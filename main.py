import os
import json
import uuid
import logging
import secrets
import time
import base64
import binascii
from pathlib import Path
from typing import Optional, List, Callable
from contextlib import asynccontextmanager
from config_loader import get_search_config, get_upload_config, cosine_to_percent, resolve_cosine_threshold
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import text
from pydantic import BaseModel, Field
import numpy as np

from database import (
    get_db, init_db, FaceLibrary, FaceMember, 
    FaceLibrarySchema, FaceMemberSchema, PaginatedResponse
)
from face_service import face_service

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if AUTH_REQUIRED and not API_KEY:
        raise RuntimeError(
            "API_KEY is not set but authentication is required. Set API_KEY "
            "(clients send it in the X-API-Key header), or set AUTH_REQUIRED=false "
            "to run without authentication (development only)."
        )

    init_db()

    # Model warmup
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    try:
        await face_service.detect_faces_async(dummy)
    except Exception as e:
        logger.warning(f"Model warmup failed: {e}")
    yield


app = FastAPI(title="ArcFace Face Recognition API", version="1.0.0", lifespan=lifespan)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    logger.exception("Unhandled exception")
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


_upload_config = get_upload_config()
ALLOWED_EXTENSIONS = set(_upload_config.get("allowed_extensions", ["jpg", "jpeg", "png", "bmp"]))
MAX_FILE_SIZE = _upload_config.get("max_file_size", 10 * 1024 * 1024)
# Coarse cap for a whole request body: /api/compare takes two files and base64 inflates by 4/3.
MAX_REQUEST_SIZE = MAX_FILE_SIZE * 2 + 1024 * 1024
CHUNK_SIZE = 1024 * 1024

API_KEY = os.environ.get("API_KEY", "")
# Fail closed: authentication is required unless it is explicitly disabled.
AUTH_REQUIRED = os.environ.get("AUTH_REQUIRED", "true").strip().lower() not in ("0", "false", "no", "off")
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()] or ["*"]
# Requests per minute per client IP, per worker. 0 disables rate limiting.
try:
    RATE_LIMIT_PER_MINUTE = max(0, int(os.environ.get("RATE_LIMIT_PER_MINUTE", "120")))
except ValueError:
    RATE_LIMIT_PER_MINUTE = 120


def _get_search_batch_size() -> int:
    """Members read per search batch (SEARCH_BATCH_SIZE env, else search.batch_size)."""
    value = os.environ.get("SEARCH_BATCH_SIZE")
    if value is None:
        value = (get_search_config() or {}).get("batch_size", 1000)
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1000


SEARCH_BATCH_SIZE = _get_search_batch_size()


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    if not API_KEY:
        # Only reachable with AUTH_REQUIRED=false: authentication is explicitly disabled.
        return await call_next(request)

    if request.url.path.startswith("/api/"):
        provided = request.headers.get("X-API-Key", "")
        # compare_digest avoids leaking the key through response timing.
        if not provided or not secrets.compare_digest(provided.encode("utf-8"), API_KEY.encode("utf-8")):
            return JSONResponse(status_code=401, content={"detail": "Missing or invalid API key. Provide via X-API-Key header."})
    return await call_next(request)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    req_id = request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
    
    body = None
    if request.method in ["POST", "PUT", "PATCH"] and not request.url.path.startswith("/api/detect"):
        content_type = request.headers.get("content-type", "")
        content_length = request.headers.get("content-length")
        if content_type.startswith("multipart/form-data"):
            # Never buffer an upload just to log it; it is already guarded by the size limit.
            body = f"<multipart body not logged: {content_type}>"
        elif content_length is None:
            body = "<body not logged: missing Content-Length>"
        elif not content_length.isdigit() or int(content_length) > MAX_REQUEST_SIZE:
            body = "<body not logged: too large>"
        else:
            try:
                body = await request.body()
                if body:
                    try:
                        body = json.loads(body)
                        if isinstance(body, dict):
                            for key in ('image', 'file'):
                                if isinstance(body.get(key), str):
                                    body = {**body, key: body[key][:30] + '...(base64 truncated)'}
                    except Exception:
                        body = str(body)[:200]
            except Exception:
                body = None
    
    logger.info(f"[{req_id}] 📥 {request.method} {request.url.path}")
    if body:
        logger.info(f"[{req_id}] 📥 Body: {body}")
    
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    
    process_time = time.time() - start_time
    logger.info(f"[{req_id}] 📤 {response.status_code} | {process_time:.3f}s")
    
    return response


class RequestBodyTooLarge(Exception):
    """Raised by BodySizeLimitMiddleware when a streamed body exceeds the limit."""


def _is_body_too_large(exc: BaseException) -> bool:
    if isinstance(exc, RequestBodyTooLarge):
        return True
    # Python 3.11+ wraps exceptions raised inside task groups in an ExceptionGroup.
    return any(_is_body_too_large(e) for e in getattr(exc, "exceptions", ()))


class BodySizeLimitMiddleware:
    """Reject oversized request bodies before anything reads them into memory.

    Content-Length is checked up front. Bodies without it (chunked transfer) are
    counted while they stream in and aborted as soon as the limit is exceeded.
    """

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for name, value in scope.get("headers", []):
            if name == b"content-length":
                try:
                    too_large = int(value) > self.max_bytes
                except ValueError:
                    await self._reject(send, 400, "Invalid Content-Length header")
                    return
                if too_large:
                    await self._reject(send)
                    return
                break

        received = 0
        response_started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise RequestBodyTooLarge()
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except BaseException as exc:
            # Nothing can be salvaged once a response has started; let it propagate.
            if response_started or not _is_body_too_large(exc):
                raise
            await self._reject(send)

    async def _reject(self, send, status_code: int = 413, detail: str = None):
        body = json.dumps({"detail": detail or f"Request body exceeds max size of {self.max_bytes} bytes"}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


class RateLimitMiddleware:
    """Per-client fixed-window request limiter (in-process, per worker).

    A coarse guard against flooding the inference endpoints. It is not a
    distributed limiter: with N workers the effective limit is N times
    ``max_requests`` per window. ``max_requests <= 0`` disables it.
    """

    def __init__(self, app, max_requests: int, window_seconds: int = 60):
        self.app = app
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets = {}

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or self.max_requests <= 0
            or not scope.get("path", "").startswith("/api/")
        ):
            await self.app(scope, receive, send)
            return

        # Keyed on the direct peer address: forwarding headers are spoofable.
        client = scope.get("client")
        key = client[0] if client else "unknown"

        now = time.monotonic()
        window_start, count = self._buckets.get(key, (now, 0))
        if now - window_start >= self.window_seconds:
            window_start, count = now, 0
        count += 1
        self._buckets[key] = (window_start, count)

        if len(self._buckets) > 10000:
            self._buckets = {
                k: v for k, v in self._buckets.items() if now - v[0] < self.window_seconds
            }

        if count > self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - window_start)))
            await self._reject(send, retry_after)
            return

        await self.app(scope, receive, send)

    async def _reject(self, send, retry_after: int):
        body = json.dumps({"detail": "Rate limit exceeded"}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 429,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"retry-after", str(retry_after).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


# Added last, so it is the outermost middleware: oversized bodies are rejected
# before the logging middleware or any route can buffer them.
app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_SIZE)
# Rejects floods before any body is read or parsed.
app.add_middleware(RateLimitMiddleware, max_requests=RATE_LIMIT_PER_MINUTE)
# Outermost as well, so CORS preflight requests are answered before auth runs.
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


def is_path_in_upload_dir(path: Path) -> bool:
    try:
        return path.resolve().absolute().parts[:len(UPLOAD_DIR.parts)] == UPLOAD_DIR.parts
    except (ValueError, OSError):
        return False


_MAGIC_BYTES = {
    b'\xff\xd8\xff': ('jpg', 'jpeg'),
    b'\x89PNG\r\n\x1a\n': ('png',),
    b'BM': ('bmp',),
}


def _get_file_ext(filename: str) -> str:
    return filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''


def validate_upload(filename: str, file_size: int, content: bytes):
    ext = _get_file_ext(filename)
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"File type '.{ext}' not allowed")

    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail=f"File exceeds max size of {MAX_FILE_SIZE} bytes")

    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    matched = False
    for magic, exts in _MAGIC_BYTES.items():
        if content[:len(magic)] == magic:
            if ext and ext not in exts:
                raise HTTPException(status_code=400, detail="File extension does not match content type")
            matched = True
            break
    if not matched:
        raise HTTPException(status_code=400, detail="File is not a supported image format")


def read_limited(read: Callable, limit: int = None) -> bytes:
    """Read from ``read(n)`` in chunks, stopping as soon as ``limit`` bytes are exceeded.

    Raises 413 before the oversized payload is fully buffered in memory.
    """
    limit = MAX_FILE_SIZE if limit is None else limit
    chunks = []
    total = 0
    while True:
        chunk = read(CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"File exceeds max size of {limit} bytes")
        chunks.append(chunk)
    return b"".join(chunks)


def read_upload_limited(file: UploadFile) -> bytes:
    """Read an uploaded file without ever buffering more than MAX_FILE_SIZE bytes."""
    return read_limited(file.file.read)


def get_import_dirs() -> List[Path]:
    """Directories that ``/members/by-path`` is allowed to read images from.

    Configured through the ``IMPORT_DIRS`` environment variable (``os.pathsep``
    separated) or ``upload.import_dirs`` in config.yaml. Defaults to ``<project>/import``.
    """
    raw = os.environ.get("IMPORT_DIRS")
    if raw is None:
        raw = _upload_config.get("import_dirs") or ["import"]
    if isinstance(raw, str):
        raw = [p for p in raw.split(os.pathsep) if p.strip()]

    dirs = []
    for entry in raw:
        path = Path(str(entry).strip()).expanduser()
        if not path.is_absolute():
            path = BASE_DIR / path
        dirs.append(path.resolve())
    return dirs


def resolve_import_path(raw_path: str) -> Path:
    """Resolve a client supplied path and confine it to the allowed import directories."""
    src = Path(raw_path).expanduser()
    if not src.is_absolute():
        src = BASE_DIR / src
    try:
        # resolve() follows symlinks, so a link cannot be used to escape the whitelist.
        src = src.resolve()
    except (OSError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid image path: {e}")

    # Whitelist first: checking existence earlier would turn this endpoint into an
    # oracle for probing arbitrary paths on the server.
    allowed = get_import_dirs()
    if not any(src == d or d in src.parents for d in allowed):
        raise HTTPException(status_code=403, detail="image_path is outside the allowed import directories")

    if not src.is_file():
        raise HTTPException(status_code=400, detail="Image file not found")
    return src


def decode_base64_image(base64_str: str) -> bytes:
    if not isinstance(base64_str, str) or not base64_str.strip():
        raise HTTPException(status_code=400, detail="Empty base64 image")

    if ',' in base64_str:
        base64_str = base64_str.split(',', 1)[1]

    # Reject oversized payloads before decoding them into memory (base64 inflates by 4/3).
    if len(base64_str) > (MAX_FILE_SIZE * 4) // 3 + 4:
        raise HTTPException(status_code=413, detail=f"File exceeds max size of {MAX_FILE_SIZE} bytes")
    
    # 修复缺失的 base64 padding
    padding = 4 - len(base64_str) % 4
    if padding != 4:
        base64_str += '=' * padding
    try:
        image_data = base64.b64decode(base64_str)
    except (binascii.Error, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {e}")
    validate_upload("image.jpg", len(image_data), image_data)
    return image_data


def save_image_bytes(image_bytes: bytes) -> Path:
    """Save image bytes to upload directory and return path."""
    filename = f"{uuid.uuid4()}.jpg"
    file_path = UPLOAD_DIR / filename
    with open(file_path, "wb") as f:
        f.write(image_bytes)
    return file_path


class Base64Request(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    image: str


class Base64SearchRequest(BaseModel):
    image: str
    top_k: int = Field(default=10, ge=1, le=1000)
    # None means "use threshold.cosine_similarity from config.yaml".
    threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    threshold_percent: float | None = Field(default=None, ge=0.0, le=100.0)


class Base64DetectRequest(BaseModel):
    image: str


class UpdateLibraryRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = None


class AddMemberRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)


class SearchRequest(BaseModel):
    top_k: int = Field(default=10, ge=1, le=1000)
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)

@app.get("/")
async def root():
    return {"message": "ArcFace Face Recognition API", "version": "1.0.0"}


@app.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "error", "database": str(e)})


class CreateLibraryRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = None


@app.post("/api/libraries", response_model=FaceLibrarySchema)
def create_library(request: CreateLibraryRequest, db: Session = Depends(get_db)):
    existing = db.query(FaceLibrary).filter(FaceLibrary.name == request.name).first()
    if existing:
        raise HTTPException(status_code=400, detail="Library name already exists")
    
    library = FaceLibrary(name=request.name, description=request.description)
    db.add(library)
    db.commit()
    db.refresh(library)
    return library


@app.get("/api/libraries", response_model=List[FaceLibrarySchema])
def list_libraries(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    query = db.query(FaceLibrary).order_by(FaceLibrary.id).offset((page - 1) * page_size).limit(page_size)
    return query.all()


@app.get("/api/libraries/{library_id}", response_model=FaceLibrarySchema)
def get_library(library_id: int, db: Session = Depends(get_db)):
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    return library


@app.put("/api/libraries/{library_id}", response_model=FaceLibrarySchema)
def update_library(library_id: int, request: UpdateLibraryRequest, db: Session = Depends(get_db)):
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    if request.name is not None:
        existing = db.query(FaceLibrary).filter(FaceLibrary.name == request.name, FaceLibrary.id != library_id).first()
        if existing:
            raise HTTPException(status_code=400, detail="Library name already exists")
        library.name = request.name
    
    if request.description is not None:
        library.description = request.description
    
    db.commit()
    db.refresh(library)
    return library


@app.delete("/api/libraries/{library_id}")
def delete_library(library_id: int, db: Session = Depends(get_db)):
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    members = db.query(FaceMember).filter(FaceMember.library_id == library_id).all()
    for m in members:
        if m.image_path and is_path_in_upload_dir(Path(m.image_path)):
            Path(m.image_path).unlink(missing_ok=True)
    db.query(FaceMember).filter(FaceMember.library_id == library_id).delete()
    db.delete(library)
    db.commit()
    return {"message": "Library deleted successfully"}


@app.get("/api/libraries/{library_id}/members", response_model=PaginatedResponse)
def list_library_members(
    library_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    total = db.query(FaceMember).filter(FaceMember.library_id == library_id).count()
    members = db.query(FaceMember).filter(FaceMember.library_id == library_id).offset((page - 1) * page_size).limit(page_size).all()
    
    items = [{"id": m.id, "record_id": m.record_id, "name": m.name, "image_path": m.image_path, "created_at": m.created_at.isoformat(), "updated_at": m.updated_at.isoformat() if m.updated_at else None} for m in members]
    
    return {"total": total, "page": page, "page_size": page_size, "items": items}


@app.post("/api/libraries/{library_id}/members")
def add_library_member(
    library_id: int,
    name: str = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    file_bytes = read_upload_limited(file)
    validate_upload(file.filename or "image.jpg", len(file_bytes), file_bytes)
    file_ext = _get_file_ext(file.filename or "image.jpg") or 'jpg'
    filename = f"{uuid.uuid4()}.{file_ext}"
    file_path = UPLOAD_DIR / filename
    
    with open(file_path, "wb") as f:
        f.write(file_bytes)
    
    try:
        embedding, face_info = face_service.extract_embedding(file_bytes)
    except Exception as e:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Face extraction failed: {str(e)}")
    
    embedding_bytes = embedding.astype(np.float32).tobytes()
    
    member = FaceMember(
        record_id=str(uuid.uuid4()),
        library_id=library_id,
        name=name,
        embedding_vector=embedding_bytes,
        image_path=str(file_path)
    )
    db.add(member)
    try:
        db.commit()
    except Exception:
        file_path.unlink(missing_ok=True)
        db.rollback()
        raise
    db.refresh(member)
    
    return {
        "id": member.id,
        "record_id": member.record_id,
        "name": member.name,
        "image_path": member.image_path,
        "face_info": face_info,
        "created_at": member.created_at.isoformat()
    }


class AddMemberByPathRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    image_path: str


@app.post("/api/libraries/{library_id}/members/by-path")
def add_library_member_by_path(
    library_id: int,
    request: AddMemberByPathRequest,
    db: Session = Depends(get_db)
):
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    src = resolve_import_path(request.image_path)

    try:
        with open(src, "rb") as f:
            file_bytes = read_limited(f.read)
    except HTTPException:
        raise
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {str(e)}")

    # Validate before writing anything, so a rejected file never lands in uploads/.
    validate_upload(src.name, len(file_bytes), file_bytes)

    file_ext = _get_file_ext(src.name) or 'jpg'
    dest = UPLOAD_DIR / f"{uuid.uuid4()}.{file_ext}"
    with open(dest, "wb") as f:
        f.write(file_bytes)

    try:
        embedding, face_info = face_service.extract_embedding(file_bytes)
    except Exception:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Face extraction failed")
    
    embedding_bytes = embedding.astype(np.float32).tobytes()
    
    member = FaceMember(
        record_id=str(uuid.uuid4()),
        library_id=library_id,
        name=request.name,
        embedding_vector=embedding_bytes,
        image_path=str(dest)
    )
    db.add(member)
    try:
        db.commit()
    except Exception:
        dest.unlink(missing_ok=True)
        db.rollback()
        raise
    db.refresh(member)
    
    return {
        "id": member.id,
        "record_id": member.record_id,
        "name": member.name,
        "image_path": member.image_path,
        "face_info": face_info,
        "created_at": member.created_at.isoformat()
    }


class UpdateMemberRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    image: str | None = None


@app.put("/api/libraries/{library_id}/members/{member_id}")
def update_library_member(
    library_id: int,
    member_id: int,
    request: UpdateMemberRequest,
    db: Session = Depends(get_db)
):
    member = db.query(FaceMember).filter(FaceMember.id == member_id, FaceMember.library_id == library_id).first()
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")
    
    if request.name is not None:
        member.name = request.name
    
    old_path = None
    new_path = None
    if request.image:
        try:
            image_bytes = decode_base64_image(request.image)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")

        # Extract first: a failure here must leave the existing image untouched.
        try:
            embedding, face_info = face_service.extract_embedding(image_bytes)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Face extraction failed: {str(e)}")

        new_path = save_image_bytes(image_bytes)
        old_path = Path(member.image_path) if member.image_path else None
        member.embedding_vector = embedding.astype(np.float32).tobytes()
        member.image_path = str(new_path)

    try:
        db.commit()
    except Exception:
        if new_path:
            new_path.unlink(missing_ok=True)
        db.rollback()
        raise
    db.refresh(member)

    # Only drop the previous image once the new one is durably recorded.
    if old_path and old_path != new_path and is_path_in_upload_dir(old_path):
        old_path.unlink(missing_ok=True)
    
    return {
        "id": member.id,
        "record_id": member.record_id,
        "name": member.name,
        "image_path": member.image_path,
        "updated_at": member.updated_at.isoformat()
    }


@app.get("/api/libraries/{library_id}/members/by-record/{record_id}")
def get_member_by_record_id(library_id: int, record_id: str, db: Session = Depends(get_db)):
    member = db.query(FaceMember).filter(FaceMember.record_id == record_id, FaceMember.library_id == library_id).first()
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")
    
    return {
        "id": member.id,
        "record_id": member.record_id,
        "name": member.name,
        "image_path": member.image_path,
        "created_at": member.created_at.isoformat()
    }


@app.delete("/api/libraries/{library_id}/members/by-record/{record_id}")
def delete_member_by_record_id(library_id: int, record_id: str, db: Session = Depends(get_db)):
    member = db.query(FaceMember).filter(FaceMember.record_id == record_id, FaceMember.library_id == library_id).first()
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")
    
    if member.image_path and is_path_in_upload_dir(Path(member.image_path)):
        Path(member.image_path).unlink(missing_ok=True)
    
    db.delete(member)
    db.commit()
    
    return {"message": "Member deleted successfully"}


@app.delete("/api/libraries/{library_id}/members/{member_id}")
def delete_library_member(library_id: int, member_id: int, db: Session = Depends(get_db)):
    member = db.query(FaceMember).filter(FaceMember.id == member_id, FaceMember.library_id == library_id).first()
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")
    
    if member.image_path and is_path_in_upload_dir(Path(member.image_path)):
        Path(member.image_path).unlink(missing_ok=True)
    
    db.delete(member)
    db.commit()
    
    return {"message": "Member deleted successfully"}


def resolve_search_threshold(top_k: int, threshold: Optional[float] = None, threshold_percent: Optional[float] = None) -> float:
    """Validate search parameters and resolve the cosine threshold to use."""
    if top_k < 1 or top_k > 1000:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 1000")
    if threshold is not None and not -1.0 <= threshold <= 1.0:
        raise HTTPException(status_code=400, detail="threshold must be between -1 and 1")
    if threshold_percent is not None and not 0.0 <= threshold_percent <= 100.0:
        raise HTTPException(status_code=400, detail="threshold_percent must be between 0 and 100")

    try:
        return resolve_cosine_threshold(threshold, threshold_percent)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


def _iter_member_batches(db: Session, library_id: int, batch_size: int):
    """Yield (id, name, embedding) rows of a library in bounded batches."""
    query = (
        db.query(FaceMember.id, FaceMember.name, FaceMember.embedding_vector)
        .filter(FaceMember.library_id == library_id)
        .order_by(FaceMember.id)
        .yield_per(batch_size)
    )
    batch = []
    for member_id, name, blob in query:
        batch.append((member_id, name, blob))
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def search_members(db: Session, library_id: int, query_embedding, top_k: int, threshold: float):
    """1:N search that never loads every embedding of the library at once.

    Members are streamed in batches of SEARCH_BATCH_SIZE; each batch is scored
    on its own and only the best top_k matches are kept, so peak memory scales
    with the batch size instead of the library size.
    """
    query_embedding = np.asarray(query_embedding, dtype=np.float32).ravel()
    dim = int(query_embedding.size)
    expected_bytes = dim * 4

    matches = []
    skipped = 0
    for batch in _iter_member_batches(db, library_id, SEARCH_BATCH_SIZE):
        member_ids, names, blobs = [], [], []
        for member_id, name, blob in batch:
            if blob is None or len(blob) != expected_bytes:
                # A corrupt or differently sized vector must not break the search.
                logger.warning(f"Skipping member {member_id}: embedding is not {dim} float32 values")
                skipped += 1
                continue
            member_ids.append(member_id)
            names.append(name)
            blobs.append(blob)

        if not member_ids:
            continue

        matrix = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(member_ids), dim)
        matches.extend(face_service.search_faces(query_embedding, matrix, member_ids, names, top_k, threshold))
        if len(matches) > top_k:
            matches.sort(key=lambda r: r["similarity"], reverse=True)
            del matches[top_k:]

    matches.sort(key=lambda r: r["similarity"], reverse=True)
    return matches[:top_k], skipped


class SearchJsonRequest(BaseModel):
    library_id: int | None = None
    image: str | None = None
    file: str | None = None
    top_k: int = Field(default=10, ge=1, le=1000)
    # None means "use threshold.cosine_similarity from config.yaml".
    threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    threshold_percent: float | None = Field(default=None, ge=0.0, le=100.0)


@app.post("/api/search")
def search_face(
    library_id: Optional[int] = Form(None),
    file: UploadFile = File(None),
    top_k: int = Form(10),
    threshold: Optional[float] = Form(None),
    threshold_percent: Optional[float] = Form(None),
    image: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    if not library_id:
        raise HTTPException(status_code=400, detail="library_id is required")

    # Cheap validation first: never run inference for a request we will reject.
    resolved_threshold = resolve_search_threshold(top_k, threshold, threshold_percent)
    
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    if file:
        file_bytes = read_upload_limited(file)
        validate_upload(file.filename or "image.jpg", len(file_bytes), file_bytes)
        # No temp file needed - process directly from bytes
        try:
            query_embedding, face_info = face_service.extract_embedding(file_bytes)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Face extraction failed: {str(e)}")
    elif image:
        try:
            image_bytes = decode_base64_image(image)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
        
        try:
            query_embedding, face_info = face_service.extract_embedding(image_bytes)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Face extraction failed: {str(e)}")
    else:
        raise HTTPException(status_code=400, detail="file or image is required")
    
    results, skipped = search_members(db, library_id, query_embedding, top_k, resolved_threshold)

    return {
        "query_face": face_info,
        "results": results,
        "threshold": resolved_threshold,
        "threshold_percent": cosine_to_percent(resolved_threshold),
        "skipped_members": skipped
    }


@app.post("/api/search/json")
def search_face_json(
    request: SearchJsonRequest,
    db: Session = Depends(get_db)
):
    if request.library_id is None:
        raise HTTPException(status_code=400, detail="library_id is required")

    resolved_threshold = resolve_search_threshold(request.top_k, request.threshold, request.threshold_percent)

    library = db.query(FaceLibrary).filter(FaceLibrary.id == request.library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    base64_image = request.image or request.file
    if not base64_image:
        raise HTTPException(status_code=400, detail="image or file is required")
    
    try:
        image_bytes = decode_base64_image(base64_image)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    
    try:
        query_embedding, face_info = face_service.extract_embedding(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face extraction failed: {str(e)}")
    
    results, skipped = search_members(db, request.library_id, query_embedding, request.top_k, resolved_threshold)

    return {
        "query_face": face_info,
        "results": results,
        "threshold": resolved_threshold,
        "threshold_percent": cosine_to_percent(resolved_threshold),
        "skipped_members": skipped
    }


@app.post("/api/detect")
def detect_face(file: UploadFile = File(...)):
    file_bytes = read_upload_limited(file)
    validate_upload(file.filename or "image.jpg", len(file_bytes), file_bytes)
    
    try:
        faces = face_service.detect_faces(file_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    return {"faces": faces, "count": len(faces)}


@app.post("/api/detect/confidence")
def detect_face_with_confidence(file: UploadFile = File(...)):
    file_bytes = read_upload_limited(file)
    validate_upload(file.filename or "image.jpg", len(file_bytes), file_bytes)
    
    try:
        faces = face_service.detect_faces_with_confidence(file_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    
    return {"faces": faces, "count": len(faces)}


@app.post("/api/libraries/{library_id}/members/base64")
def add_member_by_base64(
    library_id: int,
    request: Base64Request,
    db: Session = Depends(get_db)
):
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    try:
        image_bytes = decode_base64_image(request.image)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    
    try:
        embedding, face_info = face_service.extract_embedding(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face extraction failed: {str(e)}")
    
    # Save image to disk for reference (still needed for member records)
    filename = f"{uuid.uuid4()}.jpg"
    file_path = UPLOAD_DIR / filename
    with open(file_path, "wb") as f:
        f.write(image_bytes)
    
    embedding_bytes = embedding.astype(np.float32).tobytes()
    
    member = FaceMember(
        record_id=str(uuid.uuid4()),
        library_id=library_id,
        name=request.name,
        embedding_vector=embedding_bytes,
        image_path=str(file_path)
    )
    db.add(member)
    try:
        db.commit()
    except Exception:
        file_path.unlink(missing_ok=True)
        db.rollback()
        raise
    db.refresh(member)
    
    return {
        "id": member.id,
        "record_id": member.record_id,
        "name": member.name,
        "image_path": member.image_path,
        "face_info": face_info,
        "created_at": member.created_at.isoformat()
    }


@app.post("/api/search/base64")
def search_face_by_base64(
    library_id: int,
    request: Base64SearchRequest,
    db: Session = Depends(get_db)
):
    resolved_threshold = resolve_search_threshold(request.top_k, request.threshold, request.threshold_percent)

    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    
    try:
        image_bytes = decode_base64_image(request.image)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    
    try:
        query_embedding, face_info = face_service.extract_embedding(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face extraction failed: {str(e)}")
    
    results, skipped = search_members(db, library_id, query_embedding, request.top_k, resolved_threshold)

    return {
        "query_face": face_info,
        "results": results,
        "threshold": resolved_threshold,
        "threshold_percent": cosine_to_percent(resolved_threshold),
        "skipped_members": skipped
    }


@app.post("/api/detect/base64")
def detect_face_by_base64(request: Base64DetectRequest):
    try:
        image_bytes = decode_base64_image(request.image)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    
    try:
        faces = face_service.detect_faces(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face detection failed: {str(e)}")
    
    return {"faces": faces, "count": len(faces)}


@app.post("/api/detect/confidence/base64")
def detect_face_confidence_by_base64(request: Base64DetectRequest):
    try:
        image_bytes = decode_base64_image(request.image)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    
    try:
        faces = face_service.detect_faces_with_confidence(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Face detection failed: {str(e)}")
    
    return {"faces": faces, "count": len(faces)}


@app.post("/api/compare")
def compare_faces(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
):
    try:
        bytes1 = read_upload_limited(image1)
        bytes2 = read_upload_limited(image2)
        validate_upload(image1.filename or "image.jpg", len(bytes1), bytes1)
        validate_upload(image2.filename or "image.jpg", len(bytes2), bytes2)

        result = face_service.compare_faces(bytes1, bytes2)
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    from database import DATABASE_URL

    import uvicorn
    workers = 1
    if DATABASE_URL and not DATABASE_URL.startswith("sqlite"):
        workers = 4
    else:
        logger.warning("SQLite detected — forcing workers=1 to avoid 'database is locked' errors. Use PostgreSQL for multi-worker deployment.")

    uvicorn.run("main:app", host="0.0.0.0", port=8000, workers=workers, reload=True)
