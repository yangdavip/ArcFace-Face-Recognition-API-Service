import asyncio
import binascii
import io
import logging
import math
import os
import secrets
import time
import uuid
import base64
from contextlib import asynccontextmanager
from datetime import timezone
from pathlib import Path
from typing import Callable, List, Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
try:
    from PIL import Image
except ImportError:  # pragma: no cover - Pillow is declared in requirements, fallback is defensive
    Image = None
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
import starlette.exceptions

from config_loader import (
    ConfigError,
    cosine_to_percent,
    get_search_config,
    get_upload_config,
    is_docs_enabled,
    resolve_cosine_threshold,
)
from database import (
    FaceLibrary,
    FaceLibrarySchema,
    FaceMember,
    PaginatedResponse,
    get_db,
)
from face_service import (
    FaceModelUnavailableError,
    FaceNotFoundError,
    ImageDecodeError,
    MultipleFacesError,
    face_service,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", str(BASE_DIR / "uploads")))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _resolve_max_request_size(max_file_size: int) -> int:
    """Per-request byte cap; overridable via MAX_REQUEST_SIZE env (bytes)."""
    raw = os.environ.get("MAX_REQUEST_SIZE")
    if raw is not None:
        try:
            parsed = int(raw)
            if parsed > 0:
                return parsed
        except ValueError:
            pass
    # /api/compare takes two files and base64/multipart inflates the payload.
    return max_file_size * 2 + 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    if AUTH_REQUIRED and not API_KEY:
        raise RuntimeError(
            "API_KEY is not set but authentication is required. Set API_KEY "
            "(clients send it in the X-API-Key header), or set AUTH_REQUIRED=false "
            "to run without authentication (development only)."
        )

    # Fail fast at boot on an invalid configured threshold instead of per-request 500s.
    try:
        resolve_cosine_threshold()
    except ConfigError as e:
        raise RuntimeError(f"Invalid threshold configuration: {e}") from e

    # Apply Alembic migrations (adopting legacy create_all schemas safely).
    from startup import ensure_database_schema
    await asyncio.to_thread(ensure_database_schema)

    # Model warmup (non-fatal: lazy service retries on first real request).
    if _env_flag("MODEL_WARMUP", True):
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        try:
            await face_service.detect_faces_async(dummy)
        except Exception as e:
            logger.warning("Model warmup failed (will retry on first request): %s", e)
    yield


_docs_enabled = is_docs_enabled()
app = FastAPI(
    title="ArcFace Face Recognition API",
    version="1.0.0",
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
    lifespan=lifespan,
)


@app.exception_handler(starlette.exceptions.HTTPException)
async def http_exception_handler(request: Request, exc: starlette.exceptions.HTTPException):
    # Starlette wraps body-stream errors from form parsing in HTTPException(400);
    # when the cause is our body-size guard, surface 413 rather than 400.
    if _is_body_too_large(exc):
        return JSONResponse(status_code=413, content={"detail": "Request body exceeds the maximum allowed size"})
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    if _is_body_too_large(exc):
        return JSONResponse(status_code=413, content={"detail": "Request body exceeds the maximum allowed size"})
    return JSONResponse(status_code=422, content=jsonable_encoder({"detail": exc.errors()}))


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, HTTPException):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


_upload_config = get_upload_config() or {}
ALLOWED_EXTENSIONS = {str(e).strip().lower().lstrip(".") for e in _upload_config.get("allowed_extensions", ["jpg", "jpeg", "png", "bmp"])}
MAX_FILE_SIZE = int(_upload_config.get("max_file_size", 10 * 1024 * 1024))
# Coarse cap for a whole request body; MAX_REQUEST_SIZE env overrides it.
MAX_REQUEST_SIZE = _resolve_max_request_size(MAX_FILE_SIZE)
# Guard against decompression bombs before full pixel buffers are allocated.
MAX_IMAGE_PIXELS = int(os.environ.get("MAX_IMAGE_PIXELS", str(50_000_000)))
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


async def auth_middleware(request: Request, call_next):
    if not request.url.path.startswith("/api/"):
        return await call_next(request)

    # Read module-level state dynamically (supports runtime config changes / tests).
    if not AUTH_REQUIRED:
        return await call_next(request)

    if not API_KEY:
        # Never fail open if AUTH_REQUIRED is enabled without a configured key.
        logger.error("AUTH_REQUIRED is true but API_KEY is empty; rejecting request")
        return JSONResponse(
            status_code=503,
            content={"detail": "Authentication is enabled but API_KEY is not configured on the server."},
        )

    provided = request.headers.get("X-API-Key", "")
    # compare_digest avoids leaking the key through response timing.
    if not provided or not secrets.compare_digest(provided.encode("utf-8"), API_KEY.encode("utf-8")):
        return JSONResponse(
            status_code=401,
            content={"detail": "Missing or invalid API key. Provide via X-API-Key header."},
        )
    return await call_next(request)


async def log_requests(request: Request, call_next):
    start_time = time.monotonic()
    raw_id = (request.headers.get("X-Request-ID") or "")[:64]
    if raw_id.isascii() and raw_id and all(ch.isalnum() or ch in "-_" for ch in raw_id):
        req_id = raw_id
    else:
        req_id = str(uuid.uuid4())

    # Never buffer request bodies in middleware (keeps memory bounded and avoids double reads).
    logger.info(
        "[%s] -> %s %s content_type=%s content_length=%s",
        req_id, request.method, request.url.path,
        request.headers.get("content-type", "-"), request.headers.get("content-length", "-"),
    )

    try:
        response = await call_next(request)
    except Exception:
        # Handle unexpected exceptions here (rather than only in ServerErrorMiddleware)
        # so the 500 response also carries X-Request-ID and passes through CORS.
        logger.exception("[%s] <- 500 unhandled exception on %s %s", req_id, request.method, request.url.path)
        response = JSONResponse(status_code=500, content={"detail": "Internal server error"})
    response.headers["X-Request-ID"] = req_id

    process_time = time.monotonic() - start_time
    logger.info("[%s] <- %s %.3fs", req_id, response.status_code, process_time)
    return response


class RequestBodyTooLarge(Exception):
    """Raised by BodySizeLimitMiddleware when a streamed body exceeds the limit."""


def _is_body_too_large(exc: BaseException) -> bool:
    seen = set()
    stack = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, RequestBodyTooLarge):
            return True
        # Python 3.11+ wraps exceptions raised inside task groups in an ExceptionGroup.
        stack.extend(getattr(current, "exceptions", ()) or ())
        stack.append(current.__cause__)
        stack.append(current.__context__)
    return False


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

        content_lengths = [
            value for name, value in scope.get("headers", []) if name.lower() == b"content-length"
        ]
        if content_lengths:
            try:
                parsed = {int(value) for value in content_lengths}
            except ValueError:
                await self._reject(send, 400, "Invalid Content-Length header")
                return
            if len(parsed) != 1 or next(iter(parsed)) < 0:
                await self._reject(send, 400, "Invalid Content-Length header")
                return
            if next(iter(parsed)) > self.max_bytes:
                await self._reject(send)
                return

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
        body = json_dumps_bytes({"detail": detail or f"Request body exceeds max size of {self.max_bytes} bytes"})
        await send({
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})


def json_dumps_bytes(obj) -> bytes:
    import json
    return json.dumps(obj).encode("utf-8")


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
            or scope.get("method") == "OPTIONS"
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
            if len(self._buckets) > 50000:
                # Hard cap against memory growth from many distinct client IPs.
                self._buckets.clear()

        if count > self.max_requests:
            retry_after = max(1, int(math.ceil(self.window_seconds - (now - window_start))))
            await self._reject(send, retry_after)
            return

        await self.app(scope, receive, send)

    async def _reject(self, send, retry_after: int):
        body = json_dumps_bytes({"detail": "Rate limit exceeded"})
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


# Register inner-to-outer: add_middleware prepends to user_middleware.
# Effective outer->inner order:
#   CORS -> log_requests (X-Request-ID) -> RateLimit -> BodySizeLimit -> Auth -> Route.
# CORS is outermost so 429/413/500 responses still get CORS headers and preflight
# OPTIONS never touches rate limiting or auth. Auth runs before body consumption.
app.add_middleware(BaseHTTPMiddleware, dispatch=auth_middleware)
app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_SIZE)
app.add_middleware(RateLimitMiddleware, max_requests=RATE_LIMIT_PER_MINUTE)
app.add_middleware(BaseHTTPMiddleware, dispatch=log_requests)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


def is_path_in_upload_dir(path: Path) -> bool:
    try:
        upload_root = Path(UPLOAD_DIR).resolve()
        target = Path(path).resolve()
        return target == upload_root or upload_root in target.parents
    except (ValueError, OSError, RuntimeError):
        return False


_MAGIC_BYTES = (
    (b'\xff\xd8\xff', ('jpg', 'jpeg')),
    (b'\x89PNG\r\n\x1a\n', ('png',)),
    (b'BM', ('bmp',)),
)


def _get_file_ext(filename: str) -> str:
    return filename.rsplit('.', 1)[-1].lower() if filename and '.' in filename else ''


def _match_magic(content: bytes):
    for magic, exts in _MAGIC_BYTES:
        if content[:len(magic)] == magic:
            return exts
    return None


def _detected_extension(content: bytes, default: str = "jpg") -> str:
    matched = _match_magic(content)
    if not matched:
        return default if default in ALLOWED_EXTENSIONS else "jpg"
    return "jpg" if "jpg" in matched else matched[0]


def validate_upload(filename: Optional[str], file_size: int, content: bytes) -> str:
    """Validate extension, size, magic bytes, and actual image decodability.

    Returns the canonical extension (jpg/png/bmp). Raises HTTPException on failure:
    400 for invalid content/format, 413 for size violations.
    """
    ext = _get_file_ext(filename or "")
    allowed = {str(e).lower().lstrip('.') for e in ALLOWED_EXTENSIONS}
    if ext and ext not in allowed:
        raise HTTPException(status_code=400, detail=f"File type '.{ext}' not allowed")

    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail=f"File exceeds max size of {MAX_FILE_SIZE} bytes")

    if not content:
        raise HTTPException(status_code=400, detail="Empty file")

    matched = _match_magic(content)
    if not matched:
        raise HTTPException(status_code=400, detail="File is not a supported image format")
    if ext and ext not in matched:
        raise HTTPException(status_code=400, detail="File extension does not match content type")

    # Read image dimensions from headers first (when Pillow is present) to guard against bombs.
    if Image is not None:
        try:
            with Image.open(io.BytesIO(content)) as pil_img:
                width, height = pil_img.size
        except Exception:
            raise HTTPException(status_code=400, detail="File is not a valid image") from None
        if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
            raise HTTPException(status_code=400, detail="Image dimensions are invalid or too large")

    # Confirm the actual pixel data decodes (magic bytes alone are trivial to fake).
    try:
        img = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception:
        img = None
    if img is None or getattr(img, "size", 0) == 0:
        raise HTTPException(status_code=400, detail="File is not a decodable image")
    if img.shape[0] <= 0 or img.shape[1] <= 0 or img.shape[0] * img.shape[1] > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=400, detail="Image dimensions are invalid or too large")

    return "jpg" if "jpg" in matched else matched[0]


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
        raw = (get_upload_config() or {}).get("import_dirs") or ["import"]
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

    raw = base64_str.strip()
    if raw.lower().startswith("data:"):
        if "," not in raw:
            raise HTTPException(status_code=400, detail="Invalid data URI")
        header, raw = raw.split(",", 1)
        if ";base64" not in header.lower():
            raise HTTPException(status_code=400, detail="Data URI must be base64 encoded")
    elif "," in raw:
        raise HTTPException(status_code=400, detail="Invalid base64 image")

    # Strip whitespace/newlines commonly present in MIME-encoded base64.
    clean = "".join(raw.split())

    # Reject oversized payloads before decoding them into memory (base64 inflates by 4/3).
    if len(clean) > (MAX_FILE_SIZE * 4) // 3 + 4:
        raise HTTPException(status_code=413, detail=f"File exceeds max size of {MAX_FILE_SIZE} bytes")

    # A length congruent to 1 (mod 4) is never valid base64, even with padding.
    if len(clean) % 4 == 1:
        raise HTTPException(status_code=400, detail="Invalid base64 image length")

    clean += "=" * ((-len(clean)) % 4)
    try:
        image_data = base64.b64decode(clean, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64 image") from None

    validate_upload("", len(image_data), image_data)
    return image_data


def _write_image_atomic(image_bytes: bytes, ext: str) -> Path:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_ext = ext if ext in ALLOWED_EXTENSIONS else "jpg"
    final_path = UPLOAD_DIR / f"{uuid.uuid4()}.{safe_ext}"
    tmp_path = UPLOAD_DIR / f".{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            f.write(image_bytes)
        os.replace(tmp_path, final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return final_path


def save_image_bytes(image_bytes: bytes) -> Path:
    """Save validated image bytes to upload directory with a matching extension."""
    return _write_image_atomic(image_bytes, _detected_extension(image_bytes))


def _safe_unlink(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        if is_path_in_upload_dir(path):
            path.unlink(missing_ok=True)
    except OSError as e:
        logger.warning("Failed to remove image file %s: %s", path, e)


def _embedding_to_bytes(embedding) -> bytes:
    arr = np.asarray(embedding, dtype=np.float32).ravel()
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("Model returned an invalid embedding")
    norm = float(np.linalg.norm(arr))
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("Model returned a zero-norm embedding")
    return (arr / norm).tobytes()


def _extract_embedding_or_raise(image_bytes: bytes):
    """Run embedding extraction with uniform HTTP error mapping.

    - 400: bad image / no face / multiple faces / invalid embedding (client input)
    - 503: recognition model unavailable or failed to initialize (server state)
    - 500: unexpected server/runtime failure (logged with stack trace, not leaked)
    """
    try:
        embedding, face_info = face_service.extract_embedding(image_bytes)
        return _embedding_to_bytes(embedding), face_info
    except HTTPException:
        raise
    except (ImageDecodeError, FaceNotFoundError, MultipleFacesError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FaceModelUnavailableError as e:
        logger.error("Face recognition model unavailable: %s", e)
        raise HTTPException(status_code=503, detail="Face recognition model is unavailable") from e
    except RuntimeError as e:
        if "initialization failed" in str(e):
            logger.error("Face service initialization failed: %s", e)
            raise HTTPException(status_code=503, detail="Face recognition model is unavailable") from e
        logger.exception("Face embedding extraction runtime failure")
        raise HTTPException(status_code=500, detail="Face extraction failed due to an internal error") from e
    except Exception as e:
        logger.exception("Unexpected error during face embedding extraction")
        raise HTTPException(status_code=500, detail="Face extraction failed due to an internal error") from e


def _detect_faces_or_raise(image_bytes: bytes, with_confidence: bool = False):
    try:
        if with_confidence:
            return face_service.detect_faces_with_confidence(image_bytes)
        return face_service.detect_faces(image_bytes)
    except HTTPException:
        raise
    except (ImageDecodeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FaceModelUnavailableError as e:
        logger.error("Face detection model unavailable: %s", e)
        raise HTTPException(status_code=503, detail="Face detection model is unavailable") from e
    except Exception:
        logger.exception("Unexpected error during face detection")
        raise HTTPException(status_code=500, detail="Face detection failed due to an internal error") from None


class MemberResponse(BaseModel):
    id: int
    record_id: str
    library_id: int
    name: str
    image_path: Optional[str] = None
    image_url: Optional[str] = None
    face_info: Optional[dict] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


def _member_response(member: FaceMember, face_info: Optional[dict] = None) -> dict:
    def _iso_utc(dt):
        if dt is None:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()

    return {
        "id": member.id,
        "record_id": member.record_id,
        "library_id": member.library_id,
        "name": member.name,
        "image_path": member.image_path,
        "image_url": f"/api/libraries/{member.library_id}/members/{member.id}/image" if member.image_path else None,
        "face_info": face_info,
        "created_at": _iso_utc(member.created_at),
        "updated_at": _iso_utc(member.updated_at),
    }


def _commit_or_500(db: Session, cleanup_path: Optional[Path] = None):
    try:
        db.commit()
    except IntegrityError as e:
        db.rollback()
        if cleanup_path is not None:
            _safe_unlink(cleanup_path)
        logger.warning("Database integrity error on commit: %s", e)
        raise HTTPException(status_code=409, detail="Resource conflict (duplicate or invalid reference)") from e
    except Exception:
        db.rollback()
        if cleanup_path is not None:
            _safe_unlink(cleanup_path)
        raise


def _get_library_or_404(db: Session, library_id: int) -> FaceLibrary:
    library = db.query(FaceLibrary).filter(FaceLibrary.id == library_id).first()
    if not library:
        raise HTTPException(status_code=404, detail="Library not found")
    return library


def _validate_member_name(name: Optional[str]) -> str:
    """Strip surrounding whitespace and reject blank/overlong names (same rule as library names)."""
    clean = (name or "").strip()
    if not clean:
        raise HTTPException(status_code=400, detail="Member name cannot be blank")
    if len(clean) > 100:
        raise HTTPException(status_code=400, detail="Member name must be at most 100 characters")
    return clean


def _get_member_or_404(db: Session, library_id: int, member_id: int) -> FaceMember:
    member = (
        db.query(FaceMember)
        .filter(FaceMember.id == member_id, FaceMember.library_id == library_id)
        .first()
    )
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")
    return member


class CreateLibraryRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = None


class UpdateLibraryRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    description: str | None = None


class Base64Request(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    image: str


class AddMemberByPathRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    image_path: str


class UpdateMemberRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=100)
    image: str | None = None


class Base64DetectRequest(BaseModel):
    image: str


class Base64SearchRequest(BaseModel):
    image: str
    # Ranges validated in resolve_search_threshold so JSON and multipart return the same 400 status.
    top_k: int = 10
    threshold: float | None = None
    threshold_percent: float | None = None


class SearchJsonRequest(BaseModel):
    library_id: int | None = None
    image: str | None = None
    file: str | None = None
    top_k: int = 10
    threshold: float | None = None
    threshold_percent: float | None = None


@app.get("/")
async def root():
    return {"message": "ArcFace Face Recognition API", "version": app.version}


@app.get("/health")
def health(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception:
        logger.exception("Database health check failed")
        return JSONResponse(status_code=503, content={"status": "error", "database": "disconnected"})


@app.post("/api/libraries", response_model=FaceLibrarySchema)
def create_library(request: CreateLibraryRequest, db: Session = Depends(get_db)):
    name = request.name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Library name cannot be blank")
    existing = db.query(FaceLibrary).filter(FaceLibrary.name == name).first()
    if existing:
        raise HTTPException(status_code=400, detail="Library name already exists")

    library = FaceLibrary(name=name, description=request.description)
    db.add(library)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=400, detail="Library name already exists") from None
    db.refresh(library)
    return library


@app.get("/api/libraries", response_model=List[FaceLibrarySchema])
def list_libraries(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db)
):
    query = (
        db.query(FaceLibrary)
        .order_by(FaceLibrary.id)
        .offset((page - 1) * page_size)
        .limit(page_size)
    )
    return query.all()


@app.get("/api/libraries/{library_id}", response_model=FaceLibrarySchema)
def get_library(library_id: int, db: Session = Depends(get_db)):
    return _get_library_or_404(db, library_id)


@app.put("/api/libraries/{library_id}", response_model=FaceLibrarySchema)
def update_library(library_id: int, request: UpdateLibraryRequest, db: Session = Depends(get_db)):
    library = _get_library_or_404(db, library_id)

    if request.name is not None:
        name = request.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Library name cannot be blank")
        existing = (
            db.query(FaceLibrary)
            .filter(FaceLibrary.name == name, FaceLibrary.id != library_id)
            .first()
        )
        if existing:
            raise HTTPException(status_code=400, detail="Library name already exists")
        library.name = name

    # Distinguish "field omitted" (keep existing) from explicit `"description": null` (clear to NULL).
    if "description" in request.model_fields_set:
        library.description = request.description

    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=400, detail="Library name already exists") from None
    db.refresh(library)
    return library


@app.delete("/api/libraries/{library_id}")
def delete_library(library_id: int, db: Session = Depends(get_db)):
    library = _get_library_or_404(db, library_id)

    image_paths = [
        Path(row[0])
        for row in db.query(FaceMember.image_path).filter(FaceMember.library_id == library_id).all()
        if row[0]
    ]

    # Commit the database deletion first (DB-level ON DELETE CASCADE removes members);
    # only unlink files once the database change is durable.
    db.query(FaceMember).filter(FaceMember.library_id == library_id).delete(synchronize_session=False)
    db.delete(library)
    _commit_or_500(db)

    for path in image_paths:
        _safe_unlink(path)

    return {"message": "Library deleted successfully"}


@app.get("/api/libraries/{library_id}/members", response_model=PaginatedResponse)
def list_library_members(
    library_id: int,
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=100),
    db: Session = Depends(get_db)
):
    _get_library_or_404(db, library_id)

    total = db.query(FaceMember).filter(FaceMember.library_id == library_id).count()
    members = (
        db.query(FaceMember)
        .filter(FaceMember.library_id == library_id)
        .order_by(FaceMember.id)
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return {"total": total, "page": page, "page_size": page_size, "items": members}


@app.post("/api/libraries/{library_id}/members", response_model=MemberResponse)
def add_library_member(
    library_id: int,
    name: str = Form(..., min_length=1, max_length=100),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    _get_library_or_404(db, library_id)
    clean_name = _validate_member_name(name)

    file_bytes = read_upload_limited(file)
    ext = validate_upload(file.filename or "", len(file_bytes), file_bytes)
    # Release the DB connection before running ONNX inference; reacquired on commit.
    db.close()
    embedding_bytes, face_info = _extract_embedding_or_raise(file_bytes)

    file_path = _write_image_atomic(file_bytes, ext)
    member = FaceMember(
        record_id=str(uuid.uuid4()),
        library_id=library_id,
        name=clean_name,
        embedding_vector=embedding_bytes,
        image_path=str(file_path),
    )
    db.add(member)
    _commit_or_500(db, cleanup_path=file_path)
    db.refresh(member)
    return _member_response(member, face_info)


@app.post("/api/libraries/{library_id}/members/by-path", response_model=MemberResponse)
def add_library_member_by_path(
    library_id: int,
    request: AddMemberByPathRequest,
    db: Session = Depends(get_db)
):
    _get_library_or_404(db, library_id)
    clean_name = _validate_member_name(request.name)
    src = resolve_import_path(request.image_path)

    try:
        with open(src, "rb") as f:
            file_bytes = read_limited(f.read)
    except HTTPException:
        raise
    except OSError as e:
        raise HTTPException(status_code=400, detail="Failed to read image file") from e

    ext = validate_upload(src.name, len(file_bytes), file_bytes)
    db.close()
    embedding_bytes, face_info = _extract_embedding_or_raise(file_bytes)

    dest = _write_image_atomic(file_bytes, ext)
    member = FaceMember(
        record_id=str(uuid.uuid4()),
        library_id=library_id,
        name=clean_name,
        embedding_vector=embedding_bytes,
        image_path=str(dest),
    )
    db.add(member)
    _commit_or_500(db, cleanup_path=dest)
    db.refresh(member)
    return _member_response(member, face_info)


@app.put("/api/libraries/{library_id}/members/{member_id}", response_model=MemberResponse)
def update_library_member(
    library_id: int,
    member_id: int,
    request: UpdateMemberRequest,
    db: Session = Depends(get_db)
):
    member = _get_member_or_404(db, library_id, member_id)

    clean_name = _validate_member_name(request.name) if request.name is not None else None
    old_path = Path(member.image_path) if member.image_path else None
    new_path = None
    face_info = None

    if request.image:
        image_bytes = decode_base64_image(request.image)
        # Extract before touching DB or disk: a failure leaves existing data untouched.
        db.close()
        embedding_bytes, face_info = _extract_embedding_or_raise(image_bytes)
        try:
            new_path = _write_image_atomic(image_bytes, _detected_extension(image_bytes))
            # Re-attach to a live session after closing the connection for inference.
            member = _get_member_or_404(db, library_id, member_id)
            old_path = Path(member.image_path) if member.image_path else None
            member.embedding_vector = embedding_bytes
            member.image_path = str(new_path)
        except HTTPException:
            _safe_unlink(new_path)
            raise

    if clean_name is not None:
        member.name = clean_name

    _commit_or_500(db, cleanup_path=new_path)

    db.refresh(member)

    # Only drop the previous image once the new one is durably recorded.
    if old_path and old_path != new_path:
        _safe_unlink(old_path)

    return _member_response(member, face_info)


@app.get("/api/libraries/{library_id}/members/{member_id}", response_model=MemberResponse)
def get_library_member(library_id: int, member_id: int, db: Session = Depends(get_db)):
    member = _get_member_or_404(db, library_id, member_id)
    return _member_response(member)


@app.get("/api/libraries/{library_id}/members/{member_id}/image")
def get_library_member_image(library_id: int, member_id: int, db: Session = Depends(get_db)):
    """Authenticated image download (requires X-API-Key when AUTH_REQUIRED is true)."""
    member = _get_member_or_404(db, library_id, member_id)
    if not member.image_path:
        raise HTTPException(status_code=404, detail="Member image not found")
    path = Path(member.image_path)
    if not is_path_in_upload_dir(path) or not path.is_file():
        raise HTTPException(status_code=404, detail="Member image file not available")
    media_types = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".bmp": "image/bmp"}
    return FileResponse(path, media_type=media_types.get(path.suffix.lower(), "application/octet-stream"))


@app.get("/api/libraries/{library_id}/members/by-record/{record_id}", response_model=MemberResponse)
def get_member_by_record_id(library_id: int, record_id: str, db: Session = Depends(get_db)):
    member = (
        db.query(FaceMember)
        .filter(FaceMember.record_id == record_id, FaceMember.library_id == library_id)
        .first()
    )
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")
    return _member_response(member)


@app.delete("/api/libraries/{library_id}/members/by-record/{record_id}")
def delete_member_by_record_id(library_id: int, record_id: str, db: Session = Depends(get_db)):
    member = (
        db.query(FaceMember)
        .filter(FaceMember.record_id == record_id, FaceMember.library_id == library_id)
        .first()
    )
    if not member:
        raise HTTPException(status_code=404, detail="Member not found")

    image_path = Path(member.image_path) if member.image_path else None
    db.delete(member)
    _commit_or_500(db)
    _safe_unlink(image_path)
    return {"message": "Member deleted successfully"}


@app.delete("/api/libraries/{library_id}/members/{member_id}")
def delete_library_member(library_id: int, member_id: int, db: Session = Depends(get_db)):
    member = _get_member_or_404(db, library_id, member_id)
    image_path = Path(member.image_path) if member.image_path else None
    db.delete(member)
    _commit_or_500(db)
    _safe_unlink(image_path)
    return {"message": "Member deleted successfully"}


def resolve_search_threshold(top_k: int, threshold: Optional[float] = None, threshold_percent: Optional[float] = None) -> float:
    """Validate search parameters and resolve the cosine threshold to use."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 1000:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 1000")
    if threshold is not None:
        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="threshold must be a number between -1 and 1") from None
        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise HTTPException(status_code=400, detail="threshold must be between -1 and 1")
    if threshold_percent is not None:
        try:
            threshold_percent = float(threshold_percent)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="threshold_percent must be a number between 0 and 100") from None
        if not math.isfinite(threshold_percent) or not 0.0 <= threshold_percent <= 100.0:
            raise HTTPException(status_code=400, detail="threshold_percent must be between 0 and 100")

    try:
        return resolve_cosine_threshold(threshold, threshold_percent)
    except ConfigError as e:
        logger.error("Invalid threshold configuration: %s", e)
        raise HTTPException(status_code=500, detail="Server threshold configuration is invalid") from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


def _iter_member_batches(db: Session, library_id: int, batch_size: int):
    """Yield (id, name, embedding) rows in bounded keyset-paginated batches.

    Unlike a server-side cursor kept open across the whole scan, keyset pagination
    issues one short SELECT per batch and releases the transaction between batches
    so no DB lock or MVCC snapshot is held while model inference runs.
    """
    batch_size = max(1, int(batch_size))
    last_id = 0
    try:
        while True:
            rows = (
                db.query(FaceMember.id, FaceMember.name, FaceMember.embedding_vector)
                .filter(FaceMember.library_id == library_id, FaceMember.id > last_id)
                .order_by(FaceMember.id)
                .limit(batch_size)
                .all()
            )
            if not rows:
                break
            last_id = rows[-1][0]
            # Release the read transaction/connection before scoring this batch.
            db.rollback()
            yield [(r[0], r[1], r[2]) for r in rows]
            if len(rows) < batch_size:
                break
    finally:
        db.rollback()


def search_members(db: Session, library_id: int, query_embedding, top_k: int, threshold: float):
    """1:N search that never loads every embedding of the library at once.

    Members are streamed in batches of SEARCH_BATCH_SIZE; each batch is scored
    on its own and only the best top_k matches are kept, so peak memory scales
    with the batch size instead of the library size.
    """
    query_embedding = np.asarray(query_embedding, dtype=np.float32).ravel()
    dim = int(query_embedding.size)
    expected_bytes = dim * 4
    if dim == 0:
        raise ValueError("Query embedding is empty")

    matches = []
    skipped = 0
    batch_size = max(1, int(SEARCH_BATCH_SIZE))
    for batch in _iter_member_batches(db, library_id, batch_size):
        member_ids, names, blobs = [], [], []
        for member_id, name, blob in batch:
            if blob is None or len(blob) != expected_bytes:
                # A corrupt or differently sized vector must not break the search.
                logger.warning("Skipping member %s: embedding is not %s float32 values", member_id, dim)
                skipped += 1
                continue
            member_ids.append(member_id)
            names.append(name)
            blobs.append(bytes(blob))

        if not member_ids:
            continue

        matrix = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(member_ids), dim)
        matches.extend(face_service.search_faces(query_embedding, matrix, member_ids, names, top_k, threshold))
        if len(matches) > top_k:
            # Keep tie-breaking consistent with face_service.search_faces (member_id ascending).
            matches.sort(key=lambda r: (-r["similarity"], r["member_id"]))
            del matches[top_k:]

    matches.sort(key=lambda r: (-r["similarity"], r["member_id"]))
    return matches[:top_k], skipped


def _execute_search(
    db: Session,
    library_id: Optional[int],
    image_bytes: bytes,
    top_k: int,
    threshold: Optional[float],
    threshold_percent: Optional[float],
) -> dict:
    # Validate parameters before running any model inference.
    resolved_threshold = resolve_search_threshold(top_k, threshold, threshold_percent)
    if library_id is None:
        raise HTTPException(status_code=400, detail="library_id is required")
    _get_library_or_404(db, library_id)

    db.close()
    embedding_bytes, face_info = _extract_embedding_or_raise(image_bytes)
    query_embedding = np.frombuffer(embedding_bytes, dtype=np.float32)

    results, skipped = search_members(db, library_id, query_embedding, top_k, resolved_threshold)
    return {
        "query_face": face_info,
        "results": results,
        "threshold": resolved_threshold,
        "threshold_percent": cosine_to_percent(resolved_threshold),
        "skipped_members": skipped,
    }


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
    resolved_threshold = resolve_search_threshold(top_k, threshold, threshold_percent)
    if library_id is None:
        raise HTTPException(status_code=400, detail="library_id is required")
    _get_library_or_404(db, library_id)

    if file is not None and image:
        raise HTTPException(status_code=400, detail="Provide either file or image, not both")

    if file is not None:
        file_bytes = read_upload_limited(file)
        validate_upload(file.filename or "", len(file_bytes), file_bytes)
        image_bytes = file_bytes
    elif image:
        image_bytes = decode_base64_image(image)
    else:
        raise HTTPException(status_code=400, detail="file or image is required")

    db.close()
    embedding_bytes, face_info = _extract_embedding_or_raise(image_bytes)
    query_embedding = np.frombuffer(embedding_bytes, dtype=np.float32)
    results, skipped = search_members(db, library_id, query_embedding, top_k, resolved_threshold)
    return {
        "query_face": face_info,
        "results": results,
        "threshold": resolved_threshold,
        "threshold_percent": cosine_to_percent(resolved_threshold),
        "skipped_members": skipped,
    }


@app.post("/api/search/json")
def search_face_json(
    request: SearchJsonRequest,
    db: Session = Depends(get_db)
):
    resolve_search_threshold(request.top_k, request.threshold, request.threshold_percent)
    if request.library_id is None:
        raise HTTPException(status_code=400, detail="library_id is required")
    if request.image and request.file:
        raise HTTPException(status_code=400, detail="Provide either image or file, not both")
    base64_image = request.image or request.file
    if not base64_image:
        raise HTTPException(status_code=400, detail="image or file is required")
    image_bytes = decode_base64_image(base64_image)
    return _execute_search(
        db, request.library_id, image_bytes, request.top_k, request.threshold, request.threshold_percent
    )


@app.post("/api/detect")
def detect_face(file: UploadFile = File(...)):
    file_bytes = read_upload_limited(file)
    validate_upload(file.filename or "", len(file_bytes), file_bytes)
    faces = _detect_faces_or_raise(file_bytes, with_confidence=False)
    return {"faces": faces, "count": len(faces)}


@app.post("/api/detect/confidence", deprecated=True)
def detect_face_with_confidence(file: UploadFile = File(...)):
    """Deprecated alias of /api/detect; the score field is named `det_score` instead of `score`."""
    file_bytes = read_upload_limited(file)
    validate_upload(file.filename or "", len(file_bytes), file_bytes)
    faces = _detect_faces_or_raise(file_bytes, with_confidence=True)
    return {"faces": faces, "count": len(faces)}


@app.post("/api/libraries/{library_id}/members/base64", response_model=MemberResponse)
def add_member_by_base64(
    library_id: int,
    request: Base64Request,
    db: Session = Depends(get_db)
):
    _get_library_or_404(db, library_id)
    clean_name = _validate_member_name(request.name)
    image_bytes = decode_base64_image(request.image)
    db.close()
    embedding_bytes, face_info = _extract_embedding_or_raise(image_bytes)

    file_path = save_image_bytes(image_bytes)
    member = FaceMember(
        record_id=str(uuid.uuid4()),
        library_id=library_id,
        name=clean_name,
        embedding_vector=embedding_bytes,
        image_path=str(file_path),
    )
    db.add(member)
    _commit_or_500(db, cleanup_path=file_path)
    db.refresh(member)
    return _member_response(member, face_info)


@app.post("/api/search/base64")
def search_face_by_base64(
    library_id: int,
    request: Base64SearchRequest,
    db: Session = Depends(get_db)
):
    resolve_search_threshold(request.top_k, request.threshold, request.threshold_percent)
    _get_library_or_404(db, library_id)
    image_bytes = decode_base64_image(request.image)
    return _execute_search(
        db, library_id, image_bytes, request.top_k, request.threshold, request.threshold_percent
    )


@app.post("/api/detect/base64")
def detect_face_by_base64(request: Base64DetectRequest):
    image_bytes = decode_base64_image(request.image)
    faces = _detect_faces_or_raise(image_bytes, with_confidence=False)
    return {"faces": faces, "count": len(faces)}


@app.post("/api/detect/confidence/base64", deprecated=True)
def detect_face_confidence_by_base64(request: Base64DetectRequest):
    """Deprecated alias of /api/detect/base64 (uses `det_score` instead of `score`)."""
    image_bytes = decode_base64_image(request.image)
    faces = _detect_faces_or_raise(image_bytes, with_confidence=True)
    return {"faces": faces, "count": len(faces)}


@app.post("/api/compare")
def compare_faces(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
    threshold: Optional[float] = Query(None),
    threshold_percent: Optional[float] = Query(None),
):
    # Validate optional threshold before running any inference on either image.
    resolve_search_threshold(1, threshold, threshold_percent)
    bytes1 = read_upload_limited(image1)
    bytes2 = read_upload_limited(image2)
    validate_upload(image1.filename or "", len(bytes1), bytes1)
    validate_upload(image2.filename or "", len(bytes2), bytes2)

    try:
        if threshold is None and threshold_percent is None:
            return face_service.compare_faces(bytes1, bytes2)
        return face_service.compare_faces(bytes1, bytes2, threshold=threshold, threshold_percent=threshold_percent)
    except HTTPException:
        raise
    except (ImageDecodeError, FaceNotFoundError, MultipleFacesError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except FaceModelUnavailableError as e:
        logger.error("Face model unavailable during compare: %s", e)
        raise HTTPException(status_code=503, detail="Face recognition model is unavailable") from e
    except Exception:
        logger.exception("Unexpected error during face comparison")
        raise HTTPException(status_code=500, detail="Face comparison failed due to an internal error") from None


if __name__ == "__main__":
    from startup import main as startup_main

    startup_main()
