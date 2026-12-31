import logging
import os
import cv2
import numpy as np
from typing import List, Dict, Tuple
from insightface.app import FaceAnalysis
import onnxruntime
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from config_loader import get_model_config, resolve_cosine_threshold, cosine_to_percent

logger = logging.getLogger(__name__)

_INFERENCE_WORKERS = 4
_inference_executor = ThreadPoolExecutor(max_workers=_INFERENCE_WORKERS, thread_name_prefix="face-warmup")


class ImageDecodeError(ValueError):
    """Input bytes or file could not be decoded as an image (client error)."""


class FaceNotFoundError(ValueError):
    """No face was detected in the input image (client/input condition)."""


class MultipleFacesError(ValueError):
    """More than one face was detected when exactly one is required."""


class FaceModelUnavailableError(RuntimeError):
    """The recognition model is not loaded or failed at runtime (server condition)."""


def _max_concurrency() -> int:
    try:
        return max(1, int(os.environ.get("MODEL_MAX_CONCURRENCY", "4")))
    except ValueError:
        return 4


def get_providers():
    available = onnxruntime.get_available_providers()
    if 'CUDAExecutionProvider' in available:
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return ['CPUExecutionProvider']


def get_device_id():
    available = onnxruntime.get_available_providers()
    return 0 if 'CUDAExecutionProvider' in available else -1


def normalize_embedding(embedding) -> np.ndarray:
    """Return a finite, L2-normalized float32 1-D embedding."""
    emb = np.asarray(embedding, dtype=np.float32).ravel()
    if emb.size == 0 or not np.all(np.isfinite(emb)):
        raise ValueError("Embedding is empty or contains non-finite values")
    norm = float(np.linalg.norm(emb))
    if norm <= 0 or not np.isfinite(norm):
        raise ValueError("Zero-norm embedding cannot be normalized")
    return emb / norm


def _face_landmarks(face):
    kps = getattr(face, "kps", None)
    return np.asarray(kps).tolist() if kps is not None else None


def _face_score(face) -> float:
    score = getattr(face, "det_score", None)
    return float(score) if score is not None else 1.0


class FaceService:
    def __init__(self, model_name=None, providers=None, ctx_id=None, det_size=None, allowed_modules=None, max_concurrency=None):
        model_config = get_model_config() or {}

        if model_name is None:
            model_name = model_config.get("name", "buffalo_l")
        if det_size is None:
            det_size = model_config.get("det_size", (640, 640))
        if allowed_modules is None:
            allowed_modules = model_config.get("allowed_modules", ["detection", "recognition"])
        if providers is None:
            providers = get_providers()
        if ctx_id is None:
            ctx_id = get_device_id()

        det_size = tuple(int(x) for x in det_size)
        if len(det_size) != 2 or any(x <= 0 for x in det_size):
            raise ValueError(f"model.det_size must contain exactly 2 positive integers, got {det_size}")

        allowed_modules = list(allowed_modules) if allowed_modules else None

        self.model_name = model_name
        self.det_size = det_size
        self.allowed_modules = allowed_modules
        self._recognition_enabled = True if allowed_modules is None else ("recognition" in allowed_modules)
        self._semaphore = threading.BoundedSemaphore(max_concurrency if max_concurrency else _max_concurrency())

        analysis_kwargs = {"name": model_name, "providers": providers}
        insightface_home = os.environ.get("INSIGHTFACE_HOME", "").strip()
        if insightface_home:
            analysis_kwargs["root"] = insightface_home
        if allowed_modules:
            analysis_kwargs["allowed_modules"] = allowed_modules

        self.app = FaceAnalysis(**analysis_kwargs)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
        self.active_providers = self._detect_active_providers(providers)
        if 'CUDAExecutionProvider' in providers and 'CUDAExecutionProvider' not in self.active_providers:
            require_gpu = os.environ.get("REQUIRE_GPU", "").strip().lower() in ("1", "true", "yes", "on")
            message = (
                f"CUDAExecutionProvider was requested but model sessions are running on {self.active_providers} "
                "(CPU fallback; check onnxruntime-gpu install, CUDA/cuDNN versions and NVIDIA driver)."
            )
            if require_gpu:
                raise FaceModelUnavailableError(message)
            logger.warning(message)

    def _detect_active_providers(self, fallback) -> list:
        """Inspect the actual ORT session providers (onnxruntime silently falls back to CPU)."""
        models = getattr(self.app, "models", None) or {}
        found = []
        for model in models.values():
            session = getattr(model, "session", None)
            if session is not None and hasattr(session, "get_providers"):
                try:
                    for prov in session.get_providers():
                        if prov not in found:
                            found.append(prov)
                except Exception:
                    pass
        return found or list(fallback)

    def _read_image(self, image_input: str | bytes | np.ndarray) -> np.ndarray:
        """Read image from file path, bytes, or numpy array."""
        if isinstance(image_input, (str, os.PathLike)):
            try:
                img = cv2.imread(os.fspath(image_input))
            except Exception as e:
                raise ImageDecodeError(f"Failed to read image file: {e}") from e
        elif isinstance(image_input, (bytes, bytearray)):
            nparr = np.frombuffer(bytes(image_input), np.uint8)
            try:
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            except Exception as e:
                raise ImageDecodeError("Failed to decode image bytes") from e
        elif isinstance(image_input, np.ndarray):
            img = image_input
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}")

        if img is None or getattr(img, "size", 0) == 0:
            raise ImageDecodeError("Failed to decode image")
        return img

    def _get_faces(self, img: np.ndarray):
        """Run model inference under a concurrency guard."""
        with self._semaphore:
            try:
                return self.app.get(img)
            except Exception as e:
                raise FaceModelUnavailableError(f"Model inference failed: {e}") from e

    def _detect(self, image_input, score_key: str) -> List[Dict]:
        img = self._read_image(image_input)
        faces = self._get_faces(img)
        return [
            {
                'bbox': np.asarray(face.bbox).tolist(),
                'landmarks': _face_landmarks(face),
                score_key: _face_score(face),
            }
            for face in faces
        ]

    def detect_faces(self, image_input: str | bytes | np.ndarray) -> List[Dict]:
        return self._detect(image_input, 'score')

    def detect_faces_with_confidence(self, image_input: str | bytes | np.ndarray) -> List[Dict]:
        # Retained for backwards compatibility; only differs in the score field name.
        return self._detect(image_input, 'det_score')

    def extract_embedding(self, image_input: str | bytes | np.ndarray) -> Tuple[np.ndarray, Dict]:
        if not self._recognition_enabled:
            raise FaceModelUnavailableError(
                "Recognition module is not loaded (model.allowed_modules must include 'recognition')"
            )
        img = self._read_image(image_input)
        faces = self._get_faces(img)
        if len(faces) == 0:
            raise FaceNotFoundError("No face detected in image")
        if len(faces) > 1:
            raise MultipleFacesError("Multiple faces detected in image")

        face = faces[0]
        raw_emb = getattr(face, "embedding", None)
        if raw_emb is None:
            raise FaceModelUnavailableError("Recognition model did not return an embedding")
        embedding = normalize_embedding(raw_emb)

        return embedding, {
            'bbox': np.asarray(face.bbox).tolist(),
            'landmarks': _face_landmarks(face),
            'det_score': _face_score(face),
        }

    def search_faces(
        self,
        query_embedding: np.ndarray,
        embeddings_matrix: np.ndarray,
        member_ids: List,
        names: List[str],
        top_k: int = 10,
        threshold: float = None,
    ) -> List[Dict]:
        if threshold is None:
            threshold = resolve_cosine_threshold()

        query_norm = normalize_embedding(query_embedding)
        matrix = np.asarray(embeddings_matrix, dtype=np.float32)
        if matrix.size == 0 or matrix.shape[0] == 0:
            return []
        if matrix.ndim != 2 or matrix.shape[1] != query_norm.size:
            raise ValueError(
                f"Embedding dimension mismatch: matrix {matrix.shape} vs query dim {query_norm.size}"
            )

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        valid_rows = (norms[:, 0] > 0) & np.all(np.isfinite(matrix), axis=1)
        safe_norms = np.where(norms > 0, norms, 1.0).astype(np.float32)
        normalized_embs = matrix / safe_norms
        cosine_sims = np.clip(np.dot(normalized_embs, query_norm), -1.0, 1.0)
        # float32 dot of two identical unit vectors can land at 0.99999994 (< 1.0);
        # snap values within 1e-6 of +/-1 so self-matching always works at threshold=1.0.
        cosine_sims[np.abs(1.0 - cosine_sims) < 1e-6] = 1.0
        cosine_sims[np.abs(1.0 + cosine_sims) < 1e-6] = -1.0
        cosine_sims[~valid_rows] = -np.inf

        mask = cosine_sims >= threshold
        if not np.any(mask):
            return []

        valid_indices = np.where(mask)[0]
        valid_sims = cosine_sims[valid_indices]
        ids_for_valid = np.asarray([member_ids[i] for i in valid_indices])
        # Deterministic tie-break by member_id so batched and unbatched scans agree.
        sorted_order = np.lexsort((ids_for_valid, -valid_sims))[:max(0, int(top_k))]

        results = []
        for i in sorted_order:
            sim = max(-1.0, min(1.0, float(valid_sims[i])))
            idx = int(valid_indices[i])
            results.append({
                'member_id': member_ids[idx],
                'name': names[idx],
                'similarity': sim,
                'similarity_percent': float(cosine_to_percent(sim)),
            })
        return results

    def compare_faces(
        self,
        img1_input: str | bytes | np.ndarray,
        img2_input: str | bytes | np.ndarray,
        threshold: float = None,
        threshold_percent: float = None,
    ) -> Dict:
        if threshold is not None or threshold_percent is not None:
            default_threshold = resolve_cosine_threshold(threshold, threshold_percent)
        else:
            default_threshold = resolve_cosine_threshold()

        emb1, _ = self.extract_embedding(img1_input)
        emb2, _ = self.extract_embedding(img2_input)

        n1 = normalize_embedding(emb1)
        n2 = normalize_embedding(emb2)
        if n1.size != n2.size:
            raise ValueError("Embedding dimensions do not match")

        cosine_sim = max(-1.0, min(1.0, float(np.dot(n1, n2))))
        if abs(1.0 - cosine_sim) < 1e-6:
            cosine_sim = 1.0
        elif abs(-1.0 - cosine_sim) < 1e-6:
            cosine_sim = -1.0
        # Distance between L2-normalized unit embeddings, range [0, 2].
        euclidean_dist = float(np.linalg.norm(n1 - n2))

        return {
            'cosine_similarity': cosine_sim,
            'similarity_percent': float(cosine_to_percent(cosine_sim)),
            'euclidean_distance': euclidean_dist,
            # Same boundary rule as search_faces (>=) so both agree at the threshold.
            'is_same': bool(cosine_sim >= default_threshold),
            'threshold': default_threshold,
            'threshold_percent': float(cosine_to_percent(default_threshold)),
        }

    async def detect_faces_async(self, image_input: str | bytes | np.ndarray) -> List[Dict]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_inference_executor, self.detect_faces, image_input)


class _LazyFaceService:
    """Defers model loading until the first request.

    A failure to initialise (model file not downloaded yet, GPU not ready) is
    not cached forever: the next call retries after acquiring the lock.
    """

    def __init__(self):
        self._instance = None
        self._lock = threading.Lock()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._get_instance(), name)

    def _get_instance(self):
        if self._instance is None:
            with self._lock:
                if self._instance is None:
                    try:
                        self._instance = FaceService()
                    except Exception as e:
                        raise FaceModelUnavailableError(f"FaceService initialization failed: {e}") from e
        return self._instance


face_service = _LazyFaceService()
