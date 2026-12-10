import cv2
import numpy as np
from typing import List, Dict, Tuple
from insightface.app import FaceAnalysis
import onnxruntime
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from config_loader import get_model_config, resolve_cosine_threshold

_inference_executor = ThreadPoolExecutor(max_workers=4)


def get_providers():
    available = onnxruntime.get_available_providers()
    if 'CUDAExecutionProvider' in available:
        return ['CUDAExecutionProvider', 'CPUExecutionProvider']
    return ['CPUExecutionProvider']


def get_device_id():
    available = onnxruntime.get_available_providers()
    return 0 if 'CUDAExecutionProvider' in available else -1


class FaceService:
    def __init__(self, model_name=None, providers=None, ctx_id=None, det_size=None, allowed_modules=None):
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

        det_size = tuple(det_size)
        if len(det_size) != 2:
            raise ValueError(f"model.det_size must contain exactly 2 values, got {det_size}")

        allowed_modules = list(allowed_modules) if allowed_modules else None

        self.model_name = model_name
        self.det_size = det_size
        self.allowed_modules = allowed_modules

        analysis_kwargs = {"name": model_name, "providers": providers}
        if allowed_modules:
            # Only detection + recognition are loaded: the genderage and
            # landmark models are never returned by the API but still cost
            # memory and inference time.
            analysis_kwargs["allowed_modules"] = allowed_modules

        self.app = FaceAnalysis(**analysis_kwargs)
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)
    
    def _read_image(self, image_input: str | bytes | np.ndarray) -> np.ndarray:
        """Read image from file path, bytes, or numpy array."""
        if isinstance(image_input, str):
            img = cv2.imread(image_input)
        elif isinstance(image_input, bytes):
            nparr = np.frombuffer(image_input, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        elif isinstance(image_input, np.ndarray):
            img = image_input
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        if img is None:
            raise ValueError("Failed to decode image")
        return img
    
    def detect_faces(self, image_input: str | bytes | np.ndarray) -> List[Dict]:
        img = self._read_image(image_input)
        
        faces = self.app.get(img)
        results = []
        
        for face in faces:
            results.append({
                'bbox': face.bbox.tolist(),
                'landmarks': face.kps.tolist() if hasattr(face, 'kps') else None,
                'score': float(face.det_score) if hasattr(face, 'det_score') else 1.0,
            })
        
        return results
    
    def detect_faces_with_confidence(self, image_input: str | bytes | np.ndarray) -> List[Dict]:
        img = self._read_image(image_input)
        
        faces = self.app.get(img)
        results = []
        
        for face in faces:
            face_info = {
                'bbox': face.bbox.tolist(),
                'det_score': float(face.det_score) if hasattr(face, 'det_score') else 1.0,
            }
            
            if hasattr(face, 'kps') and face.kps is not None:
                face_info['landmarks'] = face.kps.tolist()
            else:
                face_info['landmarks'] = None
            
            results.append(face_info)
        
        return results
    
    def extract_embedding(self, image_input: str | bytes | np.ndarray) -> Tuple[np.ndarray, Dict]:
        img = self._read_image(image_input)
        
        faces = self.app.get(img)
        if len(faces) == 0:
            raise ValueError("No face detected in image")
        if len(faces) > 1:
            raise ValueError("Multiple faces detected in image")
        
        face = faces[0]
        embedding = face.embedding.astype(np.float32)
        
        return embedding, {
            'bbox': face.bbox.tolist(),
            'landmarks': face.kps.tolist() if hasattr(face, 'kps') else None,
            'det_score': float(face.det_score) if hasattr(face, 'det_score') else 1.0,
        }
    
    def search_faces(self, query_embedding: np.ndarray, embeddings_matrix: np.ndarray, member_ids: List, names: List[str], top_k: int = 10, threshold: float = None) -> List[Dict]:
        if threshold is None:
            threshold = resolve_cosine_threshold()
        
        if embeddings_matrix.shape[0] == 0:
            return []
        
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        emb_norms = np.linalg.norm(embeddings_matrix, axis=1, keepdims=True)
        emb_norms[emb_norms == 0] = 1
        normalized_embs = embeddings_matrix / emb_norms
        cosine_sims = np.dot(normalized_embs, query_norm)
        
        mask = cosine_sims >= threshold
        if not np.any(mask):
            return []
        
        valid_indices = np.where(mask)[0]
        valid_sims = cosine_sims[valid_indices]
        sorted_order = np.argsort(-valid_sims)[:top_k]
        
        return [
            {
                'member_id': member_ids[valid_indices[i]],
                'name': names[valid_indices[i]],
                'similarity': float(valid_sims[i]),
                'similarity_percent': float((valid_sims[i] + 1) / 2 * 100),
            }
            for i in sorted_order
        ]
    
    def compare_faces(self, img1_input: str | bytes | np.ndarray, img2_input: str | bytes | np.ndarray) -> Dict:
        default_threshold = resolve_cosine_threshold()
        
        emb1, _ = self.extract_embedding(img1_input)
        emb2, _ = self.extract_embedding(img2_input)
        
        norm1 = float(np.linalg.norm(emb1))
        norm2 = float(np.linalg.norm(emb2))
        if norm1 == 0 or norm2 == 0:
            raise ValueError("Zero-norm embedding cannot be compared")

        cosine_sim = float(np.dot(emb1, emb2) / (norm1 * norm2))
        euclidean_dist = float(np.linalg.norm(emb1 - emb2))
        
        return {
            'cosine_similarity': float(cosine_sim),
            'similarity_percent': float((cosine_sim + 1) / 2 * 100),
            'euclidean_distance': float(euclidean_dist),
            # Same boundary rule as search_faces (>=) so both agree at the threshold.
            'is_same': bool(cosine_sim >= default_threshold),
            'threshold': default_threshold
        }

    # Async wrappers using thread pool executor
    async def detect_faces_async(self, image_input: str | bytes | np.ndarray) -> List[Dict]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_inference_executor, self.detect_faces, image_input)

    async def detect_faces_with_confidence_async(self, image_input: str | bytes | np.ndarray) -> List[Dict]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_inference_executor, self.detect_faces_with_confidence, image_input)

    async def extract_embedding_async(self, image_input: str | bytes | np.ndarray) -> Tuple[np.ndarray, Dict]:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_inference_executor, self.extract_embedding, image_input)

    async def compare_faces_async(self, img1_input: str | bytes | np.ndarray, img2_input: str | bytes | np.ndarray) -> Dict:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(_inference_executor, self.compare_faces, img1_input, img2_input)


class _LazyFaceService:
    """Defers model loading until the first request.

    The previous version cached the first failure forever, so a transient
    problem (model file not downloaded yet, GPU not ready) permanently broke
    every later request until the process was restarted. Initialisation is now
    guarded by a lock and retried on the next call after a failure.
    """

    def __init__(self):
        self._instance = None
        self._lock = threading.Lock()

    def __getattr__(self, name):
        # __getattr__ only runs for attributes that are not found normally, so
        # _instance/_lock (set in __init__) never recurse through here.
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
                        # Deliberately not cached: the next call retries.
                        raise RuntimeError(f"FaceService initialization failed: {e}") from e
        return self._instance


face_service = _LazyFaceService()
