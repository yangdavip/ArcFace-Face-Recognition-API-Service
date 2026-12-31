"""Shared helpers for the test-suite (no ML stack required)."""
import base64
import io

import numpy as np
from PIL import Image

API_KEY = "test-api-key"


def _encode_image(fmt: str, size=(32, 32), color=(120, 140, 160)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


# Real, fully decodable images (previously only magic bytes + zeros were used).
JPEG = _encode_image("JPEG")
PNG = _encode_image("PNG")


def b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class FakeFaceService:
    """Deterministic stand-in for face_service.face_service."""

    def __init__(self):
        self.extract_error = None
        self.extract_calls = 0

    def extract_embedding(self, image_input):
        self.extract_calls += 1
        if self.extract_error is not None:
            raise self.extract_error
        return np.ones(512, dtype=np.float32) / np.sqrt(512), {
            "bbox": [0, 0, 1, 1],
            "landmarks": None,
            "det_score": 0.99,
        }

    def detect_faces(self, image_input):
        return [{"bbox": [0, 0, 1, 1], "landmarks": None, "score": 0.99}]

    def detect_faces_with_confidence(self, image_input):
        return [{"bbox": [0, 0, 1, 1], "det_score": 0.99, "landmarks": None}]

    def search_faces(self, *args, **kwargs):
        return []

    def compare_faces(self, img1_input, img2_input, threshold=None, threshold_percent=None):
        self.extract_calls += 1
        if self.extract_error is not None:
            raise self.extract_error
        resolved = threshold if threshold is not None else (threshold_percent / 100.0 * 2 - 1 if threshold_percent is not None else 0.5)
        return {
            "cosine_similarity": 0.9,
            "similarity_percent": 95.0,
            "euclidean_distance": 0.1,
            "is_same": 0.9 >= resolved,
            "threshold": resolved,
            "threshold_percent": (resolved + 1) / 2 * 100,
        }

    # Used by the lifespan warm-up.
    async def detect_faces_async(self, image_input):
        return self.detect_faces(image_input)
