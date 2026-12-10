"""Shared helpers for the test-suite (no ML stack required)."""
import base64

import numpy as np

API_KEY = "test-api-key"

# Minimal byte strings that pass main.validate_upload's magic-byte check.
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 64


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
        return np.ones(512, dtype=np.float32), {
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

    def compare_faces(self, img1_input, img2_input):
        return {
            "cosine_similarity": 0.9,
            "similarity_percent": 95.0,
            "euclidean_distance": 0.1,
            "is_same": True,
            "threshold": 0.5,
        }

    # Used by the lifespan warm-up.
    async def detect_faces_async(self, image_input):
        return self.detect_faces(image_input)
