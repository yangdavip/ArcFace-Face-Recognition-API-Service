"""Fake third-party modules so the app can be imported without the ML stack.

Only the attributes that are touched at import time are provided; the real
inference classes are never instantiated in the tests (main.face_service is
replaced by a fake in conftest.py).
"""
import sys
import types


def install():
    if "cv2" not in sys.modules:
        cv2 = types.ModuleType("cv2")
        cv2.IMREAD_COLOR = 1
        cv2.COLOR_BGR2RGB = 4
        cv2.imread = lambda *args, **kwargs: None
        cv2.imdecode = lambda *args, **kwargs: None
        cv2.cvtColor = lambda img, code: img
        sys.modules["cv2"] = cv2

    if "onnxruntime" not in sys.modules:
        ort = types.ModuleType("onnxruntime")
        ort.get_available_providers = lambda: ["CPUExecutionProvider"]
        sys.modules["onnxruntime"] = ort

    if "insightface" not in sys.modules:
        insightface = types.ModuleType("insightface")
        insightface.__path__ = []
        app_module = types.ModuleType("insightface.app")

        class FaceAnalysis:  # pragma: no cover - never instantiated in tests
            def __init__(self, *args, **kwargs):
                raise RuntimeError("stub: real insightface is not installed")

            def prepare(self, *args, **kwargs):
                pass

            def get(self, img):
                return []

        app_module.FaceAnalysis = FaceAnalysis
        insightface.app = app_module
        sys.modules["insightface"] = insightface
        sys.modules["insightface.app"] = app_module
