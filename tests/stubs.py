"""Third-party stubs so the app can be imported without the ML stack.

Only ML-only packages (`insightface`, `onnxruntime`, and `cv2` when OpenCV is not
installed) are stubbed. When Pillow is available the cv2 stub still performs REAL
image decoding/encoding (via Pillow), so upload validation tests exercise genuine
pixel decoding rather than magic-byte-only fakes. When OpenCV IS installed it is
used directly without replacement.
"""
import io
import sys
import types

import numpy as np


def install():
    try:
        import cv2  # noqa: F401
    except ImportError:
        cv2 = types.ModuleType("cv2")
        cv2.IMREAD_COLOR = 1
        cv2.COLOR_BGR2RGB = 4

        def _imdecode(buf, flags=None):
            from PIL import Image
            raw = bytes(np.asarray(buf, dtype=np.uint8).tobytes())
            try:
                with Image.open(io.BytesIO(raw)) as pil_img:
                    rgb = pil_img.convert("RGB")
                    rgb.load()
                    return np.asarray(rgb, dtype=np.uint8)[:, :, ::-1].copy()
            except Exception:
                return None

        def _imread(path, flags=None):
            try:
                with open(path, "rb") as f:
                    return _imdecode(np.frombuffer(f.read(), dtype=np.uint8), flags)
            except Exception:
                return None

        def _imencode(ext, img, params=None):
            from PIL import Image
            arr = np.asarray(img)
            if arr.ndim == 3 and arr.shape[2] == 3:
                arr = arr[:, :, ::-1]
            fmt = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".bmp": "BMP"}.get(ext.lower(), "JPEG")
            out = io.BytesIO()
            Image.fromarray(arr).save(out, format=fmt)
            return True, np.frombuffer(out.getvalue(), dtype=np.uint8)

        cv2.imdecode = _imdecode
        cv2.imread = _imread
        cv2.imencode = _imencode
        cv2.cvtColor = lambda img, code: img
        sys.modules["cv2"] = cv2

    if "onnxruntime" not in sys.modules:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            ort = types.ModuleType("onnxruntime")
            ort.get_available_providers = lambda: ["CPUExecutionProvider"]
            sys.modules["onnxruntime"] = ort

    if "insightface" not in sys.modules:
        try:
            import insightface  # noqa: F401
            import insightface.app  # noqa: F401
        except ImportError:
            insightface = types.ModuleType("insightface")
            insightface.__path__ = []
            app_module = types.ModuleType("insightface.app")

            class FaceAnalysis:  # pragma: no cover - never instantiated in unit tests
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
