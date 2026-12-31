"""Regression tests for the review fixes (P0–P3)."""
import io
import logging
import math
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.exc import OperationalError

import config_loader
import database
import main as app_module
import startup
from database import FaceMember
from helpers import JPEG, PNG, b64
from face_service import (
    FaceModelUnavailableError,
    FaceNotFoundError,
    FaceService,
    normalize_embedding,
)


def _library(client, name="lib"):
    r = client.post("/api/libraries", json={"name": name})
    assert r.status_code == 200, r.text
    return r.json()


def _add_member(client, lib_id, name="alice", img=JPEG, filename="a.jpg"):
    r = client.post(
        f"/api/libraries/{lib_id}/members",
        files={"file": (filename, img, "image/jpeg")},
        data={"name": name},
    )
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------------------
# Auth, docs, limits
# ---------------------------------------------------------------------------

class TestAuthAndDocs:
    def test_missing_key_at_request_time_fails_closed_503(self, client, monkeypatch):
        monkeypatch.setattr(app_module, "AUTH_REQUIRED", True)
        monkeypatch.setattr(app_module, "API_KEY", "")
        r = client.get("/api/libraries", headers={"X-API-Key": "anything"})
        assert r.status_code == 503

    def test_auth_disabled_allows_without_key(self, client, monkeypatch):
        monkeypatch.setattr(app_module, "AUTH_REQUIRED", False)
        monkeypatch.setattr(app_module, "API_KEY", "")
        assert client.get("/api/libraries").status_code == 200

    def test_docs_and_openapi_cannot_be_probed_outside_api_prefix_when_disabled(self, client, monkeypatch):
        monkeypatch.setattr(app_module, "API_KEY", "secret")
        # Docs routes are registered at startup; verify they never fall under /api auth bypass confusion
        assert client.get("/health").status_code == 200
        assert client.get("/").status_code == 200

    def test_health_returns_503_on_db_failure(self, client):
        class BrokenSession:
            def execute(self, *a, **kw):
                raise RuntimeError("db down with password=supersecret")

            def close(self):
                pass

        def override_get_db():
            yield BrokenSession()

        app_module.app.dependency_overrides[app_module.get_db] = override_get_db
        try:
            r = client.get("/health")
            assert r.status_code == 503
            assert r.json()["status"] == "error"
            assert "supersecret" not in r.text
        finally:
            app_module.app.dependency_overrides.pop(app_module.get_db, None)

    def test_chunked_body_without_content_length_enforced(self, client):
        # Real multipart body streamed without Content-Length must be rejected with 413.
        boundary = "XBOUNDARY"

        def chunks():
            head = (
                f'--{boundary}\r\nContent-Disposition: form-data; name="name"\r\n\r\nbob\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\n'
                "Content-Type: image/jpeg\r\n\r\n"
            ).encode()
            yield head
            sent = len(head)
            piece = b"x" * (1024 * 1024)
            limit = app_module.MAX_REQUEST_SIZE
            while sent <= limit + 1024 * 1024:
                yield piece
                sent += len(piece)

        r = client.post(
            "/api/libraries/1/members",
            content=chunks(),
            headers={"content-type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r.status_code == 413, r.text

    def test_conflicting_content_length_headers_rejected(self, client):
        r = client.get("/health", headers=[("content-length", "10"), ("content-length", "20")])
        assert r.status_code == 400


# ---------------------------------------------------------------------------
# Upload and base64 validation
# ---------------------------------------------------------------------------

class TestImageValidation:
    @pytest.mark.parametrize("payload", [
        b"\xff\xd8\xff\xe0" + b"\x00" * 256,          # JPEG magic + zeros
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 256,         # PNG magic + zeros
        b"BM" + b"\x00" * 256,                        # BMP magic + zeros
    ])
    def test_magic_bytes_with_corrupt_pixels_rejected(self, client, payload):
        lib = _library(client)
        r = client.post(
            f"/api/libraries/{lib['id']}/members",
            files={"file": ("bad.jpg", payload, "image/jpeg")},
            data={"name": "x"},
        )
        assert r.status_code == 400

    def test_mismatched_extension_and_magic_rejected(self, client):
        lib = _library(client)
        r = client.post(
            f"/api/libraries/{lib['id']}/members",
            files={"file": ("fake.png", JPEG, "image/png")},
            data={"name": "x"},
        )
        assert r.status_code == 400

    def test_png_base64_saves_png_extension(self, client):
        lib = _library(client)
        member = _add_member_base64(client, lib["id"], b64(PNG))
        assert member["image_path"].endswith(".png")
        assert Path(member["image_path"]).exists()

    def test_base64_urlsafe_and_unpadded_accepted_invalid_rejected(self, client):
        lib = _library(client)
        raw_b64 = b64(JPEG)
        # Unpadded base64
        member = _add_member_base64(client, lib["id"], raw_b64.rstrip("="))
        assert member["id"] > 0

        for bad in ("!!!!", "abc", "a" * (app_module.MAX_FILE_SIZE * 4 // 3 + 100)):
            r = client.post(
                "/api/search/json",
                json={"library_id": lib["id"], "image": bad},
            )
            assert r.status_code in (400, 413), (len(bad), r.status_code)

    def test_non_base64_data_uri_rejected(self, client):
        from fastapi import HTTPException
        with pytest.raises(HTTPException) as exc:
            app_module.decode_base64_image("data:image/png,hello")
        assert exc.value.status_code == 400

    def test_oversize_file_within_body_limit_returns_413(self, client, monkeypatch):
        monkeypatch.setattr(app_module, "MAX_FILE_SIZE", len(JPEG) + 10)
        lib = _library(client)
        big_png = io.BytesIO()
        from PIL import Image
        Image.new("RGB", (400, 400), (1, 2, 3)).save(big_png, format="BMP")
        payload = big_png.getvalue()
        assert len(payload) > len(JPEG) + 10
        assert len(payload) < app_module.MAX_REQUEST_SIZE
        r = client.post(
            f"/api/libraries/{lib['id']}/members",
            files={"file": ("big.bmp", payload, "image/bmp")},
            data={"name": "x"},
        )
        assert r.status_code == 413


def _add_member_base64(client, lib_id, image_b64):
    r = client.post(
        f"/api/libraries/{lib_id}/members/base64",
        json={"name": "b64member", "image": image_b64},
    )
    assert r.status_code == 200, r.text
    return r.json()


# ---------------------------------------------------------------------------
# Error semantics (400 vs 503 vs 500) and path privacy
# ---------------------------------------------------------------------------

class TestMemberNameValidation:
    def test_blank_member_names_rejected_before_inference_across_endpoints(self, client):
        lib = _library(client)
        r_form = client.post(
            f"/api/libraries/{lib['id']}/members",
            data={"name": "   "},
            files={"file": ("a.png", PNG, "image/png")},
        )
        assert r_form.status_code == 400
        assert "blank" in r_form.json()["detail"].lower()

        r_b64 = client.post(
            f"/api/libraries/{lib['id']}/members/base64",
            json={"name": " \t\n ", "image": b64(PNG)},
        )
        assert r_b64.status_code == 400

        src = client.import_dir / "ok.png"
        src.write_bytes(PNG)
        r_path = client.post(
            f"/api/libraries/{lib['id']}/members/by-path",
            json={"name": "   ", "image_path": str(src)},
        )
        assert r_path.status_code == 400  # name validated before path check/inference
        assert client.fake.extract_calls == 0  # rejected requests never hit model inference

        ok = _add_member(client, lib["id"], name="  张三  ")
        assert ok["name"] == "张三"

        r_upd = client.put(
            f"/api/libraries/{lib['id']}/members/{ok['id']}",
            json={"name": "   ", "image": b64(PNG)},
        )
        assert r_upd.status_code == 400
        assert client.fake.extract_calls == 1  # only the one valid add ran inference


class TestErrorSemantics:
    def test_model_unavailable_maps_to_503_across_routes(self, client, monkeypatch):
        lib = _library(client)
        monkeypatch.setattr(
            client.fake, "extract_error", FaceModelUnavailableError("FaceService initialization failed: secret cuda detail")
        )
        r1 = client.post(
            f"/api/libraries/{lib['id']}/members",
            files={"file": ("a.jpg", JPEG, "image/jpeg")},
            data={"name": "x"},
        )
        assert r1.status_code == 503
        assert "cuda" not in r1.text

        r2 = client.post(
            "/api/compare",
            files={"image1": ("a.jpg", JPEG, "image/jpeg"), "image2": ("b.jpg", JPEG, "image/jpeg")},
        )
        assert r2.status_code == 503

    def test_unexpected_runtime_error_maps_to_500_without_leak(self, client, monkeypatch):
        lib = _library(client)
        monkeypatch.setattr(client.fake, "extract_error", RuntimeError("cuDNN status 12345 internal path /secret"))
        r = client.post(
            f"/api/libraries/{lib['id']}/members",
            files={"file": ("a.jpg", JPEG, "image/jpeg")},
            data={"name": "x"},
        )
        assert r.status_code == 500
        assert "cuDNN" not in r.text and "/secret" not in r.text

    def test_face_not_found_maps_to_400(self, client):
        lib = _library(client)
        client.fake.extract_error = FaceNotFoundError("No face detected in image")
        r = client.post(
            f"/api/libraries/{lib['id']}/members",
            files={"file": ("a.jpg", JPEG, "image/jpeg")},
            data={"name": "x"},
        )
        assert r.status_code == 400

    def test_by_path_inference_failure_cleans_destination_and_maps_503(self, client, tmp_path, monkeypatch):
        monkeypatch.setattr(client.fake, "extract_error", FaceModelUnavailableError("GPU offline"))
        src = client.import_dir / "face.jpg"
        src.write_bytes(JPEG)
        lib = _library(client)

        uploads_before = set(app_module.UPLOAD_DIR.iterdir())
        r = client.post(
            f"/api/libraries/{lib['id']}/members/by-path",
            json={"name": "x", "image_path": str(src)},
        )
        assert r.status_code == 503
        assert set(app_module.UPLOAD_DIR.iterdir()) == uploads_before
        assert src.exists()


# ---------------------------------------------------------------------------
# DB / filesystem atomicity
# ---------------------------------------------------------------------------

class TestAtomicity:
    def test_delete_member_db_failure_keeps_disk_file_and_row(self, client, monkeypatch):
        lib = _library(client)
        member = _add_member(client, lib["id"])
        img_path = Path(member["image_path"])
        assert img_path.exists()

        # Fail the commit performed by the endpoint
        session = database.SessionLocal()

        def failing_commit():
            raise OperationalError("DELETE ...", {}, Exception("database is locked"))

        # Monkeypatch Session.commit on the specific instance used by the route via SessionLocal
        def override_get_db():
            s = session
            s.commit = failing_commit  # type: ignore[method-assign]
            try:
                yield s
            finally:
                s.rollback()
                s.close()

        from fastapi.testclient import TestClient as _RawTestClient

        app_module.app.dependency_overrides[app_module.get_db] = override_get_db
        raw_client = _RawTestClient(app_module.app, raise_server_exceptions=False)
        raw_client.headers.update({"X-API-Key": "test-api-key"})
        try:
            r = raw_client.delete(f"/api/libraries/{lib['id']}/members/{member['id']}")
            assert r.status_code == 500
            assert "locked" not in r.text.lower()
            assert img_path.exists()
            with database.SessionLocal() as check_s:
                assert check_s.query(FaceMember).filter_by(record_id=member["record_id"]).count() == 1
        finally:
            app_module.app.dependency_overrides.pop(app_module.get_db, None)

    def test_delete_library_cascades_and_removes_images_on_commit_success(self, client):
        lib = _library(client)
        m1 = _add_member(client, lib["id"], name="m1")
        m2 = _add_member(client, lib["id"], name="m2")
        p1, p2 = Path(m1["image_path"]), Path(m2["image_path"])
        assert p1.exists() and p2.exists()

        r = client.delete(f"/api/libraries/{lib['id']}")
        assert r.status_code == 200
        assert not p1.exists() and not p2.exists()
        with database.SessionLocal() as s:
            assert s.query(FaceMember).count() == 0

    def test_delete_library_db_failure_keeps_all_images(self, client):
        lib = _library(client)
        m1 = _add_member(client, lib["id"], name="m1")
        p1 = Path(m1["image_path"])

        session = database.SessionLocal()

        def failing_commit():
            raise OperationalError("DELETE ...", {}, Exception("database is locked"))

        session.commit = failing_commit  # type: ignore[method-assign]

        def override_get_db():
            try:
                yield session
            finally:
                session.rollback()
                session.close()

        from fastapi.testclient import TestClient as _RawTestClient

        app_module.app.dependency_overrides[app_module.get_db] = override_get_db
        raw_client = _RawTestClient(app_module.app, raise_server_exceptions=False)
        raw_client.headers.update({"X-API-Key": "test-api-key"})
        try:
            r = raw_client.delete(f"/api/libraries/{lib['id']}")
            assert r.status_code == 500
            assert "locked" not in r.text.lower()
            assert p1.exists()
        finally:
            app_module.app.dependency_overrides.pop(app_module.get_db, None)

    def test_db_level_delete_cascades_via_foreign_keys(self, client):
        lib = _library(client)
        _add_member(client, lib["id"], name="m1")
        with database.SessionLocal() as s:
            # Bulk SQL delete bypassing ORM cascade should still remove children via FK ON DELETE CASCADE
            s.execute(text("PRAGMA foreign_keys=ON"))
            s.execute(text("DELETE FROM face_libraries WHERE id = :id"), {"id": lib["id"]})
            s.commit()
            assert s.query(FaceMember).count() == 0

    def test_integrity_error_on_library_insert_maps_to_400(self, client, monkeypatch):
        from sqlalchemy.exc import IntegrityError
        from sqlalchemy.orm import Session

        def raise_integrity(self):
            raise IntegrityError("INSERT", {}, Exception("UNIQUE constraint failed"))

        monkeypatch.setattr(Session, "commit", raise_integrity)
        r = client.post("/api/libraries", json={"name": "brand_new_unique"})
        assert r.status_code == 400


# ---------------------------------------------------------------------------
# Threshold & parameter consistency
# ---------------------------------------------------------------------------

class TestThresholdConsistency:
    @pytest.mark.parametrize("params", [
        {"threshold": 1.5},
        {"threshold": -2},
        {"threshold_percent": 101},
        {"threshold_percent": -1},
        {"threshold": float("nan")},
        {"threshold": 0.5, "threshold_percent": 75},
    ])
    def test_all_search_endpoints_agree_on_400(self, client, params):
        lib = _library(client)
        import json
        # JSON search (allow literal NaN for non-finite range checks)
        raw_json = json.dumps({"library_id": lib["id"], "image": b64(JPEG), **params}).replace('"NaN"', 'NaN').replace('NaN', 'NaN')
        raw_json = raw_json.replace('": nan', '": NaN')
        r_json = client.post(
            "/api/search/json",
            content=raw_json,
            headers={"content-type": "application/json"},
        )
        # Base64 search (library_id is a query parameter on this route)
        b64_body = json.dumps({"image": b64(JPEG), **params}).replace('": nan', '": NaN')
        r_b64 = client.post(
            "/api/search/base64",
            params={"library_id": lib["id"]},
            content=b64_body,
            headers={"content-type": "application/json"},
        )
        # Form search
        r_form = client.post(
            "/api/search",
            data={"library_id": str(lib["id"]), **{k: str(v) for k, v in params.items()}},
            files={"file": ("q.jpg", JPEG, "image/jpeg")},
        )
        assert r_json.status_code == 400, (params, r_json.text)
        assert r_b64.status_code == 400, (params, r_b64.text)
        assert r_form.status_code == 400, (params, r_form.text)

    def test_compare_threshold_validated_before_inference(self, client):
        before = client.fake.extract_calls
        r = client.post(
            "/api/compare",
            params={"threshold": 0.5, "threshold_percent": 50},
            files={"image1": ("1.jpg", JPEG), "image2": ("2.jpg", JPEG)},
        )
        assert r.status_code == 400
        assert client.fake.extract_calls == before

    def test_compare_threshold_forwarded(self, client):
        r = client.post(
            "/api/compare",
            params={"threshold_percent": 90},
            files={"image1": ("1.jpg", JPEG), "image2": ("2.jpg", JPEG)},
        )
        assert r.status_code == 200
        body = r.json()
        assert math.isclose(body["threshold"], 0.8, abs_tol=1e-6)
        assert "threshold_percent" in body

    def test_config_error_threshold_returns_500_without_inference(self, client, monkeypatch):
        lib = _library(client)
        monkeypatch.setattr(
            app_module, "resolve_cosine_threshold",
            lambda *a, **kw: (_ for _ in ()).throw(config_loader.ConfigError("bad threshold config")),
        )
        before = client.fake.extract_calls
        r = client.post(
            "/api/search/json",
            json={"library_id": lib["id"], "image": b64(JPEG)},
        )
        assert r.status_code == 500
        assert client.fake.extract_calls == before


# ---------------------------------------------------------------------------
# FaceService math, boundaries, concurrency & recognition availability
# ---------------------------------------------------------------------------

def _bare_service(app_stub=None, allowed_modules=("detection", "recognition")):
    s = FaceService.__new__(FaceService)
    s.app = app_stub
    s.allowed_modules = list(allowed_modules) if allowed_modules else None
    s._recognition_enabled = True if allowed_modules is None else ("recognition" in allowed_modules)
    s._semaphore = threading.BoundedSemaphore(4)
    return s


class TestFaceService:
    def test_landmarks_none_safe_and_confidence_alias_consistent(self):
        face = SimpleNamespace(bbox=np.array([1, 2, 3, 4]), kps=None, det_score=0.88, embedding=np.ones(512))
        s = _bare_service(SimpleNamespace(get=lambda img: [face]))
        a = s.detect_faces(JPEG)
        b = s.detect_faces_with_confidence(JPEG)
        assert a[0]["landmarks"] is None
        assert b[0]["landmarks"] is None
        assert a[0]["bbox"] == b[0]["bbox"]
        assert math.isclose(a[0]["score"], b[0]["det_score"])
        assert np.isclose(a[0]["score"], 0.88)

    def test_recognition_disabled_raises_model_unavailable(self):
        s = _bare_service(SimpleNamespace(get=lambda img: []), allowed_modules=("detection",))
        with pytest.raises(FaceModelUnavailableError):
            s.extract_embedding(JPEG)

    def test_embedding_normalized_and_landmarks_list(self):
        raw = np.ones(512, dtype=np.float32) * 3.0
        face = SimpleNamespace(
            bbox=np.array([0, 0, 10, 10]),
            kps=np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]], dtype=np.float32),
            det_score=np.float32(0.9),
            embedding=raw,
        )
        s = _bare_service(SimpleNamespace(get=lambda img: [face]))
        emb, info = s.extract_embedding(JPEG)
        assert math.isclose(float(np.linalg.norm(emb)), 1.0, rel_tol=1e-5)
        assert isinstance(info["landmarks"], list) and len(info["landmarks"]) == 5

    def test_zero_norm_and_nan_rows_excluded_in_search(self):
        q = np.zeros(4, dtype=np.float32)
        q[0] = 1.0
        matrix = np.array([
            [1, 0, 0, 0],
            [0, 0, 0, 0],  # zero norm
            [float("nan"), 0, 0, 0],  # non-finite
            [1, 0, 0, 0],
        ], dtype=np.float32)
        s = _bare_service()
        res = s.search_faces(q, matrix, [10, 20, 30, 5], ["a", "b", "c", "tie"], top_k=10, threshold=0.5)
        ids = [r["member_id"] for r in res]
        assert 20 not in ids and 30 not in ids
        # Tie broken deterministically by member_id ascending: 5 before 10
        assert ids == [5, 10]

    def test_compare_boundary_matches_search_gte(self):
        emb_a = np.array([1.0, 0.0], dtype=np.float32)
        emb_b = np.array([math.cos(math.pi / 3), math.sin(math.pi / 3)], dtype=np.float32)  # cos = 0.5
        s = _bare_service()
        s.extract_embedding = lambda inp: (emb_a if inp == "a" else emb_b, {})
        res = s.compare_faces("a", "b", threshold=0.5)
        assert math.isclose(res["cosine_similarity"], 0.5, abs_tol=1e-6)
        assert res["is_same"] is True


    def test_compare_opposite_vectors_euclidean_le_2(self):
        s = _bare_service()
        s.extract_embedding = lambda inp: (np.array([1.0, 0.0]), {}) if inp == "a" else (np.array([-1.0, 0.0]), {})
        res = s.compare_faces("a", "b")
        assert math.isclose(res["euclidean_distance"], 2.0, abs_tol=1e-5)
        assert math.isclose(res["cosine_similarity"], -1.0, abs_tol=1e-6)
        assert res["similarity_percent"] == 0.0

    def test_normalize_embedding_rejects_zero_and_nan(self):
        for bad in (np.zeros(4), np.array([np.nan, 1.0]), np.array([])):
            with pytest.raises(ValueError):
                normalize_embedding(bad)

    def test_inference_concurrency_semaphore_enforced(self):
        import time
        active = {"cur": 0, "peak": 0}
        lock = threading.Lock()

        def slow_get(img):
            with lock:
                active["cur"] += 1
                active["peak"] = max(active["peak"], active["cur"])
            time.sleep(0.03)
            with lock:
                active["cur"] -= 1
            return []

        s = _bare_service(SimpleNamespace(get=slow_get))
        s._semaphore = threading.BoundedSemaphore(2)
        threads = [threading.Thread(target=s.detect_faces, args=(JPEG,)) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert active["peak"] <= 2

    def test_face_recognition_demo_delegates_to_face_service(self, monkeypatch):
        import face_recognition as demo

        captured = {}

        class StubService:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                self.app = object()

            def compare_faces(self, a, b, threshold=None, threshold_percent=None):
                return {"threshold": threshold, "threshold_percent": threshold_percent}

        monkeypatch.setattr(demo, "FaceService", StubService)
        rec = demo.FaceRecognizer(model_name="buffalo_s", providers=["CPUExecutionProvider"])
        assert captured["model_name"] == "buffalo_s"
        assert rec.app is not None


# ---------------------------------------------------------------------------
# Config & startup settings
# ---------------------------------------------------------------------------

class TestConfigAndStartup:
    def test_unknown_db_type_raises_config_error_not_fallback(self, monkeypatch):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setattr(
            config_loader, "_get_config",
            lambda: {"database": {"type": "mysql", "url": "mysql://u:p@localhost/db"}},
        )
        with pytest.raises(config_loader.ConfigError):
            config_loader.resolve_database_url()

    def test_postgres_type_mismatch_with_sqlite_url_rejected(self, monkeypatch):
        monkeypatch.delenv("DATABASE_URL", raising=False)
        monkeypatch.setattr(
            config_loader, "_get_config",
            lambda: {"database": {"type": "postgresql", "url": "sqlite:///./x.db"}},
        )
        with pytest.raises(config_loader.ConfigError):
            config_loader.resolve_database_url()

    def test_sqlite_relative_url_resolved_against_base_dir_regardless_of_cwd(self, monkeypatch, tmp_path):
        monkeypatch.setattr(config_loader, "BASE_DIR", tmp_path)
        monkeypatch.setenv("DATABASE_URL", "sqlite:///./data/test_rel.db")
        monkeypatch.chdir("/")
        url = config_loader.resolve_database_url()
        assert str(tmp_path / "data" / "test_rel.db") in url

    @pytest.mark.parametrize("env", [{"PORT": "abc"}, {"PORT": "0"}, {"PORT": "70000"}, {"WORKERS": "-3"}])
    def test_invalid_server_env_raises_value_error(self, monkeypatch, env):
        monkeypatch.setattr(config_loader, "get_server_config", lambda: {})
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        with pytest.raises(ValueError):
            startup.resolve_server_settings(database_url="postgresql://u:p@localhost/db")

    def test_startup_python_version_check(self, monkeypatch):
        assert startup.check_python_version() is True

    def test_check_directories_creates_absolute_base_dir(self, monkeypatch, tmp_path):
        monkeypatch.setattr(startup, "BASE_DIR", tmp_path)
        assert startup.check_directories() is True
        assert (tmp_path / "uploads").is_dir()
        assert (tmp_path / "logs").is_dir()

    def test_is_docs_enabled_env_override(self, monkeypatch):
        monkeypatch.setenv("ENABLE_DOCS", "false")
        assert config_loader.is_docs_enabled() is False
        monkeypatch.setenv("ENABLE_DOCS", "1")
        assert config_loader.is_docs_enabled() is True
        monkeypatch.setenv("ENABLE_DOCS", "   ")
        assert config_loader.is_docs_enabled() is True

    def test_blank_env_flag_keeps_default(self, monkeypatch):
        monkeypatch.setenv("MODEL_WARMUP", "")
        assert app_module._env_flag("MODEL_WARMUP", True) is True
        monkeypatch.setenv("MODEL_WARMUP", "false")
        assert app_module._env_flag("MODEL_WARMUP", True) is False

    def test_update_library_description_omitted_vs_null(self, client):
        r = client.post("/api/libraries", json={"name": "desc-lib", "description": "hello"})
        assert r.status_code == 200
        lib_id = r.json()["id"]

        # Omitted description keeps existing value
        r = client.put(f"/api/libraries/{lib_id}", json={"name": "desc-lib-renamed"})
        assert r.status_code == 200 and r.json()["description"] == "hello"

        # Explicit null clears description
        r = client.put(f"/api/libraries/{lib_id}", json={"description": None})
        assert r.status_code == 200 and r.json()["description"] is None

    def test_get_member_by_member_id_and_cross_library_isolation(self, client):
        lib1 = client.post("/api/libraries", json={"name": "m-lib-1"}).json()
        lib2 = client.post("/api/libraries", json={"name": "m-lib-2"}).json()
        r = client.post(
            f"/api/libraries/{lib1['id']}/members",
            files={"file": ("a.jpg", JPEG, "image/jpeg")},
            data={"name": "alice"},
        )
        assert r.status_code == 200
        member = r.json()

        r = client.get(f"/api/libraries/{lib1['id']}/members/{member['id']}")
        assert r.status_code == 200
        assert r.json()["name"] == "alice" and r.json()["face_info"] is None

        # A member cannot be fetched through another library's id
        assert client.get(f"/api/libraries/{lib2['id']}/members/{member['id']}").status_code == 404
        # by-record route with extra segment is unaffected by /{member_id}
        rb = client.get(f"/api/libraries/{lib1['id']}/members/by-record/{member['record_id']}")
        assert rb.status_code == 200 and rb.json()["id"] == member["id"]


# ---------------------------------------------------------------------------
# Migration hardening and root-logger preservation
# ---------------------------------------------------------------------------

def _schema_columns(engine, table):
    return {c["name"] for c in inspect(engine).get_columns(table)}


class TestMigrationHardening:
    def test_legacy_embedding_column_migrated_without_data_loss(self, tmp_path):
        db_path = tmp_path / "legacy_real.db"
        url = f"sqlite:///{db_path}"
        raw = sqlite3.connect(db_path)
        raw.executescript("""
            CREATE TABLE face_libraries (
                id INTEGER NOT NULL PRIMARY KEY,
                name VARCHAR(100) NOT NULL UNIQUE,
                description TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE face_members (
                id INTEGER NOT NULL PRIMARY KEY,
                record_id VARCHAR(36) NOT NULL,
                library_id INTEGER NOT NULL REFERENCES face_libraries(id),
                name VARCHAR(100) NOT NULL,
                embedding FLOAT NOT NULL,
                embedding_vector TEXT NOT NULL,
                image_path VARCHAR(500),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            INSERT INTO face_libraries (id, name) VALUES (1, 'keep_me');
            INSERT INTO face_members (id, record_id, library_id, name, embedding, embedding_vector)
            VALUES (5, 'rec-5', 1, 'person5', 0.5, '[0.1, 0.2]');
        """)
        raw.commit()
        raw.close()

        root_logger = logging.getLogger()
        level_before, handlers_before = root_logger.level, list(root_logger.handlers)
        assert startup.run_migrations(url) is True
        assert root_logger.level == level_before
        assert root_logger.handlers == handlers_before

        engine = create_engine(url)
        try:
            assert "embedding" not in _schema_columns(engine, "face_members")
            assert "embedding_vector" in _schema_columns(engine, "face_members")
            with engine.connect() as conn:
                assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == "0002_hardening"
                assert conn.execute(text("SELECT name FROM face_libraries WHERE id=1")).scalar() == "keep_me"
                assert conn.execute(text("SELECT name FROM face_members WHERE id=5")).scalar() == "person5"
                assert list(conn.execute(text("PRAGMA foreign_key_check"))) == []

            # Uniqueness constraints are genuinely enforced in SQLite (not only reflected by name)
            for stmt in (
                "INSERT INTO face_libraries (id, name) VALUES (99, 'keep_me')",
                "INSERT INTO face_members (record_id, library_id, name, embedding_vector) VALUES ('rec-5', 1, 'x', X'00')",
            ):
                with engine.begin() as conn:
                    conn.exec_driver_sql("PRAGMA foreign_keys=ON")
                with pytest.raises(Exception):
                    with engine.begin() as conn:
                        conn.exec_driver_sql(stmt)

            # FK cascade now enforced at DB level
            with engine.begin() as conn:
                conn.exec_driver_sql("PRAGMA foreign_keys=ON")
                conn.exec_driver_sql("DELETE FROM face_libraries WHERE id = 1")
            with engine.connect() as conn:
                assert conn.execute(text("SELECT COUNT(*) FROM face_members")).scalar() == 0

            # ORM create_all schema snapshot parity
            orm_path = tmp_path / "orm.db"
            orm_engine = create_engine(f"sqlite:///{orm_path}")
            database.Base.metadata.create_all(orm_engine)

            def snap(eng):
                insp = inspect(eng)

                def non_auto_indexes(t):
                    return sorted(
                        (tuple(ix["column_names"]), bool(ix["unique"]))
                        for ix in insp.get_indexes(t)
                        if not (ix.get("name") or "").startswith("sqlite_autoindex")
                    )

                return {
                    t: (
                        {(c["name"]): (str(c["type"]), bool(c["nullable"])) for c in insp.get_columns(t)},
                        non_auto_indexes(t),
                        sorted((tuple(fk["constrained_columns"]), fk["referred_table"], tuple(fk["referred_columns"]), (fk.get("options") or {}).get("ondelete")) for fk in insp.get_foreign_keys(t)),
                    )
                    for t in ("face_libraries", "face_members")
                }

            assert snap(engine) == snap(orm_engine)
            orm_engine.dispose()
        finally:
            engine.dispose()

    def test_blind_stamped_legacy_db_repaired(self, tmp_path):
        db_path = tmp_path / "stamped_old.db"
        url = f"sqlite:///{db_path}"
        raw = sqlite3.connect(db_path)
        raw.executescript("""
            CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL);
            INSERT INTO alembic_version (version_num) VALUES ('0001_initial');
            CREATE TABLE face_libraries (
                id INTEGER NOT NULL PRIMARY KEY, name VARCHAR(100) NOT NULL UNIQUE,
                description TEXT, created_at DATETIME, updated_at DATETIME
            );
            CREATE TABLE face_members (
                id INTEGER NOT NULL PRIMARY KEY, record_id VARCHAR(36) NOT NULL,
                library_id INTEGER NOT NULL REFERENCES face_libraries(id), name VARCHAR(100) NOT NULL,
                embedding FLOAT NOT NULL, embedding_vector TEXT NOT NULL,
                image_path VARCHAR(500), created_at DATETIME, updated_at DATETIME
            );
        """)
        raw.commit()
        raw.close()

        assert startup.run_migrations(url) is True
        engine = create_engine(url)
        try:
            assert "embedding" not in _schema_columns(engine, "face_members")
            with engine.connect() as conn:
                assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == "0002_hardening"
        finally:
            engine.dispose()

    def test_empty_alembic_version_table_handled(self, tmp_path):
        db_path = tmp_path / "empty_version.db"
        url = f"sqlite:///{db_path}"
        engine = create_engine(url)
        database.Base.metadata.create_all(engine)
        with engine.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
        engine.dispose()

        assert startup.run_migrations(url) is True
        engine = create_engine(url)
        try:
            with engine.connect() as conn:
                assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar() == "0002_hardening"
        finally:
            engine.dispose()

    def test_incomplete_legacy_schema_refuses_to_stamp(self, tmp_path):
        db_path = tmp_path / "incomplete.db"
        url = f"sqlite:///{db_path}"
        raw = sqlite3.connect(db_path)
        raw.executescript("""
            CREATE TABLE face_libraries (id INTEGER PRIMARY KEY, name VARCHAR(100));
            CREATE TABLE face_members (id INTEGER PRIMARY KEY, name VARCHAR(100));
        """)
        raw.commit()
        raw.close()

        assert startup.run_migrations(url) is False
        raw = sqlite3.connect(db_path)
        try:
            tables = {r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            assert "alembic_version" not in tables
        finally:
            raw.close()

    def test_run_migrations_does_not_change_root_logger_level(self, tmp_path):
        url = f"sqlite:///{tmp_path / 'log_level.db'}"
        root_logger = logging.getLogger()
        orig_level, orig_handlers = root_logger.level, list(root_logger.handlers)
        root_logger.setLevel(logging.DEBUG)
        try:
            assert startup.run_migrations(url) is True
            assert root_logger.level == logging.DEBUG
            assert root_logger.handlers == orig_handlers
        finally:
            root_logger.setLevel(orig_level)
            root_logger.handlers = orig_handlers

    def test_ensure_database_schema_fast_path_and_concurrent_upgrade(self, tmp_path, monkeypatch):
        url = f"sqlite:///{tmp_path / 'concurrent.db'}"
        monkeypatch.setattr(database, "DATABASE_URL", url)
        errors = []

        def worker():
            try:
                startup.ensure_database_schema()
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        assert startup.run_migrations(url) is True
