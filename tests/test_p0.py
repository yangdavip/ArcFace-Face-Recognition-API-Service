"""Regression tests for the P0 hardening.

Covered: API-key authentication, request/upload size limits, base64 validation,
import-path whitelist, member-update ordering and lazy model initialisation.
The real ML stack is not required: see stubs.py / helpers.py.
"""
import asyncio
import threading
import time
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import database
import face_service as fs
import main as app_module
from helpers import JPEG, b64


def make_library(client, name="lib"):
    r = client.post("/api/libraries", json={"name": name})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def add_member(client, library_id, name="alice"):
    r = client.post(
        f"/api/libraries/{library_id}/members/base64",
        json={"name": name, "image": b64(JPEG)},
    )
    assert r.status_code == 200, r.text
    return r.json()


def load_member(member_id):
    db = database.SessionLocal()
    try:
        return db.query(database.FaceMember).filter(database.FaceMember.id == member_id).first()
    finally:
        db.close()


def import_by_path(client, library_id, image_path, name="bob"):
    return client.post(
        f"/api/libraries/{library_id}/members/by-path",
        json={"name": name, "image_path": str(image_path)},
    )


class TestAuthentication:
    def test_missing_key_is_rejected(self, client):
        r = client.get("/api/libraries", headers={"X-API-Key": ""})
        assert r.status_code == 401

    def test_wrong_key_is_rejected(self, client):
        r = client.get("/api/libraries", headers={"X-API-Key": "wrong-key"})
        assert r.status_code == 401

    def test_valid_key_is_accepted(self, client):
        assert client.get("/api/libraries").status_code == 200

    def test_health_stays_public(self, client):
        assert client.get("/health", headers={"X-API-Key": ""}).status_code == 200

    def test_startup_fails_when_key_missing(self, client, monkeypatch):
        monkeypatch.setattr(app_module, "AUTH_REQUIRED", True)
        monkeypatch.setattr(app_module, "API_KEY", "")
        with pytest.raises(RuntimeError):
            with TestClient(app_module.app):
                pass


class TestRequestSizeLimits:
    def test_oversized_content_length_is_rejected_up_front(self, client):
        payload = b"x" * (app_module.MAX_REQUEST_SIZE + 1)
        r = client.post("/api/detect", files={"file": ("a.jpg", payload, "image/jpeg")})
        assert r.status_code == 413

    def test_file_over_file_limit_is_rejected(self, client):
        # Under the whole-request cap, over the per-file cap.
        payload = JPEG + b"\x00" * app_module.MAX_FILE_SIZE
        r = client.post("/api/detect", files={"file": ("a.jpg", payload, "image/jpeg")})
        assert r.status_code == 413

    def test_chunked_body_is_aborted_while_streaming(self):
        reads = []
        messages = []

        async def receive():
            reads.append(1)
            return {"type": "http.request", "body": b"x" * 8, "more_body": len(reads) < 5}

        async def send(message):
            messages.append(message)

        async def downstream(scope, receive_, send_):
            while True:
                msg = await receive_()
                if not msg.get("more_body"):
                    break

        mw = app_module.BodySizeLimitMiddleware(downstream, max_bytes=16)
        scope = {"type": "http", "method": "POST", "path": "/api/detect", "headers": []}
        asyncio.run(mw(scope, receive, send))

        start = next(m for m in messages if m["type"] == "http.response.start")
        assert start["status"] == 413
        # 8 + 8 == 16 is allowed; the third chunk crosses the limit and nothing more is read.
        assert len(reads) == 3

    def test_read_limited_stops_before_buffering_everything(self):
        reads = []

        def reader(n):
            reads.append(n)
            return b"y" * 5

        with pytest.raises(HTTPException) as exc:
            app_module.read_limited(reader, limit=10)
        assert exc.value.status_code == 413
        assert len(reads) == 3


class TestBase64Validation:
    def test_empty_payload(self, client):
        assert client.post("/api/detect/base64", json={"image": ""}).status_code == 400

    def test_malformed_payload(self, client):
        assert client.post("/api/detect/base64", json={"image": "abcde"}).status_code == 400

    def test_non_image_payload(self, client):
        r = client.post("/api/detect/base64", json={"image": b64(b"hello world")})
        assert r.status_code == 400

    def test_oversized_payload_is_rejected_before_decoding(self, client):
        big = "A" * ((app_module.MAX_FILE_SIZE * 4) // 3 + 8)
        r = client.post("/api/detect/base64", json={"image": big})
        assert r.status_code == 413

    def test_valid_payload(self, client):
        r = client.post("/api/detect/base64", json={"image": "data:image/jpeg;base64," + b64(JPEG)})
        assert r.status_code == 200

    def test_decode_helper_rejects_malformed(self):
        with pytest.raises(HTTPException) as exc:
            app_module.decode_base64_image("abcde")
        assert exc.value.status_code == 400

    def test_decode_helper_rejects_oversized(self):
        big = "A" * ((app_module.MAX_FILE_SIZE * 4) // 3 + 8)
        with pytest.raises(HTTPException) as exc:
            app_module.decode_base64_image(big)
        assert exc.value.status_code == 413


class TestImportPathWhitelist:
    def test_absolute_path_outside_whitelist(self, client):
        lib = make_library(client)
        assert import_by_path(client, lib, "/etc/passwd").status_code == 403

    def test_relative_traversal(self, client):
        lib = make_library(client)
        outside = client.import_dir / ".." / ".." / "etc" / "passwd"
        assert import_by_path(client, lib, outside).status_code == 403

    def test_symlink_escape(self, client, tmp_path):
        lib = make_library(client)
        secret = tmp_path / "secret.jpg"
        secret.write_bytes(JPEG)
        link = client.import_dir / "link.jpg"
        link.symlink_to(secret)
        assert import_by_path(client, lib, link).status_code == 403

    def test_missing_file_inside_whitelist(self, client):
        lib = make_library(client)
        assert import_by_path(client, lib, client.import_dir / "nope.jpg").status_code == 400

    def test_valid_import(self, client):
        lib = make_library(client)
        src = client.import_dir / "ok.jpg"
        src.write_bytes(JPEG)
        r = import_by_path(client, lib, src)
        assert r.status_code == 200, r.text
        assert r.json()["name"] == "bob"
        assert len(list(client.uploads.iterdir())) == 1

    def test_rejected_file_leaves_no_copy(self, client):
        lib = make_library(client)
        src = client.import_dir / "fake.jpg"
        src.write_bytes(b"this is not an image")
        assert import_by_path(client, lib, src).status_code == 400
        assert list(client.uploads.iterdir()) == []


class TestMemberUpdate:
    def test_failed_extraction_keeps_existing_image(self, client):
        lib = make_library(client)
        member = add_member(client, lib)
        old_image = Path(member["image_path"])
        assert old_image.exists()

        client.fake.extract_error = ValueError("No face detected in image")
        r = client.put(f"/api/libraries/{lib}/members/{member['id']}", json={"image": b64(JPEG)})
        assert r.status_code == 400

        assert old_image.exists()
        assert load_member(member["id"]).image_path == member["image_path"]
        assert len(list(client.uploads.iterdir())) == 1

    def test_invalid_image_keeps_existing_image(self, client):
        lib = make_library(client)
        member = add_member(client, lib)
        r = client.put(
            f"/api/libraries/{lib}/members/{member['id']}",
            json={"image": b64(b"not an image")},
        )
        assert r.status_code == 400
        assert Path(member["image_path"]).exists()
        assert load_member(member["id"]).image_path == member["image_path"]

    def test_successful_update_replaces_image(self, client):
        lib = make_library(client)
        member = add_member(client, lib)
        old_image = Path(member["image_path"])

        r = client.put(f"/api/libraries/{lib}/members/{member['id']}", json={"image": b64(JPEG)})
        assert r.status_code == 200, r.text

        new_path = r.json()["image_path"]
        assert new_path != member["image_path"]
        assert Path(new_path).exists()
        assert not old_image.exists()
        assert len(list(client.uploads.iterdir())) == 1


class TestLazyFaceService:
    def test_initialisation_is_retried_after_failure(self, monkeypatch):
        attempts = []

        class Flaky:
            def __init__(self):
                attempts.append(1)
                if len(attempts) == 1:
                    raise RuntimeError("model not downloaded yet")

            def extract_embedding(self, image_input):
                return "ok"

        monkeypatch.setattr(fs, "FaceService", Flaky)
        lazy = fs._LazyFaceService()

        with pytest.raises(RuntimeError):
            lazy.extract_embedding(b"x")
        assert lazy.extract_embedding(b"x") == "ok"
        assert len(attempts) == 2

    def test_instance_is_reused(self, monkeypatch):
        attempts = []

        class Counting:
            def __init__(self):
                attempts.append(1)

            def detect_faces(self, image_input):
                return []

        monkeypatch.setattr(fs, "FaceService", Counting)
        lazy = fs._LazyFaceService()
        lazy.detect_faces(b"x")
        lazy.detect_faces(b"x")
        assert len(attempts) == 1

    def test_concurrent_first_use_initialises_once(self, monkeypatch):
        attempts = []

        class Slow:
            def __init__(self):
                time.sleep(0.05)
                attempts.append(1)

            def detect_faces(self, image_input):
                return []

        monkeypatch.setattr(fs, "FaceService", Slow)
        lazy = fs._LazyFaceService()
        errors = []

        def worker():
            try:
                lazy.detect_faces(b"x")
            except Exception as e:  # pragma: no cover
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert len(attempts) == 1


class TestRateLimit:
    @staticmethod
    def _call(mw, host="1.2.3.4", path="/api/detect"):
        statuses = []

        async def downstream(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            if message["type"] == "http.response.start":
                statuses.append(message)

        scope = {
            "type": "http",
            "method": "POST",
            "path": path,
            "headers": [],
            "client": (host, 1234),
        }
        asyncio.run(mw(scope, receive, send))
        return statuses[0]

    @staticmethod
    def _middleware(max_requests, window_seconds=60):
        async def downstream(scope, receive, send):  # pragma: no cover - never reached when limited
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        return app_module.RateLimitMiddleware(downstream, max_requests=max_requests, window_seconds=window_seconds)

    def test_middleware_is_registered(self):
        assert any(
            mw.cls is app_module.RateLimitMiddleware
            for mw in app_module.app.user_middleware
        )

    def test_requests_over_the_limit_are_rejected(self):
        mw = self._middleware(max_requests=2)
        assert self._call(mw)["status"] == 200
        assert self._call(mw)["status"] == 200
        rejected = self._call(mw)
        assert rejected["status"] == 429
        assert any(name == b"retry-after" for name, _ in rejected["headers"])

    def test_clients_have_separate_budgets(self):
        mw = self._middleware(max_requests=1)
        assert self._call(mw, host="1.1.1.1")["status"] == 200
        assert self._call(mw, host="2.2.2.2")["status"] == 200
        assert self._call(mw, host="1.1.1.1")["status"] == 429

    def test_non_api_paths_are_not_limited(self):
        mw = self._middleware(max_requests=1)
        assert self._call(mw, path="/health")["status"] == 200
        assert self._call(mw, path="/health")["status"] == 200

    def test_zero_disables_the_limiter(self):
        mw = self._middleware(max_requests=0)
        for _ in range(5):
            assert self._call(mw)["status"] == 200

    def test_window_resets(self, monkeypatch):
        clock = {"t": 1000.0}
        monkeypatch.setattr(app_module.time, "monotonic", lambda: clock["t"])

        mw = self._middleware(max_requests=1, window_seconds=60)
        assert self._call(mw)["status"] == 200
        assert self._call(mw)["status"] == 429
        clock["t"] += 61
        assert self._call(mw)["status"] == 200
