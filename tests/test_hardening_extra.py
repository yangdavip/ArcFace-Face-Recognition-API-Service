"""Additional regression tests for defects found during post-fix verification.

Covers:
- 54b0a18 legacy JSON-text ``embedding_vector`` -> float32 BLOB conversion & search
- corrupt legacy rows abort migration without modifying the source table
- PostgreSQL branch of 0002 (native DDL, reflected FK name, ``USING ...::bytea``)
- 422 serialization when validation ctx contains a ValueError instance
- CORS / X-Request-ID on 413/429 and OPTIONS preflight bypassing rate limits
- releasing pooled DB connections before ONNX model inference
- explicit UTC offset in timestamps and threshold=1.0 self-matching
"""
import asyncio
import importlib.util
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from pydantic import BaseModel, field_validator
from sqlalchemy import create_engine

import database
import helpers
import main as app_module
import startup
from face_service import FaceService
from helpers import JPEG, b64

ROOT = Path(__file__).resolve().parents[1]


def _load_0002_module():
    path = ROOT / "migrations" / "versions" / "0002_hardening.py"
    spec = importlib.util.spec_from_file_location("mig_0002_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _create_54b0a18_db(db_path: Path, rows):
    """Create a real pre-bc57320 schema with embedding FLOAT + JSON TEXT vector."""
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE face_libraries (
                id INTEGER PRIMARY KEY,
                name VARCHAR(100) NOT NULL UNIQUE,
                description TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX ix_face_libraries_id ON face_libraries (id);
            CREATE TABLE face_members (
                id INTEGER PRIMARY KEY,
                record_id VARCHAR(36) NOT NULL,
                library_id INTEGER NOT NULL REFERENCES face_libraries(id),
                name VARCHAR(100) NOT NULL,
                embedding FLOAT NOT NULL,
                embedding_vector TEXT NOT NULL,
                image_path VARCHAR(500),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX ix_face_members_id ON face_members (id);
            CREATE UNIQUE INDEX ix_face_members_record_id ON face_members (record_id);
            """
        )
        conn.execute("INSERT INTO face_libraries (id, name) VALUES (1, 'legacy_lib')")
        for row_id, emb in rows:
            vec = np.asarray(emb, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            js = json.dumps(vec.tolist())
            conn.execute(
                "INSERT INTO face_members (id, record_id, library_id, name, embedding, embedding_vector, image_path) "
                "VALUES (?, ?, 1, ?, ?, ?, NULL)",
                (row_id, f"rec-{row_id}", f"user_{row_id}", norm, js),
            )
        conn.commit()
    finally:
        conn.close()


def _bare_service(app_get=None):
    s = FaceService.__new__(FaceService)
    s.app = SimpleNamespace(get=app_get or (lambda img: []))
    s._semaphore = __import__("threading").BoundedSemaphore(2)
    s._recognition_enabled = True
    return s


# ---------------------------------------------------------------------------
# 1. Legacy JSON embedding_vector migration
# ---------------------------------------------------------------------------

class TestLegacyJsonVectorMigration:
    def test_legacy_json_vectors_converted_and_searchable_over_http(self, client, tmp_path, monkeypatch):
        query_vec = np.ones(512, dtype=np.float32) / np.sqrt(512)
        other_vec = np.zeros(512, dtype=np.float32)
        other_vec[0] = 1.0

        # Add an off-axis component to query_vec so its JSON text length is not a multiple of 4.
        skewed = np.zeros(512, dtype=np.float32)
        skewed[1] = 1.0
        skewed[2] = 0.0012345
        skewed = (skewed / np.linalg.norm(skewed)).astype(np.float32)
        js_skewed = json.dumps(skewed.tolist())
        assert len(js_skewed) % 4 != 0  # would crash np.frombuffer(..., float32) if left as text!

        db_path = tmp_path / "legacy54.db"
        _create_54b0a18_db(db_path, [(101, query_vec), (102, other_vec), (103, skewed)])
        url = f"sqlite:///{db_path}"

        assert startup.run_migrations(url) is True

        raw = sqlite3.connect(db_path)
        try:
            cols = [r[1] for r in raw.execute("PRAGMA table_info(face_members)")]
            assert "embedding" not in cols
            stored = raw.execute("SELECT id, typeof(embedding_vector), embedding_vector FROM face_members ORDER BY id").fetchall()
            assert all(t == "blob" for _, t, _ in stored), stored
            for row_id, _, blob in stored:
                assert len(blob) == 512 * 4
            np.testing.assert_allclose(
                np.frombuffer(stored[2][2], dtype=np.float32), skewed, atol=1e-6
            )
            fks = list(raw.execute("PRAGMA foreign_key_list(face_members)"))
            assert any(fk[6].upper() == "CASCADE" for fk in fks)
        finally:
            raw.close()

        # End-to-end: search against the migrated legacy DB through FastAPI.
        legacy_engine = create_engine(url)
        Session = sa.orm.sessionmaker(bind=legacy_engine)

        def _override_get_db():
            session = Session()
            try:
                yield session
            finally:
                session.close()

        monkeypatch.setattr(client.fake, "search_faces", _bare_service().search_faces)
        app_module.app.dependency_overrides[app_module.get_db] = _override_get_db
        try:
            r = client.post(
                "/api/search/json",
                json={"library_id": 1, "image": b64(JPEG), "top_k": 5},
            )
            assert r.status_code == 200, r.text
            ids = [item["member_id"] for item in r.json()["results"]]
            assert ids[0] == 101
            assert 102 not in ids  # orthogonal vector filtered by default threshold 0.5
            assert r.json()["skipped_members"] == 0

            # Query matching member 103's exact direction
            client.fake.extract_embedding = lambda inp: (skewed, {"bbox": [0, 0, 1, 1]})  # type: ignore[attr-defined]
            r2 = client.post("/api/search/json", json={"library_id": 1, "image": b64(JPEG), "top_k": 5})
            assert r2.status_code == 200, r2.text
            assert r2.json()["results"][0]["member_id"] == 103
        finally:
            app_module.app.dependency_overrides.pop(app_module.get_db, None)
            legacy_engine.dispose()

    def test_repair_already_retyped_blob_column_containing_json_text(self, tmp_path):
        # Simulate a DB where a buggy migration changed column type to BLOB via batch copy
        # but SQLite kept TEXT storage class containing JSON strings.
        db_path = tmp_path / "half_migrated.db"
        url = f"sqlite:///{db_path}"
        eng = create_engine(url)
        with eng.begin() as conn:
            conn.exec_driver_sql("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL)")
            conn.exec_driver_sql("INSERT INTO alembic_version VALUES ('0001_initial')")
            conn.exec_driver_sql(
                "CREATE TABLE face_libraries (id INTEGER PRIMARY KEY, name VARCHAR(100) NOT NULL UNIQUE, "
                "description TEXT, created_at DATETIME, updated_at DATETIME)"
            )
            conn.exec_driver_sql(
                "CREATE TABLE face_members (id INTEGER PRIMARY KEY, record_id VARCHAR(36) NOT NULL UNIQUE, "
                "library_id INTEGER NOT NULL REFERENCES face_libraries(id) ON DELETE CASCADE, "
                "name VARCHAR(100) NOT NULL, embedding_vector BLOB NOT NULL, image_path VARCHAR(500), "
                "created_at DATETIME, updated_at DATETIME)"
            )
            conn.exec_driver_sql("INSERT INTO face_libraries (id, name) VALUES (1, 'lib')")
            vec = np.ones(512, dtype=np.float32) / np.sqrt(512)
            js = json.dumps(vec.tolist())
            conn.exec_driver_sql(
                "INSERT INTO face_members (id, record_id, library_id, name, embedding_vector) VALUES (?, ?, 1, 'a', ?)",
                (5, "rec5", js),
            )
        eng.dispose()

        assert startup.run_migrations(url) is True
        raw = sqlite3.connect(db_path)
        try:
            t, blob = raw.execute("SELECT typeof(embedding_vector), embedding_vector FROM face_members").fetchone()
            assert t == "blob" and len(blob) == 2048
        finally:
            raw.close()

    def test_corrupt_legacy_json_aborts_before_modifying_source_table(self, tmp_path):
        db_path = tmp_path / "corrupt.db"
        _create_54b0a18_db(db_path, [(1, [1.0, 2.0, 3.0]), (2, [4.0, 5.0, 6.0])])
        raw = sqlite3.connect(db_path)
        raw.execute("UPDATE face_members SET embedding_vector = '{not valid json' WHERE id = 2")
        raw.commit()
        before = list(raw.execute("SELECT id, embedding, embedding_vector FROM face_members ORDER BY id"))
        raw.close()

        assert startup.run_migrations(f"sqlite:///{db_path}") is False

        raw = sqlite3.connect(db_path)
        try:
            after = list(raw.execute("SELECT id, embedding, embedding_vector FROM face_members ORDER BY id"))
            cols = [r[1] for r in raw.execute("PRAGMA table_info(face_members)")]
            assert "embedding" in cols
            assert after == before
            tables = {r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "alembic_version" in tables:
                versions = [r[0] for r in raw.execute("SELECT version_num FROM alembic_version")]
                assert "0002_hardening" not in versions  # never marked migrated
        finally:
            raw.close()


# ---------------------------------------------------------------------------
# 2. PostgreSQL DDL path of 0002 (no Docker needed)
# ---------------------------------------------------------------------------

class TestPostgresMigrationDdl:
    def test_pg_branch_uses_reflected_fk_name_and_native_bytea_cast(self, monkeypatch):
        mig = _load_0002_module()
        js = json.dumps([0.5, -0.25, 0.0])

        class _FakeRes:
            def __init__(self):
                self.batches = [[(7, js)], [(8, "[1, 2, 3, 4]")], []]

            def fetchmany(self, n):
                return self.batches.pop(0) if self.batches else []

            def close(self):
                pass

        class _FakeBind:
            dialect = SimpleNamespace(name="postgresql")

            def __init__(self):
                self.updates = []

            def execute(self, stmt, params=None):
                if params is None:
                    return _FakeRes()
                self.updates.extend(params)
                return None

        class _FakeInspector:
            def get_table_names(self):
                return ["face_libraries", "face_members", "alembic_version"]

            def get_columns(self, table):
                if table == "face_libraries":
                    return [{"name": "id"}, {"name": "name"}]
                return [
                    {"name": "id"}, {"name": "record_id"}, {"name": "library_id"},
                    {"name": "embedding"},
                    {"name": "embedding_vector", "type": sa.Text()},
                ]

            def get_indexes(self, table):
                if table == "face_libraries":
                    return [{"name": "ix_face_libraries_id", "column_names": ["id"]}]
                return [
                    {"name": "ix_face_members_id", "column_names": ["id"]},
                    {"name": "ix_face_members_record_id", "column_names": ["record_id"]},
                ]

            def get_unique_constraints(self, table):
                return []

            def get_foreign_keys(self, table):
                if table == "face_members":
                    return [{
                        "name": "face_members_library_id_fkey",
                        "constrained_columns": ["library_id"],
                        "referred_table_name": "face_libraries",
                        "referred_columns": ["id"],
                        "options": {},
                    }]
                return []

        bind = _FakeBind()
        calls = []
        dropped_tables = []

        class _BatchOp:
            def __getattr__(self, name):
                def _rec(*args, **kwargs):
                    calls.append((name, args, kwargs))
                return _rec

        class _BatchCtx:
            def __init__(self, table, recreate):
                self.table = table
                self.recreate = recreate

            def __enter__(self):
                if self.recreate == "always":
                    dropped_tables.append(self.table)
                return _BatchOp()

            def __exit__(self, *exc):
                return False

        fake_op = SimpleNamespace(
            get_bind=lambda: bind,
            drop_index=lambda name, table_name=None: calls.append(("top_drop_index", (name, table_name), {})),
            execute=lambda sql: calls.append(("execute_sql", (sql,), {})),
            batch_alter_table=lambda table, recreate="auto", **kw: _BatchCtx(table, recreate),
        )
        monkeypatch.setattr(mig, "op", fake_op)
        monkeypatch.setattr(mig.sa, "inspect", lambda b: _FakeInspector())

        mig.upgrade()

        assert dropped_tables == [], "PostgreSQL must not recreate/copy face_members"
        drop_fks = [c[1][0] for c in calls if c[0] == "drop_constraint"]
        assert "face_members_library_id_fkey" in drop_fks
        assert mig._FK_NAME not in drop_fks  # _FK_NAME never existed in this legacy PG DB

        create_fks = [c for c in calls if c[0] == "create_foreign_key"]
        assert len(create_fks) == 1
        assert create_fks[0][1][0] == mig._FK_NAME
        assert create_fks[0][2].get("ondelete") == "CASCADE"

        assert ("drop_column", ("embedding",), {}) in calls
        assert ("top_drop_index", ("ix_face_libraries_id", "face_libraries"), {}) in calls
        assert any(c[0] == "create_unique_constraint" and c[1][0] == mig._UQ_NAME for c in calls)
        assert any(c[0] == "create_index" and c[1][0] == "ix_face_members_library_id" for c in calls)

        alter_sqls = [c[1][0] for c in calls if c[0] == "execute_sql"]
        assert any(
            "ALTER COLUMN embedding_vector TYPE BYTEA USING embedding_vector::bytea" in s for s in alter_sqls
        )

        assert len(bind.updates) == 2
        for u in bind.updates:
            assert u["v"].startswith("\\x")
        raw7 = bytes.fromhex(bind.updates[0]["v"][2:])
        np.testing.assert_allclose(np.frombuffer(raw7, dtype=np.float32), [0.5, -0.25, 0.0], atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Error serialization & middleware headers
# ---------------------------------------------------------------------------

class TestErrorsAndHeaders:
    def test_422_with_value_error_in_ctx_is_json_serializable(self):
        mini = FastAPI()
        mini.add_exception_handler(RequestValidationError, app_module.validation_exception_handler)

        class Payload(BaseModel):
            name: str

            @field_validator("name")
            @classmethod
            def _no_bad(cls, v):
                if v == "bad":
                    raise ValueError("bad name is forbidden")
                return v

        @mini.post("/check")
        def check(p: Payload):
            return p

        with TestClient(mini) as c:
            r = c.post("/check", json={"name": "bad"})
            assert r.status_code == 422
            body = r.json()
            assert isinstance(body["detail"], list) and len(body["detail"]) == 1

    def test_cors_and_request_id_present_on_429_and_413_and_preflight(self, client):
        mw = None
        # Walk the built middleware stack to find the live RateLimitMiddleware instance.
        cur = app_module.app.middleware_stack
        seen = set()
        while cur is not None and id(cur) not in seen:
            seen.add(id(cur))
            if isinstance(cur, app_module.RateLimitMiddleware):
                mw = cur
                break
            cur = getattr(cur, "app", None)

        assert mw is not None, "RateLimitMiddleware not found in built middleware stack"
        old_max = mw.max_requests
        try:
            mw.max_requests = 1
            mw._buckets.clear()
            origin = {"Origin": "https://client.example.com"}

            r1 = client.get("/api/libraries", headers={**origin, "X-API-Key": helpers.API_KEY})
            assert r1.status_code == 200

            # Preflight OPTIONS must bypass rate limiting and keep CORS headers.
            r_opt = client.options(
                "/api/libraries",
                headers={
                    **origin,
                    "Access-Control-Request-Method": "GET",
                    "X-API-Key": helpers.API_KEY,
                },
            )
            assert r_opt.status_code == 200
            assert "access-control-allow-origin" in r_opt.headers

            r2 = client.get("/api/libraries", headers={**origin, "X-API-Key": helpers.API_KEY})
            assert r2.status_code == 429
            assert "access-control-allow-origin" in r2.headers
            assert r2.headers.get("x-request-id")

            # Oversized request rejected by BodySizeLimit still gets CORS + X-Request-ID.
            mw.max_requests = old_max
            mw._buckets.clear()
            r413 = client.post(
                "/api/libraries",
                content=b'{"name":"x"}',
                headers={
                    **origin,
                    "X-API-Key": helpers.API_KEY,
                    "Content-Type": "application/json",
                    "Content-Length": str(app_module.MAX_REQUEST_SIZE + 10),
                },
            )
            assert r413.status_code == 413
            assert "access-control-allow-origin" in r413.headers
            assert r413.headers.get("x-request-id")
        finally:
            mw.max_requests = old_max
            mw._buckets.clear()


# ---------------------------------------------------------------------------
# 4. Connection pooling during inference & timestamps
# ---------------------------------------------------------------------------

class TestConnectionAndTimestamps:
    def test_inference_does_not_hold_db_pool_connections(self, client, tmp_path, monkeypatch):
        eng = create_engine(
            f"sqlite:///{tmp_path / 'pool.db'}",
            connect_args={"check_same_thread": False},
            pool_size=2,
            max_overflow=0,
        )
        database.Base.metadata.create_all(bind=eng)
        Session = sa.orm.sessionmaker(bind=eng)

        s = Session()
        lib = database.FaceLibrary(name="poollib")
        s.add(lib)
        s.commit()
        lib_id = lib.id
        s.close()

        checked_during_inference = []
        real_fake = client.fake
        orig_extract = real_fake.extract_embedding

        def _spy_extract(image_input):
            checked_during_inference.append(eng.pool.checkedout())
            return orig_extract(image_input)

        monkeypatch.setattr(real_fake, "extract_embedding", _spy_extract)

        def _override_get_db():
            session = Session()
            try:
                yield session
            finally:
                session.close()

        app_module.app.dependency_overrides[app_module.get_db] = _override_get_db
        try:
            r_add = client.post(
                f"/api/libraries/{lib_id}/members",
                files={"file": ("a.jpg", JPEG, "image/jpeg")},
                data={"name": "alice"},
            )
            assert r_add.status_code == 200, r_add.text
            member_id = r_add.json()["id"]
            ts = r_add.json()["created_at"]
            assert ts.endswith("+00:00")
            parsed = datetime.fromisoformat(ts)
            assert parsed.utcoffset() is not None
            assert abs((datetime.now(timezone.utc) - parsed).total_seconds()) < 30

            r_search = client.post(
                "/api/search/json",
                json={"library_id": lib_id, "image": b64(JPEG), "top_k": 5},
            )
            assert r_search.status_code == 200, r_search.text

            r_upd = client.put(
                f"/api/libraries/{lib_id}/members/{member_id}",
                json={"image": b64(JPEG)},
            )
            assert r_upd.status_code == 200, r_upd.text

            r_list = client.get(f"/api/libraries/{lib_id}/members")
            assert r_list.status_code == 200, r_list.text
            assert r_list.json()["items"][0]["created_at"].endswith(("+00:00", "Z"))

            assert len(checked_during_inference) >= 3
            assert all(n == 0 for n in checked_during_inference), checked_during_inference
        finally:
            app_module.app.dependency_overrides.pop(app_module.get_db, None)
            eng.dispose()


# ---------------------------------------------------------------------------
# 5. Exact threshold self-matching under float32 rounding
# ---------------------------------------------------------------------------

class TestFloat32ThresholdOne:
    def test_search_self_match_at_threshold_one(self):
        rng = np.random.default_rng(20261231)
        mat = rng.standard_normal((200, 512)).astype(np.float32)
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        s = _bare_service()
        names = [f"n{i}" for i in range(200)]
        for i in (0, 7, 42, 199):
            res = s.search_faces(mat[i], mat, list(range(200)), names, top_k=200, threshold=1.0)
            ids = {r["member_id"] for r in res}
            assert i in ids
        # Identical vectors across rows must all self-match at threshold_percent=100 (cos=1).
        same = np.repeat(mat[:1], 50, axis=0)
        res_all = s.search_faces(mat[0], same, list(range(50)), names[:50], top_k=50, threshold=1.0)
        assert {r["member_id"] for r in res_all} == set(range(50))

    def test_compare_identical_noncanonical_float_vectors_at_threshold_one(self):
        rng = np.random.default_rng(42)
        raw = rng.standard_normal(512).astype(np.float32) * 7.3
        s = _bare_service()
        emb = np.asarray(raw / np.linalg.norm(raw), dtype=np.float32)
        s.extract_embedding = lambda inp: (emb, {})
        res = s.compare_faces("a", "a", threshold=1.0)
        assert res["cosine_similarity"] == 1.0
        assert res["similarity_percent"] == 100.0
        assert res["is_same"] is True


# ---------------------------------------------------------------------------
# 6. Image download endpoint, X-Request-ID safety, unhandled 500 headers,
#    batch transaction release and CUDA fallback detection
# ---------------------------------------------------------------------------

class TestOperationalHardening:
    def test_member_image_download_requires_auth_and_blocks_traversal(self, client, tmp_path):
        r_lib = client.post("/api/libraries", json={"name": "img-lib"})
        lib_id = r_lib.json()["id"]
        r_add = client.post(
            f"/api/libraries/{lib_id}/members",
            files={"file": ("a.jpg", JPEG, "image/jpeg")},
            data={"name": "bob"},
        )
        assert r_add.status_code == 200
        member = r_add.json()
        mid = member["id"]
        assert member["image_url"] == f"/api/libraries/{lib_id}/members/{mid}/image"

        # List items also carry image_url.
        items = client.get(f"/api/libraries/{lib_id}/members").json()["items"]
        assert items[0]["image_url"] == member["image_url"]

        # Unauthenticated download is rejected.
        r_noauth = client.get(member["image_url"], headers={"X-API-Key": "wrong-key"})
        assert r_noauth.status_code == 401

        # Authenticated download returns exact image bytes with image/jpeg.
        r_img = client.get(member["image_url"])
        assert r_img.status_code == 200
        assert r_img.headers["content-type"].startswith("image/jpeg")
        assert r_img.content == JPEG

        # Cross-library access is rejected.
        other_lib = client.post("/api/libraries", json={"name": "img-lib-2"}).json()["id"]
        assert client.get(f"/api/libraries/{other_lib}/members/{mid}/image").status_code == 404

        # If DB path is tampered to point outside UPLOAD_DIR, do not serve it.
        outside = tmp_path / "secret.jpg"
        outside.write_bytes(b"secret-bytes")
        s = database.SessionLocal()
        try:
            s.query(database.FaceMember).filter(database.FaceMember.id == mid).update(
                {database.FaceMember.image_path: str(outside)}
            )
            s.commit()
        finally:
            s.close()
        assert client.get(member["image_url"]).status_code == 404

    def test_request_id_non_ascii_replaced_and_valid_preserved(self, client):
        # Real clients on the wire can send arbitrary non-ASCII header bytes (latin-1 decoded by ASGI).
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": "/api/libraries",
            "raw_path": b"/api/libraries",
            "query_string": b"",
            "headers": [
                (b"host", b"testserver"),
                (b"x-api-key", helpers.API_KEY.encode("ascii")),
                (b"x-request-id", b"\xe4\xb8\xad\xff-test"),
            ],
            "client": ("127.0.0.1", 12345),
            "server": ("testserver", 80),
        }
        captured = {}
        sent_body = False

        async def _receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {"type": "http.request", "body": b"", "more_body": False}
            return {"type": "http.disconnect"}

        async def _send(message):
            if message["type"] == "http.response.start":
                captured["status"] = message["status"]
                captured["headers"] = {k.lower(): v for k, v in message["headers"]}

        asyncio.run(app_module.app(scope, _receive, _send))
        assert captured["status"] == 200
        rid_bytes = captured["headers"][b"x-request-id"]
        rid = rid_bytes.decode("ascii")  # must be pure ASCII, encodable in latin-1
        assert len(rid) == 36 and "-" in rid

        r_good = client.get("/api/libraries", headers={"X-Request-ID": "trace-abc_123"})
        assert r_good.headers["x-request-id"] == "trace-abc_123"

    def test_unhandled_exception_returns_500_with_request_id_and_no_leak(self, client, caplog):
        @app_module.app.get("/api/__unhandled_boom_test")
        def _boom():
            raise RuntimeError("sensitive-internal-stack-detail-xyz")

        try:
            with caplog.at_level("ERROR"):
                r = client.get("/api/__unhandled_boom_test", headers={"X-Request-ID": "req-boom-1"})
            assert r.status_code == 500
            assert r.json() == {"detail": "Internal server error"}
            assert "sensitive-internal-stack-detail-xyz" not in r.text
            assert r.headers.get("x-request-id") == "req-boom-1"
            assert any("req-boom-1" in rec.getMessage() and rec.levelno == 40 for rec in caplog.records)
        finally:
            app_module.app.routes[:] = [
                rt for rt in app_module.app.routes if getattr(rt, "path", "") != "/api/__unhandled_boom_test"
            ]

    def test_search_releases_db_transaction_between_batches(self, monkeypatch):
        import uuid as _uuid
        database.Base.metadata.drop_all(bind=database.engine)
        database.Base.metadata.create_all(bind=database.engine)
        db_session = database.SessionLocal()
        try:
            self._run_batch_txn_check(db_session, monkeypatch, _uuid)
        finally:
            db_session.close()

    def _run_batch_txn_check(self, db_session, monkeypatch, _uuid):
        lib = database.FaceLibrary(name="txn-lib")
        db_session.add(lib)
        db_session.commit()
        for i in range(5):
            db_session.add(database.FaceMember(
                record_id=str(_uuid.uuid4()),
                library_id=lib.id,
                name=f"m{i}",
                embedding_vector=np.ones(8, dtype=np.float32).tobytes(),
            ))
        db_session.commit()

        in_txn_during_scoring = []

        class _Scoring:
            def search_faces(self, q, matrix, ids, names, top_k, threshold):
                in_txn_during_scoring.append(db_session.in_transaction())
                return [{"member_id": ids[0], "name": names[0], "similarity": 1.0, "similarity_percent": 100.0}]

        monkeypatch.setattr(app_module, "face_service", _Scoring())
        monkeypatch.setattr(app_module, "SEARCH_BATCH_SIZE", 2)
        results, skipped = app_module.search_members(db_session, lib.id, np.ones(8, dtype=np.float32), 5, 0.5)
        assert skipped == 0 and results
        assert in_txn_during_scoring == [False, False, False]

    def test_cuda_requested_but_cpu_active_warns_or_fails(self, monkeypatch, caplog):
        import face_service as fs_mod

        class _FakeFA:
            def __init__(self, *a, **kw):
                self.models = {
                    "recognition": SimpleNamespace(
                        session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
                    )
                }

            def prepare(self, *a, **kw):
                pass

        monkeypatch.setattr(fs_mod, "FaceAnalysis", _FakeFA)
        monkeypatch.setenv("MODEL_MAX_CONCURRENCY", "1")

        monkeypatch.delenv("REQUIRE_GPU", raising=False)
        with caplog.at_level("WARNING", logger="face_service"):
            svc = fs_mod.FaceService(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        assert svc.active_providers == ["CPUExecutionProvider"]
        assert any("CPU fallback" in rec.getMessage() for rec in caplog.records)

        monkeypatch.setenv("REQUIRE_GPU", "true")
        from face_service import FaceModelUnavailableError
        with pytest.raises(FaceModelUnavailableError):
            fs_mod.FaceService(providers=["CUDAExecutionProvider", "CPUExecutionProvider"])


def test_insightface_home_env_passed_as_root_to_face_analysis(monkeypatch, tmp_path):
    """Regression: startup.py checks $INSIGHTFACE_HOME/models, so FaceAnalysis must use the same root."""
    import face_service as fs_module

    captured = {}

    class DummyApp:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = {}

        def prepare(self, ctx_id=None, det_size=None):
            pass

    monkeypatch.setenv("INSIGHTFACE_HOME", str(tmp_path))
    monkeypatch.setattr(fs_module, "FaceAnalysis", DummyApp)
    monkeypatch.setattr(fs_module, "get_providers", lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(fs_module, "get_device_id", lambda: -1)
    fs_module.FaceService()
    assert captured.get("root") == str(tmp_path)
