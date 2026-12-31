"""P1 regressions: configuration takes effect, batched search, migrations."""
import uuid
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine, inspect

import config_loader
import database
import face_service as fs
import main as app_module
import startup
from helpers import JPEG, b64

ROOT = Path(__file__).resolve().parent.parent


class _RecordingFaceAnalysis:
    """Stand-in for insightface FaceAnalysis that records how it was built."""

    last = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.prepare_kwargs = None
        type(self).last = self

    def prepare(self, **kwargs):
        self.prepare_kwargs = kwargs

    def get(self, img):
        return []


class TestModelConfig:
    def test_model_config_is_applied(self, monkeypatch):
        monkeypatch.setattr(fs, "FaceAnalysis", _RecordingFaceAnalysis)
        monkeypatch.setattr(fs, "get_model_config", lambda: {
            "name": "custom_pack",
            "det_size": [320, 480],
            "allowed_modules": ["detection"],
        })

        service = fs.FaceService()

        assert service.model_name == "custom_pack"
        assert service.det_size == (320, 480)
        assert service.allowed_modules == ["detection"]
        assert _RecordingFaceAnalysis.last.kwargs["name"] == "custom_pack"
        assert _RecordingFaceAnalysis.last.kwargs["allowed_modules"] == ["detection"]
        assert _RecordingFaceAnalysis.last.prepare_kwargs == {"ctx_id": -1, "det_size": (320, 480)}

    def test_explicit_arguments_win(self, monkeypatch):
        monkeypatch.setattr(fs, "FaceAnalysis", _RecordingFaceAnalysis)
        monkeypatch.setattr(fs, "get_model_config", lambda: {"name": "from_config", "det_size": [640, 640]})

        service = fs.FaceService(model_name="explicit", det_size=(128, 128), allowed_modules=[])

        assert service.model_name == "explicit"
        assert service.det_size == (128, 128)
        # An empty list means "load every module", so the kwarg is omitted.
        assert "allowed_modules" not in _RecordingFaceAnalysis.last.kwargs

    def test_invalid_det_size_is_rejected(self, monkeypatch):
        monkeypatch.setattr(fs, "FaceAnalysis", _RecordingFaceAnalysis)
        monkeypatch.setattr(fs, "get_model_config", lambda: {"det_size": [640]})

        with pytest.raises(ValueError):
            fs.FaceService()


class TestThresholds:
    def test_percent_and_cosine_conversion(self):
        assert config_loader.percent_to_cosine(75) == pytest.approx(0.5)
        assert config_loader.cosine_to_percent(0.5) == pytest.approx(75.0)
        assert config_loader.percent_to_cosine(100) == pytest.approx(1.0)
        assert config_loader.cosine_to_percent(-1) == pytest.approx(0.0)

    def test_resolution_rules(self, monkeypatch):
        monkeypatch.setattr(config_loader, "get_threshold_config", lambda: {
            "cosine_similarity": 0.6,
            "similarity_percent": 80,
        })
        assert config_loader.resolve_cosine_threshold() == 0.6
        assert config_loader.resolve_cosine_threshold(0.2) == 0.2
        assert config_loader.resolve_cosine_threshold(None, 75) == pytest.approx(0.5)
        with pytest.raises(ValueError):
            config_loader.resolve_cosine_threshold(0.2, 75)

        monkeypatch.setattr(config_loader, "get_threshold_config", lambda: {"similarity_percent": 75})
        assert config_loader.resolve_cosine_threshold() == pytest.approx(0.5)

        monkeypatch.setattr(config_loader, "get_threshold_config", lambda: {})
        assert config_loader.resolve_cosine_threshold() == config_loader.DEFAULT_COSINE_THRESHOLD

    def test_search_uses_configured_threshold(self, monkeypatch):
        monkeypatch.setattr(fs, "resolve_cosine_threshold", lambda *a, **k: 0.8)
        service = fs.FaceService.__new__(fs.FaceService)

        query = np.array([1, 1, 0, 0], dtype=np.float32)
        matrix = np.array([[1, 1, 0, 0], [1, 0, 0, 0]], dtype=np.float32)

        results = service.search_faces(query, matrix, [1, 2], ["exact", "partial"], top_k=5)
        assert [r["member_id"] for r in results] == [1]

    def test_search_matches_at_the_boundary(self):
        service = fs.FaceService.__new__(fs.FaceService)
        query = np.array([1.0, 0.0], dtype=np.float32)
        matrix = np.array([[1.0, 0.0]], dtype=np.float32)

        results = service.search_faces(query, matrix, [7], ["x"], top_k=1, threshold=1.0)
        assert [r["member_id"] for r in results] == [7]

    def test_compare_uses_configured_threshold(self, monkeypatch):
        service = fs.FaceService.__new__(fs.FaceService)
        emb = np.array([1.0, 0.0], dtype=np.float32)
        monkeypatch.setattr(service, "extract_embedding", lambda img: (emb, {}))
        monkeypatch.setattr(fs, "resolve_cosine_threshold", lambda *a, **k: 1.0)

        result = service.compare_faces(b"a", b"b")

        assert result["cosine_similarity"] == pytest.approx(1.0)
        assert result["threshold"] == 1.0
        # >= at the boundary, the same rule search_faces uses.
        assert result["is_same"] is True

    def test_compare_rejects_zero_norm_embedding(self, monkeypatch):
        service = fs.FaceService.__new__(fs.FaceService)
        monkeypatch.setattr(service, "extract_embedding", lambda img: (np.zeros(4, dtype=np.float32), {}))

        with pytest.raises(ValueError):
            service.compare_faces(b"a", b"b")


def _seed_members(session, library_id, count, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    for i in range(count):
        vec = rng.normal(size=dim).astype(np.float32)
        session.add(database.FaceMember(
            record_id=str(uuid.uuid4()),
            library_id=library_id,
            name=f"m{i}",
            embedding_vector=vec.tobytes(),
        ))
    session.commit()


@pytest.fixture()
def db_session():
    database.Base.metadata.drop_all(bind=database.engine)
    database.Base.metadata.create_all(bind=database.engine)
    session = database.SessionLocal()
    try:
        yield session
    finally:
        session.close()


def _use_real_search(monkeypatch):
    """main.search_members must run the real numpy implementation, not the fake service."""
    service = fs.FaceService.__new__(fs.FaceService)
    monkeypatch.setattr(app_module, "face_service", service)
    return service


class TestBatchedSearch:
    def test_batches_match_full_scan(self, db_session, monkeypatch):
        library = database.FaceLibrary(name="lib")
        db_session.add(library)
        db_session.commit()
        _seed_members(db_session, library.id, 7, dim=16, seed=1)

        service = _use_real_search(monkeypatch)
        query = np.random.default_rng(2).normal(size=16).astype(np.float32)

        members = db_session.query(database.FaceMember).order_by(database.FaceMember.id).all()
        full_matrix = np.frombuffer(
            b"".join(m.embedding_vector for m in members), dtype=np.float32
        ).reshape(-1, 16)
        expected = service.search_faces(
            query,
            full_matrix,
            [m.id for m in members],
            [m.name for m in members],
            top_k=3,
            threshold=-1.0,
        )
        assert len(expected) == 3

        for batch_size in (1, 2, 3, 100):
            monkeypatch.setattr(app_module, "SEARCH_BATCH_SIZE", batch_size)
            results, skipped = app_module.search_members(db_session, library.id, query, 3, -1.0)

            assert skipped == 0
            assert [r["member_id"] for r in results] == [r["member_id"] for r in expected]
            assert [round(r["similarity"], 6) for r in results] == [
                round(r["similarity"], 6) for r in expected
            ]

    def test_rows_are_read_in_batches(self, db_session, monkeypatch):
        library = database.FaceLibrary(name="lib")
        db_session.add(library)
        db_session.commit()
        _seed_members(db_session, library.id, 5, dim=8, seed=4)

        _use_real_search(monkeypatch)
        monkeypatch.setattr(app_module, "SEARCH_BATCH_SIZE", 2)

        seen = []
        original = app_module._iter_member_batches

        def spy(db, library_id, batch_size):
            for batch in original(db, library_id, batch_size):
                seen.append(len(batch))
                yield batch

        monkeypatch.setattr(app_module, "_iter_member_batches", spy)

        results, skipped = app_module.search_members(db_session, library.id, np.ones(8, dtype=np.float32), 5, -1.0)

        assert seen == [2, 2, 1]
        assert skipped == 0
        assert len(results) == 5

    def test_corrupt_embeddings_are_skipped(self, db_session, monkeypatch):
        library = database.FaceLibrary(name="lib")
        db_session.add(library)
        db_session.commit()
        _seed_members(db_session, library.id, 3, dim=16, seed=3)
        db_session.add(database.FaceMember(
            record_id=str(uuid.uuid4()),
            library_id=library.id,
            name="broken",
            embedding_vector=b"\x00" * 8,
        ))
        db_session.commit()

        _use_real_search(monkeypatch)
        monkeypatch.setattr(app_module, "SEARCH_BATCH_SIZE", 2)

        results, skipped = app_module.search_members(db_session, library.id, np.ones(16, dtype=np.float32), 10, -1.0)

        assert skipped == 1
        assert len(results) == 3
        assert all(r["name"] != "broken" for r in results)

    def test_other_libraries_are_not_searched(self, db_session, monkeypatch):
        lib_a = database.FaceLibrary(name="a")
        lib_b = database.FaceLibrary(name="b")
        db_session.add_all([lib_a, lib_b])
        db_session.commit()
        _seed_members(db_session, lib_a.id, 2, dim=8, seed=5)
        _seed_members(db_session, lib_b.id, 3, dim=8, seed=6)

        _use_real_search(monkeypatch)
        results, skipped = app_module.search_members(db_session, lib_a.id, np.ones(8, dtype=np.float32), 10, -1.0)

        assert skipped == 0
        assert len(results) == 2


class TestSearchRoutes:
    @staticmethod
    def _library(client):
        return client.post("/api/libraries", json={"name": "lib"}).json()

    def test_json_search_reports_resolved_threshold(self, client):
        lib = self._library(client)
        r = client.post("/api/search/json", json={"library_id": lib["id"], "image": b64(JPEG)})

        assert r.status_code == 200
        body = r.json()
        assert body["results"] == []
        assert body["threshold"] == pytest.approx(0.5)
        assert body["threshold_percent"] == pytest.approx(75.0)
        assert body["skipped_members"] == 0

    def test_json_search_accepts_threshold_percent(self, client):
        lib = self._library(client)
        r = client.post("/api/search/json", json={
            "library_id": lib["id"],
            "image": b64(JPEG),
            "threshold_percent": 90,
        })

        assert r.status_code == 200
        assert r.json()["threshold"] == pytest.approx(0.8)

    def test_json_search_rejects_both_thresholds(self, client):
        lib = self._library(client)
        r = client.post("/api/search/json", json={
            "library_id": lib["id"],
            "image": b64(JPEG),
            "threshold": 0.5,
            "threshold_percent": 75,
        })

        assert r.status_code == 400
        assert "not both" in r.json()["detail"]

    def test_json_search_rejects_out_of_range_threshold(self, client):
        lib = self._library(client)
        r = client.post("/api/search/json", json={"library_id": lib["id"], "image": b64(JPEG), "threshold": 1.5})

        assert r.status_code == 400

    def test_form_search_validates_before_inference(self, client):
        lib = self._library(client)
        r = client.post(
            "/api/search",
            data={"library_id": lib["id"], "top_k": "0"},
            files={"file": ("a.jpg", JPEG, "image/jpeg")},
        )

        assert r.status_code == 400
        assert "top_k" in r.json()["detail"]
        assert client.fake.extract_calls == 0

    def test_base64_search_reports_threshold(self, client):
        lib = self._library(client)
        r = client.post(f"/api/search/base64?library_id={lib['id']}", json={"image": b64(JPEG), "threshold": 0.3})

        assert r.status_code == 200
        assert r.json()["threshold"] == pytest.approx(0.3)
        assert r.json()["threshold_percent"] == pytest.approx(65.0)

    def test_route_uses_batched_search(self, client, monkeypatch):
        service = fs.FaceService.__new__(fs.FaceService)
        monkeypatch.setattr(app_module, "face_service", service)
        monkeypatch.setattr(app_module, "SEARCH_BATCH_SIZE", 2)
        monkeypatch.setattr(service, "extract_embedding", lambda img: (
            np.ones(8, dtype=np.float32),
            {"bbox": [0, 0, 1, 1], "landmarks": None, "det_score": 0.9},
        ))

        lib = self._library(client)
        session = database.SessionLocal()
        try:
            for i in range(5):
                session.add(database.FaceMember(
                    record_id=str(uuid.uuid4()),
                    library_id=lib["id"],
                    name=f"m{i}",
                    # Same vector as the query below, so every member scores 1.0.
                    embedding_vector=np.ones(8, dtype=np.float32).tobytes(),
                ))
            session.commit()
        finally:
            session.close()

        r = client.post("/api/search/json", json={"library_id": lib["id"], "image": b64(JPEG), "top_k": 3})

        assert r.status_code == 200
        body = r.json()
        assert len(body["results"]) == 3
        assert all(res["similarity"] == pytest.approx(1.0) for res in body["results"])
        assert body["skipped_members"] == 0


def _alembic_config(url):
    from alembic.config import Config

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "migrations"))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def _schema_snapshot(engine):
    insp = inspect(engine)
    snapshot = {}
    for table in sorted(insp.get_table_names()):
        if table == "alembic_version":
            continue
        snapshot[table] = {
            "columns": {c["name"]: (str(c["type"]), c["nullable"]) for c in insp.get_columns(table)},
            "indexes": sorted(
                (i["name"], tuple(i["column_names"]), bool(i["unique"])) for i in insp.get_indexes(table)
            ),
            "unique_constraints": sorted(tuple(uc["column_names"]) for uc in insp.get_unique_constraints(table)),
            "foreign_keys": sorted(
                (fk["constrained_columns"][0], fk["referred_table"], fk["referred_columns"][0])
                for fk in insp.get_foreign_keys(table)
            ),
        }
    return snapshot


class TestMigrations:
    def test_migration_matches_orm_schema(self, tmp_path):
        from alembic import command

        orm_engine = create_engine(f"sqlite:///{tmp_path / 'orm.db'}")
        database.Base.metadata.create_all(bind=orm_engine)
        orm_snapshot = _schema_snapshot(orm_engine)
        orm_engine.dispose()

        command.upgrade(_alembic_config(f"sqlite:///{tmp_path / 'mig.db'}"), "head")
        mig_engine = create_engine(f"sqlite:///{tmp_path / 'mig.db'}")
        try:
            assert _schema_snapshot(mig_engine) == orm_snapshot
        finally:
            mig_engine.dispose()

    def test_upgrade_is_idempotent(self, tmp_path):
        from alembic import command

        url = f"sqlite:///{tmp_path / 'twice.db'}"
        cfg = _alembic_config(url)
        command.upgrade(cfg, "head")
        command.upgrade(cfg, "head")

        engine = create_engine(url)
        try:
            tables = set(inspect(engine).get_table_names())
        finally:
            engine.dispose()
        assert {"face_libraries", "face_members", "alembic_version"} <= tables

    def test_downgrade_removes_tables(self, tmp_path):
        from alembic import command

        url = f"sqlite:///{tmp_path / 'down.db'}"
        cfg = _alembic_config(url)
        command.upgrade(cfg, "head")
        command.downgrade(cfg, "base")

        engine = create_engine(url)
        try:
            tables = set(inspect(engine).get_table_names())
        finally:
            engine.dispose()
        assert "face_members" not in tables
        assert "face_libraries" not in tables


class TestStartupMigrations:
    def test_run_migrations_creates_schema(self, tmp_path, monkeypatch):
        url = f"sqlite:///{tmp_path / 'fresh.db'}"
        monkeypatch.setattr(database, "DATABASE_URL", url)

        assert startup.run_migrations() is True

        engine = create_engine(url)
        try:
            assert {"face_libraries", "face_members"} <= set(inspect(engine).get_table_names())
        finally:
            engine.dispose()

    def test_run_migrations_stamps_and_upgrades_legacy_schema(self, tmp_path, monkeypatch):
        url = f"sqlite:///{tmp_path / 'legacy.db'}"
        engine = create_engine(url)
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "CREATE TABLE face_libraries (id INTEGER PRIMARY KEY, name VARCHAR(100) NOT NULL UNIQUE, "
                "description TEXT, created_at DATETIME, updated_at DATETIME)"
            )
            conn.exec_driver_sql(
                "CREATE TABLE face_members (id INTEGER PRIMARY KEY, record_id VARCHAR(36) NOT NULL, "
                "library_id INTEGER NOT NULL REFERENCES face_libraries(id), name VARCHAR(100) NOT NULL, "
                "embedding FLOAT NOT NULL, embedding_vector TEXT NOT NULL, image_path VARCHAR(500), "
                "created_at DATETIME, updated_at DATETIME)"
            )
            conn.exec_driver_sql("INSERT INTO face_libraries (id, name) VALUES (1, 'legacy')")
        engine.dispose()

        monkeypatch.setattr(database, "DATABASE_URL", url)
        assert startup.run_migrations() is True

        engine = create_engine(url)
        try:
            insp = inspect(engine)
            with engine.connect() as conn:
                version = conn.exec_driver_sql("SELECT version_num FROM alembic_version").scalar()
                cols = {c["name"] for c in insp.get_columns("face_members")}
                assert version == "0002_hardening"
                assert "embedding" not in cols
                assert "embedding_vector" in cols
        finally:
            engine.dispose()

    def test_run_migrations_stamps_current_shape_schema_to_head(self, tmp_path, monkeypatch):
        url = f"sqlite:///{tmp_path / 'current_unstamped.db'}"
        engine = create_engine(url)
        database.Base.metadata.create_all(bind=engine)
        engine.dispose()

        monkeypatch.setattr(database, "DATABASE_URL", url)
        assert startup.run_migrations() is True

        engine = create_engine(url)
        try:
            with engine.connect() as conn:
                version = conn.exec_driver_sql("SELECT version_num FROM alembic_version").scalar()
        finally:
            engine.dispose()
        assert version == "0002_hardening"


class TestServerSettings:
    @staticmethod
    def _clear_env(monkeypatch):
        for var in ("HOST", "PORT", "WORKERS", "RELOAD"):
            monkeypatch.delenv(var, raising=False)

    def test_config_is_used(self, monkeypatch):
        self._clear_env(monkeypatch)
        monkeypatch.setattr(config_loader, "get_server_config", lambda: {
            "host": "127.0.0.1",
            "port": 9001,
            "workers": 8,
            "reload": False,
        })

        settings = startup.resolve_server_settings("postgresql://u:p@h/db")

        assert settings == {
            "host": "127.0.0.1",
            "port": 9001,
            "workers": 8,
            "reload": False,
            "sqlite_forced_single": False,
        }

    def test_environment_wins(self, monkeypatch):
        self._clear_env(monkeypatch)
        monkeypatch.setattr(config_loader, "get_server_config", lambda: {
            "host": "127.0.0.1",
            "port": 9001,
            "workers": 8,
        })
        monkeypatch.setenv("HOST", "0.0.0.0")
        monkeypatch.setenv("PORT", "8080")
        monkeypatch.setenv("WORKERS", "2")
        monkeypatch.setenv("RELOAD", "true")

        settings = startup.resolve_server_settings("postgresql://u:p@h/db")

        assert settings["host"] == "0.0.0.0"
        assert settings["port"] == 8080
        assert settings["reload"] is True
        assert settings["workers"] == 1  # reload implies a single worker

    def test_sqlite_forces_single_worker(self, monkeypatch):
        self._clear_env(monkeypatch)
        monkeypatch.setattr(config_loader, "get_server_config", lambda: {"workers": 4})

        settings = startup.resolve_server_settings("sqlite:///tmp.db")

        assert settings["workers"] == 1
        assert settings["sqlite_forced_single"] is True

    def test_defaults(self, monkeypatch):
        self._clear_env(monkeypatch)
        monkeypatch.setattr(config_loader, "get_server_config", lambda: {})

        settings = startup.resolve_server_settings("postgresql://u:p@h/db")

        assert settings == {
            "host": "0.0.0.0",
            "port": 8000,
            "workers": 4,
            "reload": False,
            "sqlite_forced_single": False,
        }
