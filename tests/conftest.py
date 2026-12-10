import os
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
for _p in (str(ROOT), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stubs

stubs.install()

import helpers

# Must be set before database.py / main.py are imported: both read the
# environment at import time.
_TMP = Path(tempfile.mkdtemp(prefix="arcface-tests-"))
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP / 'test.db'}"
os.environ["API_KEY"] = helpers.API_KEY
# Keep the rate limiter out of the way; its behaviour is unit-tested directly.
os.environ["RATE_LIMIT_PER_MINUTE"] = "100000"
os.environ.pop("AUTH_REQUIRED", None)
os.environ.pop("IMPORT_DIRS", None)

import pytest
from fastapi.testclient import TestClient

import database
import main as app_module


@pytest.fixture()
def client(tmp_path, monkeypatch):
    database.Base.metadata.drop_all(bind=database.engine)
    database.Base.metadata.create_all(bind=database.engine)

    fake = helpers.FakeFaceService()
    monkeypatch.setattr(app_module, "face_service", fake)

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(app_module, "UPLOAD_DIR", uploads)

    import_dir = tmp_path / "import"
    import_dir.mkdir()
    monkeypatch.setenv("IMPORT_DIRS", str(import_dir))

    with TestClient(app_module.app) as c:
        c.headers.update({"X-API-Key": helpers.API_KEY})
        c.fake = fake
        c.uploads = uploads
        c.import_dir = import_dir
        yield c
