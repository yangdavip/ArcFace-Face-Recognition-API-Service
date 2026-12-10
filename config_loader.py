import os
import yaml
import threading
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
CONFIG_FILE = BASE_DIR / "config.yaml"

_config = None
_config_lock = threading.Lock()


def _get_config():
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                if CONFIG_FILE.exists():
                    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                        _config = yaml.safe_load(f) or {}
                else:
                    _config = {}
    return _config


def get_database_url():
    config = _get_config()
    db_config = config.get("database", {})
    db_type = db_config.get("type", "sqlite")
    
    if db_type == "sqlite":
        url = db_config.get("url", "sqlite:///./face_recognition.db")
        if url.startswith("sqlite:///./"):
            rel = url[len("sqlite:///./"):]
            resolved = BASE_DIR / rel
            return f"sqlite:///{resolved}"
        return url
    elif db_type == "postgresql":
        return os.environ.get("DATABASE_URL", db_config.get("url", ""))
    return f"sqlite:///{BASE_DIR / 'face_recognition.db'}"


def get_server_config():
    return _get_config().get("server", {})


def get_model_config():
    return _get_config().get("model", {})


def get_upload_config():
    return _get_config().get("upload", {})


def get_threshold_config():
    return _get_config().get("threshold", {
        "cosine_similarity": 0.5,
        "similarity_percent": 75
    })


def get_search_config():
    return _get_config().get("search", {})


DEFAULT_COSINE_THRESHOLD = 0.5


def percent_to_cosine(percent: float) -> float:
    """Convert a 0-100 similarity percentage into the equivalent cosine value."""
    return float(percent) / 100 * 2 - 1


def cosine_to_percent(cosine: float) -> float:
    """Convert a cosine similarity into the 0-100 percentage scale."""
    return (float(cosine) + 1) / 2 * 100


def resolve_cosine_threshold(threshold=None, threshold_percent=None) -> float:
    """Resolve the cosine threshold shared by search and compare.

    Explicit arguments win. Otherwise threshold.cosine_similarity from
    config.yaml is used, falling back to threshold.similarity_percent and
    finally DEFAULT_COSINE_THRESHOLD. Passing both arguments is a client
    error and raises ValueError.
    """
    if threshold is not None and threshold_percent is not None:
        raise ValueError("Provide either threshold or threshold_percent, not both")

    if threshold is not None:
        return float(threshold)
    if threshold_percent is not None:
        return percent_to_cosine(threshold_percent)

    threshold_config = get_threshold_config() or {}
    cosine = threshold_config.get("cosine_similarity")
    if cosine is not None:
        return float(cosine)
    percent = threshold_config.get("similarity_percent")
    if percent is not None:
        return percent_to_cosine(percent)
    return DEFAULT_COSINE_THRESHOLD
