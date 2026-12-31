import os
import yaml
import threading
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()
CONFIG_FILE = BASE_DIR / "config.yaml"

_config = None
_config_lock = threading.Lock()


class ConfigError(ValueError):
    """Raised when config.yaml contains an invalid value (server misconfiguration)."""


def _get_config():
    global _config
    if _config is None:
        with _config_lock:
            if _config is None:
                if CONFIG_FILE.exists():
                    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                        loaded = yaml.safe_load(f)
                    if loaded is not None and not isinstance(loaded, dict):
                        raise ConfigError("config.yaml top-level structure must be a mapping")
                    _config = loaded or {}
                else:
                    _config = {}
    return _config


def reset_config_cache():
    """Drop the cached config.yaml (mainly for tests and reload tooling)."""
    global _config
    with _config_lock:
        _config = None


def _normalize_sqlite_url(url: str) -> str:
    """Resolve relative sqlite paths against BASE_DIR and ensure parent dir exists."""
    if not url.startswith("sqlite"):
        return url
    prefix = "sqlite:///"
    if not url.startswith(prefix):
        return url
    rest = url[len(prefix):]
    if rest in ("", ":memory:"):
        return url
    # sqlite:////abs/path -> rest starts with '/', absolute path (4 slashes total).
    # sqlite:///./x.db or sqlite:///x.db -> relative to cwd in SQLAlchemy; anchor to BASE_DIR.
    path = Path(rest)
    if not path.is_absolute():
        path = BASE_DIR / path
    resolved = path.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{resolved}"


def resolve_database_url() -> str:
    """Resolve the database URL consistently for engine creation and migrations.

    Priority: DATABASE_URL env var > config.yaml database.url.
    Unknown database.type or type/URL mismatches raise ConfigError instead of
    silently falling back to SQLite.
    """
    config = _get_config()
    db_config = config.get("database") or {}
    if not isinstance(db_config, dict):
        raise ConfigError("database section in config.yaml must be a mapping")

    env_url = (os.environ.get("DATABASE_URL") or "").strip()
    if env_url:
        return _normalize_sqlite_url(env_url)

    db_type = str(db_config.get("type", "sqlite")).strip().lower()
    if db_type == "sqlite":
        url = str(db_config.get("url") or "sqlite:///./face_recognition.db").strip()
        if not url.startswith("sqlite"):
            raise ConfigError(f"database.type is 'sqlite' but database.url is {url!r}")
        return _normalize_sqlite_url(url)
    if db_type == "postgresql":
        url = str(db_config.get("url") or "").strip()
        if not url:
            raise ConfigError("database.url is required when database.type is 'postgresql'")
        if not url.startswith("postgresql"):
            raise ConfigError(f"database.type is 'postgresql' but database.url is {url!r}")
        return url
    raise ConfigError(f"Unsupported database.type: {db_type!r} (expected 'sqlite' or 'postgresql')")


def get_database_url():
    return resolve_database_url()


def get_server_config():
    return _get_config().get("server") or {}


def get_model_config():
    return _get_config().get("model") or {}


def get_upload_config():
    return _get_config().get("upload") or {}


def get_threshold_config():
    return _get_config().get("threshold") or {}


def get_search_config():
    return _get_config().get("search") or {}


def is_docs_enabled() -> bool:
    """Whether interactive /docs and /redoc should be exposed (env ENABLE_DOCS or config server.docs)."""
    env_val = os.environ.get("ENABLE_DOCS")
    if env_val is not None and env_val.strip():
        return env_val.strip().lower() in ("1", "true", "yes", "on")
    server_val = get_server_config().get("docs")
    if isinstance(server_val, bool):
        return server_val
    if server_val is not None:
        return str(server_val).strip().lower() in ("1", "true", "yes", "on")
    return True


DEFAULT_COSINE_THRESHOLD = 0.5


def percent_to_cosine(percent: float) -> float:
    """Convert a 0-100 similarity percentage into the equivalent cosine value."""
    return float(percent) / 100 * 2 - 1


def cosine_to_percent(cosine: float) -> float:
    """Convert a cosine similarity into the 0-100 percentage scale (clamped)."""
    cos = max(-1.0, min(1.0, float(cosine)))
    return (cos + 1) / 2 * 100


def _validate_range(value, low: float, high: float, label: str, exc_type=ValueError) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise exc_type(f"{label} must be a number between {low} and {high}") from None
    if v != v or v in (float("inf"), float("-inf")) or not low <= v <= high:
        raise exc_type(f"{label} must be between {low} and {high}")
    return v


def resolve_cosine_threshold(threshold=None, threshold_percent=None) -> float:
    """Resolve the cosine threshold shared by search and compare.

    Explicit arguments win. Otherwise threshold.cosine_similarity from
    config.yaml is used, falling back to threshold.similarity_percent and
    finally DEFAULT_COSINE_THRESHOLD. Passing both arguments is a client
    error and raises ValueError; invalid values in config.yaml raise ConfigError.
    """
    if threshold is not None and threshold_percent is not None:
        raise ValueError("Provide either threshold or threshold_percent, not both")

    if threshold is not None:
        return _validate_range(threshold, -1.0, 1.0, "threshold")
    if threshold_percent is not None:
        return percent_to_cosine(_validate_range(threshold_percent, 0.0, 100.0, "threshold_percent"))

    threshold_config = get_threshold_config() or {}
    cosine = threshold_config.get("cosine_similarity")
    if cosine is not None:
        return _validate_range(cosine, -1.0, 1.0, "threshold.cosine_similarity", ConfigError)
    percent = threshold_config.get("similarity_percent")
    if percent is not None:
        return percent_to_cosine(_validate_range(percent, 0.0, 100.0, "threshold.similarity_percent", ConfigError))
    return DEFAULT_COSINE_THRESHOLD
