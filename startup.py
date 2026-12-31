#!/usr/bin/env python3
import logging
import os
import sys
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# 中文日志颜色
class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BLUE = '\033[94m'
    RESET = '\033[0m'


def log_info(msg):
    print(f"{Colors.GREEN}[启动]{Colors.RESET} {msg}", flush=True)


def log_warn(msg):
    print(f"{Colors.YELLOW}[警告]{Colors.RESET} {msg}", flush=True)


def log_error(msg):
    print(f"{Colors.RED}[错误]{Colors.RESET} {msg}", flush=True)


def log_success(msg):
    print(f"{Colors.GREEN}[成功]{Colors.RESET} {msg}", flush=True)


def log_step(msg):
    print(f"{Colors.BLUE}[步骤]{Colors.RESET} {msg}", flush=True)


def _is_truthy(value) -> bool:
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


def check_python_version():
    """检查 Python 版本（与类型标注 `X | Y` 及依赖要求一致，需 3.10+）"""
    log_step("检查 Python 版本...")
    version = sys.version_info
    if (version.major, version.minor) >= (3, 10):
        log_success(f"Python 版本: {version.major}.{version.minor}.{version.micro}")
        return True
    log_error(f"Python 版本过低: {version.major}.{version.minor}, 需要 3.10+")
    return False


def check_dependencies():
    """检查依赖包是否安装"""
    log_step("检查依赖包...")

    # Import names (Pillow -> PIL, PyYAML -> yaml, python-multipart -> multipart)
    required_packages = [
        'fastapi', 'uvicorn', 'sqlalchemy', 'alembic', 'multipart',
        'insightface', 'onnxruntime', 'numpy', 'cv2', 'PIL', 'yaml',
    ]
    optional_packages = {
        'psycopg2': 'PostgreSQL 数据库支持（使用 PostgreSQL 时必需）',
    }

    missing = []
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)

    for package, desc in optional_packages.items():
        try:
            __import__(package)
        except ImportError:
            log_warn(f"缺少可选依赖 {package}（{desc}，当前使用 SQLite 可忽略）")

    if missing:
        log_error(f"缺少必要依赖包: {', '.join(missing)}")
        log_info("请运行: pip install -r requirements.txt（GPU 环境使用 requirements-gpu.txt）")
        return False

    log_success("所有必要依赖包已安装")
    return True


def check_disk_space():
    """检查磁盘空间"""
    log_step("检查磁盘空间...")

    import shutil
    total, used, free = shutil.disk_usage(str(BASE_DIR))
    free_gb = free // (2**30)

    if free_gb < 1:
        log_error(f"磁盘空间不足: 剩余 {free_gb} GB")
        return False
    if free_gb < 5:
        log_warn(f"磁盘空间较小: 剩余 {free_gb} GB")
    else:
        log_success(f"磁盘空间充足: 剩余 {free_gb} GB")

    return True


def check_directories():
    """检查必要目录（基于项目根目录绝对路径，不依赖当前工作目录）"""
    log_step("检查目录结构...")

    dirs = [BASE_DIR / 'uploads', BASE_DIR / 'import', BASE_DIR / 'logs']
    custom_upload = os.environ.get("UPLOAD_DIR")
    if custom_upload:
        p = Path(custom_upload).expanduser()
        dirs.append(p if p.is_absolute() else (BASE_DIR / p))
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

    log_success("目录检查完成")
    return True


def wait_for_database(max_retries=30, retry_interval=2):
    """等待数据库就绪"""
    log_step("等待数据库就绪...")

    from config_loader import resolve_database_url
    from sqlalchemy import create_engine, text
    from sqlalchemy.pool import NullPool

    try:
        db_url = os.getenv("DATABASE_URL") or resolve_database_url()
    except Exception as e:
        log_error(f"数据库配置无效: {e}")
        return False

    connect_args = {"check_same_thread": False, "timeout": 5} if db_url.startswith("sqlite") else {"connect_timeout": 5}
    engine = create_engine(db_url, echo=False, poolclass=NullPool, connect_args=connect_args)

    try:
        for i in range(max_retries):
            try:
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                log_success("数据库已就绪")
                return True
            except Exception as e:
                if i < max_retries - 1:
                    log_warn(f"等待数据库连接... ({i + 1}/{max_retries})")
                    time.sleep(retry_interval)
                else:
                    log_error(f"数据库连接超时: {str(e)}")
                    return False
    finally:
        engine.dispose()

    return False


def init_database():
    """初始化数据库表（统一走 Alembic 迁移，避免 ORM create_all 与迁移状态脱节）"""
    return run_migrations()


_REQUIRED_LIBRARY_COLS = {"id", "name"}
_REQUIRED_MEMBER_COLS = {"id", "record_id", "library_id", "name", "embedding_vector"}


def _schema_can_be_adopted(insp) -> tuple[bool, str]:
    """Check that an existing pre-Alembic schema is structurally compatible with 0001_initial.

    Legacy databases may additionally have the historical ``embedding`` column; 0002
    removes it and converts ``embedding_vector`` to BLOB during ``upgrade head``.
    """
    tables = set(insp.get_table_names())
    if not {"face_libraries", "face_members"}.issubset(tables):
        missing = sorted({"face_libraries", "face_members"} - tables)
        return False, f"存在部分业务表但缺少表: {missing}"

    lib_cols = {c["name"] for c in insp.get_columns("face_libraries")}
    member_cols = {c["name"] for c in insp.get_columns("face_members")}
    missing_lib = sorted(_REQUIRED_LIBRARY_COLS - lib_cols)
    missing_member = sorted(_REQUIRED_MEMBER_COLS - member_cols)
    if missing_lib or missing_member:
        return False, f"旧表缺少必要列 (face_libraries: {missing_lib}, face_members: {missing_member})"
    return True, ""


def _alembic_config(database_url: str):
    from alembic.config import Config

    cfg = Config(str(BASE_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BASE_DIR / "migrations"))
    cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    # Never let Alembic fileConfig touch the application's root logger levels.
    cfg.attributes["configure_logging"] = False
    return cfg


def _head_revision(cfg) -> str:
    from alembic.script import ScriptDirectory

    return ScriptDirectory.from_config(cfg).get_current_head()


# Alembic's command runner and its module loader ("env") are not thread-safe
# in-process; serialize migration runs within this process.
_MIGRATION_THREAD_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


from contextlib import contextmanager  # noqa: E402


@contextmanager
def _quiet_alembic_logs():
    """Suppress noisy Alembic plugin/migration INFO logs in-process; restore levels on exit."""
    quiet_loggers = [
        logging.getLogger(name)
        for name in ("alembic", "alembic.runtime.migration", "alembic.runtime.plugins")
    ]
    saved_levels = [lg.level for lg in quiet_loggers]
    try:
        for lg in quiet_loggers:
            lg.setLevel(logging.WARNING)
        yield
    finally:
        for lg, lvl in zip(quiet_loggers, saved_levels):
            lg.setLevel(lvl)


def _sqlite_db_path(url: str):
    from sqlalchemy.engine import make_url

    parsed = make_url(url)
    db_file = parsed.database
    if not db_file or db_file == ":memory:" or db_file.startswith("file:"):
        return None
    return Path(db_file).resolve()


def _database_is_at_head(conn, head: str) -> bool:
    from sqlalchemy import inspect, text

    insp = inspect(conn)
    tables = set(insp.get_table_names())
    if not {"face_libraries", "face_members", "alembic_version"}.issubset(tables):
        return False
    versions = list(conn.execute(text("SELECT version_num FROM alembic_version")).scalars())
    if versions != [head]:
        return False
    member_cols = {c["name"] for c in insp.get_columns("face_members")}
    if "embedding" in member_cols or "embedding_vector" not in member_cols:
        return False
    if conn.dialect.name == "sqlite":
        non_blob = conn.exec_driver_sql(
            "SELECT COUNT(*) FROM face_members WHERE typeof(embedding_vector) != 'blob'"
        ).scalar()
        if non_blob:
            return False
    return True


def _run_migrations_locked(url: str, is_sqlite: bool, engine, text, inspect) -> bool:
    from alembic import command

    locked_pg = False
    lock_file = None
    conn = engine.connect()
    try:
        if is_sqlite:
            conn.exec_driver_sql("PRAGMA busy_timeout=30000")
            conn.exec_driver_sql("PRAGMA foreign_keys=OFF")
            conn.commit()
            # journal_mode cannot change inside a transaction.
            conn.exec_driver_sql("PRAGMA journal_mode=WAL")
            conn.commit()

            # Cross-process file lock so multiple worker processes never run
            # concurrent CREATE/ALTER migrations against the same SQLite file.
            try:
                import fcntl

                db_path = _sqlite_db_path(url)
                if db_path is not None:
                    db_path.parent.mkdir(parents=True, exist_ok=True)
                    lock_file = open(f"{db_path}.migrate.lock", "a+")
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            except ImportError:
                lock_file = None  # Non-POSIX platforms fall back to thread lock
        elif url.startswith("postgresql"):
            conn.execute(text("SELECT pg_advisory_lock(947215)"))
            conn.commit()
            locked_pg = True

        with _quiet_alembic_logs():
            cfg = _alembic_config(url)
            cfg.attributes["connection"] = conn
            cfg.attributes["configure_logging"] = False
            head = _head_revision(cfg)

            # Double-checked under both in-process and cross-process locks.
            if _database_is_at_head(conn, head):
                conn.commit()
                log_success("数据库已处于最新迁移版本，跳过迁移")
                return True
            conn.commit()

            insp = inspect(conn)
            tables = set(insp.get_table_names())
            versions = []
            if "alembic_version" in tables:
                versions = list(conn.execute(text("SELECT version_num FROM alembic_version")).scalars())

            if not versions:
                if "face_libraries" in tables or "face_members" in tables:
                    ok, reason = _schema_can_be_adopted(insp)
                    conn.commit()
                    if not ok:
                        raise RuntimeError(f"拒绝盲目标记(stamp)不兼容的已有表结构: {reason}。请备份数据库并人工核对。")
                    command.stamp(cfg, "0001_initial")
                    conn.commit()
                    log_info("已验证旧版表结构兼容，标记基线 0001_initial 并继续执行后续迁移")
            conn.commit()
            command.upgrade(cfg, "head")
            conn.commit()

        # Verify post-conditions explicitly.
        post_insp = inspect(conn)
        post_tables = set(post_insp.get_table_names())
        if not {"face_libraries", "face_members"}.issubset(post_tables):
            raise RuntimeError(f"迁移后仍缺少业务表: {sorted(post_tables)}")
        version_rows = list(conn.execute(text("SELECT version_num FROM alembic_version")).scalars())
        if version_rows != [head]:
            raise RuntimeError(f"迁移版本校验失败: {version_rows} != [{head}]")
        member_cols = {c["name"] for c in post_insp.get_columns("face_members")}
        if "embedding" in member_cols or "embedding_vector" not in member_cols:
            raise RuntimeError(f"迁移后 face_members 列结构仍异常: {sorted(member_cols)}")
        if is_sqlite:
            non_blob = conn.exec_driver_sql(
                "SELECT COUNT(*) FROM face_members WHERE typeof(embedding_vector) != 'blob'"
            ).scalar()
            if non_blob:
                raise RuntimeError(f"迁移后仍有 {non_blob} 条 embedding_vector 不是 BLOB 格式")
            violations = list(conn.exec_driver_sql("PRAGMA foreign_key_check"))
            if violations:
                raise RuntimeError(f"迁移后外键完整性检查失败: {violations[:5]}")
            conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        conn.commit()

        log_success("数据库迁移完成")
        return True
    finally:
        try:
            conn.rollback()
            if is_sqlite:
                try:
                    conn.exec_driver_sql("PRAGMA foreign_keys=ON")
                    conn.commit()
                except Exception:
                    pass
            if locked_pg:
                try:
                    conn.execute(text("SELECT pg_advisory_unlock(947215)"))
                    conn.commit()
                except Exception as unlock_err:
                    log_warn(f"释放数据库迁移锁异常: {unlock_err}")
        finally:
            conn.close()
            if lock_file is not None:
                try:
                    import fcntl

                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
                except Exception:
                    pass
                lock_file.close()


def run_migrations(database_url: str = None) -> bool:
    """Apply Alembic migrations and safely adopt pre-Alembic databases.

    Unlike blind stamping:
    * empty ``alembic_version`` tables are handled explicitly;
    * unstamped tables are checked for structural compatibility before stamping
      ``0001_initial``, then upgraded through ``0002_hardening`` (which removes
      legacy ``embedding`` columns and restores missing indexes/constraints);
    * databases that were blind-stamped by older versions and never upgraded
      are repaired as well;
    * concurrent callers are serialized in-process (thread lock), and across
      processes via an advisory lock (PostgreSQL) or flock (SQLite).
    """
    log_step("执行数据库迁移...")

    try:
        from sqlalchemy import create_engine, inspect, text
        from sqlalchemy.pool import NullPool
        import database as db_module
    except ImportError as e:
        log_error(f"未安装 Alembic/SQLAlchemy 依赖，无法执行迁移: {e}")
        return False

    url = database_url or db_module.DATABASE_URL
    is_sqlite = url.startswith("sqlite")
    connect_args = {"check_same_thread": False, "timeout": 30} if is_sqlite else {}

    try:
        engine = create_engine(url, poolclass=NullPool, connect_args=connect_args)
    except Exception as e:
        log_error(f"创建数据库引擎失败: {e}")
        return False

    try:
        with _MIGRATION_THREAD_LOCK:
            return _run_migrations_locked(url, is_sqlite, engine, text, inspect)
    except Exception as e:
        logger.exception("数据库迁移失败")
        log_error(f"数据库迁移失败 ({type(e).__name__}): {e}")
        return False
    finally:
        engine.dispose()


def ensure_database_schema() -> None:
    """Fast path for application lifespan: migrate only when DB is not already at head."""
    from sqlalchemy import create_engine
    from sqlalchemy.pool import NullPool
    import database as db_module

    url = db_module.DATABASE_URL
    with _quiet_alembic_logs():
        cfg = _alembic_config(url)
        head = _head_revision(cfg)
    connect_args = {"check_same_thread": False, "timeout": 30} if url.startswith("sqlite") else {}

    engine = create_engine(url, poolclass=NullPool, connect_args=connect_args)
    try:
        with _MIGRATION_THREAD_LOCK:
            with engine.connect() as conn:
                if _database_is_at_head(conn, head):
                    conn.commit()
                    return
    finally:
        engine.dispose()

    if not run_migrations(url):
        raise RuntimeError("数据库迁移失败，服务拒绝启动（请查看启动日志中的具体迁移错误）")


def check_model_files():
    """检查本地 InsightFace 模型文件是否已存在（缺失时提示首用自动下载）"""
    log_step("检查人脸识别模型...")

    try:
        from config_loader import get_model_config
    except Exception as e:
        log_warn(f"读取模型配置失败: {e}")
        return not _is_truthy(os.environ.get("STRICT_MODEL_CHECK"))

    model_name = (get_model_config() or {}).get("name", "buffalo_l")
    model_root = Path(os.environ.get("INSIGHTFACE_HOME", str(Path.home() / ".insightface"))) / "models" / str(model_name)

    log_info(f"模型目录: {model_root}")
    onnx_files = list(model_root.glob("*.onnx")) if model_root.is_dir() else []
    if onnx_files:
        log_success(f"模型文件已就绪（{len(onnx_files)} 个 .onnx 文件）")
        return True

    if _is_truthy(os.environ.get("STRICT_MODEL_CHECK")):
        log_error(f"未在 {model_root} 找到 .onnx 模型文件（STRICT_MODEL_CHECK 已开启）")
        return False
    log_warn(f"未在本地找到 {model_name} 模型文件；首次推理时会自动下载（离线部署请提前放入该目录或开启 STRICT_MODEL_CHECK）")
    return True


def resolve_server_settings(database_url=None):
    """Resolve host/port/workers/reload from environment, config.yaml and defaults.

    Environment variables (HOST, PORT, WORKERS, RELOAD) win over config.yaml.
    SQLite is always forced to a single worker to avoid lock contention, and
    reload mode implies a single worker as well.
    """
    from config_loader import get_server_config, get_database_url

    server_config = get_server_config() or {}
    if database_url is None:
        database_url = os.getenv("DATABASE_URL") or get_database_url()

    def _flag(value, default=False):
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")

    host = str(os.environ.get("HOST") or server_config.get("host") or "0.0.0.0")

    raw_port = os.environ.get("PORT") or server_config.get("port") or 8000
    try:
        port = int(raw_port)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid PORT value {raw_port!r}: must be an integer between 1 and 65535") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"Invalid PORT value {port}: must be between 1 and 65535")

    workers_raw = os.environ.get("WORKERS")
    if workers_raw is None:
        workers_raw = server_config.get("workers")
    workers = None
    if workers_raw not in (None, ""):
        try:
            workers = int(workers_raw)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid WORKERS value {workers_raw!r}: must be a positive integer") from None
        if workers < 1:
            raise ValueError(f"Invalid WORKERS value {workers}: must be >= 1")

    is_sqlite = bool(database_url) and database_url.startswith("sqlite")
    forced_single = False
    if workers is None:
        workers = 1 if is_sqlite else 4
    elif is_sqlite and workers > 1:
        forced_single = True
        workers = 1

    reload_enabled = _flag(os.environ.get("RELOAD"), _flag(server_config.get("reload"), False))
    if reload_enabled:
        workers = 1

    return {
        "host": host,
        "port": port,
        "workers": workers,
        "reload": reload_enabled,
        "sqlite_forced_single": forced_single,
    }


def start_server():
    """启动服务"""
    log_step("启动 FastAPI 服务...")

    from config_loader import is_docs_enabled
    from database import DATABASE_URL

    import uvicorn

    settings = resolve_server_settings(DATABASE_URL)
    workers = settings["workers"]
    if settings["sqlite_forced_single"]:
        log_warn("SQLite 模式 — 强制 workers=1 避免数据库锁冲突。生产环境建议使用 PostgreSQL。")

    log_success("服务启动检查完成!")
    log_info("=" * 50)
    log_info(f"Workers: {workers}")
    log_info(f"监听地址: {settings['host']}:{settings['port']}")
    if is_docs_enabled():
        log_info(f"API 文档: http://localhost:{settings['port']}/docs")
        log_info(f"ReDoc:    http://localhost:{settings['port']}/redoc")
    log_info("=" * 50)

    uvicorn.run(
        "main:app",
        host=settings["host"],
        port=settings["port"],
        workers=workers,
        reload=settings["reload"],
        log_level="info",
    )


def main():
    print()
    log_info("=" * 50)
    log_info("  ArcFace 人脸识别 API 服务")
    log_info("=" * 50)
    print()

    if not check_python_version():
        sys.exit(1)
    if not check_dependencies():
        sys.exit(1)
    if not check_directories():
        sys.exit(1)
    if not check_disk_space():
        sys.exit(1)
    if not wait_for_database():
        sys.exit(1)
    if not run_migrations():
        sys.exit(1)
    if not check_model_files():
        sys.exit(1)

    print()
    log_success("所有检查通过！启动服务...")
    print()
    start_server()


if __name__ == "__main__":
    main()
