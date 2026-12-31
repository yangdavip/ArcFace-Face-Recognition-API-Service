from datetime import datetime, timezone
from typing import Optional, List

from sqlalchemy import create_engine, Index, UniqueConstraint, event
from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, Text, LargeBinary
from sqlalchemy.orm import sessionmaker, declarative_base, relationship
from sqlalchemy.sql import func
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from config_loader import resolve_database_url

DATABASE_URL = resolve_database_url()

connect_args = {}
pool_kwargs = {}
if DATABASE_URL.startswith("sqlite"):
    # SQLite allows cross-thread access with a process-local pool; rely on DB locking + busy_timeout.
    connect_args = {"check_same_thread": False, "timeout": 30}
else:
    pool_kwargs = {
        "pool_size": 10,
        "max_overflow": 20,
        "pool_pre_ping": True,
    }

engine = create_engine(DATABASE_URL, connect_args=connect_args, **pool_kwargs)

if DATABASE_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragmas(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        try:
            # Avoid PRAGMA journal_mode=WAL here: changing journal mode on every
            # new connection contends on SQLite file locks. WAL is set once by migrations.
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=30000")
            cursor.execute("PRAGMA synchronous=NORMAL")
        finally:
            cursor.close()


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def _utcnow() -> datetime:
    """Naive UTC timestamp (matches DateTime without tz; independent of DB timezone)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class FaceLibrary(Base):
    __tablename__ = "face_libraries"
    __table_args__ = (
        UniqueConstraint("name"),
    )

    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime, default=_utcnow, server_default=func.now(), nullable=True)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow, server_default=func.now(), nullable=True)

    members = relationship(
        "FaceMember",
        back_populates="library",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class FaceMember(Base):
    __tablename__ = "face_members"
    __table_args__ = (
        UniqueConstraint("record_id", name="uq_face_members_record_id"),
        Index("ix_face_members_library_id", "library_id", "id"),
    )

    id = Column(Integer, primary_key=True)
    record_id = Column(String(36), nullable=False)
    library_id = Column(Integer, ForeignKey("face_libraries.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(100), nullable=False)
    embedding_vector = Column(LargeBinary, nullable=False)
    image_path = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=_utcnow, server_default=func.now(), nullable=True)
    updated_at = Column(DateTime, default=_utcnow, onupdate=_utcnow, server_default=func.now(), nullable=True)

    library = relationship("FaceLibrary", back_populates="members")


class FaceLibrarySchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    description: Optional[str] = None


class FaceMemberSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    record_id: str
    library_id: int
    name: str
    image_path: Optional[str] = None
    image_url: Optional[str] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def _assume_utc_for_naive(cls, value):
        if isinstance(value, datetime) and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value

    @model_validator(mode="after")
    def _fill_image_url(self):
        if self.image_path and not self.image_url:
            self.image_url = f"/api/libraries/{self.library_id}/members/{self.id}/image"
        return self


class PaginatedResponse(BaseModel):
    total: int
    page: int
    page_size: int
    items: List[FaceMemberSchema]


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create tables directly from ORM metadata (for tests / emergency seeding only).

    Normal startup goes through Alembic migrations (startup.run_migrations).
    """
    Base.metadata.create_all(bind=engine)
