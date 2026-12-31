"""schema hardening and legacy cleanup

Revision ID: 0002_hardening
Revises: 0001_initial
Create Date: 2026-12-31 04:00:00

Idempotently upgrades both 0001_initial databases and pre-Alembic legacy schemas
(which may carry a legacy ``embedding FLOAT NOT NULL`` column, TEXT-typed
``embedding_vector`` storing JSON float arrays, and a partial index set, even if
previously blind-stamped):

* converts legacy JSON-text ``embedding_vector`` values into packed float32 bytes
  (validated in a read-only pass before any write so corrupt rows abort cleanly);
* drops legacy ``embedding`` and ensures ``embedding_vector`` is BLOB/BYTEA;
* removes redundant single-column PK / library indexes;
* enforces unique ``record_id`` via a named constraint;
* sets FK ``face_members.library_id -> face_libraries.id`` ON DELETE CASCADE;
* creates composite index ``(library_id, id)`` for ordered pagination & search.

PostgreSQL uses native DDL (no table recreate / INSERT...SELECT copy) and reflects
real constraint names so pre-existing ``face_members_library_id_fkey`` is handled.
"""
import json
import math
import struct
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0002_hardening"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_FK_NAME = "fk_face_members_library_id_face_libraries"
_UQ_NAME = "uq_face_members_record_id"
_NAMING = {"fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s"}
_REDUNDANT_INDEXES = (
    "ix_face_members_id",
    "ix_face_members_record_id",
    "ix_member_library_created",
)
_BATCH = 500


def _is_cascade_fk(fks) -> bool:
    for fk in fks:
        if list(fk.get("constrained_columns") or []) != ["library_id"]:
            continue
        if (fk.get("options") or {}).get("ondelete", "").upper() == "CASCADE":
            return True
    return False


def _json_vector_to_f32_bytes(text: str, row_id) -> bytes:
    try:
        parsed = json.loads(text)
    except Exception as e:
        raise RuntimeError(
            f"face_members id={row_id} 的旧版 embedding_vector 不是合法 JSON 数值数组，已中止迁移以保护数据: {e}"
        ) from e
    if not isinstance(parsed, list) or not parsed:
        raise RuntimeError(f"face_members id={row_id} 的 embedding_vector 不是非空数值数组，已中止迁移")
    values = []
    for item in parsed:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise RuntimeError(f"face_members id={row_id} 的 embedding_vector 含非数值元素，已中止迁移")
        try:
            fv = float(item)
        except (OverflowError, ValueError) as e:
            raise RuntimeError(f"face_members id={row_id} 的 embedding_vector 数值超出范围") from e
        if not math.isfinite(fv):
            raise RuntimeError(f"face_members id={row_id} 的 embedding_vector 含 NaN/Inf，已中止迁移")
        values.append(fv)
    return struct.pack(f"<{len(values)}f", *values)


def _to_binary_embedding(val, row_id):
    """Return (packed_bytes, changed) for a raw DB value of embedding_vector."""
    if val is None:
        raise RuntimeError(f"face_members id={row_id} 的 embedding_vector 为 NULL，无法迁移")
    if isinstance(val, str):
        return _json_vector_to_f32_bytes(val, row_id), True
    if isinstance(val, memoryview):
        val = val.tobytes()
    if isinstance(val, bytes):
        stripped = val.lstrip()
        if stripped.startswith(b"["):
            # A BLOB value containing legacy JSON text (e.g. previously stamped
            # and column-retyped without data conversion). Only convert when it
            # strictly parses as a numeric JSON array.
            try:
                return _json_vector_to_f32_bytes(val, row_id), True
            except RuntimeError:
                if len(val) % 4 != 0:
                    raise
                return val, False
        if len(val) % 4 != 0:
            raise RuntimeError(
                f"face_members id={row_id} 的 embedding_vector 长度 {len(val)} 不是 4 的倍数且非 JSON，拒绝猜测性转换"
            )
        return val, False
    raise RuntimeError(f"face_members id={row_id} 的 embedding_vector 类型异常: {type(val).__name__}")


def _convert_legacy_vector_data(bind) -> None:
    """Convert TEXT/JSON embedding_vector values to packed float32 bytes in place.

    Pass 1 validates every row without writing anything; Pass 2 writes in small
    batches. On PostgreSQL TEXT columns are populated with ``\\x`` hex text and
    later cast via ``ALTER COLUMN ... TYPE BYTEA USING embedding_vector::bytea``.
    """
    def _scan():
        result = bind.execute(sa.text("SELECT id, embedding_vector FROM face_members"))
        try:
            while True:
                rows = result.fetchmany(_BATCH)
                if not rows:
                    break
                yield from rows
        finally:
            result.close()

    # Pass 1: validate all rows read-only before mutating anything.
    for row_id, val in _scan():
        _to_binary_embedding(val, row_id)

    # Pass 2: apply converted values in batches.
    batch_updates = []
    is_pg = bind.dialect.name == "postgresql"
    col_is_binary = _embedding_vector_is_binary(bind)

    def _flush():
        nonlocal batch_updates
        if not batch_updates:
            return
        if is_pg and not col_is_binary:
            stmt = sa.text(
                "UPDATE face_members SET embedding_vector = :v WHERE id = :id"
            ).bindparams(sa.bindparam("v", type_=sa.Text()))
            payload = [{"id": rid, "v": "\\x" + packed.hex()} for rid, packed in batch_updates]
        else:
            stmt = sa.text(
                "UPDATE face_members SET embedding_vector = :v WHERE id = :id"
            ).bindparams(sa.bindparam("v", type_=sa.LargeBinary()))
            payload = [{"id": rid, "v": packed} for rid, packed in batch_updates]
        bind.execute(stmt, payload)
        batch_updates = []

    for row_id, val in _scan():
        packed, changed = _to_binary_embedding(val, row_id)
        if changed:
            batch_updates.append((row_id, packed))
            if len(batch_updates) >= _BATCH:
                _flush()
    _flush()


def _embedding_vector_is_binary(bind) -> bool:
    inspector = sa.inspect(bind)
    for col in inspector.get_columns("face_members"):
        if col["name"] == "embedding_vector":
            return isinstance(col["type"], sa.LargeBinary)
    return False


def _drop_redundant_lib_index(inspector, tables) -> None:
    if "face_libraries" not in tables:
        return
    lib_indexes = {i["name"] for i in inspector.get_indexes("face_libraries")}
    if "ix_face_libraries_id" in lib_indexes:
        op.drop_index("ix_face_libraries_id", table_name="face_libraries")


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"
    inspector = sa.inspect(bind)
    tables = set(inspector.get_table_names())

    _drop_redundant_lib_index(inspector, tables)

    if "face_members" not in tables:
        return

    # Data conversion runs first while the original schema/columns are still intact.
    _convert_legacy_vector_data(bind)

    inspector = sa.inspect(bind)
    columns = {c["name"]: c for c in inspector.get_columns("face_members")}
    indexes = {i["name"]: i for i in inspector.get_indexes("face_members")}
    named_uqs = {u["name"] for u in inspector.get_unique_constraints("face_members") if u.get("name")}
    fks = inspector.get_foreign_keys("face_members")
    vector_is_binary = isinstance(columns["embedding_vector"]["type"], sa.LargeBinary)

    target_index = indexes.get("ix_face_members_library_id")
    index_ok = target_index is not None and list(target_index["column_names"] or []) == ["library_id", "id"]
    cascade_ok = _is_cascade_fk(fks)

    if is_pg:
        # Native PostgreSQL DDL avoids recreating/copying the whole table.
        if not vector_is_binary:
            # Pass 2 already converted all legacy TEXT rows to "\x<hex>" text.
            op.execute(
                "ALTER TABLE face_members "
                "ALTER COLUMN embedding_vector TYPE BYTEA USING embedding_vector::bytea"
            )
        with op.batch_alter_table("face_members", recreate="auto") as batch_op:
            if "embedding" in columns:
                batch_op.drop_column("embedding")
            for ix_name in _REDUNDANT_INDEXES:
                if ix_name in indexes:
                    batch_op.drop_index(ix_name)
            if not index_ok and "ix_face_members_library_id" in indexes:
                batch_op.drop_index("ix_face_members_library_id")

            if not cascade_ok:
                for fk in fks:
                    if list(fk.get("constrained_columns") or []) == ["library_id"] and fk.get("name"):
                        batch_op.drop_constraint(fk["name"], type_="foreignkey")
                batch_op.create_foreign_key(
                    _FK_NAME, "face_libraries", ["library_id"], ["id"], ondelete="CASCADE"
                )

            if _UQ_NAME not in named_uqs:
                batch_op.create_unique_constraint(_UQ_NAME, ["record_id"])
            if not index_ok:
                batch_op.create_index("ix_face_members_library_id", ["library_id", "id"], unique=False)
        return

    needs_recreate = (
        "embedding" in columns
        or not vector_is_binary
        or any(ix in indexes for ix in _REDUNDANT_INDEXES)
        or not index_ok
        or not cascade_ok
        or _UQ_NAME not in named_uqs
    )
    if not needs_recreate:
        return

    with op.batch_alter_table("face_members", recreate="always", naming_convention=_NAMING) as batch_op:
        if "embedding" in columns:
            batch_op.drop_column("embedding")
        if not vector_is_binary:
            batch_op.alter_column(
                "embedding_vector",
                existing_type=columns["embedding_vector"]["type"],
                type_=sa.LargeBinary(),
                existing_nullable=False,
            )
        for ix_name in (*_REDUNDANT_INDEXES, "ix_face_members_library_id"):
            if ix_name in indexes:
                batch_op.drop_index(ix_name)

        if not cascade_ok:
            for fk in fks:
                if list(fk.get("constrained_columns") or []) == ["library_id"]:
                    # SQLite reflected unnamed FKs are named via _NAMING during batch copy.
                    batch_op.drop_constraint(_FK_NAME, type_="foreignkey")
                    break
            batch_op.create_foreign_key(
                _FK_NAME, "face_libraries", ["library_id"], ["id"], ondelete="CASCADE"
            )

        if _UQ_NAME not in named_uqs:
            batch_op.create_unique_constraint(_UQ_NAME, ["record_id"])

        if not index_ok:
            batch_op.create_index("ix_face_members_library_id", ["library_id", "id"], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"
    inspector = sa.inspect(bind)
    if "face_members" not in inspector.get_table_names():
        return

    indexes = {i["name"] for i in inspector.get_indexes("face_members")}
    named_uqs = {u["name"] for u in inspector.get_unique_constraints("face_members") if u.get("name")}
    fks = inspector.get_foreign_keys("face_members")
    library_fk_names = [
        fk["name"] for fk in fks
        if list(fk.get("constrained_columns") or []) == ["library_id"] and fk.get("name")
    ]

    recreate = "auto" if is_pg else "always"
    with op.batch_alter_table("face_members", recreate=recreate, naming_convention=_NAMING) as batch_op:
        if "ix_face_members_library_id" in indexes:
            batch_op.drop_index("ix_face_members_library_id")
        drop_names = library_fk_names if is_pg else [_FK_NAME]
        for fk_name in drop_names:
            batch_op.drop_constraint(fk_name, type_="foreignkey")
        batch_op.create_foreign_key(_FK_NAME, "face_libraries", ["library_id"], ["id"])
        if _UQ_NAME in named_uqs:
            batch_op.drop_constraint(_UQ_NAME, type_="unique")
        batch_op.create_index("ix_face_members_id", ["id"], unique=False)
        batch_op.create_index("ix_face_members_record_id", ["record_id"], unique=True)
        batch_op.create_index("ix_face_members_library_id", ["library_id"], unique=False)
        batch_op.create_index("ix_member_library_created", ["library_id", "created_at"], unique=False)

    lib_indexes = {i["name"] for i in sa.inspect(op.get_bind()).get_indexes("face_libraries")}
    if "ix_face_libraries_id" not in lib_indexes:
        op.create_index("ix_face_libraries_id", "face_libraries", ["id"], unique=False)
