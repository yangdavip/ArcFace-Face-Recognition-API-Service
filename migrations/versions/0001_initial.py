"""initial schema

Revision ID: 0001_initial
Revises:
Create Date: 2026-01-01 00:00:00

Creates the tables that database.init_db() used to create, so deployments that
already ran create_all() can simply be stamped (see startup.run_migrations).
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "face_libraries",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("name"),
    )
    op.create_index("ix_face_libraries_id", "face_libraries", ["id"], unique=False)

    op.create_table(
        "face_members",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("record_id", sa.String(length=36), nullable=False),
        sa.Column("library_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.String(length=100), nullable=False),
        sa.Column("embedding_vector", sa.LargeBinary(), nullable=False),
        sa.Column("image_path", sa.String(length=500), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.func.now(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.func.now(), nullable=True),
        sa.ForeignKeyConstraint(["library_id"], ["face_libraries.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_face_members_id", "face_members", ["id"], unique=False)
    op.create_index("ix_face_members_record_id", "face_members", ["record_id"], unique=True)
    op.create_index("ix_face_members_library_id", "face_members", ["library_id"], unique=False)
    op.create_index("ix_member_library_created", "face_members", ["library_id", "created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_member_library_created", table_name="face_members")
    op.drop_index("ix_face_members_library_id", table_name="face_members")
    op.drop_index("ix_face_members_record_id", table_name="face_members")
    op.drop_index("ix_face_members_id", table_name="face_members")
    op.drop_table("face_members")
    op.drop_index("ix_face_libraries_id", table_name="face_libraries")
    op.drop_table("face_libraries")
