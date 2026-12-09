"""Milestone 2 ingestion idempotency ledger with TTL expiration.

Revision ID: 0002_milestone2_ingest_idempotency
Revises: 0001_milestone1_initial
Create Date: 2026-12-09 12:20:00
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002_milestone2_ingest_idempotency"
down_revision: Union[str, None] = "0001_milestone1_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "ingest_idempotency",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("site_id", sa.String(length=64), sa.ForeignKey("sites.site_id"), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("request_sha256", sa.String(length=128), nullable=False),
        sa.Column("pass_id", sa.String(length=64), nullable=False),
        sa.Column("media_kind", sa.String(length=32), nullable=False),
        sa.Column("status_code", sa.Integer(), nullable=False, server_default="201"),
        sa.Column("response_json", sa.Text(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("site_id", "idempotency_key", name="uq_ingest_idempotency_site_key"),
    )
    op.create_index("ix_ingest_idempotency_site_id", "ingest_idempotency", ["site_id"])
    op.create_index("ix_ingest_idempotency_pass_id", "ingest_idempotency", ["pass_id"])
    op.create_index("ix_ingest_idempotency_expires_at", "ingest_idempotency", ["expires_at"])


def downgrade() -> None:
    op.drop_table("ingest_idempotency")
