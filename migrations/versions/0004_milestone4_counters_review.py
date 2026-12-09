"""Milestone 4 site hourly counters & score histogram table.

Revision ID: 0004_milestone4_counters
Revises: 0003_milestone3_context
Create Date: 2026-12-09 13:35:00
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0004_milestone4_counters"
down_revision: Union[str, None] = "0003_milestone3_context"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "site_hourly_counters",
        sa.Column("site_id", sa.String(length=64), nullable=False),
        sa.Column("bucket_hour", sa.String(length=24), nullable=False),
        sa.Column("total_screened", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("flagged_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("unflagged_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("score_00_02_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("score_02_04_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("score_04_06_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("score_06_08_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("score_08_10_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["site_id"], ["sites.site_id"]),
        sa.PrimaryKeyConstraint("site_id", "bucket_hour"),
    )


def downgrade() -> None:
    op.drop_table("site_hourly_counters")
