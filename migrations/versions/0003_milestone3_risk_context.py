"""Milestone 3 risk context, reason codes, and missing modules persistence columns.

Revision ID: 0003_milestone3_context
Revises: 0002_milestone2_ingest
Create Date: 2026-12-09 13:05:00
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003_milestone3_context"
down_revision: Union[str, None] = "0002_milestone2_ingest"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "risk_events",
        sa.Column("road_context_type", sa.String(length=32), nullable=False, server_default="bridge"),
    )
    op.add_column(
        "risk_events",
        sa.Column("reason_codes_json", sa.Text(), nullable=False, server_default="[]"),
    )
    op.add_column(
        "risk_events",
        sa.Column("missing_modules_json", sa.Text(), nullable=False, server_default="[]"),
    )


def downgrade() -> None:
    op.drop_column("risk_events", "missing_modules_json")
    op.drop_column("risk_events", "reason_codes_json")
    op.drop_column("risk_events", "road_context_type")
