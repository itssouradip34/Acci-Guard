"""Milestone 4 extension: configurable site body_zones and visible->thermal homography calibration.

Revision ID: 0005_thermal_visual_homography
Revises: 0004_milestone4_counters
Create Date: 2026-12-09 14:25:00
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0005_thermal_visual_homography"
down_revision: Union[str, None] = "0004_milestone4_counters"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "sites",
        sa.Column(
            "body_zones_json",
            sa.Text(),
            nullable=False,
            server_default='["engine_area", "cargo_area", "tyres", "brake_hub", "exhaust"]',
        ),
    )
    op.add_column(
        "sites",
        sa.Column("homography_matrix_json", sa.Text(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("sites", "homography_matrix_json")
    op.drop_column("sites", "body_zones_json")
