"""Milestone 1 initial schema: sites, encrypted risk_events, module_signals, evidence, officer_actions, audit_logs, site_pass_counters.

Revision ID: 0001_milestone1_initial
Revises:
Create Date: 2026-12-09 11:40:00
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0001_milestone1_initial"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "sites",
        sa.Column("site_id", sa.String(length=64), primary_key=True),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("corridor", sa.String(length=256), nullable=False),
        sa.Column("protected_segment", sa.String(length=256), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("active_phase", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("sensor_inventory_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("road_context_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("sensor_key_hashes_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )

    op.create_table(
        "risk_events",
        sa.Column("event_id", sa.String(length=64), primary_key=True),
        sa.Column("pass_id", sa.String(length=64), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("site_id", sa.String(length=64), sa.ForeignKey("sites.site_id"), nullable=False),
        sa.Column("plate_ciphertext", sa.Text(), nullable=False),
        sa.Column("plate_nonce", sa.String(length=64), nullable=False),
        sa.Column("encryption_key_id", sa.String(length=64), nullable=False),
        sa.Column("plate_hmac", sa.String(length=128), nullable=False),
        sa.Column("hmac_key_id", sa.String(length=64), nullable=False),
        sa.Column("plate_confidence", sa.Float(), nullable=False),
        sa.Column("vehicle_category", sa.String(length=64), nullable=False),
        sa.Column("risk_level", sa.String(length=16), nullable=False),
        sa.Column("risk_score", sa.Float(), nullable=False),
        sa.Column("overall_confidence", sa.Float(), nullable=False),
        sa.Column("requires_human_review", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="pending"),
        sa.Column("recommended_action", sa.Text(), nullable=False),
        sa.Column("ruleset_version", sa.String(length=64), nullable=False),
        sa.Column("applied_thresholds_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("is_synthetic", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("payload_json", sa.Text(), nullable=False),
        sa.UniqueConstraint("site_id", "pass_id", name="uq_risk_events_site_pass"),
    )
    op.create_index("ix_risk_events_pass_id", "risk_events", ["pass_id"])
    op.create_index("ix_risk_events_timestamp", "risk_events", ["timestamp"])
    op.create_index("ix_risk_events_site_id", "risk_events", ["site_id"])
    op.create_index("ix_risk_events_plate_hmac", "risk_events", ["plate_hmac"])
    op.create_index("ix_risk_events_risk_level", "risk_events", ["risk_level"])
    op.create_index("ix_risk_events_risk_score", "risk_events", ["risk_score"])
    op.create_index("ix_risk_events_status", "risk_events", ["status"])
    op.create_index("ix_risk_events_is_synthetic", "risk_events", ["is_synthetic"])

    op.create_table(
        "module_signals",
        sa.Column("signal_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "event_id",
            sa.String(length=64),
            sa.ForeignKey("risk_events.event_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("pass_id", sa.String(length=64), nullable=False),
        sa.Column("captured_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("site_id", sa.String(length=64), nullable=False),
        sa.Column("sensor_id", sa.String(length=64), nullable=False),
        sa.Column("module", sa.String(length=32), nullable=False),
        sa.Column("finding", sa.String(length=128), nullable=False),
        sa.Column("score", sa.Float(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("plate_confidence", sa.Float(), nullable=True),
        sa.Column("vehicle_category", sa.String(length=64), nullable=True),
        sa.Column("evidence_uri", sa.String(length=512), nullable=True),
        sa.Column("metadata_json", sa.Text(), nullable=False, server_default="{}"),
    )
    op.create_index("ix_module_signals_event_id", "module_signals", ["event_id"])
    op.create_index("ix_module_signals_pass_id", "module_signals", ["pass_id"])
    op.create_index("ix_module_signals_site_id", "module_signals", ["site_id"])
    op.create_index("ix_module_signals_module", "module_signals", ["module"])

    op.create_table(
        "evidence",
        sa.Column("evidence_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "event_id",
            sa.String(length=64),
            sa.ForeignKey("risk_events.event_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "signal_id",
            sa.String(length=64),
            sa.ForeignKey("module_signals.signal_id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("site_id", sa.String(length=64), nullable=False),
        sa.Column("module", sa.String(length=32), nullable=False),
        sa.Column("media_type", sa.String(length=32), nullable=False),
        sa.Column("bucket", sa.String(length=128), nullable=False),
        sa.Column("object_key", sa.String(length=512), nullable=False, unique=True),
        sa.Column("content_type", sa.String(length=128), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=128), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_evidence_event_id", "evidence", ["event_id"])
    op.create_index("ix_evidence_site_id", "evidence", ["site_id"])
    op.create_index("ix_evidence_expires_at", "evidence", ["expires_at"])

    op.create_table(
        "officer_actions",
        sa.Column("action_id", sa.String(length=64), primary_key=True),
        sa.Column(
            "event_id",
            sa.String(length=64),
            sa.ForeignKey("risk_events.event_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("officer_id", sa.String(length=64), nullable=False),
        sa.Column("officer_role", sa.String(length=32), nullable=False),
        sa.Column("decision", sa.String(length=32), nullable=False),
        sa.Column("note", sa.Text(), nullable=False, server_default=""),
        sa.Column("inspection_outcome", sa.String(length=256), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_officer_actions_event_id", "officer_actions", ["event_id"])
    op.create_index("ix_officer_actions_officer_id", "officer_actions", ["officer_id"])

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("audit_id", sa.String(length=64), nullable=False, unique=True),
        sa.Column("actor_id", sa.String(length=64), nullable=False),
        sa.Column("actor_role", sa.String(length=32), nullable=False),
        sa.Column("action", sa.String(length=64), nullable=False),
        sa.Column("target_type", sa.String(length=64), nullable=False),
        sa.Column("target_id", sa.String(length=64), nullable=True),
        sa.Column("details_json", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("hmac_signature", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_audit_logs_actor_id", "audit_logs", ["actor_id"])
    op.create_index("ix_audit_logs_action", "audit_logs", ["action"])

    op.create_table(
        "site_pass_counters",
        sa.Column("site_id", sa.String(length=64), sa.ForeignKey("sites.site_id"), primary_key=True),
        sa.Column("bucket_date", sa.String(length=16), primary_key=True),
        sa.Column("total_screened", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("flagged_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("unflagged_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("low_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("medium_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("high_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("site_pass_counters")
    op.drop_table("audit_logs")
    op.drop_table("officer_actions")
    op.drop_table("evidence")
    op.drop_table("module_signals")
    op.drop_table("risk_events")
    op.drop_table("sites")
