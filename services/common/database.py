"""SQLAlchemy ORM models and session factory for KRSIP Milestone 1.

Storage invariants:
- Plates are NEVER stored in plaintext: only AES-256-GCM ciphertext + nonce + key_id
  and keyed HMAC-SHA256 blind index + hmac_key_id.
- Unflagged passes are never written to risk_events, module_signals, or evidence;
  only aggregate counts are recorded in site_pass_counters.
- audit_logs have NO cascading foreign key so audit records survive evidence/event purges.
"""

from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from .config import get_settings


class Base(DeclarativeBase):
    pass


class SiteRecord(Base):
    __tablename__ = "sites"

    site_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    corridor: Mapped[str] = mapped_column(String(256))
    protected_segment: Mapped[str] = mapped_column(String(256))
    latitude: Mapped[float] = mapped_column(Float)
    longitude: Mapped[float] = mapped_column(Float)
    active_phase: Mapped[int] = mapped_column(Integer, default=1)
    sensor_inventory_json: Mapped[str] = mapped_column(Text, default="{}")
    road_context_json: Mapped[str] = mapped_column(Text, default="{}")
    body_zones_json: Mapped[str] = mapped_column(
        Text, default='["engine_area", "cargo_area", "tyres", "brake_hub", "exhaust"]'
    )
    homography_matrix_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    sensor_key_hashes_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class RiskEventRecord(Base):
    __tablename__ = "risk_events"
    __table_args__ = (
        UniqueConstraint("site_id", "pass_id", name="uq_risk_events_site_pass"),
    )

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    pass_id: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    site_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("sites.site_id"), index=True
    )

    # Encrypted plate at rest + keyed HMAC blind index (no plaintext plate column)
    plate_ciphertext: Mapped[str] = mapped_column(Text)
    plate_nonce: Mapped[str] = mapped_column(String(64))
    encryption_key_id: Mapped[str] = mapped_column(String(64))
    plate_hmac: Mapped[str] = mapped_column(String(128), index=True)
    hmac_key_id: Mapped[str] = mapped_column(String(64))

    plate_confidence: Mapped[float] = mapped_column(Float)
    vehicle_category: Mapped[str] = mapped_column(String(64))
    risk_level: Mapped[str] = mapped_column(String(16), index=True)
    risk_score: Mapped[float] = mapped_column(Float, index=True)
    overall_confidence: Mapped[float] = mapped_column(Float)
    requires_human_review: Mapped[bool] = mapped_column(Boolean, default=True)
    status: Mapped[str] = mapped_column(String(16), default="flagged", index=True)
    recommended_action: Mapped[str] = mapped_column(Text)
    ruleset_version: Mapped[str] = mapped_column(String(64), default="phase1-rules-v1.1")
    road_context_type: Mapped[str] = mapped_column(String(32), default="bridge")
    reason_codes_json: Mapped[str] = mapped_column(Text, default="[]")
    missing_modules_json: Mapped[str] = mapped_column(Text, default="[]")
    applied_thresholds_json: Mapped[str] = mapped_column(Text, default="{}")
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    payload_json: Mapped[str] = mapped_column(Text)


class SignalRecord(Base):
    __tablename__ = "module_signals"

    signal_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("risk_events.event_id", ondelete="CASCADE"), index=True
    )
    pass_id: Mapped[str] = mapped_column(String(64), index=True)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    site_id: Mapped[str] = mapped_column(String(64), index=True)
    sensor_id: Mapped[str] = mapped_column(String(64))
    module: Mapped[str] = mapped_column(String(32), index=True)
    finding: Mapped[str] = mapped_column(String(128))
    score: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    plate_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    vehicle_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    evidence_uri: Mapped[str | None] = mapped_column(String(512), nullable=True)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")


class EvidenceRecord(Base):
    __tablename__ = "evidence"

    evidence_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("risk_events.event_id", ondelete="CASCADE"), index=True
    )
    signal_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("module_signals.signal_id", ondelete="SET NULL"), nullable=True
    )
    site_id: Mapped[str] = mapped_column(String(64), index=True)
    module: Mapped[str] = mapped_column(String(32))
    media_type: Mapped[str] = mapped_column(String(32), default="context_image")
    bucket: Mapped[str] = mapped_column(String(128))
    object_key: Mapped[str] = mapped_column(String(512), unique=True)
    content_type: Mapped[str] = mapped_column(String(128))
    size_bytes: Mapped[int] = mapped_column(Integer)
    sha256: Mapped[str] = mapped_column(String(128))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class OfficerActionRecord(Base):
    __tablename__ = "officer_actions"

    action_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    event_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("risk_events.event_id", ondelete="CASCADE"), index=True
    )
    officer_id: Mapped[str] = mapped_column(String(64), index=True)
    officer_role: Mapped[str] = mapped_column(String(32))
    decision: Mapped[str] = mapped_column(String(32))
    note: Mapped[str] = mapped_column(Text, default="")
    inspection_outcome: Mapped[str | None] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class AuditLogRecord(Base):
    """Independent tamper-evident audit ledger (never cascade-deleted)."""

    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    audit_id: Mapped[str] = mapped_column(String(64), unique=True)
    actor_id: Mapped[str] = mapped_column(String(64), index=True)
    actor_role: Mapped[str] = mapped_column(String(32))
    action: Mapped[str] = mapped_column(String(64), index=True)
    target_type: Mapped[str] = mapped_column(String(64))
    target_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    hmac_signature: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class SitePassCounterRecord(Base):
    """Aggregate pass counters per site & UTC date (no plates, no media)."""

    __tablename__ = "site_pass_counters"

    site_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("sites.site_id"), primary_key=True
    )
    bucket_date: Mapped[str] = mapped_column(String(16), primary_key=True)
    total_screened: Mapped[int] = mapped_column(Integer, default=0)
    flagged_count: Mapped[int] = mapped_column(Integer, default=0)
    unflagged_count: Mapped[int] = mapped_column(Integer, default=0)
    low_count: Mapped[int] = mapped_column(Integer, default=0)
    medium_count: Mapped[int] = mapped_column(Integer, default=0)
    high_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class SiteHourlyCounterRecord(Base):
    """Aggregate pass counters & score distribution per site and UTC hour (no plates, no media)."""

    __tablename__ = "site_hourly_counters"

    site_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("sites.site_id"), primary_key=True
    )
    bucket_hour: Mapped[str] = mapped_column(String(24), primary_key=True)
    total_screened: Mapped[int] = mapped_column(Integer, default=0)
    flagged_count: Mapped[int] = mapped_column(Integer, default=0)
    unflagged_count: Mapped[int] = mapped_column(Integer, default=0)
    score_00_02_count: Mapped[int] = mapped_column(Integer, default=0)
    score_02_04_count: Mapped[int] = mapped_column(Integer, default=0)
    score_04_06_count: Mapped[int] = mapped_column(Integer, default=0)
    score_06_08_count: Mapped[int] = mapped_column(Integer, default=0)
    score_08_10_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class IngestIdempotencyRecord(Base):
    """Idempotency ledger for POST /api/v1/ingest/upload retries."""

    __tablename__ = "ingest_idempotency"
    __table_args__ = (
        UniqueConstraint("site_id", "idempotency_key", name="uq_ingest_idempotency_site_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    site_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("sites.site_id"), index=True
    )
    idempotency_key: Mapped[str] = mapped_column(String(128))
    request_sha256: Mapped[str] = mapped_column(String(128))
    pass_id: Mapped[str] = mapped_column(String(64), index=True)
    media_kind: Mapped[str] = mapped_column(String(32))
    status_code: Mapped[int] = mapped_column(Integer, default=201)
    response_json: Mapped[str] = mapped_column(Text)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


def create_db_engine(database_url: str | None = None):
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


engine = create_db_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine=None) -> None:
    Base.metadata.create_all(bind=target_engine or engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
