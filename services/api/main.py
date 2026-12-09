"""KRSIP FastAPI Application (Milestone 1 — Foundation & Pilot API).

Key Milestone 1 guarantees:
- Separate plate encryption (AES-256-GCM) and HMAC blind-index keys validated at startup.
- Flagged-only DB & object storage persistence: unflagged low-risk passes stay only in the
  Redis/memory TTL staging buffer until completion/timeout and update aggregate counters only.
- No plaintext plates in risk_events, module_signals, site_pass_counters, or audit_logs.
- Non-cascading audit logs + expired evidence retention purge from DB and MinIO.
- Per-site hashed X-Sensor-Key authentication.
"""

import base64
import hashlib
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from data.synthetic.generator import generate_synthetic_passes
from services.anpr.detector import ANPRService
from services.common import database as db_mod
from services.common.config import (
    get_settings,
    load_pilot_site_config,
    load_risk_rules_catalog,
)
from services.common.crypto import decrypt_plate, encrypt_plate, hash_site_sensor_key
from services.common.database import (
    AuditLogRecord,
    EvidenceRecord,
    IngestIdempotencyRecord,
    OfficerActionRecord,
    RiskEventRecord,
    SignalRecord,
    SiteHourlyCounterRecord,
    SitePassCounterRecord,
    SiteRecord,
    get_db,
)
from services.worker.queue import (
    AnalysisQueue,
    JobTooLargeError,
    QueuedAnalysisJob,
    create_analysis_queue,
    encrypt_job_payload,
)
from services.worker.sanitizer import MediaKind, inspect_and_sanitize_upload, max_bytes_for_kind
from services.common.event_bus import MemoryEventBus
from services.common.rate_limit import SiteRateLimiter, create_rate_limiter
from services.common.records_provider import MockVehicleRecordsProvider
from services.common.retention import purge_expired_evidence
from services.common.schemas import (
    AuditLogEntry,
    Evidence,
    ModuleSignal,
    OfficerAction,
    OfficerActionRequest,
    ResQRouteEventHook,
    RiskEvent,
)
from services.common.security import (
    AuthenticatedUser,
    assert_site_sensor_authorized,
    authenticate_pilot_user,
    create_access_token,
    get_current_user,
    mask_plate,
    require_roles,
    sign_audit_payload,
    verify_sensor_ingest_key,
)
from services.common.staging import PassStagingBuffer, create_staging_buffer
from services.common.storage import ObjectStorage, create_object_storage
from services.risk_engine.engine import RiskAssessmentEngine, UnsupportedModuleError
from services.vehicle_health.load.checker import LoadVerificationService
from services.vehicle_health.thermal.screener import ThermalScreeningService

# Re-exported so tests can monkeypatch api_main.SessionLocal if desired
SessionLocal = db_mod.SessionLocal
logger = logging.getLogger("krsip.api")


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: AuthenticatedUser


class SignalIngestResponse(BaseModel):
    signal_id: str
    pass_id: str
    persisted: bool
    pass_status: str
    risk_event: RiskEvent


class AlertDetailResponse(BaseModel):
    alert: RiskEvent
    actions: List[OfficerAction]


class ActionSubmitResponse(BaseModel):
    alert: RiskEvent
    action: OfficerAction
    resqroute_hook: Optional[ResQRouteEventHook] = None


class WebcamScreenRequest(BaseModel):
    image_base64: str = Field(..., min_length=20)
    ocr_full_frame_fallback: bool = True
    submit_pass: bool = True
    measured_gvw_kg: Optional[float] = Field(default=None, gt=0)
    speed_kmh: float = Field(default=35.0, ge=0.0, le=160.0)
    left_wheel_temp_c: Optional[float] = Field(default=None, ge=-10.0, le=500.0)
    right_wheel_temp_c: Optional[float] = Field(default=None, ge=-10.0, le=500.0)
    ambient_temp_c: float = Field(default=31.0, ge=-10.0, le=65.0)
    recent_braking: bool = False


class WebcamScreenResponse(BaseModel):
    pass_id: str
    image_width: int
    image_height: int
    anpr_signal: ModuleSignal
    load_signal: Optional[ModuleSignal] = None
    thermal_signal: Optional[ModuleSignal] = None
    risk_event: Optional[RiskEvent] = None
    persisted: bool = False


class UploadIngestResponse(BaseModel):
    job_id: str
    pass_id: str
    site_id: str
    media_kind: MediaKind
    canonical_mime: str
    sha256: str
    size_bytes: int
    idempotency_key: str
    replayed: bool = False
    persisted: bool = False
    pass_status: str = "queued"
    status: str = "queued"
    is_synthetic: bool = False
    signal_ids: List[str] = Field(default_factory=list)
    modules: List[str] = Field(default_factory=list)
    risk_event: Optional[RiskEvent] = None


event_bus = MemoryEventBus()
records_provider = MockVehicleRecordsProvider()


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _record_audit(
    db: Session,
    *,
    actor_id: str,
    actor_role: str,
    action: str,
    target_type: str,
    target_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    now = datetime.now(timezone.utc)
    details_dict = details or {}
    sig = sign_audit_payload(
        actor_id=actor_id,
        actor_role=actor_role,
        action=action,
        target_type=target_type,
        target_id=target_id,
        details=details_dict,
        created_at_iso=now.isoformat(),
    )
    row = AuditLogRecord(
        audit_id=str(uuid.uuid4()),
        actor_id=actor_id,
        actor_role=actor_role,
        action=action,
        target_type=target_type,
        target_id=target_id,
        details_json=json.dumps(details_dict, default=str),
        hmac_signature=sig,
        created_at=now,
    )
    db.add(row)
    db.commit()


def _configured_site_key_hashes(site_id: str) -> List[str]:
    settings = get_settings()
    custom_map: Dict[str, Any] = {}
    if settings.site_sensor_keys.strip():
        custom_map = json.loads(settings.site_sensor_keys)
    raw_entry = custom_map.get(site_id)
    if raw_entry is not None:
        raw_keys = raw_entry if isinstance(raw_entry, list) else [raw_entry]
        return [hash_site_sensor_key(site_id, str(k)) for k in raw_keys if str(k).strip()]
    return [hash_site_sensor_key(site_id, settings.sensor_ingest_key)]


def _upsert_site_record(
    db: Session,
    *,
    site_id: str,
    name: str,
    corridor: str,
    protected_segment: str,
    latitude: float,
    longitude: float,
    active_phase: int,
    sensor_inv: Dict[str, Any],
    road_ctx: Dict[str, Any],
    body_zones: Optional[List[str]] = None,
    homography_cal: Optional[Dict[str, Any]] = None,
) -> SiteRecord:
    key_hashes = _configured_site_key_hashes(site_id)
    zones_json = json.dumps(body_zones or ["engine_area", "cargo_area", "tyres", "brake_hub", "exhaust"])
    homography_json = json.dumps(homography_cal) if homography_cal is not None else None
    existing = db.get(SiteRecord, site_id)
    if existing is None:
        row = SiteRecord(
            site_id=site_id,
            name=name,
            corridor=corridor,
            protected_segment=protected_segment,
            latitude=latitude,
            longitude=longitude,
            active_phase=active_phase,
            sensor_inventory_json=json.dumps(sensor_inv),
            road_context_json=json.dumps(road_ctx),
            body_zones_json=zones_json,
            homography_matrix_json=homography_json,
            sensor_key_hashes_json=json.dumps(key_hashes),
        )
        db.add(row)
        return row
    existing.name = name
    existing.corridor = corridor
    existing.protected_segment = protected_segment
    existing.latitude = latitude
    existing.longitude = longitude
    existing.active_phase = active_phase
    existing.sensor_inventory_json = json.dumps(sensor_inv)
    existing.road_context_json = json.dumps(road_ctx)
    existing.body_zones_json = zones_json
    existing.homography_matrix_json = homography_json
    existing.sensor_key_hashes_json = json.dumps(key_hashes)
    return existing


def _sync_pilot_site(db: Session) -> SiteRecord:
    site_cfg = load_pilot_site_config()
    site_meta = site_cfg.site
    primary = _upsert_site_record(
        db,
        site_id=site_meta.site_id,
        name=site_meta.name,
        corridor=site_meta.corridor,
        protected_segment=site_meta.protected_segment,
        latitude=site_meta.latitude,
        longitude=site_meta.longitude,
        active_phase=site_meta.active_phase,
        sensor_inv=site_cfg.sensors.model_dump(),
        road_ctx=site_meta.road_context.model_dump(),
        body_zones=list(site_meta.body_zones),
        homography_cal=site_meta.homography_calibration.model_dump(),
    )
    catalog = load_risk_rules_catalog()
    for s in catalog.sites:
        if s.site_id != site_meta.site_id:
            _upsert_site_record(
                db,
                site_id=s.site_id,
                name=s.name,
                corridor=s.corridor,
                protected_segment=s.protected_segment,
                latitude=s.latitude,
                longitude=s.longitude,
                active_phase=s.active_phase,
                sensor_inv=s.sensors.model_dump(),
                road_ctx=s.road_context.model_dump(),
                body_zones=list(s.body_zones),
                homography_cal=s.homography_calibration.model_dump(),
            )
    db.commit()
    return primary


def _expected_modules_for_site(site_row: SiteRecord) -> List[str]:
    try:
        inv = json.loads(site_row.sensor_inventory_json or "{}")
    except json.JSONDecodeError:
        inv = {}
    modules: List[str] = []
    if inv.get("anpr_camera_id"):
        modules.append("anpr")
    if inv.get("wim_sensor_id"):
        modules.append("load")
    if inv.get("thermal_camera_id"):
        modules.extend(["thermal_wheel", "thermal_body"])
    if inv.get("visible_camera_id") or inv.get("anpr_camera_id"):
        modules.extend(["visual_wheel", "visual_body"])
    return modules or load_pilot_site_config().sensors.expected_modules()


def _increment_site_counter(
    db: Session,
    *,
    site_id: str,
    timestamp: datetime,
    flagged: bool,
    risk_level: str,
    risk_score: float = 0.0,
) -> None:
    ts_utc = _ensure_utc(timestamp)
    bucket_date = ts_utc.date().isoformat()
    counter = db.get(SitePassCounterRecord, (site_id, bucket_date))
    if counter is None:
        counter = SitePassCounterRecord(
            site_id=site_id,
            bucket_date=bucket_date,
            total_screened=0,
            flagged_count=0,
            unflagged_count=0,
            low_count=0,
            medium_count=0,
            high_count=0,
        )
        db.add(counter)

    counter.total_screened += 1
    if flagged:
        counter.flagged_count += 1
    else:
        counter.unflagged_count += 1
    if risk_level == "low":
        counter.low_count += 1
    elif risk_level == "medium":
        counter.medium_count += 1
    elif risk_level == "high":
        counter.high_count += 1
    counter.updated_at = datetime.now(timezone.utc)

    bucket_hour = ts_utc.strftime("%Y-%m-%dT%H:00Z")
    hourly = db.get(SiteHourlyCounterRecord, (site_id, bucket_hour))
    if hourly is None:
        hourly = SiteHourlyCounterRecord(
            site_id=site_id,
            bucket_hour=bucket_hour,
            total_screened=0,
            flagged_count=0,
            unflagged_count=0,
            score_00_02_count=0,
            score_02_04_count=0,
            score_04_06_count=0,
            score_06_08_count=0,
            score_08_10_count=0,
        )
        db.add(hourly)
    hourly.total_screened += 1
    if flagged:
        hourly.flagged_count += 1
    else:
        hourly.unflagged_count += 1
    if risk_score < 0.2:
        hourly.score_00_02_count += 1
    elif risk_score < 0.4:
        hourly.score_02_04_count += 1
    elif risk_score < 0.6:
        hourly.score_04_06_count += 1
    elif risk_score < 0.8:
        hourly.score_06_08_count += 1
    else:
        hourly.score_08_10_count += 1
    hourly.updated_at = datetime.now(timezone.utc)


def _sanitized_payload_json(event: RiskEvent) -> str:
    """Serialize RiskEvent for DB storage with ZERO plaintext plate strings."""
    clean = event.model_copy(deep=True)
    clean.vehicle.plate = mask_plate(clean.vehicle.plate)
    if clean.vehicle_profile is not None:
        clean.vehicle_profile.plate = mask_plate(clean.vehicle_profile.plate)
    for sig_summary in clean.signals:
        if isinstance(sig_summary.metadata, dict) and "plate" in sig_summary.metadata:
            sig_summary.metadata = {k: v for k, v in sig_summary.metadata.items() if k != "plate"}
    return clean.model_dump_json()


def _hydrate_event_for_user(
    row: RiskEventRecord,
    db: Session,
    user: AuthenticatedUser,
) -> RiskEvent:
    event = RiskEvent.model_validate_json(row.payload_json)
    evidence_rows = (
        db.query(EvidenceRecord)
        .filter(EvidenceRecord.event_id == row.event_id)
        .order_by(EvidenceRecord.created_at.asc())
        .all()
    )
    event.evidence = [
        Evidence(
            evidence_id=uuid.UUID(e.evidence_id),
            event_id=uuid.UUID(e.event_id),
            signal_id=uuid.UUID(e.signal_id) if e.signal_id else None,
            site_id=e.site_id,
            module=e.module,
            media_type=e.media_type,  # type: ignore[arg-type]
            bucket=e.bucket,
            object_key=e.object_key,
            content_type=e.content_type,
            size_bytes=e.size_bytes,
            sha256=e.sha256,
            expires_at=_ensure_utc(e.expires_at),
            created_at=_ensure_utc(e.created_at),
        )
        for e in evidence_rows
    ]

    settings = get_settings()
    allowed_plaintext_roles = ("traffic_officer", "rto_inspector", "supervisor")
    if user.role not in allowed_plaintext_roles and settings.mask_plates_for_readonly:
        # payload_json already stores the masked plate; do not expose plaintext to readonly/admin roles
        return event

    plaintext_plate = decrypt_plate(row.plate_ciphertext, row.plate_nonce, row.encryption_key_id)
    event.vehicle.plate = plaintext_plate
    event.vehicle.plate_masked = mask_plate(plaintext_plate)
    if event.vehicle_profile is not None:
        event.vehicle_profile.plate = plaintext_plate
    return event


def _is_flagged(event: RiskEvent, signals: List[ModuleSignal]) -> bool:
    if event.risk_level in ("medium", "high"):
        return True
    return any(s.finding.startswith("manual_plate_check") for s in signals)


def _assess_signals(
    signals: List[ModuleSignal],
    *,
    is_synthetic: bool = False,
) -> RiskEvent:
    engine = RiskAssessmentEngine(load_pilot_site_config())
    profile = None
    for sig in signals:
        if sig.plate and sig.plate != "UNREADABLE":
            profile = records_provider.lookup_by_plate(sig.plate)
            if profile is not None:
                break
    return engine.assess_pass(
        pass_id=signals[0].pass_id,
        site_id=signals[0].site_id,
        signals=signals,
        vehicle_profile=profile,
        is_synthetic=is_synthetic,
    )


def _persist_flagged_pass(
    db: Session,
    signals: List[ModuleSignal],
    risk_event: RiskEvent,
    *,
    is_synthetic: bool = False,
) -> RiskEvent:
    encrypted = encrypt_plate(risk_event.vehicle.plate)
    sanitized_json = _sanitized_payload_json(risk_event)
    applied_json = json.dumps(risk_event.applied_thresholds, default=str)

    existing_event = (
        db.query(RiskEventRecord)
        .filter(
            RiskEventRecord.site_id == risk_event.site_id,
            RiskEventRecord.pass_id == risk_event.pass_id,
        )
        .first()
    )

    if existing_event is not None:
        prev_level = existing_event.risk_level
        risk_event.event_id = uuid.UUID(existing_event.event_id)
        risk_event.status = existing_event.status  # type: ignore[assignment]
        existing_event.timestamp = risk_event.timestamp
        existing_event.plate_ciphertext = encrypted.ciphertext_b64
        existing_event.plate_nonce = encrypted.nonce_b64
        existing_event.encryption_key_id = encrypted.key_id
        existing_event.plate_hmac = encrypted.hmac_hex
        existing_event.hmac_key_id = encrypted.hmac_key_id
        existing_event.plate_confidence = risk_event.vehicle.plate_confidence
        existing_event.vehicle_category = risk_event.vehicle.category
        existing_event.risk_level = risk_event.risk_level
        existing_event.risk_score = risk_event.risk_score
        existing_event.overall_confidence = risk_event.overall_confidence
        existing_event.recommended_action = risk_event.recommended_action
        existing_event.ruleset_version = risk_event.ruleset_version
        existing_event.road_context_type = risk_event.road_context_type
        existing_event.reason_codes_json = json.dumps(risk_event.reason_codes)
        existing_event.missing_modules_json = json.dumps(risk_event.missing_modules)
        existing_event.applied_thresholds_json = applied_json
        existing_event.is_synthetic = existing_event.is_synthetic or is_synthetic
        existing_event.payload_json = _sanitized_payload_json(risk_event)

        if prev_level != risk_event.risk_level:
            bucket_date = _ensure_utc(risk_event.timestamp).date().isoformat()
            counter = db.get(SitePassCounterRecord, (risk_event.site_id, bucket_date))
            if counter is not None:
                if prev_level == "high" and counter.high_count > 0:
                    counter.high_count -= 1
                elif prev_level == "medium" and counter.medium_count > 0:
                    counter.medium_count -= 1
                elif prev_level == "low" and counter.low_count > 0:
                    counter.low_count -= 1
                if risk_event.risk_level == "high":
                    counter.high_count += 1
                elif risk_event.risk_level == "medium":
                    counter.medium_count += 1
                elif risk_event.risk_level == "low":
                    counter.low_count += 1
    else:
        db.add(
            RiskEventRecord(
                event_id=str(risk_event.event_id),
                pass_id=risk_event.pass_id,
                timestamp=risk_event.timestamp,
                site_id=risk_event.site_id,
                plate_ciphertext=encrypted.ciphertext_b64,
                plate_nonce=encrypted.nonce_b64,
                encryption_key_id=encrypted.key_id,
                plate_hmac=encrypted.hmac_hex,
                hmac_key_id=encrypted.hmac_key_id,
                plate_confidence=risk_event.vehicle.plate_confidence,
                vehicle_category=risk_event.vehicle.category,
                risk_level=risk_event.risk_level,
                risk_score=risk_event.risk_score,
                overall_confidence=risk_event.overall_confidence,
                requires_human_review=True,
                status=risk_event.status,
                recommended_action=risk_event.recommended_action,
                ruleset_version=risk_event.ruleset_version,
                road_context_type=risk_event.road_context_type,
                reason_codes_json=json.dumps(risk_event.reason_codes),
                missing_modules_json=json.dumps(risk_event.missing_modules),
                applied_thresholds_json=applied_json,
                is_synthetic=is_synthetic,
                payload_json=sanitized_json,
            )
        )
        _increment_site_counter(
            db,
            site_id=risk_event.site_id,
            timestamp=risk_event.timestamp,
            flagged=True,
            risk_level=risk_event.risk_level,
            risk_score=risk_event.risk_score,
        )

    db.flush()
    for sig in signals:
        if db.get(SignalRecord, str(sig.signal_id)) is None:
            meta_clean = {k: v for k, v in sig.metadata.items() if k != "plate"}
            db.add(
                SignalRecord(
                    signal_id=str(sig.signal_id),
                    event_id=str(risk_event.event_id),
                    pass_id=sig.pass_id,
                    captured_at=_ensure_utc(sig.captured_at or sig.timestamp),
                    received_at=_ensure_utc(sig.received_at or datetime.now(timezone.utc)),
                    site_id=sig.site_id,
                    sensor_id=sig.sensor_id,
                    module=sig.module,
                    finding=sig.finding,
                    score=sig.score,
                    confidence=sig.confidence,
                    plate_confidence=sig.plate_confidence,
                    vehicle_category=sig.vehicle_category,
                    evidence_uri=sig.evidence_uri,
                    metadata_json=json.dumps(meta_clean, default=str),
                )
            )
    db.commit()
    return risk_event


def _ingest_signal_for_pass(
    db: Session,
    signal: ModuleSignal,
    staging_buffer: PassStagingBuffer,
    *,
    is_synthetic: bool = False,
) -> tuple[RiskEvent, bool, str]:
    """Validate, stage, and either persist (flagged) or finalize counters (unflagged)."""
    engine = RiskAssessmentEngine(load_pilot_site_config())
    engine.validate_signal_supported(signal)

    now_utc = datetime.now(timezone.utc)
    if signal.received_at is None:
        signal = signal.model_copy(update={"received_at": now_utc})

    event_bus.publish_signal(signal)

    # Check if pass is already persisted (earlier signal already flagged this pass)
    existing_event = (
        db.query(RiskEventRecord)
        .filter(
            RiskEventRecord.site_id == signal.site_id,
            RiskEventRecord.pass_id == signal.pass_id,
        )
        .first()
    )
    if existing_event is not None:
        prior_rows = (
            db.query(SignalRecord)
            .filter(SignalRecord.event_id == existing_event.event_id)
            .order_by(SignalRecord.captured_at.asc())
            .all()
        )
        prior_signals: List[ModuleSignal] = []
        decrypted_plate = decrypt_plate(
            existing_event.plate_ciphertext,
            existing_event.plate_nonce,
            existing_event.encryption_key_id,
        )
        for r in prior_rows:
            meta_dict = json.loads(r.metadata_json or "{}")
            prior_signals.append(
                ModuleSignal(
                    signal_id=uuid.UUID(r.signal_id),
                    pass_id=r.pass_id,
                    captured_at=_ensure_utc(r.captured_at),
                    received_at=_ensure_utc(r.received_at),
                    site_id=r.site_id,
                    sensor_id=r.sensor_id,
                    module=r.module,  # type: ignore[arg-type]
                    finding=r.finding,
                    score=r.score,
                    confidence=r.confidence,
                    plate=decrypted_plate if r.module == "anpr" else None,
                    plate_confidence=r.plate_confidence,
                    vehicle_category=r.vehicle_category,
                    evidence_uri=r.evidence_uri,
                    model_version=meta_dict.get("model_version"),
                    metadata=meta_dict,
                )
            )
        combined = prior_signals + [signal]
        risk_event = _assess_signals(combined, is_synthetic=is_synthetic or existing_event.is_synthetic)
        persisted_event = _persist_flagged_pass(db, combined, risk_event, is_synthetic=is_synthetic)
        return persisted_event, True, "flagged_persisted"

    # Stage in Redis/Memory TTL buffer until all expected modules report or signal flags
    settings = get_settings()
    staged_signals = staging_buffer.stage_signal(signal, ttl_seconds=settings.staging_ttl_seconds)
    risk_event = _assess_signals(staged_signals, is_synthetic=is_synthetic)

    site_row = db.get(SiteRecord, signal.site_id) or _sync_pilot_site(db)
    expected_mods = set(_expected_modules_for_site(site_row))
    reported_mods = {s.module for s in staged_signals}
    pass_complete = expected_mods.issubset(reported_mods)

    if _is_flagged(risk_event, staged_signals):
        staging_buffer.pop_pass(signal.site_id, signal.pass_id)
        persisted_event = _persist_flagged_pass(
            db, staged_signals, risk_event, is_synthetic=is_synthetic
        )
        return persisted_event, True, "flagged_persisted"

    if pass_complete:
        staging_buffer.pop_pass(signal.site_id, signal.pass_id)
        _increment_site_counter(
            db,
            site_id=signal.site_id,
            timestamp=risk_event.timestamp,
            flagged=False,
            risk_level=risk_event.risk_level,
            risk_score=risk_event.risk_score,
        )
        db.commit()
        return risk_event, False, "completed_unflagged"

    return risk_event, False, "staged"


def flush_expired_passes(
    db: Session,
    staging_buffer: PassStagingBuffer,
    *,
    now_ts: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Finalize staged passes whose TTL expired, recording missing_modules."""
    expired = staging_buffer.collect_expired(now_ts=now_ts)
    results: List[Dict[str, Any]] = []
    for site_id, pass_id, signals in expired:
        risk_event = _assess_signals(signals, is_synthetic=False)
        flagged = _is_flagged(risk_event, signals)
        if flagged:
            persisted_event = _persist_flagged_pass(db, signals, risk_event, is_synthetic=False)
            results.append(
                {
                    "site_id": site_id,
                    "pass_id": pass_id,
                    "persisted": True,
                    "missing_modules": persisted_event.missing_modules,
                    "risk_level": persisted_event.risk_level,
                    "event_id": str(persisted_event.event_id),
                }
            )
        else:
            _increment_site_counter(
                db,
                site_id=site_id,
                timestamp=risk_event.timestamp,
                flagged=False,
                risk_level=risk_event.risk_level,
                risk_score=risk_event.risk_score,
            )
            db.commit()
            results.append(
                {
                    "site_id": site_id,
                    "pass_id": pass_id,
                    "persisted": False,
                    "missing_modules": risk_event.missing_modules,
                    "risk_level": risk_event.risk_level,
                    "event_id": None,
                }
            )
    return results


def seed_initial_pilot_data(db: Session, staging_buffer: PassStagingBuffer) -> int:
    """Seed flagged synthetic passes only when KRSIP_SEED_DEMO=true."""
    if db.query(RiskEventRecord).count() > 0:
        return 0
    _sync_pilot_site(db)
    samples = generate_synthetic_passes(count=12, seed=20261205)
    persisted_count = 0
    for sample in samples:
        preview = _assess_signals(sample.signals, is_synthetic=True)
        if not _is_flagged(preview, sample.signals):
            continue
        _persist_flagged_pass(db, sample.signals, preview, is_synthetic=True)
        persisted_count += 1
    return persisted_count


def _run_maintenance_cycle(
    db: Session,
    staging_buffer: PassStagingBuffer,
    object_storage: ObjectStorage,
    *,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Scheduled maintenance cycle: finalize expired staged passes & purge expired evidence."""
    cutoff = now or datetime.now(timezone.utc)
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=timezone.utc)
    flushed = flush_expired_passes(db, staging_buffer, now_ts=cutoff.timestamp())
    has_expired_evidence = (
        db.query(EvidenceRecord)
        .filter(EvidenceRecord.expires_at <= cutoff)
        .first()
        is not None
    )
    has_expired_idem = (
        db.query(IngestIdempotencyRecord)
        .filter(IngestIdempotencyRecord.expires_at <= cutoff)
        .first()
        is not None
    )
    purged = (
        purge_expired_evidence(db, object_storage, now=cutoff)
        if (has_expired_evidence or has_expired_idem)
        else {"purged_count": 0, "purged_idempotency_count": 0}
    )
    return {
        "flushed_count": len(flushed),
        "purged_count": purged["purged_count"],
        "purged_idempotency_count": purged.get("purged_idempotency_count", 0),
    }


def create_app() -> FastAPI:
    settings = get_settings()
    object_storage: ObjectStorage = create_object_storage(settings)
    staging_buffer: PassStagingBuffer = create_staging_buffer(settings)
    analysis_queue: AnalysisQueue = create_analysis_queue(settings)
    rate_limiter: SiteRateLimiter = create_rate_limiter(settings)
    anpr_service = ANPRService(records_provider=records_provider)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Fail fast if crypto keys, production auth guard, or production stub guard fail
        startup_settings = get_settings()
        db_mod.init_db(db_mod.engine)
        session_factory = SessionLocal if SessionLocal is not db_mod.SessionLocal else db_mod.SessionLocal
        with session_factory() as db:
            _sync_pilot_site(db)
            if startup_settings.seed_demo:
                seed_initial_pilot_data(db, staging_buffer)
        yield

    app = FastAPI(
        title="KRSIP - Kolkata Road Safety Intelligence Platform",
        version="0.4.0",
        description="Milestone 4 dashboard, review workflow, simulator, and reliable worker pre-screening API.",
        lifespan=lifespan,
    )
    app.state.object_storage = object_storage
    app.state.staging_buffer = staging_buffer
    app.state.analysis_queue = analysis_queue
    app.state.rate_limiter = rate_limiter

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Sensor-Key"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/v1/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    def health(db: Session = Depends(get_db)) -> Response:
        site_cfg = load_pilot_site_config()
        db_ok = False
        try:
            db.execute(text("SELECT 1"))
            db_ok = True
        except Exception:
            db_ok = False

        storage_ok = object_storage.health_check()
        staging_ok = staging_buffer.health_check()
        queue_ok = analysis_queue.health_check()
        all_ok = db_ok and storage_ok and staging_ok and queue_ok

        body = {
            "status": "ok" if all_ok else "degraded",
            "service": "krsip-api",
            "phase": site_cfg.site.active_phase,
            "site_id": site_cfg.site.site_id,
            "requires_human_review_locked": True,
            "checks": {
                "database": "ok" if db_ok else "error",
                "object_storage": "ok" if storage_ok else "error",
                "staging_buffer": "ok" if staging_ok else "error",
                "analysis_queue": "ok" if queue_ok else "error",
            },
        }
        return JSONResponse(status_code=200 if all_ok else 503, content=body)

    @app.post("/api/v1/auth/login", response_model=LoginResponse)
    def login(body: LoginRequest, db: Session = Depends(get_db)) -> LoginResponse:
        user = authenticate_pilot_user(body.username, body.password)
        if user is None:
            _record_audit(
                db,
                actor_id=body.username,
                actor_role="unknown",
                action="auth_login_failed",
                target_type="session",
                details={"reason": "invalid_credentials"},
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid username or password.",
            )
        token = create_access_token(user)
        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="auth_login_success",
            target_type="session",
            details={"badge_number": user.badge_number},
        )
        return LoginResponse(access_token=token, user=user)

    @app.get("/api/v1/auth/me", response_model=AuthenticatedUser)
    def me(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        return user

    @app.post("/signals", response_model=SignalIngestResponse, status_code=status.HTTP_201_CREATED)
    @app.post("/api/v1/signals", response_model=SignalIngestResponse, status_code=status.HTTP_201_CREATED)
    def ingest_signal(
        signal: ModuleSignal,
        sensor_key: str = Depends(verify_sensor_ingest_key),
        db: Session = Depends(get_db),
    ) -> SignalIngestResponse:
        site_row = db.get(SiteRecord, signal.site_id)
        stored_hashes: List[str] = []
        if site_row is not None:
            stored_hashes = json.loads(site_row.sensor_key_hashes_json or "[]")
        assert_site_sensor_authorized(signal.site_id, sensor_key, stored_hashes)

        try:
            risk_event, persisted, pass_status = _ingest_signal_for_pass(
                db, signal, staging_buffer
            )
        except UnsupportedModuleError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return SignalIngestResponse(
            signal_id=str(signal.signal_id),
            pass_id=signal.pass_id,
            persisted=persisted,
            pass_status=pass_status,
            risk_event=risk_event,
        )

    @app.get("/alerts", response_model=List[RiskEvent])
    @app.get("/api/v1/alerts", response_model=List[RiskEvent])
    def list_alerts(
        status_filter: Optional[str] = Query(default=None, alias="status"),
        risk_level: Optional[str] = Query(default=None),
        site_id: Optional[str] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> List[RiskEvent]:
        query = db.query(RiskEventRecord)
        if status_filter:
            if status_filter == "unreviewed":
                query = query.filter(RiskEventRecord.status.in_(["flagged", "pending_review", "pending"]))
            elif status_filter == "pending":
                query = query.filter(RiskEventRecord.status.in_(["pending", "pending_review"]))
            else:
                query = query.filter(RiskEventRecord.status == status_filter)
        if risk_level:
            query = query.filter(RiskEventRecord.risk_level == risk_level)
        if site_id:
            query = query.filter(RiskEventRecord.site_id == site_id)
        rows = (
            query.order_by(desc(RiskEventRecord.risk_score), desc(RiskEventRecord.timestamp))
            .limit(limit)
            .all()
        )
        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="alerts_queue_viewed",
            target_type="risk_event_list",
            details={"count": len(rows), "status_filter": status_filter, "risk_level": risk_level},
        )
        return [_hydrate_event_for_user(r, db, user) for r in rows]

    @app.get("/api/v1/alerts/{event_id}", response_model=AlertDetailResponse)
    def get_alert_detail(
        event_id: str,
        user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> AlertDetailResponse:
        row = db.get(RiskEventRecord, event_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Alert not found.")
        actions_rows = (
            db.query(OfficerActionRecord)
            .filter(OfficerActionRecord.event_id == event_id)
            .order_by(OfficerActionRecord.created_at.desc())
            .all()
        )
        actions = [
            OfficerAction(
                action_id=uuid.UUID(a.action_id),
                event_id=uuid.UUID(a.event_id),
                officer_id=a.officer_id,
                officer_role=a.officer_role,  # type: ignore[arg-type]
                decision=a.decision,  # type: ignore[arg-type]
                note=a.note,
                inspection_outcome=a.inspection_outcome,
                created_at=a.created_at,
            )
            for a in actions_rows
        ]
        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="alert_detail_viewed",
            target_type="risk_event",
            target_id=event_id,
        )
        alert = _hydrate_event_for_user(row, db, user)
        return AlertDetailResponse(alert=alert, actions=actions)

    @app.post("/api/v1/alerts/{event_id}/action", response_model=ActionSubmitResponse)
    def submit_officer_action(
        event_id: str,
        body: OfficerActionRequest,
        user: AuthenticatedUser = Depends(
            require_roles("traffic_officer", "rto_inspector", "supervisor")
        ),
        db: Session = Depends(get_db),
    ) -> ActionSubmitResponse:
        row = db.get(RiskEventRecord, event_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Alert not found.")

        alert = _hydrate_event_for_user(row, db, user)
        if body.decision == "pending_review":
            if row.status in ("confirmed", "dismissed"):
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=f"Cannot move alert from '{row.status}' back to 'pending_review'.",
                )
            alert.status = "pending_review"
            row.status = "pending_review"
            row.payload_json = _sanitized_payload_json(alert)
        elif body.decision in ("confirmed", "dismissed"):
            alert.status = body.decision
            row.status = body.decision
            row.payload_json = _sanitized_payload_json(alert)

        action = OfficerAction(
            event_id=uuid.UUID(event_id),
            officer_id=user.user_id,
            officer_role=user.role,
            decision=body.decision,
            note=body.note,
            inspection_outcome=body.inspection_outcome,
        )
        db.add(
            OfficerActionRecord(
                action_id=str(action.action_id),
                event_id=event_id,
                officer_id=action.officer_id,
                officer_role=action.officer_role,
                decision=action.decision,
                note=action.note,
                inspection_outcome=action.inspection_outcome,
                created_at=action.created_at,
            )
        )
        db.commit()

        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action=f"officer_{body.decision}",
            target_type="risk_event",
            target_id=event_id,
            details={"note": body.note, "inspection_outcome": body.inspection_outcome},
        )

        resqroute_hook: Optional[ResQRouteEventHook] = None
        if body.decision == "confirmed" and alert.risk_level == "high":
            site_cfg = load_pilot_site_config()
            resqroute_hook = ResQRouteEventHook(
                event_id=alert.event_id,
                site_id=alert.site_id,
                corridor=site_cfg.site.corridor,
                risk_level=alert.risk_level,
                risk_score=alert.risk_score,
                vehicle_category=alert.vehicle.category,
                recommended_action=alert.recommended_action,
                confirmed_by_officer=user.user_id,
                timestamp=datetime.now(timezone.utc),
            )

        return ActionSubmitResponse(alert=alert, action=action, resqroute_hook=resqroute_hook)

    @app.get("/api/v1/sites")
    def get_sites(
        user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> List[Dict[str, Any]]:
        sites = db.query(SiteRecord).all()
        if not sites:
            sites = [_sync_pilot_site(db)]
        out: List[Dict[str, Any]] = []
        for s in sites:
            events = db.query(RiskEventRecord).filter(RiskEventRecord.site_id == s.site_id).all()
            counters = (
                db.query(SitePassCounterRecord)
                .filter(SitePassCounterRecord.site_id == s.site_id)
                .all()
            )
            out.append(
                {
                    "site_id": s.site_id,
                    "name": s.name,
                    "corridor": s.corridor,
                    "latitude": s.latitude,
                    "longitude": s.longitude,
                    "protected_segment": s.protected_segment,
                    "active_phase": s.active_phase,
                    "sensors": json.loads(s.sensor_inventory_json or "{}"),
                    "road_context": json.loads(s.road_context_json or "{}"),
                    "body_zones": json.loads(
                        s.body_zones_json
                        or '["engine_area", "cargo_area", "tyres", "brake_hub", "exhaust"]'
                    ),
                    "homography_calibration": (
                        json.loads(s.homography_matrix_json)
                        if s.homography_matrix_json
                        else None
                    ),
                    "total_passes": sum(c.total_screened for c in counters),
                    "unflagged_passes": sum(c.unflagged_count for c in counters),
                    "flagged_passes": len(events),
                    "high_risk_count": sum(1 for e in events if e.risk_level == "high"),
                    "medium_risk_count": sum(1 for e in events if e.risk_level == "medium"),
                    "pending_count": sum(
                        1 for e in events if e.status in ("flagged", "pending_review", "pending")
                    ),
                }
            )
        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="sites_viewed",
            target_type="site_list",
            details={"site_count": len(out)},
        )
        return out

    @app.get("/api/v1/evidence/{evidence_id}/content")
    def get_evidence_content(
        evidence_id: str,
        user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> Response:
        row = db.get(EvidenceRecord, evidence_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Evidence artifact not found.")
        now_utc = datetime.now(timezone.utc)
        expires_at = _ensure_utc(row.expires_at)
        if expires_at <= now_utc:
            raise HTTPException(
                status_code=status.HTTP_410_GONE,
                detail="Evidence artifact expired under retention policy.",
            )
        try:
            raw = object_storage.get_bytes(row.object_key)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Evidence object missing from storage.") from exc

        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="evidence_viewed",
            target_type="evidence",
            target_id=evidence_id,
            details={
                "event_id": row.event_id,
                "site_id": row.site_id,
                "media_type": row.media_type,
                "expires_at": expires_at.isoformat(),
            },
        )
        return Response(
            content=raw,
            media_type=row.content_type,
            headers={
                "X-Content-Type-Options": "nosniff",
                "X-Evidence-Expires-At": expires_at.isoformat(),
                "Cache-Control": "no-store",
            },
        )

    @app.get("/api/v1/analytics/pass-counters")
    def get_pass_counter_analytics(
        user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        hourly_rows = (
            db.query(SiteHourlyCounterRecord)
            .order_by(SiteHourlyCounterRecord.bucket_hour.asc(), SiteHourlyCounterRecord.site_id.asc())
            .all()
        )
        daily_rows = db.query(SitePassCounterRecord).all()

        site_totals: Dict[str, Dict[str, Any]] = {}
        for d in daily_rows:
            entry = site_totals.setdefault(
                d.site_id,
                {"site_id": d.site_id, "total_screened": 0, "flagged_count": 0, "unflagged_count": 0},
            )
            entry["total_screened"] += d.total_screened
            entry["flagged_count"] += d.flagged_count
            entry["unflagged_count"] += d.unflagged_count

        score_bins = [
            {"bucket": "0.0-0.2", "count": sum(h.score_00_02_count for h in hourly_rows)},
            {"bucket": "0.2-0.4", "count": sum(h.score_02_04_count for h in hourly_rows)},
            {"bucket": "0.4-0.6", "count": sum(h.score_04_06_count for h in hourly_rows)},
            {"bucket": "0.6-0.8", "count": sum(h.score_06_08_count for h in hourly_rows)},
            {"bucket": "0.8-1.0", "count": sum(h.score_08_10_count for h in hourly_rows)},
        ]
        passes_per_site_hour = [
            {
                "site_id": h.site_id,
                "bucket_hour": h.bucket_hour,
                "total_screened": h.total_screened,
                "flagged_count": h.flagged_count,
                "unflagged_count": h.unflagged_count,
            }
            for h in hourly_rows
        ]
        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="analytics_counters_viewed",
            target_type="site_pass_counters",
            details={"hour_buckets": len(passes_per_site_hour)},
        )
        return {
            "passes_per_site": list(site_totals.values()),
            "passes_per_site_hour": passes_per_site_hour,
            "score_distribution": score_bins,
        }

    @app.get("/api/v1/eval/summary")
    def get_eval_summary(
        _user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        events = db.query(RiskEventRecord).all()
        confirmed = sum(1 for e in events if e.status == "confirmed")
        dismissed = sum(1 for e in events if e.status == "dismissed")
        flagged = sum(1 for e in events if e.status == "flagged")
        pending_review = sum(1 for e in events if e.status == "pending_review")
        pending = sum(1 for e in events if e.status in ("flagged", "pending_review", "pending"))
        reviewed = confirmed + dismissed
        live_precision_proxy = round(confirmed / reviewed, 4) if reviewed > 0 else None

        report_json_path = Path("eval/reports/phase1_baseline_metrics.json")
        baseline_report = None
        if report_json_path.exists():
            baseline_report = json.loads(report_json_path.read_text(encoding="utf-8"))

        return {
            "total_alerts": len(events),
            "flagged": flagged,
            "pending_review": pending_review,
            "pending": pending,
            "confirmed": confirmed,
            "dismissed": dismissed,
            "live_precision_proxy": live_precision_proxy,
            "baseline_eval_report": baseline_report,
        }

    @app.get("/api/v1/audit-logs", response_model=List[AuditLogEntry])
    def list_audit_logs(
        limit: int = Query(default=50, ge=1, le=200),
        _user: AuthenticatedUser = Depends(require_roles("supervisor", "auditor")),
        db: Session = Depends(get_db),
    ) -> List[AuditLogEntry]:
        rows = db.query(AuditLogRecord).order_by(AuditLogRecord.id.desc()).limit(limit).all()
        return [
            AuditLogEntry(
                audit_id=uuid.UUID(r.audit_id),
                actor_id=r.actor_id,
                actor_role=r.actor_role,
                action=r.action,
                target_type=r.target_type,
                target_id=r.target_id,
                details=json.loads(r.details_json or "{}"),
                hmac_signature=r.hmac_signature,
                created_at=r.created_at,
            )
            for r in rows
        ]

    @app.post("/api/v1/admin/purge-expired")
    def trigger_evidence_purge(
        user: AuthenticatedUser = Depends(require_roles("admin")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        return purge_expired_evidence(
            db,
            object_storage,
            actor_id=user.user_id,
            actor_role=user.role,
        )

    @app.post("/api/v1/admin/flush-staged")
    def trigger_flush_staged(
        _user: AuthenticatedUser = Depends(require_roles("admin")),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        flushed = flush_expired_passes(db, staging_buffer)
        return {"flushed_count": len(flushed), "passes": flushed}

    @app.get("/api/v1/admin/dlq")
    def list_worker_dlq(
        limit: int = Query(default=50, ge=1, le=200),
        _user: AuthenticatedUser = Depends(require_roles("admin")),
    ) -> List[Dict[str, Any]]:
        jobs = analysis_queue.list_dlq(limit=limit)
        return [
            {
                "job_id": j.job_id,
                "pass_id": j.pass_id,
                "site_id": j.site_id,
                "sensor_id": j.sensor_id,
                "media_kind": j.media_kind,
                "attempt": j.attempt,
                "last_error": j.last_error,
                "enqueued_at": j.enqueued_at.isoformat(),
            }
            for j in jobs
        ]

    @app.post("/api/v1/demo/simulate-pass", response_model=RiskEvent)
    def simulate_pilot_pass(
        scenario_index: Optional[int] = Query(default=None, ge=0, le=59),
        user: AuthenticatedUser = Depends(
            require_roles("traffic_officer", "rto_inspector", "supervisor")
        ),
        db: Session = Depends(get_db),
    ) -> RiskEvent:
        if settings.env.lower() == "production":
            raise HTTPException(status_code=403, detail="Simulation disabled in production.")
        samples = generate_synthetic_passes(count=60, seed=20261205)
        flagged_samples = [
            s for s in samples if _is_flagged(_assess_signals(s.signals, is_synthetic=True), s.signals)
        ] or samples
        idx = (
            scenario_index % len(flagged_samples)
            if scenario_index is not None
            else (db.query(RiskEventRecord).count() % len(flagged_samples))
        )
        chosen = flagged_samples[idx]
        unique_pass_id = f"{chosen.pass_id}-LIVE-{uuid.uuid4().hex[:6].upper()}"
        latest_event: Optional[RiskEvent] = None
        for sig in chosen.signals:
            sig_copy = sig.model_copy(
                update={
                    "signal_id": uuid.uuid4(),
                    "pass_id": unique_pass_id,
                    "timestamp": datetime.now(timezone.utc),
                    "captured_at": datetime.now(timezone.utc),
                }
            )
            latest_event, _persisted, _status = _ingest_signal_for_pass(
                db, sig_copy, staging_buffer, is_synthetic=True
            )
        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="demo_pass_simulated",
            target_type="risk_event",
            target_id=str(latest_event.event_id) if latest_event else None,
            details={"scenario": chosen.scenario, "condition": chosen.condition},
        )
        assert latest_event is not None
        return latest_event

    @app.post("/api/v1/demo/simulate-traffic")
    def simulate_four_site_traffic(
        user: AuthenticatedUser = Depends(
            require_roles("traffic_officer", "rto_inspector", "supervisor")
        ),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        if settings.env.lower() == "production" or settings.worker_mode != "stub":
            raise HTTPException(
                status_code=403,
                detail="Synthetic traffic simulation is disabled in production.",
            )
        from services.worker.consumer import AnalysisWorkerConsumer
        from tools.simulate_traffic import (
            SCRIPTED_FOUR_SITE_TRAFFIC,
            render_synthetic_evidence_frame,
        )

        tag = uuid.uuid4().hex[:6].upper()
        now_ref = datetime.now(timezone.utc).replace(minute=15, second=0, microsecond=0)
        site_cfg = load_pilot_site_config()
        ttl_expires_at = datetime.now(timezone.utc) + timedelta(days=site_cfg.retention.media_ttl_days)
        session_factory = SessionLocal if SessionLocal is not db_mod.SessionLocal else db_mod.SessionLocal

        submitted_passes: List[Dict[str, Any]] = []
        for idx, vehicle in enumerate(SCRIPTED_FOUR_SITE_TRAFFIC):
            raw_bytes, mime, _fname = render_synthetic_evidence_frame(vehicle)
            pass_id = f"PASS-SIM-{tag}-{idx + 1:02d}"
            captured_at = now_ref + timedelta(hours=vehicle.hour_offset, minutes=idx * 3)
            sanitized = inspect_and_sanitize_upload(
                media_kind=vehicle.media_kind,  # type: ignore[arg-type]
                raw_bytes=raw_bytes,
                declared_content_type=mime,
                settings=settings,
            )
            meta: Dict[str, Any] = {
                "simulate_risk": vehicle.simulate_risk,
                "simulate_unreadable": vehicle.simulate_unreadable,
                "plate": vehicle.plate,
                "vehicle_category": vehicle.vehicle_category,
                "simulator_description": vehicle.description,
                "incomplete_only": vehicle.incomplete_only,
            }
            if vehicle.measured_gvw_kg is not None and not vehicle.incomplete_only:
                meta["measured_gvw_kg"] = vehicle.measured_gvw_kg

            job_id = str(uuid.uuid4())
            idem_key = f"sim-ui-{tag}-{idx + 1:02d}"
            enc_b64, nonce_b64, meta_b64, meta_nonce_b64, key_id = encrypt_job_payload(
                job_id,
                sanitized.raw_bytes,
                metadata=meta,
                settings=settings,
            )
            queued_job = QueuedAnalysisJob(
                job_id=job_id,
                pass_id=pass_id,
                site_id=vehicle.site_id,
                sensor_id=vehicle.sensor_id,
                media_kind=sanitized.media_kind,
                canonical_mime=sanitized.canonical_mime,
                safe_extension=sanitized.safe_extension,
                sha256=sanitized.sha256,
                size_bytes=sanitized.size_bytes,
                captured_at=captured_at,
                is_synthetic=True,
                idempotency_key=idem_key,
                encrypted_metadata_b64=meta_b64,
                metadata_nonce_b64=meta_nonce_b64,
                encrypted_payload_b64=enc_b64,
                payload_nonce_b64=nonce_b64,
                payload_key_id=key_id,
            )
            db.add(
                IngestIdempotencyRecord(
                    site_id=vehicle.site_id,
                    idempotency_key=idem_key,
                    request_sha256=sanitized.sha256,
                    pass_id=pass_id,
                    media_kind=sanitized.media_kind,
                    status_code=202,
                    response_json=UploadIngestResponse(
                        job_id=job_id,
                        pass_id=pass_id,
                        site_id=vehicle.site_id,
                        media_kind=sanitized.media_kind,
                        canonical_mime=sanitized.canonical_mime,
                        sha256=sanitized.sha256,
                        size_bytes=sanitized.size_bytes,
                        idempotency_key=idem_key,
                        status="queued",
                        is_synthetic=True,
                    ).model_dump_json(),
                    expires_at=ttl_expires_at,
                )
            )
            db.commit()
            analysis_queue.enqueue(queued_job)
            submitted_passes.append({"pass_id": pass_id, "site_id": vehicle.site_id})

        consumer = AnalysisWorkerConsumer(
            queue=analysis_queue,
            session_factory=session_factory,
            staging_buffer=staging_buffer,
            object_storage=object_storage,
            ingest_signal_fn=lambda db_s, sig, sb, is_syn: _ingest_signal_for_pass(
                db_s, sig, sb, is_synthetic=is_syn
            ),
        )
        drained = consumer.drain_available(max_jobs=len(SCRIPTED_FOUR_SITE_TRAFFIC) + 5)
        flushed = flush_expired_passes(
            db, staging_buffer, now_ts=datetime.now(timezone.utc).timestamp() + 3600
        )
        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="demo_four_site_traffic_simulated",
            target_type="simulation_batch",
            target_id=tag,
            details={"submitted": len(submitted_passes), "processed": len(drained)},
        )
        return {
            "batch_tag": tag,
            "sites_covered": sorted({p["site_id"] for p in submitted_passes}),
            "submitted_count": len(submitted_passes),
            "processed_count": len(drained),
            "flushed_unflagged_or_incomplete": len(flushed),
        }

    @app.post("/api/v1/anpr/screen-image", response_model=WebcamScreenResponse)
    def screen_camera_image(
        body: WebcamScreenRequest,
        user: AuthenticatedUser = Depends(
            require_roles("traffic_officer", "rto_inspector", "supervisor")
        ),
        db: Session = Depends(get_db),
    ) -> WebcamScreenResponse:
        raw_b64 = body.image_base64.split(",", 1)[-1].strip()
        try:
            img_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc

        sanitized_cam = inspect_and_sanitize_upload(
            media_kind="image",
            raw_bytes=img_bytes,
            settings=get_settings(),
        )
        arr = np.frombuffer(sanitized_cam.raw_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            raise HTTPException(status_code=400, detail="Could not decode image frame.")

        h, w = frame.shape[:2]
        site_cfg = load_pilot_site_config()
        pass_id = f"PASS-CAM-{uuid.uuid4().hex[:8].upper()}"

        anpr_sig, profile = anpr_service.screen_frame(
            pass_id=pass_id,
            site_id=site_cfg.site.site_id,
            sensor_id=site_cfg.sensors.anpr_camera_id,
            frame=frame,
            ocr_full_frame_fallback=body.ocr_full_frame_fallback,
        )

        load_sig: Optional[ModuleSignal] = None
        thermal_sig: Optional[ModuleSignal] = None
        risk_event: Optional[RiskEvent] = None
        persisted = False

        if body.measured_gvw_kg is not None:
            load_sig = LoadVerificationService(site_cfg.thresholds.load).evaluate_load(
                pass_id=pass_id,
                site_id=site_cfg.site.site_id,
                sensor_id=site_cfg.sensors.wim_sensor_id,
                measured_gvw_kg=body.measured_gvw_kg,
                permitted_gvw_kg=profile.permitted_gvw_kg if profile else None,
                speed_kmh=body.speed_kmh,
                plate=anpr_sig.plate,
            )

        if body.left_wheel_temp_c is not None and body.right_wheel_temp_c is not None:
            thermal_sig = ThermalScreeningService(site_cfg.thresholds.thermal).evaluate_thermal_wheel(
                pass_id=pass_id,
                site_id=site_cfg.site.site_id,
                sensor_id=site_cfg.sensors.thermal_camera_id,
                left_wheel_temps_c=[body.left_wheel_temp_c],
                right_wheel_temps_c=[body.right_wheel_temp_c],
                ambient_temp_c=body.ambient_temp_c,
                recent_braking=body.recent_braking,
                plate=anpr_sig.plate,
            )

        if body.submit_pass:
            batch = [s for s in (anpr_sig, load_sig, thermal_sig) if s is not None]
            for sig in batch:
                risk_event, persisted, _ = _ingest_signal_for_pass(db, sig, staging_buffer)

            # Flagged-only evidence storage in MinIO/ObjectStorage
            if persisted and risk_event is not None:
                object_key = f"{site_cfg.site.site_id}/{pass_id}/anpr_crop_{uuid.uuid4().hex[:8]}.jpg"
                stored = object_storage.put_bytes(
                    object_key=object_key,
                    data=img_bytes,
                    content_type="image/jpeg",
                )
                expires_at = datetime.now(timezone.utc) + timedelta(
                    days=site_cfg.retention.media_ttl_days
                )
                ev_id = uuid.uuid4()
                db.add(
                    EvidenceRecord(
                        evidence_id=str(ev_id),
                        event_id=str(risk_event.event_id),
                        signal_id=str(anpr_sig.signal_id),
                        site_id=site_cfg.site.site_id,
                        module="anpr",
                        media_type="anpr_crop",
                        bucket=stored.bucket,
                        object_key=stored.object_key,
                        content_type=stored.content_type,
                        size_bytes=stored.size_bytes,
                        sha256=stored.sha256,
                        expires_at=expires_at,
                    )
                )
                ev_model = Evidence(
                    evidence_id=ev_id,
                    event_id=risk_event.event_id,
                    signal_id=anpr_sig.signal_id,
                    site_id=site_cfg.site.site_id,
                    module="anpr",
                    media_type="anpr_crop",
                    bucket=stored.bucket,
                    object_key=stored.object_key,
                    content_type=stored.content_type,
                    size_bytes=stored.size_bytes,
                    sha256=stored.sha256,
                    expires_at=expires_at,
                )
                risk_event.evidence = [ev_model]
                db.commit()

        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="webcam_anpr_screened",
            target_type="pass",
            target_id=pass_id,
            details={
                "plate_masked": mask_plate(anpr_sig.plate or ""),
                "finding": anpr_sig.finding,
                "submitted": body.submit_pass,
                "persisted": persisted,
            },
        )

        return WebcamScreenResponse(
            pass_id=pass_id,
            image_width=w,
            image_height=h,
            anpr_signal=anpr_sig,
            load_signal=load_sig,
            thermal_signal=thermal_sig,
            risk_event=risk_event,
            persisted=persisted,
        )

    @app.get("/api/v1/ingest/jobs/{job_id}")
    def get_ingest_job_status(
        job_id: str,
        _user: AuthenticatedUser = Depends(get_current_user),
    ) -> Dict[str, Any]:
        st = analysis_queue.get_job_status(job_id)
        if st is None:
            raise HTTPException(status_code=404, detail="Analysis job not found.")
        return st

    @app.post(
        "/api/v1/ingest/upload",
        response_model=UploadIngestResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def ingest_media_upload(
        file: UploadFile = File(...),
        media_kind: MediaKind = Form(...),
        site_id: str = Form(..., min_length=2, max_length=64),
        sensor_id: str = Form(..., min_length=2, max_length=64),
        pass_id: Optional[str] = Form(default=None),
        is_synthetic: bool = Form(default=False),
        captured_at: Optional[datetime] = Form(default=None),
        metadata_json: str = Form(default="{}"),
        idempotency_key: Optional[str] = Header(default=None, alias="Idempotency-Key"),
        sensor_key: str = Depends(verify_sensor_ingest_key),
        db: Session = Depends(get_db),
    ) -> UploadIngestResponse:
        # Never trust or persist file.filename; validate site sensor auth & rate limits first.
        try:
            site_row = db.get(SiteRecord, site_id)
            stored_hashes: List[str] = []
            if site_row is not None:
                stored_hashes = json.loads(site_row.sensor_key_hashes_json or "[]")
            assert_site_sensor_authorized(site_id, sensor_key, stored_hashes)

            current_settings = get_settings()
            rl = rate_limiter.check_and_consume(
                site_id,
                limit=current_settings.ingest_rate_limit_per_site,
                window_seconds=current_settings.ingest_rate_limit_window_seconds,
            )
            if not rl.allowed:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Upload rate limit exceeded for site '{site_id}'.",
                    headers={"Retry-After": str(rl.retry_after_seconds)},
                )

            idem_clean = (idempotency_key or "").strip()
            if len(idem_clean) < 4 or len(idem_clean) > 128:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Idempotency-Key header (4-128 characters) is required.",
                )

            try:
                meta_dict = json.loads(metadata_json or "{}")
                if not isinstance(meta_dict, dict):
                    raise ValueError("metadata_json must decode to a JSON object.")
            except Exception as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid metadata_json payload: {exc}",
                ) from exc

            # Stream into memory-only buffer capped by media_kind limit
            limit = max_bytes_for_kind(media_kind, settings=current_settings)
            chunks: List[bytes] = []
            total_read = 0
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > limit:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Upload exceeds maximum allowed size for '{media_kind}' ({limit} bytes).",
                    )
                chunks.append(chunk)
            raw_bytes = b"".join(chunks)
        finally:
            # Close and delete any Starlette SpooledTemporaryFile immediately
            await file.close()

        sanitized = inspect_and_sanitize_upload(
            media_kind=media_kind,
            raw_bytes=raw_bytes,
            declared_content_type=file.content_type,
            settings=current_settings,
        )

        request_fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "sha256": sanitized.sha256,
                    "media_kind": sanitized.media_kind,
                    "sensor_id": sensor_id,
                    "pass_id": pass_id or "",
                    "is_synthetic": is_synthetic,
                    "metadata": meta_dict,
                },
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()

        now_utc = datetime.now(timezone.utc)
        existing_idem = (
            db.query(IngestIdempotencyRecord)
            .filter(
                IngestIdempotencyRecord.site_id == site_id,
                IngestIdempotencyRecord.idempotency_key == idem_clean,
            )
            .first()
        )
        if existing_idem is not None:
            if _ensure_utc(existing_idem.expires_at) <= now_utc:
                db.delete(existing_idem)
                db.commit()
            else:
                if existing_idem.request_sha256 != request_fingerprint:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail="Idempotency-Key reused with different upload payload.",
                    )
                cached = UploadIngestResponse.model_validate_json(existing_idem.response_json)
                cached.replayed = True
                return cached

        resolved_pass_id = (
            pass_id
            or f"PASS-ING-{hashlib.sha256(f'{site_id}:{idem_clean}'.encode('utf-8')).hexdigest()[:10].upper()}"
        )

        # Enqueue encrypted analysis job off the request path for async worker consumption
        site_cfg = load_pilot_site_config()
        ttl_expires_at = now_utc + timedelta(days=site_cfg.retention.media_ttl_days)
        job_id = str(uuid.uuid4())
        enc_b64, nonce_b64, meta_b64, meta_nonce_b64, key_id = encrypt_job_payload(
            job_id,
            sanitized.raw_bytes,
            metadata=meta_dict,
            settings=current_settings,
        )
        queued_job = QueuedAnalysisJob(
            job_id=job_id,
            pass_id=resolved_pass_id,
            site_id=site_id,
            sensor_id=sensor_id,
            media_kind=sanitized.media_kind,
            canonical_mime=sanitized.canonical_mime,
            safe_extension=sanitized.safe_extension,
            sha256=sanitized.sha256,
            size_bytes=sanitized.size_bytes,
            captured_at=_ensure_utc(captured_at or now_utc),
            is_synthetic=is_synthetic,
            idempotency_key=idem_clean,
            encrypted_metadata_b64=meta_b64,
            metadata_nonce_b64=meta_nonce_b64,
            encrypted_payload_b64=enc_b64,
            payload_nonce_b64=nonce_b64,
            payload_key_id=key_id,
        )
        try:
            analysis_queue.enqueue(queued_job)
        except JobTooLargeError as exc:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=str(exc),
            ) from exc

        response_obj = UploadIngestResponse(
            job_id=job_id,
            pass_id=resolved_pass_id,
            site_id=site_id,
            media_kind=sanitized.media_kind,
            canonical_mime=sanitized.canonical_mime,
            sha256=sanitized.sha256,
            size_bytes=sanitized.size_bytes,
            idempotency_key=idem_clean,
            replayed=False,
            persisted=False,
            pass_status="queued",
            status="queued",
            is_synthetic=is_synthetic,
            signal_ids=[],
            modules=[],
            risk_event=None,
        )

        try:
            db.add(
                IngestIdempotencyRecord(
                    site_id=site_id,
                    idempotency_key=idem_clean,
                    request_sha256=request_fingerprint,
                    pass_id=resolved_pass_id,
                    media_kind=sanitized.media_kind,
                    status_code=202,
                    response_json=response_obj.model_dump_json(),
                    expires_at=ttl_expires_at,
                )
            )
            db.commit()
        except IntegrityError:
            db.rollback()
            concurrent = (
                db.query(IngestIdempotencyRecord)
                .filter(
                    IngestIdempotencyRecord.site_id == site_id,
                    IngestIdempotencyRecord.idempotency_key == idem_clean,
                )
                .one()
            )
            if concurrent.request_sha256 != request_fingerprint:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Idempotency-Key reused with different upload payload.",
                )
            cached = UploadIngestResponse.model_validate_json(concurrent.response_json)
            cached.replayed = True
            return cached

        _record_audit(
            db,
            actor_id=f"sensor:{sensor_id}",
            actor_role="sensor",
            action="media_ingest_queued",
            target_type="pass",
            target_id=resolved_pass_id,
            details={
                "job_id": job_id,
                "media_kind": sanitized.media_kind,
                "sha256": sanitized.sha256,
                "size_bytes": sanitized.size_bytes,
                "is_synthetic": is_synthetic,
            },
        )
        return response_obj

    return app


app = create_app()
