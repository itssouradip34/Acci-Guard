"""KRSIP FastAPI Application (Phase 0 & Phase 1).

Provides authenticated alert review endpoints, sensor signal ingestion,
officer feedback logging, tamper-evident audit logs, and site telemetry.
"""

import base64
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import desc
from sqlalchemy.orm import Session

from data.synthetic.generator import generate_synthetic_passes
from services.anpr.detector import ANPRService
from services.common.config import get_settings, load_pilot_site_config
from services.common.database import (
    AuditLogRecord,
    OfficerActionRecord,
    RiskEventRecord,
    SessionLocal,
    SignalRecord,
    get_db,
    init_db,
)
from services.common.event_bus import MemoryEventBus
from services.common.records_provider import MockVehicleRecordsProvider
from services.common.schemas import (
    AuditLogEntry,
    ModuleSignal,
    OfficerAction,
    OfficerActionRequest,
    ResQRouteEventHook,
    RiskEvent,
)
from services.common.security import (
    AuthenticatedUser,
    authenticate_pilot_user,
    create_access_token,
    get_current_user,
    mask_plate,
    require_roles,
    sign_audit_payload,
    verify_sensor_ingest_key,
)
from services.risk_engine.engine import RiskAssessmentEngine, UnsupportedModuleError
from services.vehicle_health.load.checker import LoadVerificationService
from services.vehicle_health.thermal.screener import ThermalScreeningService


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


event_bus = MemoryEventBus()
records_provider = MockVehicleRecordsProvider()
anpr_service = ANPRService(records_provider=records_provider)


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


def _ensure_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _persist_and_assess_signal(db: Session, signal: ModuleSignal) -> RiskEvent:
    engine = RiskAssessmentEngine(load_pilot_site_config())
    engine.validate_signal_supported(signal)

    event_bus.publish_signal(signal)

    existing_sig = db.get(SignalRecord, str(signal.signal_id))
    if existing_sig is None:
        sig_row = SignalRecord(
            signal_id=str(signal.signal_id),
            pass_id=signal.pass_id,
            timestamp=signal.timestamp,
            site_id=signal.site_id,
            sensor_id=signal.sensor_id,
            module=signal.module,
            finding=signal.finding,
            score=signal.score,
            confidence=signal.confidence,
            plate=signal.plate,
            plate_confidence=signal.plate_confidence,
            vehicle_category=signal.vehicle_category,
            evidence_uri=signal.evidence_uri,
            metadata_json=json.dumps(signal.metadata, default=str),
        )
        db.add(sig_row)
        db.commit()

    rows = (
        db.query(SignalRecord)
        .filter(SignalRecord.pass_id == signal.pass_id)
        .order_by(SignalRecord.timestamp.asc())
        .all()
    )
    pass_signals = [
        ModuleSignal(
            signal_id=uuid.UUID(r.signal_id),
            pass_id=r.pass_id,
            timestamp=_ensure_utc(r.timestamp),
            site_id=r.site_id,
            sensor_id=r.sensor_id,
            module=r.module,  # type: ignore[arg-type]
            finding=r.finding,
            score=r.score,
            confidence=r.confidence,
            plate=r.plate,
            plate_confidence=r.plate_confidence,
            vehicle_category=r.vehicle_category,
            evidence_uri=r.evidence_uri,
            metadata=json.loads(r.metadata_json or "{}"),
        )
        for r in rows
    ]

    profile = None
    for s in pass_signals:
        if s.plate and s.plate != "UNREADABLE":
            profile = records_provider.lookup_by_plate(s.plate)
            if profile is not None:
                break

    risk_event = engine.assess_pass(
        pass_id=signal.pass_id,
        site_id=signal.site_id,
        signals=pass_signals,
        vehicle_profile=profile,
    )

    existing_event = (
        db.query(RiskEventRecord)
        .filter(RiskEventRecord.pass_id == signal.pass_id)
        .first()
    )
    if existing_event is not None:
        risk_event.event_id = uuid.UUID(existing_event.event_id)
        risk_event.status = existing_event.status  # type: ignore[assignment]
        existing_event.timestamp = risk_event.timestamp
        existing_event.plate = risk_event.vehicle.plate
        existing_event.plate_confidence = risk_event.vehicle.plate_confidence
        existing_event.vehicle_category = risk_event.vehicle.category
        existing_event.risk_level = risk_event.risk_level
        existing_event.risk_score = risk_event.risk_score
        existing_event.overall_confidence = risk_event.overall_confidence
        existing_event.recommended_action = risk_event.recommended_action
        existing_event.payload_json = risk_event.model_dump_json()
    else:
        db.add(
            RiskEventRecord(
                event_id=str(risk_event.event_id),
                pass_id=risk_event.pass_id,
                timestamp=risk_event.timestamp,
                site_id=risk_event.site_id,
                plate=risk_event.vehicle.plate,
                plate_confidence=risk_event.vehicle.plate_confidence,
                vehicle_category=risk_event.vehicle.category,
                risk_level=risk_event.risk_level,
                risk_score=risk_event.risk_score,
                overall_confidence=risk_event.overall_confidence,
                requires_human_review=True,
                status=risk_event.status,
                recommended_action=risk_event.recommended_action,
                payload_json=risk_event.model_dump_json(),
            )
        )
    db.commit()
    return risk_event


def seed_initial_pilot_data(db: Session) -> None:
    if db.query(RiskEventRecord).count() > 0:
        return
    samples = generate_synthetic_passes(count=12, seed=20261205)
    for sample in samples:
        for sig in sample.signals:
            _persist_and_assess_signal(db, sig)


def _apply_role_privacy(event: RiskEvent, user: AuthenticatedUser) -> RiskEvent:
    settings = get_settings()
    if user.role == "auditor" and settings.mask_plates_for_readonly:
        event.vehicle.plate = mask_plate(event.vehicle.plate)
        if event.vehicle_profile is not None:
            event.vehicle_profile.plate = mask_plate(event.vehicle_profile.plate)
    return event


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    with SessionLocal() as db:
        seed_initial_pilot_data(db)
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="KRSIP - Kolkata Road Safety Intelligence Platform",
        version="0.1.0",
        description="Phase 0 & Phase 1 heavy-vehicle pre-screening and officer review API.",
        lifespan=lifespan,
    )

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
    def health() -> Dict[str, Any]:
        site_cfg = load_pilot_site_config()
        return {
            "status": "ok",
            "service": "krsip-api",
            "phase": site_cfg.site.active_phase,
            "site_id": site_cfg.site.site_id,
            "requires_human_review_locked": True,
        }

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
        _sensor_key: str = Depends(verify_sensor_ingest_key),
        db: Session = Depends(get_db),
    ) -> SignalIngestResponse:
        try:
            risk_event = _persist_and_assess_signal(db, signal)
        except UnsupportedModuleError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc),
            ) from exc
        return SignalIngestResponse(
            signal_id=str(signal.signal_id),
            pass_id=signal.pass_id,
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
        return [_apply_role_privacy(RiskEvent.model_validate_json(r.payload_json), user) for r in rows]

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
        alert = _apply_role_privacy(RiskEvent.model_validate_json(row.payload_json), user)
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

        alert = RiskEvent.model_validate_json(row.payload_json)
        if body.decision in ("confirmed", "dismissed"):
            alert.status = body.decision
            row.status = body.decision
            row.payload_json = alert.model_dump_json()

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
        _user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> List[Dict[str, Any]]:
        site_cfg = load_pilot_site_config()
        events = db.query(RiskEventRecord).filter(RiskEventRecord.site_id == site_cfg.site.site_id).all()
        return [
            {
                "site_id": site_cfg.site.site_id,
                "name": site_cfg.site.name,
                "corridor": site_cfg.site.corridor,
                "latitude": site_cfg.site.latitude,
                "longitude": site_cfg.site.longitude,
                "protected_segment": site_cfg.site.protected_segment,
                "active_phase": site_cfg.site.active_phase,
                "sensors": site_cfg.sensors.model_dump(),
                "total_passes": len(events),
                "high_risk_count": sum(1 for e in events if e.risk_level == "high"),
                "medium_risk_count": sum(1 for e in events if e.risk_level == "medium"),
                "pending_count": sum(1 for e in events if e.status == "pending"),
            }
        ]

    @app.get("/api/v1/eval/summary")
    def get_eval_summary(
        _user: AuthenticatedUser = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> Dict[str, Any]:
        events = db.query(RiskEventRecord).all()
        confirmed = sum(1 for e in events if e.status == "confirmed")
        dismissed = sum(1 for e in events if e.status == "dismissed")
        pending = sum(1 for e in events if e.status == "pending")
        reviewed = confirmed + dismissed
        live_precision_proxy = round(confirmed / reviewed, 4) if reviewed > 0 else None

        report_json_path = Path("eval/reports/phase1_baseline_metrics.json")
        baseline_report = None
        if report_json_path.exists():
            baseline_report = json.loads(report_json_path.read_text(encoding="utf-8"))

        return {
            "total_alerts": len(events),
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
        idx = scenario_index if scenario_index is not None else (db.query(RiskEventRecord).count() % len(samples))
        chosen = samples[idx]
        unique_pass_id = f"{chosen.pass_id}-LIVE-{uuid.uuid4().hex[:6].upper()}"
        latest_event: Optional[RiskEvent] = None
        for sig in chosen.signals:
            sig_copy = sig.model_copy(
                update={
                    "signal_id": uuid.uuid4(),
                    "pass_id": unique_pass_id,
                    "timestamp": datetime.now(timezone.utc),
                }
            )
            latest_event = _persist_and_assess_signal(db, sig_copy)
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

        arr = np.frombuffer(img_bytes, dtype=np.uint8)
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
            thermal_sig = ThermalScreeningService(site_cfg.thresholds.thermal).evaluate_thermal(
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
            risk_event = _persist_and_assess_signal(db, anpr_sig)
            if load_sig is not None:
                risk_event = _persist_and_assess_signal(db, load_sig)
            if thermal_sig is not None:
                risk_event = _persist_and_assess_signal(db, thermal_sig)

        _record_audit(
            db,
            actor_id=user.user_id,
            actor_role=user.role,
            action="webcam_anpr_screened",
            target_type="pass",
            target_id=pass_id,
            details={"plate": anpr_sig.plate, "finding": anpr_sig.finding, "submitted": body.submit_pass},
        )

        return WebcamScreenResponse(
            pass_id=pass_id,
            image_width=w,
            image_height=h,
            anpr_signal=anpr_sig,
            load_signal=load_sig,
            thermal_signal=thermal_sig,
            risk_event=risk_event,
        )

    return app


app = create_app()
