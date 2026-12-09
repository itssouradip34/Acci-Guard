"""Typed Pydantic v2 contracts shared across all KRSIP modules."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator, model_validator

from services.common.config import RoadContext, RoadContextType


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


ModuleName = Literal[
    "anpr",
    "load",
    "thermal_wheel",
    "thermal_body",
    "visual_wheel",
    "visual_body",
    "wheel_vision",
    "body_condition",
    "smoke_flag",
    "acoustic",
]

RiskLevel = Literal["low", "medium", "high"]
AlertStatus = Literal["flagged", "pending_review", "pending", "confirmed", "dismissed"]
OfficerDecision = Literal["pending_review", "confirmed", "dismissed", "note_only"]
OfficerRole = Literal["traffic_officer", "rto_inspector", "supervisor", "auditor", "admin"]
MediaType = Literal["anpr_crop", "thermal_frame", "context_image", "video_clip", "audio_clip"]


class Site(BaseModel):
    """Screening checkpoint metadata, sensor inventory, and road context."""

    site_id: str = Field(..., min_length=2, max_length=64)
    name: str
    corridor: str
    protected_segment: str
    latitude: float
    longitude: float
    active_phase: int = 1
    sensor_inventory: Dict[str, str] = Field(default_factory=dict)
    road_context: RoadContext = Field(default_factory=RoadContext)
    body_zones: List[str] = Field(
        default_factory=lambda: ["engine_area", "cargo_area", "tyres", "brake_hub", "exhaust"]
    )
    homography_calibration: Optional[Dict[str, Any]] = None
    created_at: datetime = Field(default_factory=utc_now)


class Evidence(BaseModel):
    """Metadata for flagged-vehicle media stored in MinIO/object storage."""

    evidence_id: UUID = Field(default_factory=uuid4)
    event_id: UUID
    signal_id: Optional[UUID] = None
    site_id: str
    module: str
    media_type: MediaType = "context_image"
    bucket: str
    object_key: str
    content_type: str
    size_bytes: int = Field(..., ge=0)
    sha256: str
    expires_at: datetime
    created_at: datetime = Field(default_factory=utc_now)


class SitePassCounter(BaseModel):
    """Privacy-preserving aggregate pass counter (no plates, no media)."""

    site_id: str
    bucket_date: str
    total_screened: int = 0
    flagged_count: int = 0
    unflagged_count: int = 0
    low_count: int = 0
    medium_count: int = 0
    high_count: int = 0
    updated_at: datetime = Field(default_factory=utc_now)


class VehicleProfile(BaseModel):
    """Authorised vehicle registry record (synthesised or VAHAN-backed)."""

    plate: str = Field(..., min_length=4, max_length=20)
    category: str = Field(..., description="e.g. heavy_trailer, container_truck, oil_tanker, bus")
    permitted_gvw_kg: int = Field(..., gt=0)
    registration_year: int = Field(..., ge=1980, le=2035)
    fitness_valid: bool
    puc_valid: bool
    insurance_valid: bool
    prior_verified_violations: int = Field(default=0, ge=0)
    last_inspection_date: Optional[str] = None
    axle_count: int = Field(default=4, ge=2, le=12)
    is_synthetic: bool = True


class ModuleSignal(BaseModel):
    """Independent event published by a screening module."""

    signal_id: UUID = Field(default_factory=uuid4)
    pass_id: str = Field(..., min_length=3, max_length=64)
    timestamp: datetime = Field(default_factory=utc_now)
    captured_at: Optional[datetime] = None
    received_at: Optional[datetime] = None
    site_id: str = Field(..., min_length=2, max_length=64)
    sensor_id: str = Field(..., min_length=2, max_length=64)
    module: ModuleName
    finding: str = Field(..., min_length=2, max_length=120)
    score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    plate: Optional[str] = Field(default=None, max_length=20)
    plate_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    vehicle_category: Optional[str] = Field(default=None, max_length=64)
    evidence_uri: Optional[str] = None
    model_version: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def sync_timestamps(self) -> "ModuleSignal":
        if self.captured_at is None:
            self.captured_at = self.timestamp
        else:
            self.timestamp = self.captured_at
        return self


class VehicleSummary(BaseModel):
    plate: str
    plate_confidence: float = Field(..., ge=0.0, le=1.0)
    category: str
    plate_masked: Optional[str] = None
    plate_hash: Optional[str] = None


class SignalSummary(BaseModel):
    module: str
    finding: str
    score: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    weight: float = Field(default=0.0, ge=0.0, le=1.0)
    evidence_uri: Optional[str] = None
    model_version: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RiskEvent(BaseModel):
    """Explainable risk assessment emitted by the Risk Assessment Engine."""

    event_id: UUID = Field(default_factory=uuid4)
    pass_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    site_id: str
    vehicle: VehicleSummary
    vehicle_profile: Optional[VehicleProfile] = None
    signals: List[SignalSummary]
    missing_modules: List[str] = Field(default_factory=list)
    risk_level: RiskLevel
    risk_score: float = Field(..., ge=0.0, le=1.0)
    overall_confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: List[str]
    reason_codes: List[str] = Field(default_factory=list)
    recommended_action: str
    ruleset_version: str = "phase1-rules-v1.1"
    calibrated: bool = False
    road_context_type: RoadContextType = "bridge"
    applied_thresholds: Dict[str, Any] = Field(default_factory=dict)
    is_synthetic: bool = False
    evidence: List[Evidence] = Field(default_factory=list)
    requires_human_review: Literal[True] = True
    status: AlertStatus = "flagged"

    @field_validator("requires_human_review")
    @classmethod
    def enforce_human_review(cls, value: bool) -> Literal[True]:
        if value is not True:
            raise ValueError("Automated enforcement is prohibited: requires_human_review must be True.")
        return True


class OfficerActionRequest(BaseModel):
    decision: OfficerDecision
    note: str = Field(default="", max_length=1000)
    inspection_outcome: Optional[str] = Field(default=None, max_length=256)


class OfficerAction(BaseModel):
    action_id: UUID = Field(default_factory=uuid4)
    event_id: UUID
    officer_id: str
    officer_role: OfficerRole
    decision: OfficerDecision
    note: str = ""
    inspection_outcome: Optional[str] = None
    created_at: datetime = Field(default_factory=utc_now)


class AuditLogEntry(BaseModel):
    audit_id: UUID = Field(default_factory=uuid4)
    actor_id: str
    actor_role: str
    action: str
    target_type: str
    target_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    hmac_signature: str
    created_at: datetime = Field(default_factory=utc_now)


class ResQRouteEventHook(BaseModel):
    """Outbound interface stub for ResQRoute (crash/emergency dispatch is external)."""

    event_id: UUID
    site_id: str
    corridor: str
    risk_level: RiskLevel
    risk_score: float
    vehicle_category: str
    recommended_action: str
    confirmed_by_officer: str
    timestamp: datetime
