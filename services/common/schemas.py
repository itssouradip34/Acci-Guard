"""Typed Pydantic v2 contracts shared across all KRSIP modules."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


ModuleName = Literal[
    "anpr",
    "load",
    "thermal",
    "wheel_vision",
    "body_condition",
    "smoke_flag",
    "acoustic",
]

RiskLevel = Literal["low", "medium", "high"]
AlertStatus = Literal["pending", "confirmed", "dismissed"]
OfficerDecision = Literal["confirmed", "dismissed", "note_only"]
OfficerRole = Literal["traffic_officer", "rto_inspector", "supervisor", "auditor"]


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
    metadata: Dict[str, Any] = Field(default_factory=dict)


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
    recommended_action: str
    requires_human_review: Literal[True] = True
    status: AlertStatus = "pending"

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
