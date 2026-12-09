"""Milestone 2 worker stub analyzers returning synthetic ModuleSignal outputs.

IMPORTANT:
- No real ML models are loaded or run here.
- Must NOT import or touch services/vehicle_health/acoustic/ (Phase 2 gated).
- All outputs are explicitly tagged with model_version="stub".
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict

from services.common.schemas import ModuleName, ModuleSignal

from .sanitizer import MediaKind

STUB_MODEL_VERSION = "stub"


@dataclass(frozen=True)
class WorkerAnalysisJob:
    pass_id: str
    site_id: str
    sensor_id: str
    media_kind: MediaKind
    sha256: str
    size_bytes: int
    captured_at: datetime
    is_synthetic: bool = True
    evidence_uri: str | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _deterministic_bucket(sha256_hex: str) -> int:
    return int(sha256_hex[:8], 16)


def _synthetic_plate_for_job(job: WorkerAnalysisJob) -> str:
    explicit = job.metadata.get("plate")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().upper()
    plates = ("WB-XX-1234", "WB-XX-2401", "WB-XX-3890", "WB-XX-4512", "WB-XX-7710")
    return plates[_deterministic_bucket(job.sha256) % len(plates)]


def _risk_hint_score(job: WorkerAnalysisJob, *, default_low: float, high_val: float, med_val: float) -> float:
    hint = str(job.metadata.get("simulate_risk", "auto")).lower()
    if hint == "high":
        return high_val
    if hint == "medium":
        return med_val
    return default_low


class StubAnalyzer(ABC):
    module_name: ModuleName
    model_version: str = STUB_MODEL_VERSION

    @abstractmethod
    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        """Return a synthetic ModuleSignal tagged with model_version='stub'."""


class StubANPRAnalyzer(StubAnalyzer):
    module_name: ModuleName = "anpr"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        plate = _synthetic_plate_for_job(job)
        hint = str(job.metadata.get("simulate_risk", "auto")).lower()
        unreadable = bool(job.metadata.get("simulate_unreadable", False))
        if unreadable:
            plate = "UNREADABLE"
            finding = "manual_plate_check_unreadable"
            score = 0.45
            conf = 0.25
        elif hint == "high":
            finding = "records_fitness_expired_or_violation"
            score = 0.72
            conf = 0.88
        else:
            finding = "stub_anpr_clear"
            score = 0.08
            conf = 0.90

        return ModuleSignal(
            pass_id=job.pass_id,
            timestamp=job.captured_at or datetime.now(timezone.utc),
            captured_at=job.captured_at,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            module="anpr",
            finding=finding,
            score=score,
            confidence=conf,
            plate=plate,
            plate_confidence=conf,
            vehicle_category=str(job.metadata.get("vehicle_category", "heavy_trailer")),
            evidence_uri=job.evidence_uri,
            model_version=STUB_MODEL_VERSION,
            metadata={
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
            },
        )


class StubThermalAnalyzer(StubAnalyzer):
    module_name: ModuleName = "thermal"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        score = _risk_hint_score(job, default_low=0.07, high_val=0.91, med_val=0.52)
        if score >= 0.80:
            finding = "stub_thermal_brake_overheat_critical"
        elif score >= 0.45:
            finding = "stub_thermal_lr_asymmetry_warning"
        else:
            finding = "stub_thermal_normal"

        return ModuleSignal(
            pass_id=job.pass_id,
            timestamp=job.captured_at or datetime.now(timezone.utc),
            captured_at=job.captured_at,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            module="thermal",
            finding=finding,
            score=score,
            confidence=0.87,
            plate=_synthetic_plate_for_job(job) if "plate" in job.metadata else None,
            evidence_uri=job.evidence_uri,
            model_version=STUB_MODEL_VERSION,
            metadata={
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
            },
        )


class StubSmokeAnalyzer(StubAnalyzer):
    module_name: ModuleName = "smoke_flag"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        score = _risk_hint_score(job, default_low=0.05, high_val=0.82, med_val=0.45)
        finding = "smoke_check_required" if score >= 0.40 else "stub_smoke_clear"
        return ModuleSignal(
            pass_id=job.pass_id,
            timestamp=job.captured_at or datetime.now(timezone.utc),
            captured_at=job.captured_at,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            module="smoke_flag",
            finding=finding,
            score=score,
            confidence=0.81,
            evidence_uri=job.evidence_uri,
            model_version=STUB_MODEL_VERSION,
            metadata={
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
            },
        )


class StubLoadAnalyzer(StubAnalyzer):
    module_name: ModuleName = "load"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        measured = job.metadata.get("measured_gvw_kg")
        permitted = job.metadata.get("permitted_gvw_kg", 35000.0)
        if isinstance(measured, (int, float)) and isinstance(permitted, (int, float)) and permitted > 0:
            ratio = float(measured) / float(permitted)
            if ratio >= 1.15:
                score, finding = 0.90, "stub_overload_critical"
            elif ratio >= 1.05:
                score, finding = 0.55, "stub_overload_warning"
            else:
                score, finding = 0.05, "stub_load_within_limit"
        else:
            score = _risk_hint_score(job, default_low=0.05, high_val=0.88, med_val=0.52)
            finding = "stub_overload_critical" if score >= 0.80 else "stub_load_within_limit"

        return ModuleSignal(
            pass_id=job.pass_id,
            timestamp=job.captured_at or datetime.now(timezone.utc),
            captured_at=job.captured_at,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            module="load",
            finding=finding,
            score=score,
            confidence=0.89,
            evidence_uri=job.evidence_uri,
            model_version=STUB_MODEL_VERSION,
            metadata={
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
            },
        )


class StubAudioSignalGenerator(StubAnalyzer):
    """Self-contained synthetic audio stub for Milestone 2 ingestion routing.

    Does NOT import or alter services/vehicle_health/acoustic/.
    """

    module_name: ModuleName = "acoustic"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        score = _risk_hint_score(job, default_low=0.06, high_val=0.86, med_val=0.50)
        finding = "stub_audio_anomaly_flagged" if score >= 0.45 else "stub_audio_normal"
        return ModuleSignal(
            pass_id=job.pass_id,
            timestamp=job.captured_at or datetime.now(timezone.utc),
            captured_at=job.captured_at,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            module="acoustic",
            finding=finding,
            score=score,
            confidence=0.78,
            plate=_synthetic_plate_for_job(job) if "plate" in job.metadata else None,
            evidence_uri=job.evidence_uri,
            model_version=STUB_MODEL_VERSION,
            metadata={
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
            },
        )
