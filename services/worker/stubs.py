"""Worker stub analyzers returning synthetic ModuleSignal outputs.

IMPORTANT:
- No real ML models are loaded or run here.
- Must NOT import or touch services/vehicle_health/acoustic/ (Phase 2 gated).
- All outputs are explicitly tagged with model_version="stub".
- Includes all four split thermal/visual modules:
  `thermal_wheel`, `thermal_body`, `visual_wheel`, `visual_body`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List

from services.common.config import DEFAULT_BODY_ZONES, load_pilot_site_config, load_risk_rules_catalog
from services.common.schemas import ModuleName, ModuleSignal
from services.vehicle_health.thermal.registration import (
    map_visible_box_to_thermal,
    resolve_site_homography,
)
from services.vehicle_health.thermal.screener import ThermalScreeningService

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


def _site_body_zones(site_id: str) -> List[str]:
    catalog = load_risk_rules_catalog()
    for s_def in catalog.sites:
        if s_def.site_id == site_id:
            return list(s_def.body_zones or DEFAULT_BODY_ZONES)
    return list(load_pilot_site_config().site.body_zones or DEFAULT_BODY_ZONES)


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


class StubThermalWheelAnalyzer(StubAnalyzer):
    module_name: ModuleName = "thermal_wheel"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        hint = str(job.metadata.get("simulate_risk", "auto")).lower()
        ambient = float(job.metadata.get("ambient_temp_c", 31.0))
        vehicle_avg = float(job.metadata.get("vehicle_avg_temp_c", ambient + 18.0))
        if hint == "high":
            left_temps = [ambient + 96.0, ambient + 44.0]
            right_temps = [ambient + 41.0, ambient + 40.0]
        elif hint == "medium":
            left_temps = [ambient + 64.0, ambient + 36.0]
            right_temps = [ambient + 38.0, ambient + 35.0]
        else:
            left_temps = [ambient + 22.0, ambient + 20.0]
            right_temps = [ambient + 21.0, ambient + 19.0]

        visible_wheel_box = job.metadata.get("visible_wheel_box") or [120.0, 290.0, 230.0, 410.0]
        sig = ThermalScreeningService().evaluate_thermal_wheel(
            pass_id=job.pass_id,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            left_wheel_temps_c=left_temps,
            right_wheel_temps_c=right_temps,
            ambient_temp_c=ambient,
            vehicle_avg_temp_c=vehicle_avg,
            recent_braking=bool(job.metadata.get("recent_braking", False)),
            plate=_synthetic_plate_for_job(job) if "plate" in job.metadata else None,
            evidence_uri=job.evidence_uri,
            visible_wheel_box=visible_wheel_box,
            model_version=STUB_MODEL_VERSION,
        )
        sig.timestamp = job.captured_at or datetime.now(timezone.utc)
        sig.captured_at = job.captured_at
        sig.metadata.update(
            {
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
            }
        )
        return sig


class StubThermalBodyAnalyzer(StubAnalyzer):
    module_name: ModuleName = "thermal_body"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        hint = str(job.metadata.get("simulate_risk", "auto")).lower()
        ambient = float(job.metadata.get("ambient_temp_c", 31.0))
        zones = _site_body_zones(job.site_id)

        baseline_offsets = {
            "engine_area": 32.0,
            "cargo_area": 8.0,
            "tyres": 20.0,
            "brake_hub": 26.0,
            "exhaust": 48.0,
        }
        zone_temps: Dict[str, float] = {}
        for z in zones:
            zone_temps[z] = ambient + baseline_offsets.get(z, 18.0)

        if hint == "high":
            if "cargo_area" in zone_temps:
                zone_temps["cargo_area"] = ambient + 72.0
            if "engine_area" in zone_temps:
                zone_temps["engine_area"] = ambient + 86.0
        elif hint == "medium":
            if "engine_area" in zone_temps:
                zone_temps["engine_area"] = ambient + 52.0

        visible_zone_boxes = job.metadata.get("visible_zone_boxes") or {
            z: [80.0 + i * 95.0, 120.0, 170.0 + i * 95.0, 260.0]
            for i, z in enumerate(zones[:5])
        }

        sig = ThermalScreeningService().evaluate_thermal_body(
            pass_id=job.pass_id,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            zone_temps_c=zone_temps,
            ambient_temp_c=ambient,
            body_zones=zones,
            plate=_synthetic_plate_for_job(job) if "plate" in job.metadata else None,
            evidence_uri=job.evidence_uri,
            visible_zone_boxes=visible_zone_boxes,
            model_version=STUB_MODEL_VERSION,
        )
        sig.timestamp = job.captured_at or datetime.now(timezone.utc)
        sig.captured_at = job.captured_at
        sig.metadata.update(
            {
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
            }
        )
        return sig


class StubVisualWheelAnalyzer(StubAnalyzer):
    module_name: ModuleName = "visual_wheel"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        score = _risk_hint_score(job, default_low=0.06, high_val=0.84, med_val=0.49)
        if score >= 0.70:
            finding = "stub_visual_wheel_bulge_or_missing_nuts"
            defects = ["sidewall_bulge", "missing_lug_nut"]
        elif score >= 0.40:
            finding = "stub_visual_wheel_tread_wear_warning"
            defects = ["low_tread_depth"]
        else:
            finding = "stub_visual_wheel_clear"
            defects = []

        visible_box = job.metadata.get("visible_wheel_box") or [140.0, 300.0, 250.0, 415.0]
        cal = resolve_site_homography(job.site_id)
        reg = map_visible_box_to_thermal(visible_box, cal)

        return ModuleSignal(
            pass_id=job.pass_id,
            timestamp=job.captured_at or datetime.now(timezone.utc),
            captured_at=job.captured_at,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            module="visual_wheel",
            finding=finding,
            score=score,
            confidence=0.84,
            plate=_synthetic_plate_for_job(job) if "plate" in job.metadata else None,
            evidence_uri=job.evidence_uri,
            model_version=STUB_MODEL_VERSION,
            metadata={
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
                "defects": defects,
                "visible_box": reg["source_visible_box"],
                "registered_thermal_box": reg["thermal_box"],
                "calibration_id": reg["calibration_id"],
            },
        )


class StubVisualBodyAnalyzer(StubAnalyzer):
    module_name: ModuleName = "visual_body"

    def analyze(self, job: WorkerAnalysisJob) -> ModuleSignal:
        score = _risk_hint_score(job, default_low=0.05, high_val=0.80, med_val=0.46)
        zones = _site_body_zones(job.site_id)
        target_zone = zones[1] if len(zones) > 1 else (zones[0] if zones else "cargo_area")
        if score >= 0.70:
            finding = f"stub_visual_body_structural_hazard_{target_zone}"
            damage_type = "safety_critical"
        elif score >= 0.40:
            finding = f"stub_visual_body_damage_warning_{target_zone}"
            damage_type = "inspection_recommended"
        else:
            finding = "stub_visual_body_clear"
            damage_type = "none"

        visible_box = job.metadata.get("visible_body_box") or [70.0, 95.0, 560.0, 390.0]
        cal = resolve_site_homography(job.site_id)
        reg = map_visible_box_to_thermal(visible_box, cal)

        return ModuleSignal(
            pass_id=job.pass_id,
            timestamp=job.captured_at or datetime.now(timezone.utc),
            captured_at=job.captured_at,
            site_id=job.site_id,
            sensor_id=job.sensor_id,
            module="visual_body",
            finding=finding,
            score=score,
            confidence=0.82,
            plate=_synthetic_plate_for_job(job) if "plate" in job.metadata else None,
            evidence_uri=job.evidence_uri,
            model_version=STUB_MODEL_VERSION,
            metadata={
                "stub": True,
                "model_version": STUB_MODEL_VERSION,
                "is_synthetic": job.is_synthetic,
                "media_kind": job.media_kind,
                "artifact_sha256": job.sha256,
                "configured_zones": zones,
                "affected_zone": target_zone if score >= 0.40 else None,
                "damage_type": damage_type,
                "visible_box": reg["source_visible_box"],
                "registered_thermal_box": reg["thermal_box"],
                "calibration_id": reg["calibration_id"],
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
