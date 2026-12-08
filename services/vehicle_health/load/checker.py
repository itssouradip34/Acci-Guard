"""Phase 1 Load Limit Verification Service.

Compares measured gross vehicle weight (GVW) against permitted GVW from records,
adjusting confidence when WIM speed exceeds calibrated bounds.
"""

from typing import Optional

from services.common.config import LoadThresholds, load_pilot_site_config
from services.common.schemas import ModuleSignal


class LoadVerificationService:
    def __init__(self, thresholds: Optional[LoadThresholds] = None) -> None:
        self.thresholds = thresholds or load_pilot_site_config().thresholds.load

    def evaluate_load(
        self,
        *,
        pass_id: str,
        site_id: str,
        sensor_id: str,
        measured_gvw_kg: float,
        permitted_gvw_kg: Optional[int],
        speed_kmh: float = 35.0,
        plate: Optional[str] = None,
        evidence_uri: Optional[str] = None,
    ) -> ModuleSignal:
        confidence = self._compute_wim_confidence(speed_kmh)

        if permitted_gvw_kg is None or permitted_gvw_kg <= 0:
            # Missing baseline permitted GVW: lower confidence and refer rather than assuming normal.
            return ModuleSignal(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                module="load",
                finding="permitted_gvw_unavailable_manual_weigh",
                score=0.40,
                confidence=round(confidence * 0.60, 3),
                plate=plate,
                evidence_uri=evidence_uri,
                metadata={
                    "measured_gvw_kg": round(measured_gvw_kg, 1),
                    "permitted_gvw_kg": None,
                    "speed_kmh": round(speed_kmh, 1),
                },
            )

        overload_kg = measured_gvw_kg - permitted_gvw_kg
        overload_pct = (overload_kg / permitted_gvw_kg) * 100.0

        if overload_pct >= self.thresholds.critical_overload_pct:
            finding = "overload_critical"
            score = min(1.0, 0.75 + (overload_pct - self.thresholds.critical_overload_pct) / 40.0)
        elif overload_pct >= self.thresholds.warning_overload_pct:
            finding = "overload_warning"
            span = max(1.0, self.thresholds.critical_overload_pct - self.thresholds.warning_overload_pct)
            score = 0.40 + 0.35 * ((overload_pct - self.thresholds.warning_overload_pct) / span)
        elif overload_pct > 0.0:
            finding = "within_tolerance_margin"
            score = 0.15
        else:
            finding = "load_normal"
            score = 0.0

        return ModuleSignal(
            pass_id=pass_id,
            site_id=site_id,
            sensor_id=sensor_id,
            module="load",
            finding=finding,
            score=round(score, 3),
            confidence=round(confidence, 3),
            plate=plate,
            evidence_uri=evidence_uri,
            metadata={
                "measured_gvw_kg": round(measured_gvw_kg, 1),
                "permitted_gvw_kg": permitted_gvw_kg,
                "overload_margin_kg": round(overload_kg, 1),
                "overload_margin_pct": round(overload_pct, 2),
                "speed_kmh": round(speed_kmh, 1),
            },
        )

    def _compute_wim_confidence(self, speed_kmh: float) -> float:
        base = self.thresholds.wim_base_confidence
        if speed_kmh <= self.thresholds.wim_speed_penalty_start_kmh:
            return base
        excess = speed_kmh - self.thresholds.wim_speed_penalty_start_kmh
        degraded = base - (excess * 0.012)
        return max(0.40, min(base, degraded))
