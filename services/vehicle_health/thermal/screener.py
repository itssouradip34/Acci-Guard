"""Phase 1 Thermal Brake & Wheel-Hub Screening Service.

Accounts for ambient temperature, left-right axle temperature asymmetry,
and recent braking context (cannot assess full mechanical health alone).
"""

from typing import List, Optional

from services.common.config import ThermalThresholds, load_pilot_site_config
from services.common.schemas import ModuleSignal


class ThermalScreeningService:
    def __init__(self, thresholds: Optional[ThermalThresholds] = None) -> None:
        self.thresholds = thresholds or load_pilot_site_config().thresholds.thermal

    def evaluate_thermal(
        self,
        *,
        pass_id: str,
        site_id: str,
        sensor_id: str,
        left_wheel_temps_c: List[float],
        right_wheel_temps_c: List[float],
        ambient_temp_c: Optional[float] = None,
        recent_braking: bool = False,
        plate: Optional[str] = None,
        evidence_uri: Optional[str] = None,
    ) -> ModuleSignal:
        ambient = (
            ambient_temp_c
            if ambient_temp_c is not None
            else self.thresholds.default_ambient_temp_c
        )

        if not left_wheel_temps_c or not right_wheel_temps_c:
            return ModuleSignal(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                module="thermal",
                finding="thermal_sensor_incomplete",
                score=0.35,
                confidence=0.30,
                plate=plate,
                evidence_uri=evidence_uri,
                metadata={"ambient_temp_c": ambient, "reason": "Missing left or right wheel readings"},
            )

        max_temp = max(max(left_wheel_temps_c), max(right_wheel_temps_c))
        excess_over_ambient = max_temp - ambient

        axle_pairs = min(len(left_wheel_temps_c), len(right_wheel_temps_c))
        lr_deltas = [abs(left_wheel_temps_c[i] - right_wheel_temps_c[i]) for i in range(axle_pairs)]
        max_lr_delta = max(lr_deltas) if lr_deltas else 0.0

        heat_score = self._score_metric(
            excess_over_ambient,
            self.thresholds.warning_above_ambient_c,
            self.thresholds.critical_above_ambient_c,
        )
        asymmetry_score = self._score_metric(
            max_lr_delta,
            self.thresholds.warning_lr_delta_c,
            self.thresholds.critical_lr_delta_c,
        )

        raw_score = max(heat_score, asymmetry_score, (heat_score * 0.6 + asymmetry_score * 0.4))
        if recent_braking:
            # Heavy vehicles descending an approach ramp may show elevated brake heat normally.
            raw_score *= self.thresholds.recent_braking_dampening_factor

        score = round(min(1.0, max(0.0, raw_score)), 3)
        confidence = 0.88 if not recent_braking else 0.74
        if len(left_wheel_temps_c) != len(right_wheel_temps_c):
            confidence = round(confidence * 0.85, 3)

        if score >= 0.70:
            finding = "brake_thermal_critical_asymmetry" if asymmetry_score >= heat_score else "brake_overheat_critical"
        elif score >= 0.35:
            finding = "brake_thermal_warning"
        else:
            finding = "thermal_normal"

        return ModuleSignal(
            pass_id=pass_id,
            site_id=site_id,
            sensor_id=sensor_id,
            module="thermal",
            finding=finding,
            score=score,
            confidence=round(confidence, 3),
            plate=plate,
            evidence_uri=evidence_uri,
            metadata={
                "ambient_temp_c": round(ambient, 1),
                "max_wheel_temp_c": round(max_temp, 1),
                "excess_above_ambient_c": round(excess_over_ambient, 1),
                "max_left_right_delta_c": round(max_lr_delta, 1),
                "left_wheel_temps_c": [round(t, 1) for t in left_wheel_temps_c],
                "right_wheel_temps_c": [round(t, 1) for t in right_wheel_temps_c],
                "recent_braking": recent_braking,
            },
        )

    @staticmethod
    def _score_metric(value: float, warn: float, crit: float) -> float:
        if value <= warn * 0.7:
            return 0.0
        if value < warn:
            return 0.25 * ((value - warn * 0.7) / max(1.0, warn * 0.3))
        if value < crit:
            return 0.40 + 0.35 * ((value - warn) / max(1.0, crit - warn))
        return min(1.0, 0.75 + 0.25 * ((value - crit) / max(1.0, crit * 0.5)))
