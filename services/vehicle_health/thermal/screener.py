"""Thermal Screening Services (Split into `thermal_wheel` and `thermal_body`).

Computes rule-based baseline features (no real ML models loaded):
- `thermal_wheel`: left-right axle temperature asymmetry, wheel vs vehicle average,
  and peak wheel excess over ambient temperature, plus optional visible->thermal ROI.
- `thermal_body`: per-zone body surface delta vs ambient temperature against
  configurable body zones and road-context-specific thresholds.
"""

from typing import Any, Dict, List, Optional, Sequence

from services.common.config import (
    DEFAULT_BODY_ZONES,
    PilotSiteConfig,
    RoadContextType,
    ThermalThresholds,
    load_pilot_site_config,
    load_risk_rules_catalog,
)
from services.common.schemas import ModuleSignal

from .registration import map_visible_box_to_thermal, resolve_site_homography


class ThermalScreeningService:
    def __init__(
        self,
        thresholds: Optional[ThermalThresholds] = None,
        site_config: Optional[PilotSiteConfig] = None,
    ) -> None:
        self.site_config = site_config or load_pilot_site_config()
        self.thresholds = thresholds or self.site_config.thresholds.thermal

    def evaluate_thermal_wheel(
        self,
        *,
        pass_id: str,
        site_id: str,
        sensor_id: str,
        left_wheel_temps_c: List[float],
        right_wheel_temps_c: List[float],
        ambient_temp_c: Optional[float] = None,
        vehicle_avg_temp_c: Optional[float] = None,
        recent_braking: bool = False,
        plate: Optional[str] = None,
        evidence_uri: Optional[str] = None,
        visible_wheel_box: Optional[Sequence[float]] = None,
        model_version: Optional[str] = None,
    ) -> ModuleSignal:
        ambient = (
            ambient_temp_c
            if ambient_temp_c is not None
            else self.thresholds.default_ambient_temp_c
        )
        registered_roi: Optional[Dict[str, Any]] = None
        if visible_wheel_box is not None:
            cal = resolve_site_homography(site_id, self.site_config)
            registered_roi = map_visible_box_to_thermal(visible_wheel_box, cal)

        if not left_wheel_temps_c or not right_wheel_temps_c:
            meta: Dict[str, Any] = {
                "ambient_temp_c": ambient,
                "reason": "Missing left or right wheel readings",
            }
            if registered_roi is not None:
                meta["registered_thermal_box"] = registered_roi["thermal_box"]
                meta["registration"] = registered_roi
            return ModuleSignal(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                module="thermal_wheel",
                finding="thermal_wheel_incomplete",
                score=0.35,
                confidence=0.30,
                plate=plate,
                evidence_uri=evidence_uri,
                model_version=model_version,
                metadata=meta,
            )

        all_wheels = list(left_wheel_temps_c) + list(right_wheel_temps_c)
        max_temp = max(all_wheels)
        excess_over_ambient = max_temp - ambient

        # Baseline feature 1: left-right wheel temperature asymmetry
        axle_pairs = min(len(left_wheel_temps_c), len(right_wheel_temps_c))
        lr_deltas = [round(abs(left_wheel_temps_c[i] - right_wheel_temps_c[i]), 2) for i in range(axle_pairs)]
        max_lr_delta = max(lr_deltas) if lr_deltas else 0.0

        # Baseline feature 2: wheel temperature versus overall vehicle average
        baseline_vehicle_avg = (
            float(vehicle_avg_temp_c)
            if vehicle_avg_temp_c is not None
            else (sum(all_wheels) / max(1, len(all_wheels)))
        )
        wheel_vs_vehicle_avg = max_temp - baseline_vehicle_avg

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
        vehicle_avg_score = self._score_metric(
            wheel_vs_vehicle_avg,
            self.thresholds.warning_vs_vehicle_avg_c,
            self.thresholds.critical_vs_vehicle_avg_c,
        )

        raw_score = max(
            heat_score,
            asymmetry_score,
            vehicle_avg_score,
            (heat_score * 0.45 + asymmetry_score * 0.35 + vehicle_avg_score * 0.20),
        )
        if recent_braking:
            raw_score *= self.thresholds.recent_braking_dampening_factor

        score = round(min(1.0, max(0.0, raw_score)), 3)
        confidence = 0.88 if not recent_braking else 0.74
        if len(left_wheel_temps_c) != len(right_wheel_temps_c):
            confidence = round(confidence * 0.85, 3)

        if score >= 0.70:
            finding = (
                "brake_thermal_critical_asymmetry"
                if asymmetry_score >= max(heat_score, vehicle_avg_score)
                else "brake_overheat_critical"
            )
        elif score >= 0.35:
            finding = "brake_thermal_warning"
        else:
            finding = "thermal_wheel_normal"

        metadata: Dict[str, Any] = {
            "ambient_temp_c": round(ambient, 1),
            "vehicle_avg_temp_c": round(baseline_vehicle_avg, 1),
            "max_wheel_temp_c": round(max_temp, 1),
            "excess_above_ambient_c": round(excess_over_ambient, 1),
            "left_right_asymmetry_c": round(max_lr_delta, 1),
            "max_left_right_delta_c": round(max_lr_delta, 1),
            "lr_deltas_c": lr_deltas,
            "wheel_vs_vehicle_avg_c": round(wheel_vs_vehicle_avg, 1),
            "left_wheel_temps_c": [round(t, 1) for t in left_wheel_temps_c],
            "right_wheel_temps_c": [round(t, 1) for t in right_wheel_temps_c],
            "recent_braking": recent_braking,
        }
        if registered_roi is not None:
            metadata["registered_thermal_box"] = registered_roi["thermal_box"]
            metadata["registration"] = registered_roi

        return ModuleSignal(
            pass_id=pass_id,
            site_id=site_id,
            sensor_id=sensor_id,
            module="thermal_wheel",
            finding=finding,
            score=score,
            confidence=round(confidence, 3),
            plate=plate,
            evidence_uri=evidence_uri,
            model_version=model_version,
            metadata=metadata,
        )

    def evaluate_thermal_body(
        self,
        *,
        pass_id: str,
        site_id: str,
        sensor_id: str,
        zone_temps_c: Dict[str, float],
        ambient_temp_c: Optional[float] = None,
        road_context_type: Optional[RoadContextType] = None,
        body_zones: Optional[List[str]] = None,
        plate: Optional[str] = None,
        evidence_uri: Optional[str] = None,
        visible_zone_boxes: Optional[Dict[str, Sequence[float]]] = None,
        model_version: Optional[str] = None,
    ) -> ModuleSignal:
        ambient = (
            ambient_temp_c
            if ambient_temp_c is not None
            else self.thresholds.default_ambient_temp_c
        )

        # Resolve configurable site body zones & road-context thresholds dynamically
        catalog = load_risk_rules_catalog()
        site_def = next((s for s in catalog.sites if s.site_id == site_id), None)
        configured_zones = list(
            body_zones
            or (site_def.body_zones if site_def is not None else self.site_config.site.body_zones)
            or DEFAULT_BODY_ZONES
        )
        site_ov = self.site_config.thresholds.risk_engine.site_overrides.get(site_id)
        ctx: RoadContextType = (
            road_context_type
            or (site_ov.road_context if site_ov and site_ov.road_context else None)
            or (site_def.road_context.context_type if site_def else self.site_config.site.road_context.context_type)
        )
        ctx_profile = self.site_config.thresholds.risk_engine.road_context_profiles.get(ctx)
        zone_thresh_map = ctx_profile.body_zone_thresholds if ctx_profile else {}

        zone_vs_ambient: Dict[str, float] = {}
        zone_scores: Dict[str, float] = {}
        thresholds_used: Dict[str, Dict[str, float]] = {}
        missing_zones: List[str] = []

        for zone in configured_zones:
            if zone not in zone_temps_c:
                missing_zones.append(zone)
                continue
            delta = float(zone_temps_c[zone]) - ambient
            zone_vs_ambient[zone] = round(delta, 1)
            z_cfg = zone_thresh_map.get(zone)
            warn_c = z_cfg.warning_above_ambient_c if z_cfg else 40.0
            crit_c = z_cfg.critical_above_ambient_c if z_cfg else 70.0
            thresholds_used[zone] = {
                "warning_above_ambient_c": warn_c,
                "critical_above_ambient_c": crit_c,
            }
            zone_scores[zone] = round(self._score_metric(delta, warn_c, crit_c), 3)

        registered_zones: Dict[str, Any] = {}
        if visible_zone_boxes:
            cal = resolve_site_homography(site_id, self.site_config)
            for zname, vbox in visible_zone_boxes.items():
                if zname in configured_zones:
                    registered_zones[zname] = map_visible_box_to_thermal(vbox, cal)

        if not zone_scores:
            return ModuleSignal(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                module="thermal_body",
                finding="thermal_body_incomplete",
                score=0.35,
                confidence=0.30,
                plate=plate,
                evidence_uri=evidence_uri,
                model_version=model_version,
                metadata={
                    "ambient_temp_c": round(ambient, 1),
                    "road_context_type": ctx,
                    "configured_zones": configured_zones,
                    "missing_zones": missing_zones,
                    "zone_vs_ambient_c": {},
                },
            )

        hotspot_zone = max(zone_scores, key=lambda z: zone_scores[z])
        max_score = zone_scores[hotspot_zone]
        conf = max(0.30, round(0.86 - 0.08 * len(missing_zones), 3))

        if max_score >= 0.70:
            finding = f"body_zone_overheat_critical_{hotspot_zone}"
        elif max_score >= 0.35:
            finding = f"body_zone_thermal_warning_{hotspot_zone}"
        else:
            finding = "thermal_body_normal"

        meta_out: Dict[str, Any] = {
            "ambient_temp_c": round(ambient, 1),
            "road_context_type": ctx,
            "configured_zones": configured_zones,
            "missing_zones": missing_zones,
            "zone_temps_c": {k: round(float(zone_temps_c[k]), 1) for k in zone_vs_ambient},
            "zone_vs_ambient_c": zone_vs_ambient,
            "zone_scores": zone_scores,
            "hotspot_zone": hotspot_zone,
            "max_zone_excess_above_ambient_c": zone_vs_ambient[hotspot_zone],
            "zone_thresholds_applied": thresholds_used,
        }
        if registered_zones:
            meta_out["registered_zone_boxes"] = registered_zones

        return ModuleSignal(
            pass_id=pass_id,
            site_id=site_id,
            sensor_id=sensor_id,
            module="thermal_body",
            finding=finding,
            score=max_score,
            confidence=conf,
            plate=plate,
            evidence_uri=evidence_uri,
            model_version=model_version,
            metadata=meta_out,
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
