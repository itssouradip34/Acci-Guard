"""Milestone 3 Configurable Per-Site & Road-Context Weighted-Rule Risk Assessment Engine.

Design rules enforced:
1. Transparent weighted rules (no black-box fusion) configured via versioned YAML per site
   and road context (straight, normal_bend, sharp_bend, bridge).
2. Missing expected modules reduce overall_confidence explicitly, are recorded in
   missing_modules & reason_codes, and NEVER count as score=0.0 ("normal") in fusion.
3. Every RiskEvent records ruleset_version, road_context_type, exact applied_thresholds,
   and structured reason_codes alongside human-readable explanation bullets.
4. requires_human_review is locked to True.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from services.common.config import (
    PilotSiteConfig,
    RoadContextType,
    load_pilot_site_config,
)
from services.common.schemas import (
    ModuleSignal,
    RiskEvent,
    RiskLevel,
    SignalSummary,
    VehicleProfile,
    VehicleSummary,
)
from services.common.security import hash_plate, mask_plate


class UnsupportedModuleError(ValueError):
    """Raised when a signal's module is not supported by the risk engine."""


class RiskAssessmentEngine:
    def __init__(self, site_config: Optional[PilotSiteConfig] = None) -> None:
        self.site_config = site_config or load_pilot_site_config()
        self.cfg = self.site_config.thresholds.risk_engine

    def _resolve_weight_map(self, override_weights: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        weights = dict(self.cfg.weights)
        if override_weights:
            weights.update(override_weights)
        return {
            "thermal_wheel": weights.get("thermal_wheel", 0.20),
            "thermal_body": weights.get("thermal_body", 0.15),
            "visual_wheel": weights.get("visual_wheel", 0.10),
            "visual_body": weights.get("visual_body", 0.10),
            "load": weights.get("load", 0.25),
            "anpr": weights.get("anpr_records", weights.get("anpr", 0.20)),
            "smoke_flag": weights.get("smoke_flag", 0.10),
            "acoustic": weights.get("acoustic", 0.10),
        }

    def resolve_site_context_rules(
        self,
        site_id: str,
        *,
        road_context_override: Optional[RoadContextType] = None,
    ) -> Dict[str, Any]:
        """Resolve exact ruleset_version, context_type, cutoffs, weights & expected modules."""
        site_ov = self.cfg.site_overrides.get(site_id)
        if road_context_override is not None:
            context_type: RoadContextType = road_context_override
        elif site_ov is not None and site_ov.road_context is not None:
            context_type = site_ov.road_context
        else:
            context_type = self.site_config.site.road_context.context_type

        ctx_profile = self.cfg.road_context_profiles.get(context_type)

        # Preserve explicit site override -> road_context profile -> global defaults
        if site_ov is not None and site_ov.risk_levels is not None:
            medium_min = site_ov.risk_levels.medium_min_score
            high_min = site_ov.risk_levels.high_min_score
        elif ctx_profile is not None:
            medium_min = ctx_profile.medium_min_score
            high_min = ctx_profile.high_min_score
        else:
            medium_min = self.cfg.risk_levels.medium_min_score
            high_min = self.cfg.risk_levels.high_min_score

        if site_ov is not None and site_ov.severe_single_module_score is not None:
            severe_min = site_ov.severe_single_module_score
        elif ctx_profile is not None:
            severe_min = ctx_profile.severe_single_module_score
        else:
            severe_min = 0.80

        ov_weights = dict(ctx_profile.weights) if (ctx_profile and ctx_profile.weights) else {}
        if site_ov is not None and site_ov.weights:
            ov_weights.update(site_ov.weights)
        weight_map = self._resolve_weight_map(ov_weights or None)

        expected_base = (
            list(site_ov.expected_modules)
            if (site_ov is not None and site_ov.expected_modules is not None)
            else list(self.cfg.expected_pilot_modules)
        )
        optional_set = set(self.cfg.optional_modules)
        expected_modules = [m for m in expected_base if m not in optional_set]

        ruleset_version = (
            site_ov.ruleset_version
            if (site_ov is not None and site_ov.ruleset_version)
            else self.cfg.ruleset_version
        )
        if site_ov is not None and site_ov.calibrated is not None:
            calibrated = site_ov.calibrated
        elif ctx_profile is not None:
            calibrated = ctx_profile.calibrated
        else:
            calibrated = self.cfg.calibrated

        from services.common.config import DEFAULT_BODY_ZONES, load_risk_rules_catalog

        catalog = load_risk_rules_catalog()
        site_def = next((s for s in catalog.sites if s.site_id == site_id), None)
        body_zones = list(
            site_def.body_zones
            if site_def is not None
            else (self.site_config.site.body_zones or DEFAULT_BODY_ZONES)
        )
        raw_zone_thresh = ctx_profile.body_zone_thresholds if ctx_profile is not None else {}
        zone_thresholds = {
            z: raw_zone_thresh[z].model_dump()
            for z in body_zones
            if z in raw_zone_thresh
        }

        return {
            "ruleset_version": ruleset_version,
            "calibrated": bool(calibrated),
            "context_type": context_type,
            "medium_min_score": float(medium_min),
            "high_min_score": float(high_min),
            "severe_single_module_score": float(severe_min),
            "weight_map": weight_map,
            "expected_modules": expected_modules,
            "body_zones": body_zones,
            "body_zone_thresholds": zone_thresholds,
        }

    def validate_signal_supported(self, signal: ModuleSignal) -> None:
        weight_map = self._resolve_weight_map()
        if signal.module not in weight_map:
            supported = ", ".join(sorted(weight_map.keys()))
            raise UnsupportedModuleError(
                f"Module '{signal.module}' is not configured in risk_engine.weights "
                f"(supported: {supported})."
            )

    def assess_pass(
        self,
        *,
        pass_id: str,
        site_id: str,
        signals: List[ModuleSignal],
        vehicle_profile: Optional[VehicleProfile] = None,
        is_synthetic: bool = False,
        road_context_type: Optional[RoadContextType] = None,
    ) -> RiskEvent:
        if not signals:
            raise ValueError("Cannot assess a vehicle pass with zero signals.")

        by_module: Dict[str, ModuleSignal] = {}
        for sig in signals:
            by_module[sig.module] = sig

        resolved = self.resolve_site_context_rules(site_id, road_context_override=road_context_type)
        weight_map: Dict[str, float] = resolved["weight_map"]
        medium_min: float = resolved["medium_min_score"]
        high_min: float = resolved["high_min_score"]
        severe_min: float = resolved["severe_single_module_score"]
        expected: List[str] = resolved["expected_modules"]
        active_context: RoadContextType = resolved["context_type"]
        ruleset_version: str = resolved["ruleset_version"]
        calibrated: bool = bool(resolved.get("calibrated", False))

        weighted_risk_sum = 0.0
        active_weight_sum = 0.0
        confidences: List[float] = []
        summaries: List[SignalSummary] = []
        explanations: List[str] = []
        reason_codes: List[str] = [f"CONTEXT_{active_context.upper()}_RULESET"]

        for mod_name, sig in by_module.items():
            if mod_name not in weight_map:
                raise UnsupportedModuleError(
                    f"Module '{mod_name}' has no explicit configured weight in risk_engine.weights."
                )
            weight = weight_map[mod_name]
            weighted_risk_sum += sig.score * weight
            active_weight_sum += weight
            confidences.append(sig.confidence)
            summaries.append(
                SignalSummary(
                    module=mod_name,
                    finding=sig.finding,
                    score=round(sig.score, 3),
                    confidence=round(sig.confidence, 3),
                    weight=round(weight, 3),
                    evidence_uri=sig.evidence_uri,
                    model_version=sig.model_version,
                    metadata=sig.metadata,
                )
            )
            explanations.append(
                f"[{mod_name.upper()}] {sig.finding} "
                f"(score={sig.score:.2f}, confidence={sig.confidence:.2f}, weight={weight:.2f})"
            )
            if sig.score >= high_min:
                reason_codes.append(f"SIGNAL_{mod_name.upper()}_CRITICAL")
            elif sig.score >= medium_min:
                reason_codes.append(f"SIGNAL_{mod_name.upper()}_ELEVATED")

        # Missing expected modules are NEVER treated as score=0.0 ("normal"):
        # active_weight_sum includes only reported modules, and confidence is explicitly penalized.
        missing_modules = [m for m in expected if m not in by_module]

        normalized_score = (
            min(1.0, weighted_risk_sum / active_weight_sum) if active_weight_sum > 0 else 0.0
        )

        # Single severe safety-critical module escalation
        escalated = False
        for sig in by_module.values():
            if sig.score >= severe_min and sig.confidence >= 0.70:
                if normalized_score < max(0.70, high_min):
                    escalated = True
                normalized_score = max(normalized_score, 0.70, high_min)
        if escalated:
            reason_codes.append("SEVERE_SINGLE_MODULE_ESCALATION")

        if "anpr" in by_module and by_module["anpr"].finding.startswith("manual_plate_check"):
            normalized_score = max(normalized_score, medium_min)
            reason_codes.append("MANUAL_PLATE_CHECK_MIN_MEDIUM")

        risk_score = round(min(1.0, max(0.0, normalized_score)), 3)

        mean_conf = sum(confidences) / len(confidences)
        penalty = len(missing_modules) * self.cfg.missing_signal_confidence_penalty
        overall_confidence = round(max(0.10, min(1.0, mean_conf - penalty)), 3)

        if missing_modules:
            reason_codes.append("MISSING_MODULES_PENALTY")
            for mm in missing_modules:
                reason_codes.append(f"MISSING_MODULE_{mm.upper()}")
            explanations.append(
                f"Incomplete screening: missing signal(s) from [{', '.join(missing_modules)}] "
                f"reduced confidence by {penalty:.2f}; missing sensors are not assumed normal."
            )

        risk_level = self._classify_risk_level(risk_score, medium_min=medium_min, high_min=high_min)
        if risk_level == "low" and not missing_modules:
            reason_codes.append("ALL_SIGNALS_WITHIN_THRESHOLD")

        explanations.append(
            f"[CONTEXT:{active_context}] Applied {ruleset_version} cutoffs "
            f"(medium>={medium_min:.2f}, high>={high_min:.2f}) -> {risk_level.upper()} ({risk_score:.3f})."
        )

        recommended_action = self._build_recommendation(
            risk_level=risk_level,
            by_module=by_module,
            missing_modules=missing_modules,
            site_name=site_id,
        )

        plate, plate_conf, category = self._resolve_vehicle_identity(by_module, vehicle_profile)
        latest_ts = max(
            (
                s.timestamp.replace(tzinfo=timezone.utc)
                if s.timestamp.tzinfo is None
                else s.timestamp.astimezone(timezone.utc)
            )
            for s in signals
        )

        applied_thresholds = {
            "ruleset_version": ruleset_version,
            "calibrated": calibrated,
            "site_id": site_id,
            "road_context_type": active_context,
            "body_zones": resolved.get("body_zones", []),
            "body_zone_thresholds": resolved.get("body_zone_thresholds", {}),
            "risk_engine": {
                "weights": weight_map,
                "risk_levels": {
                    "medium_min_score": medium_min,
                    "high_min_score": high_min,
                },
                "severe_single_module_score": severe_min,
                "expected_modules": expected,
                "missing_signal_confidence_penalty": self.cfg.missing_signal_confidence_penalty,
            },
            "load": self.site_config.thresholds.load.model_dump(),
            "thermal": self.site_config.thresholds.thermal.model_dump(),
            "anpr": {
                "min_plate_confidence": self.site_config.thresholds.anpr.min_plate_confidence,
            },
        }

        # Deduplicate reason codes preserving deterministic order
        deduped_reasons = list(dict.fromkeys(reason_codes))

        return RiskEvent(
            pass_id=pass_id,
            timestamp=latest_ts,
            site_id=site_id,
            vehicle=VehicleSummary(
                plate=plate,
                plate_confidence=round(plate_conf, 3),
                category=category,
                plate_masked=mask_plate(plate),
                plate_hash=hash_plate(plate),
            ),
            vehicle_profile=vehicle_profile,
            signals=summaries,
            missing_modules=missing_modules,
            risk_level=risk_level,
            risk_score=risk_score,
            overall_confidence=overall_confidence,
            explanation=explanations,
            reason_codes=deduped_reasons,
            recommended_action=recommended_action,
            ruleset_version=ruleset_version,
            calibrated=calibrated,
            road_context_type=active_context,
            applied_thresholds=applied_thresholds,
            is_synthetic=is_synthetic,
            requires_human_review=True,
            status="flagged",
        )

    def _classify_risk_level(
        self,
        risk_score: float,
        *,
        medium_min: Optional[float] = None,
        high_min: Optional[float] = None,
    ) -> RiskLevel:
        med = medium_min if medium_min is not None else self.cfg.risk_levels.medium_min_score
        high = high_min if high_min is not None else self.cfg.risk_levels.high_min_score
        if risk_score >= high:
            return "high"
        if risk_score >= med:
            return "medium"
        return "low"

    @staticmethod
    def _resolve_vehicle_identity(
        by_module: Dict[str, ModuleSignal],
        vehicle_profile: Optional[VehicleProfile],
    ) -> tuple[str, float, str]:
        anpr = by_module.get("anpr")
        if anpr:
            plate = anpr.plate or "UNREADABLE"
            conf = anpr.plate_confidence if anpr.plate_confidence is not None else anpr.confidence
            cat = anpr.vehicle_category or (vehicle_profile.category if vehicle_profile else "heavy_vehicle")
            return plate, conf, cat
        for sig in by_module.values():
            if sig.plate:
                return sig.plate, sig.plate_confidence or 0.5, sig.vehicle_category or "heavy_vehicle"
        if vehicle_profile:
            return vehicle_profile.plate, 0.9, vehicle_profile.category
        return "UNREADABLE", 0.0, "unknown_heavy_vehicle"

    @staticmethod
    def _build_recommendation(
        *,
        risk_level: RiskLevel,
        by_module: Dict[str, ModuleSignal],
        missing_modules: List[str],
        site_name: str,
    ) -> str:
        checks: List[str] = []
        if "thermal_wheel" in by_module and by_module["thermal_wheel"].score >= 0.35:
            checks.append("brake/wheel-hub thermal & mechanical check")
        if "thermal_body" in by_module and by_module["thermal_body"].score >= 0.35:
            checks.append("body-zone IR hotspot check")
        if "visual_wheel" in by_module and by_module["visual_wheel"].score >= 0.35:
            checks.append("tyre/lug-nut physical wheel check")
        if "visual_body" in by_module and by_module["visual_body"].score >= 0.35:
            checks.append("body structural/securing check")
        if "load" in by_module and by_module["load"].score >= 0.35:
            checks.append("static weighbridge GVW verification")
        if "anpr" in by_module and by_module["anpr"].score >= 0.35:
            checks.append("registration/fitness/manual plate verification")
        if "smoke_flag" in by_module and by_module["smoke_flag"].score >= 0.35:
            checks.append("emission check")
        if "acoustic" in by_module and by_module["acoustic"].score >= 0.35:
            checks.append("mechanical inspection")

        if risk_level == "high":
            detail = ", ".join(checks) if checks else "full safety inspection"
            return (
                f"HIGH RISK REFERRAL: Flag vehicle for officer pull-over and {detail} "
                f"before entering {site_name}."
            )
        if risk_level == "medium":
            detail = ", ".join(checks) if checks else "targeted spot inspection"
            return (
                f"MEDIUM RISK ADVISORY: Route to officer review queue for {detail} "
                f"prior to {site_name}."
            )
        if missing_modules:
            return (
                f"LOW OBSERVED RISK (INCOMPLETE SENSORS: {', '.join(missing_modules)}): "
                "Officer discretion advised; missing sensors not cleared."
            )
        return "CLEAR: Routine automated screening passed within thresholds."
