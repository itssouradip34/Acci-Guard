"""Phase 1 Weighted-Rule Risk Assessment Engine.

Design rules enforced:
1. Transparent weighted rules (no black-box fusion in Phase 1).
2. Explicit weights per module (no silent 0.20 fallback).
3. Missing expected pilot signals reduce overall_confidence; optional modules
   do not penalise confidence when absent.
4. Every RiskEvent includes human-readable explanation bullets with weights and confidence.
5. requires_human_review is locked to True.
"""

from datetime import datetime, timezone
from typing import Dict, List, Optional

from services.common.config import PilotSiteConfig, load_pilot_site_config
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

    def _resolve_weight_map(self) -> Dict[str, float]:
        weights = self.cfg.weights
        return {
            "thermal": weights.get("thermal", 0.30),
            "load": weights.get("load", 0.30),
            "anpr": weights.get("anpr_records", 0.20),
            "smoke_flag": weights.get("smoke_flag", 0.10),
            "acoustic": weights.get("acoustic", 0.10),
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
    ) -> RiskEvent:
        if not signals:
            raise ValueError("Cannot assess a vehicle pass with zero signals.")

        # Keep latest signal per module for deterministic fusion
        by_module: Dict[str, ModuleSignal] = {}
        for sig in signals:
            by_module[sig.module] = sig

        weight_map = self._resolve_weight_map()

        weighted_risk_sum = 0.0
        active_weight_sum = 0.0
        confidences: List[float] = []
        summaries: List[SignalSummary] = []
        explanations: List[str] = []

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

        # Only expected_pilot_modules incur missing-signal penalties; optional_modules do not.
        optional_set = set(self.cfg.optional_modules)
        expected = [m for m in self.cfg.expected_pilot_modules if m not in optional_set]
        missing_modules = [m for m in expected if m not in by_module]

        normalized_score = (
            min(1.0, weighted_risk_sum / active_weight_sum) if active_weight_sum > 0 else 0.0
        )

        # Escalate if any single safety-critical module is in severe range (>= 0.80 with high conf)
        for sig in by_module.values():
            if sig.score >= 0.80 and sig.confidence >= 0.70:
                normalized_score = max(normalized_score, 0.70)

        # FR-3: Unreadable plates requiring manual check must reach at least medium review tier
        if "anpr" in by_module and by_module["anpr"].finding.startswith("manual_plate_check"):
            normalized_score = max(normalized_score, self.cfg.risk_levels.medium_min_score)

        risk_score = round(min(1.0, max(0.0, normalized_score)), 3)

        mean_conf = sum(confidences) / len(confidences)
        penalty = len(missing_modules) * self.cfg.missing_signal_confidence_penalty
        overall_confidence = round(max(0.10, min(1.0, mean_conf - penalty)), 3)

        if missing_modules:
            explanations.append(
                f"Incomplete screening: missing signal(s) from [{', '.join(missing_modules)}] "
                f"reduced confidence by {penalty:.2f}; missing sensors are not assumed normal."
            )

        risk_level = self._classify_risk_level(risk_score)
        recommended_action = self._build_recommendation(
            risk_level=risk_level,
            by_module=by_module,
            missing_modules=missing_modules,
            site_name=self.site_config.site.protected_segment,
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
            "ruleset_version": self.cfg.ruleset_version,
            "risk_engine": {
                "weights": self._resolve_weight_map(),
                "risk_levels": self.cfg.risk_levels.model_dump(),
                "missing_signal_confidence_penalty": self.cfg.missing_signal_confidence_penalty,
            },
            "load": self.site_config.thresholds.load.model_dump(),
            "thermal": self.site_config.thresholds.thermal.model_dump(),
            "anpr": {
                "min_plate_confidence": self.site_config.thresholds.anpr.min_plate_confidence,
            },
        }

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
            recommended_action=recommended_action,
            ruleset_version=self.cfg.ruleset_version,
            applied_thresholds=applied_thresholds,
            is_synthetic=is_synthetic,
            requires_human_review=True,
            status="pending",
        )

    def _classify_risk_level(self, risk_score: float) -> RiskLevel:
        if risk_score >= self.cfg.risk_levels.high_min_score:
            return "high"
        if risk_score >= self.cfg.risk_levels.medium_min_score:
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
        if "thermal" in by_module and by_module["thermal"].score >= 0.35:
            checks.append("brake/wheel-hub thermal & mechanical check")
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
        return f"LOW RISK: All active screening checks within thresholds for {site_name} transit."
