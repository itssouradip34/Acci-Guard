"""Phase 1 ANPR wrapper using ModelRegistry (YOLOv12/11/8) and two-engine OCR.

Never fabricates plates when unreadable or below confidence threshold (FR-3).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from services.common.config import ANPRThresholds, AppSettings, get_settings, load_pilot_site_config
from services.common.model_registry import ModelRegistry
from services.common.records_provider import MockVehicleRecordsProvider, VehicleRecordsProvider
from services.common.schemas import ModuleSignal, VehicleProfile

from .ocr import CombinedOCRResult, EasyOCRReader, PlateOCR, combine_plate_ocr_engines
from .plate_validator import format_plate_display, normalize_plate_text, validate_indian_plate


class YOLODetectorWrapper:
    """Wrapper delegating YOLO plate/vehicle detection to ModelRegistry."""

    def __init__(
        self,
        plate_model_path: Optional[str] = None,
        vehicle_model_path: Optional[str] = None,
        *,
        registry: Optional[ModelRegistry] = None,
        thresholds: Optional[ANPRThresholds] = None,
    ) -> None:
        settings = get_settings()
        if registry is not None:
            self.registry = registry
        else:
            custom_settings = AppSettings(
                detector_family=settings.detector_family,
                device=settings.device,
                plate_model_path=plate_model_path or settings.plate_model_path,
                vehicle_model_path=vehicle_model_path or settings.vehicle_model_path,
                smoke_model_path=settings.smoke_model_path,
                wheel_thermal_model_path=settings.wheel_thermal_model_path,
            )
            self.registry = ModelRegistry(settings=custom_settings)
        self.plate_model_path = Path(plate_model_path or self.registry.settings.plate_model_path)
        self.vehicle_model_path = Path(vehicle_model_path or self.registry.settings.vehicle_model_path)
        self.thresholds = thresholds or load_pilot_site_config().thresholds.anpr
        self._fallback_ocr: Optional[EasyOCRReader] = None

    def weights_available(self) -> Dict[str, bool]:
        return {
            "plate_model": self.registry.is_available("plate"),
            "vehicle_model": self.registry.is_available("vehicle"),
        }

    def detect_plate_regions(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
    ) -> List[Tuple[List[float], float]]:
        """Run configured YOLO detector on a BGR frame using registry device & imgsz."""
        conf = conf_threshold if conf_threshold is not None else self.thresholds.yolo_plate_conf
        size = imgsz if imgsz is not None else self.thresholds.imgsz
        detections = self.registry.predict_boxes("plate", frame, conf=conf, imgsz=size)
        return [(bbox, box_conf) for bbox, box_conf, _cls_id in detections]

    def read_plate_text(self, plate_crop: np.ndarray) -> Tuple[Optional[str], float]:
        """Single-engine convenience wrapper retained for backwards compatibility."""
        if plate_crop is None or plate_crop.size == 0:
            return None, 0.0
        try:
            if self._fallback_ocr is None:
                self._fallback_ocr = EasyOCRReader()
            return self._fallback_ocr.read(plate_crop)
        except Exception:
            return None, 0.0


class ANPRService:
    """Evaluates plate reads (dual-OCR) and authorised vehicle registry status."""

    def __init__(
        self,
        records_provider: Optional[VehicleRecordsProvider] = None,
        thresholds: Optional[ANPRThresholds] = None,
        yolo_wrapper: Optional[YOLODetectorWrapper] = None,
        primary_ocr: Optional[PlateOCR] = None,
        secondary_ocr: Optional[PlateOCR] = None,
    ) -> None:
        site_cfg = load_pilot_site_config()
        self.records_provider = records_provider or MockVehicleRecordsProvider()
        self.thresholds = thresholds or site_cfg.thresholds.anpr
        self.yolo_wrapper = yolo_wrapper or YOLODetectorWrapper(thresholds=self.thresholds)
        self.primary_ocr = primary_ocr
        self.secondary_ocr = secondary_ocr

    def evaluate_plate_observation(
        self,
        *,
        pass_id: str,
        site_id: str,
        sensor_id: str,
        plate_text: Optional[str],
        plate_confidence: float,
        observed_category: Optional[str] = None,
        evidence_uri: Optional[str] = None,
        reference_year: int = 2026,
        ocr_disagreed: bool = False,
        extra_metadata: Optional[Dict[str, object]] = None,
    ) -> Tuple[ModuleSignal, Optional[VehicleProfile]]:
        """Assess plate confidence + vehicle compliance records into a ModuleSignal."""
        norm = normalize_plate_text(plate_text or "")
        is_valid, format_reason = validate_indian_plate(norm)
        base_meta: Dict[str, object] = dict(extra_metadata or {})

        if not norm or plate_confidence < self.thresholds.min_plate_confidence or not is_valid:
            # FR-3: Never guess or fabricate a registration plate on low confidence.
            finding = "manual_plate_check:models_disagree" if ocr_disagreed else "manual_plate_check"
            score = 0.45
            if ocr_disagreed:
                score = round(
                    max(score, 0.55) * self.thresholds.ocr_disagreement_score_multiplier, 3
                )
            base_meta.update(
                {
                    "raw_plate_candidate": norm or None,
                    "format_valid": is_valid,
                    "reason": (
                        "OCR engines disagreed"
                        if ocr_disagreed
                        else (format_reason if not is_valid else "Below min_plate_confidence threshold")
                    ),
                    "manual_check_required": True,
                }
            )
            signal = ModuleSignal(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                module="anpr",
                finding=finding,
                score=score,
                confidence=round(max(0.10, min(plate_confidence, 0.70)), 3),
                plate="UNREADABLE",
                plate_confidence=round(max(0.0, plate_confidence), 3),
                vehicle_category=observed_category or "unknown_heavy_vehicle",
                evidence_uri=evidence_uri,
                metadata=base_meta,
            )
            return signal, None

        display_plate = format_plate_display(norm)
        profile = self.records_provider.lookup_by_plate(norm)
        if profile is None:
            base_meta.update({"record_found": False, "format_reason": format_reason})
            signal = ModuleSignal(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                module="anpr",
                finding="record_not_found_manual_check",
                score=0.55,
                confidence=round(min(0.85, plate_confidence), 3),
                plate=display_plate,
                plate_confidence=round(plate_confidence, 3),
                vehicle_category=observed_category or "unverified_heavy_vehicle",
                evidence_uri=evidence_uri,
                metadata=base_meta,
            )
            return signal, None

        risk_score, issues = self._score_vehicle_record(profile, reference_year=reference_year)
        finding = "records_compliant" if not issues else f"records_flagged:{','.join(issues)}"
        base_meta.update(
            {
                "record_found": True,
                "fitness_valid": profile.fitness_valid,
                "puc_valid": profile.puc_valid,
                "insurance_valid": profile.insurance_valid,
                "prior_verified_violations": profile.prior_verified_violations,
                "vehicle_age_years": max(0, reference_year - profile.registration_year),
                "issues": issues,
            }
        )
        signal = ModuleSignal(
            pass_id=pass_id,
            site_id=site_id,
            sensor_id=sensor_id,
            module="anpr",
            finding=finding,
            score=round(risk_score, 3),
            confidence=round(plate_confidence, 3),
            plate=profile.plate,
            plate_confidence=round(plate_confidence, 3),
            vehicle_category=profile.category,
            evidence_uri=evidence_uri,
            metadata=base_meta,
        )
        return signal, profile

    def screen_frame(
        self,
        *,
        pass_id: str,
        site_id: str,
        sensor_id: str,
        frame: np.ndarray,
        evidence_uri: Optional[str] = None,
        ocr_full_frame_fallback: bool = False,
    ) -> Tuple[ModuleSignal, Optional[VehicleProfile]]:
        """Run YOLO plate detection + two-engine OCR combination on a camera frame."""
        detections = self.yolo_wrapper.detect_plate_regions(
            frame,
            conf_threshold=self.thresholds.yolo_plate_conf,
            imgsz=self.thresholds.imgsz,
        )
        reg = self.yolo_wrapper.registry

        if not detections:
            if ocr_full_frame_fallback:
                ocr_res = combine_plate_ocr_engines(
                    frame,
                    primary=self.primary_ocr,
                    secondary=self.secondary_ocr,
                    thresholds=self.thresholds,
                )
                extra = self._ocr_metadata(
                    ocr_res=ocr_res,
                    detection_mode="full_frame_ocr_fallback",
                    detected_boxes=[],
                    detector_family=reg.detector_family,
                    device=reg.device,
                )
                return self.evaluate_plate_observation(
                    pass_id=pass_id,
                    site_id=site_id,
                    sensor_id=sensor_id,
                    plate_text=ocr_res.plate_text,
                    plate_confidence=round(ocr_res.confidence * 0.85, 3) if ocr_res.plate_text else ocr_res.confidence,
                    evidence_uri=evidence_uri,
                    ocr_disagreed=ocr_res.disagreed,
                    extra_metadata=extra,
                )

            sig, prof = self.evaluate_plate_observation(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                plate_text=None,
                plate_confidence=0.0,
                evidence_uri=evidence_uri,
                extra_metadata={
                    "detection_mode": "yolo_no_plate_found",
                    "detected_boxes": [],
                    "detector_family": reg.detector_family,
                    "device": reg.device,
                },
            )
            return sig, prof

        best_bbox, det_conf = max(detections, key=lambda item: item[1])
        x1, y1, x2, y2 = [max(0, int(c)) for c in best_bbox]
        crop = frame[y1:y2, x1:x2]
        ocr_res = combine_plate_ocr_engines(
            crop,
            primary=self.primary_ocr,
            secondary=self.secondary_ocr,
            thresholds=self.thresholds,
        )
        if ocr_res.plate_text:
            combined_conf = round(min(det_conf, ocr_res.confidence), 3)
        elif ocr_res.disagreed:
            combined_conf = round(min(det_conf, ocr_res.confidence), 3)
        else:
            combined_conf = round(det_conf * 0.4, 3)

        extra = self._ocr_metadata(
            ocr_res=ocr_res,
            detection_mode="yolo_plate_crop",
            detected_boxes=[{"bbox": best_bbox, "confidence": round(det_conf, 3)}],
            detector_family=reg.detector_family,
            device=reg.device,
        )
        return self.evaluate_plate_observation(
            pass_id=pass_id,
            site_id=site_id,
            sensor_id=sensor_id,
            plate_text=ocr_res.plate_text,
            plate_confidence=combined_conf,
            evidence_uri=evidence_uri,
            ocr_disagreed=ocr_res.disagreed,
            extra_metadata=extra,
        )

    @staticmethod
    def _ocr_metadata(
        *,
        ocr_res: CombinedOCRResult,
        detection_mode: str,
        detected_boxes: List[Dict[str, object]],
        detector_family: str,
        device: str,
    ) -> Dict[str, object]:
        return {
            "detection_mode": detection_mode,
            "detected_boxes": detected_boxes,
            "detector_family": detector_family,
            "device": device,
            "ocr_agreement": ocr_res.agreement,
            "degraded": ocr_res.degraded,
            "model_a": ocr_res.model_a,
            "model_b": ocr_res.model_b,
        }

    @staticmethod
    def _score_vehicle_record(profile: VehicleProfile, reference_year: int) -> Tuple[float, List[str]]:
        score = 0.0
        issues: List[str] = []
        if not profile.fitness_valid:
            score += 0.45
            issues.append("expired_fitness")
        if not profile.insurance_valid:
            score += 0.25
            issues.append("expired_insurance")
        if not profile.puc_valid:
            score += 0.15
            issues.append("expired_puc")
        if profile.prior_verified_violations >= 3:
            score += 0.20
            issues.append("repeat_violations")
        elif profile.prior_verified_violations >= 1:
            score += 0.08
            issues.append("prior_violation_history")
        age = max(0, reference_year - profile.registration_year)
        if age >= 12:
            score += 0.10
            issues.append("aging_heavy_vehicle")
        return min(1.0, score), issues
