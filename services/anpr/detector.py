"""Phase 1 ANPR wrapper using ResQ-Guard YOLOv8 weights and VehicleRecordsProvider.

Never fabricates plates when unreadable or below confidence threshold (FR-3).
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from services.common.config import ANPRThresholds, get_settings, load_pilot_site_config
from services.common.records_provider import MockVehicleRecordsProvider, VehicleRecordsProvider
from services.common.schemas import ModuleSignal, VehicleProfile

from .plate_validator import format_plate_display, normalize_plate_text, validate_indian_plate


class YOLODetectorWrapper:
    """Lazy wrapper around Ultralytics YOLOv8 models sourced from ResQ-Guard."""

    def __init__(self, plate_model_path: str, vehicle_model_path: str) -> None:
        self.plate_model_path = Path(plate_model_path)
        self.vehicle_model_path = Path(vehicle_model_path)
        self._plate_model: Any = None
        self._vehicle_model: Any = None
        self._ocr_reader: Any = None

    def weights_available(self) -> Dict[str, bool]:
        return {
            "plate_model": self.plate_model_path.exists(),
            "vehicle_model": self.vehicle_model_path.exists(),
        }

    def _ensure_models_loaded(self) -> None:
        cache_dir = Path(".cache/ultralytics").resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_dir))

        if self._plate_model is None and self.plate_model_path.exists():
            from ultralytics import YOLO

            self._plate_model = YOLO(str(self.plate_model_path))
        if self._vehicle_model is None and self.vehicle_model_path.exists():
            from ultralytics import YOLO

            self._vehicle_model = YOLO(str(self.vehicle_model_path))

    def detect_plate_regions(
        self, frame: np.ndarray, conf_threshold: float = 0.25
    ) -> List[Tuple[List[float], float]]:
        """Run YOLOv8 license plate localization on a BGR frame."""
        if frame is None or frame.size == 0:
            return []
        self._ensure_models_loaded()
        if self._plate_model is None:
            return []
        results = self._plate_model.predict(
            frame, conf=conf_threshold, verbose=False, device="cpu"
        )
        boxes_out: List[Tuple[List[float], float]] = []
        if results and results[0].boxes is not None:
            for i in range(len(results[0].boxes)):
                xyxy = [float(v) for v in results[0].boxes.xyxy[i].tolist()]
                conf = float(results[0].boxes.conf[i].item())
                boxes_out.append((xyxy, conf))
        return boxes_out

    def read_plate_text(self, plate_crop: np.ndarray) -> Tuple[Optional[str], float]:
        """Run EasyOCR on a cropped plate image when enabled."""
        if plate_crop is None or plate_crop.size == 0:
            return None, 0.0
        try:
            if self._ocr_reader is None:
                import easyocr

                self._ocr_reader = easyocr.Reader(["en"], gpu=False, verbose=False)
            results = self._ocr_reader.readtext(plate_crop)
        except Exception:
            return None, 0.0
        if not results:
            return None, 0.0
        best_text = "".join(item[1] for item in results)
        avg_conf = float(sum(item[2] for item in results) / len(results))
        return normalize_plate_text(best_text), round(avg_conf, 4)


class ANPRService:
    """Evaluates plate reads and authorised vehicle registry status."""

    def __init__(
        self,
        records_provider: Optional[VehicleRecordsProvider] = None,
        thresholds: Optional[ANPRThresholds] = None,
        yolo_wrapper: Optional[YOLODetectorWrapper] = None,
    ) -> None:
        settings = get_settings()
        site_cfg = load_pilot_site_config()
        self.records_provider = records_provider or MockVehicleRecordsProvider()
        self.thresholds = thresholds or site_cfg.thresholds.anpr
        self.yolo_wrapper = yolo_wrapper or YOLODetectorWrapper(
            plate_model_path=settings.plate_model_path,
            vehicle_model_path=settings.vehicle_model_path,
        )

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
    ) -> Tuple[ModuleSignal, Optional[VehicleProfile]]:
        """Assess plate confidence + vehicle compliance records into a ModuleSignal."""
        norm = normalize_plate_text(plate_text or "")
        is_valid, format_reason = validate_indian_plate(norm)

        if not norm or plate_confidence < self.thresholds.min_plate_confidence or not is_valid:
            # FR-3: Never guess or fabricate a registration plate on low confidence.
            signal = ModuleSignal(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                module="anpr",
                finding="manual_plate_check",
                score=0.45,
                confidence=round(max(0.10, min(plate_confidence, 0.70)), 3),
                plate="UNREADABLE",
                plate_confidence=round(max(0.0, plate_confidence), 3),
                vehicle_category=observed_category or "unknown_heavy_vehicle",
                evidence_uri=evidence_uri,
                metadata={
                    "raw_plate_candidate": norm or None,
                    "format_valid": is_valid,
                    "reason": format_reason if not is_valid else "Below min_plate_confidence threshold",
                    "manual_check_required": True,
                },
            )
            return signal, None

        display_plate = format_plate_display(norm)
        profile = self.records_provider.lookup_by_plate(norm)
        if profile is None:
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
                metadata={
                    "record_found": False,
                    "format_reason": format_reason,
                },
            )
            return signal, None

        risk_score, issues = self._score_vehicle_record(profile, reference_year=reference_year)
        finding = "records_compliant" if not issues else f"records_flagged:{','.join(issues)}"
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
            metadata={
                "record_found": True,
                "fitness_valid": profile.fitness_valid,
                "puc_valid": profile.puc_valid,
                "insurance_valid": profile.insurance_valid,
                "prior_verified_violations": profile.prior_verified_violations,
                "vehicle_age_years": max(0, reference_year - profile.registration_year),
                "issues": issues,
            },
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
        """Run YOLOv8 plate detection + OCR on a camera frame."""
        detections = self.yolo_wrapper.detect_plate_regions(
            frame, conf_threshold=self.thresholds.yolo_plate_conf
        )
        if not detections:
            if ocr_full_frame_fallback:
                ocr_text, ocr_conf = self.yolo_wrapper.read_plate_text(frame)
                sig, prof = self.evaluate_plate_observation(
                    pass_id=pass_id,
                    site_id=site_id,
                    sensor_id=sensor_id,
                    plate_text=ocr_text,
                    plate_confidence=round(ocr_conf * 0.85, 3) if ocr_text else 0.0,
                    evidence_uri=evidence_uri,
                )
                sig.metadata["detection_mode"] = "full_frame_ocr_fallback"
                sig.metadata["detected_boxes"] = []
                return sig, prof

            sig, prof = self.evaluate_plate_observation(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=sensor_id,
                plate_text=None,
                plate_confidence=0.0,
                evidence_uri=evidence_uri,
            )
            sig.metadata["detection_mode"] = "yolo_no_plate_found"
            sig.metadata["detected_boxes"] = []
            return sig, prof

        best_bbox, det_conf = max(detections, key=lambda item: item[1])
        x1, y1, x2, y2 = [max(0, int(c)) for c in best_bbox]
        crop = frame[y1:y2, x1:x2]
        ocr_text, ocr_conf = self.yolo_wrapper.read_plate_text(crop)
        combined_conf = round(min(det_conf, ocr_conf) if ocr_text else det_conf * 0.4, 3)
        sig, prof = self.evaluate_plate_observation(
            pass_id=pass_id,
            site_id=site_id,
            sensor_id=sensor_id,
            plate_text=ocr_text,
            plate_confidence=combined_conf,
            evidence_uri=evidence_uri,
        )
        sig.metadata["detection_mode"] = "yolo_plate_crop"
        sig.metadata["detected_boxes"] = [{"bbox": best_bbox, "confidence": round(det_conf, 3)}]
        return sig, prof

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
