"""Two-engine ANPR OCR protocol, adapters, and combination policy."""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, Tuple

import numpy as np

from services.common.config import ANPRThresholds, get_settings

from .plate_validator import normalize_plate_text, validate_indian_plate


class PlateOCR(Protocol):
    """Protocol for independent license-plate OCR engines."""

    engine_name: str

    def read(self, crop: np.ndarray) -> Tuple[Optional[str], float]:
        """Return (plate_text, confidence) for a cropped plate image."""
        ...


class FastPlateOCR:
    """Primary ONNX-based plate OCR wrapping fast-plate-ocr."""

    engine_name = "fast_plate_ocr"

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or ANPRThresholds().fast_plate_ocr_model
        self._recognizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._recognizer is not None:
            return
        from fast_plate_ocr import LicensePlateRecognizer

        self._recognizer = LicensePlateRecognizer(self.model_name)

    def read(self, crop: np.ndarray) -> Tuple[Optional[str], float]:
        if crop is None or crop.size == 0:
            return None, 0.0
        self._ensure_loaded()
        try:
            output = self._recognizer.run(crop, return_confidence=True)
        except TypeError:
            output = self._recognizer.run(crop)

        text_raw: Optional[str] = None
        conf = 0.0
        if isinstance(output, tuple) and len(output) == 2:
            plates, confs = output
            text_raw = plates[0] if isinstance(plates, (list, tuple)) and plates else str(plates or "")
            if isinstance(confs, (list, tuple, np.ndarray)) and len(confs) > 0:
                conf = float(np.mean(confs[0]) if isinstance(confs[0], (list, tuple, np.ndarray)) else np.mean(confs))
            elif isinstance(confs, (int, float)):
                conf = float(confs)
        elif isinstance(output, (list, tuple)) and output:
            text_raw = str(output[0])
            conf = 0.80
        elif isinstance(output, str):
            text_raw = output
            conf = 0.80

        norm = normalize_plate_text(text_raw or "")
        if not norm:
            return None, 0.0
        return norm, round(max(0.0, min(1.0, conf)), 4)


class EasyOCRReader:
    """Secondary independent OCR engine wrapping EasyOCR."""

    engine_name = "easyocr"

    def __init__(self) -> None:
        self._reader: Any = None

    def _ensure_loaded(self) -> None:
        if self._reader is not None:
            return
        import easyocr

        self._reader = easyocr.Reader(["en"], gpu=False, verbose=False)

    def read(self, crop: np.ndarray) -> Tuple[Optional[str], float]:
        if crop is None or crop.size == 0:
            return None, 0.0
        self._ensure_loaded()
        results = self._reader.readtext(crop)
        if not results:
            return None, 0.0
        best_text = "".join(item[1] for item in results)
        avg_conf = float(sum(item[2] for item in results) / len(results))
        norm = normalize_plate_text(best_text)
        if not norm:
            return None, 0.0
        return norm, round(max(0.0, min(1.0, avg_conf)), 4)


def build_ocr_engine(engine_name: str, thresholds: Optional[ANPRThresholds] = None) -> PlateOCR:
    key = engine_name.strip().lower()
    if key == "fast_plate_ocr":
        return FastPlateOCR(model_name=(thresholds.fast_plate_ocr_model if thresholds else None))
    if key == "easyocr":
        return EasyOCRReader()
    raise ValueError(f"Unsupported OCR engine '{engine_name}'.")


@dataclass
class CombinedOCRResult:
    plate_text: Optional[str]
    confidence: float
    agreement: str
    disagreed: bool
    degraded: bool
    model_a: Dict[str, Any] = field(default_factory=dict)
    model_b: Dict[str, Any] = field(default_factory=dict)


def _run_single_ocr(engine: Optional[PlateOCR], slot_name: str, crop: np.ndarray) -> Dict[str, Any]:
    if engine is None:
        return {
            "engine": slot_name,
            "available": False,
            "text": None,
            "confidence": 0.0,
            "valid_format": False,
            "error": "Engine not configured",
        }
    try:
        raw_text, conf = engine.read(crop)
        norm = normalize_plate_text(raw_text or "")
        is_valid, reason = validate_indian_plate(norm)
        return {
            "engine": getattr(engine, "engine_name", slot_name),
            "available": True,
            "text": norm or None,
            "confidence": round(max(0.0, min(1.0, float(conf))), 4),
            "valid_format": is_valid,
            "format_reason": reason,
        }
    except Exception as exc:
        return {
            "engine": getattr(engine, "engine_name", slot_name),
            "available": False,
            "text": None,
            "confidence": 0.0,
            "valid_format": False,
            "error": str(exc),
        }


def combine_plate_ocr_engines(
    crop: np.ndarray,
    *,
    primary: Optional[PlateOCR] = None,
    secondary: Optional[PlateOCR] = None,
    thresholds: Optional[ANPRThresholds] = None,
) -> CombinedOCRResult:
    """Run primary (A) and secondary (B) OCR on a crop and fuse per Sections 3.1 & 4."""
    cfg = thresholds or ANPRThresholds()
    settings = get_settings()
    engine_a = primary if primary is not None else build_ocr_engine(settings.plate_ocr_primary, cfg)
    engine_b = secondary if secondary is not None else build_ocr_engine(settings.plate_ocr_secondary, cfg)

    out_a = _run_single_ocr(engine_a, "model_a", crop)
    out_b = _run_single_ocr(engine_b, "model_b", crop)

    avail_a = bool(out_a["available"])
    avail_b = bool(out_b["available"])

    if not avail_a and not avail_b:
        return CombinedOCRResult(
            plate_text=None,
            confidence=0.0,
            agreement="both_unavailable",
            disagreed=False,
            degraded=True,
            model_a=out_a,
            model_b=out_b,
        )

    if avail_a != avail_b:
        active = out_a if avail_a else out_b
        scaled_conf = round(active["confidence"] * cfg.ocr_single_engine_confidence_multiplier, 4)
        return CombinedOCRResult(
            plate_text=active["text"] if active["valid_format"] else None,
            confidence=scaled_conf if active["text"] else 0.0,
            agreement="single_engine_degraded",
            disagreed=False,
            degraded=True,
            model_a=out_a,
            model_b=out_b,
        )

    text_a = out_a["text"]
    text_b = out_b["text"]
    conf_a = float(out_a["confidence"])
    conf_b = float(out_b["confidence"])
    valid_a = bool(out_a["valid_format"])
    valid_b = bool(out_b["valid_format"])

    # Agree and valid Indian plate format -> min confidence (+ configurable bonus, default 0.0)
    if text_a and text_a == text_b and valid_a:
        combined_conf = min(1.0, min(conf_a, conf_b) + cfg.ocr_agreement_confidence_bonus)
        return CombinedOCRResult(
            plate_text=text_a,
            confidence=round(combined_conf, 4),
            agreement="agree",
            disagreed=False,
            degraded=False,
            model_a=out_a,
            model_b=out_b,
        )

    # Differ: if exactly one passes Indian plate format validator, take the valid one.
    if text_a != text_b:
        if valid_a and not valid_b:
            return CombinedOCRResult(
                plate_text=text_a,
                confidence=round(conf_a, 4),
                agreement="validator_resolved_a",
                disagreed=False,
                degraded=False,
                model_a=out_a,
                model_b=out_b,
            )
        if valid_b and not valid_a:
            return CombinedOCRResult(
                plate_text=text_b,
                confidence=round(conf_b, 4),
                agreement="validator_resolved_b",
                disagreed=False,
                degraded=False,
                model_a=out_a,
                model_b=out_b,
            )

    # Neither valid, or both valid with DIFFERENT plates -> true disagreement / manual_plate_check
    has_conflict = bool(text_a and text_b and text_a != text_b)
    disagree_conf = round(min(conf_a, conf_b) * cfg.ocr_disagreement_confidence_multiplier, 4)
    return CombinedOCRResult(
        plate_text=None,
        confidence=disagree_conf if (text_a or text_b) else 0.0,
        agreement="disagree" if has_conflict else "unreadable",
        disagreed=has_conflict,
        degraded=False,
        model_a=out_a,
        model_b=out_b,
    )
