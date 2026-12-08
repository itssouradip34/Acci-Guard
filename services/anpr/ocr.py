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

    def __init__(
        self,
        model_name: Optional[str] = None,
        unverified_confidence_fallback: Optional[float] = None,
    ) -> None:
        defaults = ANPRThresholds()
        self.model_name = model_name or defaults.fast_plate_ocr_model
        self.unverified_confidence_fallback = (
            unverified_confidence_fallback
            if unverified_confidence_fallback is not None
            else defaults.ocr_unverified_confidence_fallback
        )
        self._recognizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._recognizer is not None:
            return
        from fast_plate_ocr import LicensePlateRecognizer

        self._recognizer = LicensePlateRecognizer(self.model_name)

    @staticmethod
    def _extract_real_confidence(item: Any) -> Optional[float]:
        char_probs = getattr(item, "char_probs", None)
        if char_probs is not None:
            arr = np.asarray(char_probs, dtype=float).ravel()
            if arr.size > 0:
                return float(np.mean(arr))
        direct_conf = getattr(item, "confidence", None)
        if isinstance(direct_conf, (int, float)):
            return float(direct_conf)
        return None

    def read(self, crop: np.ndarray) -> Tuple[Optional[str], float]:
        if crop is None or crop.size == 0:
            return None, 0.0
        self._ensure_loaded()
        try:
            output = self._recognizer.run(crop, return_confidence=True)
        except TypeError:
            output = self._recognizer.run(crop)

        text_raw: Optional[str] = None
        real_conf: Optional[float] = None

        if isinstance(output, tuple) and len(output) == 2:
            plates, confs = output
            first_plate = plates[0] if isinstance(plates, (list, tuple)) and plates else plates
            text_raw = str(first_plate or "")
            if isinstance(confs, (list, tuple, np.ndarray)) and len(confs) > 0:
                arr = np.asarray(confs[0] if isinstance(confs[0], (list, tuple, np.ndarray)) else confs, dtype=float)
                if arr.size > 0:
                    real_conf = float(np.mean(arr))
            elif isinstance(confs, (int, float)):
                real_conf = float(confs)
        elif isinstance(output, (list, tuple)) and output:
            first = output[0]
            if isinstance(first, str):
                text_raw = first
            else:
                text_raw = getattr(first, "plate", None) or getattr(first, "text", None)
                if text_raw is None:
                    text_raw = str(first)
                real_conf = self._extract_real_confidence(first)
        elif isinstance(output, str):
            text_raw = output
        elif output is not None:
            text_raw = getattr(output, "plate", None) or getattr(output, "text", None)
            real_conf = self._extract_real_confidence(output)

        norm = normalize_plate_text(text_raw or "")
        if not norm:
            return None, 0.0

        # Never invent a passing confidence when the library does not return one.
        if real_conf is None:
            return norm, round(max(0.0, min(1.0, self.unverified_confidence_fallback)), 4)
        return norm, round(max(0.0, min(1.0, real_conf)), 4)


class EasyOCRReader:
    """Secondary independent OCR engine wrapping EasyOCR."""

    engine_name = "easyocr"

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = (device or get_settings().device).strip()
        self.use_gpu = self.device.lower().startswith("cuda")
        self._reader: Any = None

    def _ensure_loaded(self) -> None:
        if self._reader is not None:
            return
        import easyocr

        self._reader = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)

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
    cfg = thresholds or ANPRThresholds()
    if key == "fast_plate_ocr":
        return FastPlateOCR(
            model_name=cfg.fast_plate_ocr_model,
            unverified_confidence_fallback=cfg.ocr_unverified_confidence_fallback,
        )
    if key == "easyocr":
        return EasyOCRReader(device=get_settings().device)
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
    # If the other engine returned nothing at all, apply a confidence penalty.
    if text_a != text_b:
        one_returned_nothing = bool(text_a) != bool(text_b)
        mult = cfg.ocr_single_read_confidence_multiplier if one_returned_nothing else 1.0
        if valid_a and not valid_b:
            return CombinedOCRResult(
                plate_text=text_a,
                confidence=round(conf_a * mult, 4),
                agreement="single_read_a" if one_returned_nothing else "validator_resolved_a",
                disagreed=False,
                degraded=False,
                model_a=out_a,
                model_b=out_b,
            )
        if valid_b and not valid_a:
            return CombinedOCRResult(
                plate_text=text_b,
                confidence=round(conf_b * mult, 4),
                agreement="single_read_b" if one_returned_nothing else "validator_resolved_b",
                disagreed=False,
                degraded=False,
                model_a=out_a,
                model_b=out_b,
            )

    # Neither valid, or both valid with DIFFERENT plates -> route to manual_plate_check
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
