"""Lazy, cached model registry for KRSIP YOLO and vision models.

Supports switching detector families via config (KRSIP_DETECTOR_FAMILY:
yolo12 | yolo11 | yolov8), configurable device (cpu | cuda:0 | mps),
slot enable flags, and fallback to legacy plate weights with warning.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

import numpy as np
from pydantic import BaseModel

from services.common.config import AppSettings, get_settings

logger = logging.getLogger("krsip.model_registry")

DetectorFamily = Literal["yolo12", "yolo11", "yolov8"]
ModelSlot = Literal["plate", "vehicle", "smoke", "wheel_thermal"]


class ModelAvailability(BaseModel):
    slot: str
    enabled: bool
    available: bool
    path: str
    resolved_path: Optional[str] = None
    exists: bool
    loaded: bool
    fallback_used: bool = False
    load_error: Optional[str] = None
    detector_family: DetectorFamily
    device: str
    family_mismatch_warning: Optional[str] = None


@dataclass
class _RegisteredModel:
    slot: str
    path: Path
    enabled: bool = True
    fallback_path: Optional[Path] = None
    instance: Any = None
    resolved_path: Optional[Path] = None
    fallback_used: bool = False
    load_failed: bool = False
    load_error: Optional[str] = None


def _default_yolo_loader(model_path: str) -> Any:
    cache_dir = Path(".cache/ultralytics").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_dir))
    from ultralytics import YOLO

    return YOLO(model_path)


class ModelRegistry:
    """Centralized lazy loader and cache for YOLO detection models."""

    def __init__(
        self,
        settings: Optional[AppSettings] = None,
        yolo_loader: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.detector_family: DetectorFamily = self.settings.detector_family
        self.device: str = self.settings.device
        self._loader: Callable[[str], Any] = yolo_loader or _default_yolo_loader

        plate_path = Path(self.settings.plate_model_path)
        plate_fallback = plate_path.parent / "license_plate_yolov8.pt"

        self._slots: Dict[str, _RegisteredModel] = {
            "plate": _RegisteredModel(
                slot="plate",
                path=plate_path,
                enabled=self.settings.anpr_use_yolo,
                fallback_path=plate_fallback,
            ),
            "vehicle": _RegisteredModel(
                slot="vehicle",
                path=Path(self.settings.vehicle_model_path),
                enabled=self.settings.anpr_use_yolo,
            ),
            "smoke": _RegisteredModel(
                slot="smoke",
                path=Path(self.settings.smoke_model_path),
                enabled=self.settings.enable_smoke,
            ),
            "wheel_thermal": _RegisteredModel(
                slot="wheel_thermal",
                path=Path(self.settings.wheel_thermal_model_path),
                enabled=self.settings.enable_thermal_vision,
            ),
        }

    def _resolve_weights_path(self, entry: _RegisteredModel) -> Optional[Path]:
        if entry.path.exists():
            entry.resolved_path = entry.path
            entry.fallback_used = False
            return entry.path
        if entry.fallback_path is not None and entry.fallback_path.exists():
            if not entry.fallback_used:
                logger.warning(
                    "Configured %s weights '%s' not found; falling back to legacy weights '%s'.",
                    entry.slot,
                    entry.path,
                    entry.fallback_path,
                )
            entry.resolved_path = entry.fallback_path
            entry.fallback_used = True
            return entry.fallback_path
        entry.resolved_path = None
        entry.fallback_used = False
        return None

    def is_available(self, slot: str) -> bool:
        entry = self._slots.get(slot)
        if entry is None or not entry.enabled or entry.load_failed:
            return False
        return self._resolve_weights_path(entry) is not None

    def get_model(self, slot: str) -> Any:
        entry = self._slots.get(slot)
        if entry is None:
            raise KeyError(f"Unknown model slot '{slot}'.")
        if not entry.enabled or entry.load_failed:
            return None
        if entry.instance is not None:
            return entry.instance
        target = self._resolve_weights_path(entry)
        if target is None:
            return None
        try:
            entry.instance = self._loader(str(target))
        except ImportError as exc:
            logger.error(
                "Missing dependency while loading %s model from '%s': %s",
                slot,
                target,
                exc,
            )
            entry.load_failed = True
            entry.load_error = str(exc)
            entry.instance = None
            return None
        except Exception as exc:
            logger.error(
                "Failed to load %s model from '%s': %s",
                slot,
                target,
                exc,
            )
            entry.load_failed = True
            entry.load_error = str(exc)
            entry.instance = None
            return None
        return entry.instance

    def predict_boxes(
        self,
        slot: str,
        frame: np.ndarray,
        *,
        conf: float = 0.25,
        imgsz: int = 640,
    ) -> List[tuple[List[float], float, int]]:
        """Run YOLO detection on a BGR frame; returns [(xyxy, conf, cls_id), ...]."""
        entry = self._slots.get(slot)
        if entry is None or not entry.enabled or frame is None or frame.size == 0:
            return []
        model = self.get_model(slot)
        if model is None:
            return []
        try:
            results = model.predict(
                frame,
                conf=conf,
                imgsz=imgsz,
                device=self.device,
                verbose=False,
            )
        except NotImplementedError as exc:
            if self.device != "cpu" and "nms" in str(exc).lower():
                logger.warning(
                    "CUDA kernel unavailable for torchvision::nms on device '%s' (%s); falling back to cpu.",
                    self.device,
                    exc,
                )
                self.device = "cpu"
                results = model.predict(
                    frame,
                    conf=conf,
                    imgsz=imgsz,
                    device="cpu",
                    verbose=False,
                )
            else:
                raise
        detections: List[tuple[List[float], float, int]] = []
        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                xyxy = [float(v) for v in boxes.xyxy[i].tolist()]
                box_conf = float(boxes.conf[i].item())
                cls_id = int(boxes.cls[i].item()) if getattr(boxes, "cls", None) is not None else 0
                detections.append((xyxy, box_conf, cls_id))
        return detections

    def report_availability(self) -> Dict[str, ModelAvailability]:
        report: Dict[str, ModelAvailability] = {}
        for slot, entry in self._slots.items():
            resolved = self._resolve_weights_path(entry) if entry.enabled else None
            active_path = resolved or entry.path
            mismatch: Optional[str] = None
            if self.detector_family == "yolo12" and "yolov8" in active_path.name.lower():
                mismatch = (
                    "Configured detector_family is yolo12, but active weights filename indicates yolov8. "
                    "Retrain on yolo12 before production use."
                )
            report[slot] = ModelAvailability(
                slot=slot,
                enabled=entry.enabled,
                available=bool(entry.enabled and resolved is not None and not entry.load_failed),
                path=str(entry.path),
                resolved_path=str(resolved) if resolved is not None else None,
                exists=resolved is not None if entry.enabled else entry.path.exists(),
                loaded=entry.instance is not None,
                fallback_used=entry.fallback_used,
                load_error=entry.load_error,
                detector_family=self.detector_family,
                device=self.device,
                family_mismatch_warning=mismatch,
            )
        return report

    def clear_cache(self) -> None:
        for entry in self._slots.values():
            entry.instance = None
            entry.load_failed = False
            entry.load_error = None
