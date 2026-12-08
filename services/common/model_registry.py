"""Lazy, cached model registry for KRSIP YOLO and vision models.

Supports switching detector families via config (KRSIP_DETECTOR_FAMILY:
yolo12 | yolo11 | yolov8), configurable device (cpu | cuda:0 | mps),
and explicit availability reporting when model weights are absent.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

import numpy as np
from pydantic import BaseModel

from services.common.config import AppSettings, get_settings

DetectorFamily = Literal["yolo12", "yolo11", "yolov8"]
ModelSlot = Literal["plate", "vehicle", "smoke", "wheel_thermal"]


class ModelAvailability(BaseModel):
    slot: str
    path: str
    exists: bool
    loaded: bool
    detector_family: DetectorFamily
    device: str
    family_mismatch_warning: Optional[str] = None


@dataclass
class _RegisteredModel:
    slot: str
    path: Path
    enabled: bool = True
    instance: Any = None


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

        self._slots: Dict[str, _RegisteredModel] = {
            "plate": _RegisteredModel(
                slot="plate",
                path=Path(self.settings.plate_model_path),
                enabled=self.settings.anpr_use_yolo,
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

    def is_available(self, slot: str) -> bool:
        entry = self._slots.get(slot)
        if entry is None:
            return False
        return entry.path.exists()

    def get_model(self, slot: str) -> Any:
        entry = self._slots.get(slot)
        if entry is None:
            raise KeyError(f"Unknown model slot '{slot}'.")
        if entry.instance is not None:
            return entry.instance
        if not entry.path.exists():
            return None
        entry.instance = self._loader(str(entry.path))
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
        if frame is None or frame.size == 0:
            return []
        model = self.get_model(slot)
        if model is None:
            return []
        results = model.predict(
            frame,
            conf=conf,
            imgsz=imgsz,
            device=self.device,
            verbose=False,
        )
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
            path_str = str(entry.path)
            mismatch: Optional[str] = None
            lower_name = entry.path.name.lower()
            if self.detector_family == "yolo12" and "yolov8" in lower_name:
                mismatch = (
                    "Configured detector_family is yolo12, but weights filename indicates yolov8. "
                    "Retrain on yolo12 before production use."
                )
            report[slot] = ModelAvailability(
                slot=slot,
                path=path_str,
                exists=entry.path.exists(),
                loaded=entry.instance is not None,
                detector_family=self.detector_family,
                device=self.device,
                family_mismatch_warning=mismatch,
            )
        return report

    def clear_cache(self) -> None:
        for entry in self._slots.values():
            entry.instance = None
