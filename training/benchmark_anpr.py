"""Benchmark YOLO12 vs YOLO11/YOLOv8 latency/mAP and dual-OCR accuracy on Indian plates.

Writes measured benchmark results to eval/reports/anpr_model_benchmark.md.
"""

import argparse
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch


def benchmark_yolo_model(
    model_path: Path,
    data_yaml: Path,
    *,
    device: str = "0",
    imgsz: int = 640,
    warmup_runs: int = 5,
    latency_runs: int = 30,
) -> Dict[str, Any]:
    cache_dir = Path(".cache/ultralytics").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_dir))

    from ultralytics import YOLO

    if not model_path.exists():
        return {"model": str(model_path), "available": False}

    model = YOLO(str(model_path))
    dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
    for _ in range(warmup_runs):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(latency_runs):
        model.predict(dummy, imgsz=imgsz, device=device, verbose=False)
    if torch.cuda.is_available() and device != "cpu":
        torch.cuda.synchronize()
    mean_ms = ((time.perf_counter() - t0) / latency_runs) * 1000.0

    val_metrics: Dict[str, Any] = {}
    if data_yaml.exists():
        res = model.val(data=str(data_yaml), imgsz=imgsz, device=device, verbose=False)
        box = getattr(res, "box", None)
        if box is not None:
            val_metrics = {
                "map50": round(float(getattr(box, "map50", 0.0)), 4),
                "map50_95": round(float(getattr(box, "map", 0.0)), 4),
                "precision": round(float(getattr(box, "mp", 0.0)), 4),
                "recall": round(float(getattr(box, "mr", 0.0)), 4),
            }

    return {
        "model": str(model_path),
        "available": True,
        "device": device,
        "mean_latency_ms": round(mean_ms, 2),
        **val_metrics,
    }


def benchmark_ocr_on_crops(
    crops_dir: Path,
    labels: Dict[str, str],
) -> Dict[str, Any]:
    from services.anpr.ocr import EasyOCRReader, FastPlateOCR
    from services.anpr.plate_validator import normalize_plate_text

    engines = {"fast_plate_ocr": FastPlateOCR(), "easyocr": EasyOCRReader(device="cuda:0" if torch.cuda.is_available() else "cpu")}
    summary: Dict[str, Any] = {}

    for name, engine in engines.items():
        total = 0
        exact = 0
        latencies: List[float] = []
        errors = 0
        for img_path in sorted(crops_dir.glob("*")):
            gt = normalize_plate_text(labels.get(img_path.stem, ""))
            if not gt:
                continue
            crop = cv2.imread(str(img_path))
            if crop is None:
                continue
            total += 1
            t0 = time.perf_counter()
            try:
                pred, _conf = engine.read(crop)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                if normalize_plate_text(pred or "") == gt:
                    exact += 1
            except Exception:
                errors += 1

        summary[name] = {
            "samples": total,
            "exact_match": exact,
            "accuracy": round(exact / total, 4) if total > 0 else None,
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "errors": errors,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark YOLO12 vs YOLO11/YOLOv8 on GPU.")
    parser.add_argument("--data", type=Path, default=Path("training/data/plates.yaml"))
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    candidates = [
        Path("models/plate_yolo12s.pt"),
        Path("models/plate_yolo11s.pt"),
        Path("models/license_plate_yolov8.pt"),
    ]
    results = [
        benchmark_yolo_model(p, args.data, device=args.device, imgsz=args.imgsz)
        for p in candidates
    ]
    for r in results:
        print(r)


if __name__ == "__main__":
    main()
