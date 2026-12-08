"""GPU training script for KRSIP YOLOv12 Indian license plate detector.

Tuned for 4 GB VRAM GPUs (e.g. NVIDIA GeForce RTX 2050) using AMP and small batches.
Outputs trained weights to models/plate_yolo12s.pt (or specified output path).
"""

import argparse
import os
import shutil
from pathlib import Path

import torch


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return requested


def train_plate_detector(
    *,
    data_yaml: Path,
    base_weights: str = "yolo12s.pt",
    output_path: Path = Path("models/plate_yolo12s.pt"),
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 4,
    device: str = "0",
    project_dir: Path = Path("training/runs"),
    run_name: str = "plate_yolo12s",
) -> Path:
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML '{data_yaml}' not found. Provide a YOLO-format Indian plate dataset."
        )

    cache_dir = Path(".cache/ultralytics").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache_dir))

    from ultralytics import YOLO

    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("GPU device requested but CUDA is not available.")

    model = YOLO(base_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        amp=True,
        workers=2,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
    )

    save_dir = Path(getattr(results, "save_dir", project_dir / run_name))
    best_weights = save_dir / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Expected trained weights at '{best_weights}', not found.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, output_path)
    print(f"[OK] Saved trained weights to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv12 plate detector on GPU.")
    parser.add_argument("--data", type=Path, default=Path("training/data/plates.yaml"))
    parser.add_argument("--weights", type=str, default="yolo12s.pt")
    parser.add_argument("--out", type=Path, default=Path("models/plate_yolo12s.pt"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4, help="Keep <= 8 for 4GB RTX 2050 VRAM")
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()

    train_plate_detector(
        data_yaml=args.data,
        base_weights=args.weights,
        output_path=args.out,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )


if __name__ == "__main__":
    main()
