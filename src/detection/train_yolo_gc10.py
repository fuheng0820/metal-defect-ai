"""Train a YOLOv8 baseline on GC10-DET."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from ultralytics import YOLO


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 on GC10-DET.")
    parser.add_argument("--data", type=Path, default=project_root() / "configs" / "gc10_yolo.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLOv8 model checkpoint.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", default="auto", help="Batch size or 'auto'.")
    parser.add_argument("--device", default=None, help="CUDA device id, 'cpu', or None for auto.")
    parser.add_argument(
        "--project",
        type=Path,
        default=project_root() / "results" / "gc10_yolo_baseline",
        help="Directory where Ultralytics training outputs are saved.",
    )
    parser.add_argument("--name", default="train", help="Run name inside the project directory.")
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def resolve_batch(batch_value: str):
    if isinstance(batch_value, int):
        return batch_value
    value = str(batch_value).strip().lower()
    if value == "auto":
        return -1
    return int(value)


def print_metrics(metrics) -> None:
    box = metrics.box
    print("Validation metrics:")
    print(f"  mAP50: {box.map50:.4f}")
    print(f"  Precision: {box.mp:.4f}")
    print(f"  Recall: {box.mr:.4f}")


def main() -> int:
    args = parse_args()
    args.data = args.data.resolve()
    args.project = args.project.resolve()

    if not args.data.exists():
        print(f"ERROR: data config not found: {args.data}")
        print("Run from the project root or pass --data configs/gc10_yolo.yaml.")
        return 1

    cuda_available = torch.cuda.is_available()
    selected_device = args.device
    if selected_device is None:
        selected_device = 0 if cuda_available else "cpu"

    if selected_device == "cpu" or not cuda_available:
        print("WARNING: No GPU detected or CPU device selected. YOLOv8 training on CPU will be very slow.")

    # Ultralytics resolves relative data paths from the current process directory.
    # Running from the project root makes data/gc10-det match configs/gc10_yolo.yaml.
    os.chdir(project_root())

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": resolve_batch(args.batch),
        "device": selected_device,
        "project": str(args.project),
        "name": args.name,
        "workers": args.workers,
        "exist_ok": True,
    }

    print("Starting YOLOv8 training with:")
    for key, value in train_kwargs.items():
        print(f"  {key}: {value}")

    model.train(**train_kwargs)

    best_path = args.project / args.name / "weights" / "best.pt"
    eval_model = YOLO(str(best_path)) if best_path.exists() else model
    metrics = eval_model.val(data=str(args.data), imgsz=args.imgsz, device=selected_device)
    print_metrics(metrics)

    print(f"Training outputs saved under: {args.project / args.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
