"""Run YOLOv8 predictions on the GC10-DET test split."""

from __future__ import annotations

import argparse
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Predict GC10-DET test images with trained YOLOv8 weights.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=root / "results" / "gc10_yolo_baseline" / "train" / "weights" / "best.pt",
        help="Path to trained best.pt.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=root / "data" / "gc10-det" / "test" / "images",
        help="Directory of test images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "gc10_yolo_baseline" / "predictions",
        help="Where rendered predictions are saved.",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-images", type=int, default=20)
    parser.add_argument("--device", default=None, help="CUDA device id, 'cpu', or None for auto.")
    return parser.parse_args()


def list_images(source: Path) -> list[Path]:
    if not source.exists():
        return []
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def main() -> int:
    args = parse_args()

    if not args.weights.exists():
        print(f"ERROR: trained weights not found: {args.weights}")
        print("Train first, or pass --weights path/to/best.pt.")
        return 1

    images = list_images(args.source)
    if not images:
        print(f"ERROR: no test images found under: {args.source}")
        print("Expected images in data/gc10-det/test/images/.")
        return 1

    try:
        import torch
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        print(f"ERROR: missing Python dependency: {exc.name}")
        print("Install dependencies first: pip install ultralytics pillow")
        return 1

    device = args.device
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    if device == "cpu" or not torch.cuda.is_available():
        print("WARNING: GPU not detected or CPU selected. Prediction will run on CPU.")

    selected = images[: args.max_images]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(args.weights))
    results = model.predict(
        source=[str(path) for path in selected],
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        save=True,
        project=str(args.output_dir.parent),
        name=args.output_dir.name,
        exist_ok=True,
        verbose=False,
    )

    for image_path, result in zip(selected, results):
        print(f"\nImage: {image_path}")
        if result.boxes is None or len(result.boxes) == 0:
            print("  no detections")
            continue

        names = result.names
        boxes_xyxy = result.boxes.xyxy.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        classes = result.boxes.cls.cpu().tolist()
        for cls, conf, bbox in zip(classes, confs, boxes_xyxy):
            class_id = int(cls)
            class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
            x1, y1, x2, y2 = bbox
            print(
                f"  class={class_name} confidence={conf:.4f} "
                f"bbox_xyxy=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})"
            )

    print(f"\nPrediction images saved to: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
