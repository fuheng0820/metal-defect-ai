"""Check a GC10-DET dataset prepared in YOLO detection format.

Expected layout:
    data/gc10-det/
      train/images/*.jpg
      train/labels/*.txt
      val/images/*.jpg
      val/labels/*.txt
      test/images/*.jpg
      test/labels/*.txt
      names.txt                 optional

Each label line must be:
    class_id x_center y_center width height

where coordinates are normalized to [0, 1].
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_NAMES = [
    "punching_hole",
    "welding_line",
    "crescent_gap",
    "water_spot",
    "oil_spot",
    "silk_spot",
    "inclusion",
    "rolled_pit",
    "crease",
    "waist_folding",
]


class DatasetFormatError(RuntimeError):
    """Raised when the dataset is not in YOLO detection format."""


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check GC10-DET YOLO dataset format.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=project_root() / "data" / "gc10-det",
        help="Path to GC10-DET dataset root.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root() / "results" / "gc10_yolo_baseline" / "sample_labels",
        help="Where to save label visualization samples.",
    )
    parser.add_argument("--samples", type=int, default=5, help="Number of labeled samples to draw.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted(p for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def read_names(data_dir: Path) -> list[str]:
    candidates = [
        data_dir / "names.txt",
        data_dir / "classes.txt",
        data_dir / "class_names.txt",
    ]
    for path in candidates:
        if path.exists():
            names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if names:
                return names
    return DEFAULT_NAMES


def detect_non_yolo_hints(data_dir: Path) -> list[str]:
    hints = []
    if list(data_dir.rglob("*.xml")):
        hints.append("found VOC XML annotations (*.xml)")
    if list(data_dir.rglob("*.json")):
        hints.append("found JSON annotations (*.json), possibly COCO")
    if list(data_dir.rglob("*.csv")):
        hints.append("found CSV annotations (*.csv)")
    return hints


def require_yolo_layout(data_dir: Path) -> None:
    if not data_dir.exists():
        raise DatasetFormatError(
            f"Dataset directory does not exist: {data_dir}\n"
            "Put GC10-DET under data/gc10-det/ before running this script."
        )

    split_dirs = [data_dir / split for split in ("train", "val", "test")]
    has_split_layout = all((split / "images").exists() and (split / "labels").exists() for split in split_dirs)
    has_flat_layout = (data_dir / "images").exists() and (data_dir / "labels").exists()

    if has_split_layout or has_flat_layout:
        return

    hints = detect_non_yolo_hints(data_dir)
    hint_text = f" Detected: {', '.join(hints)}." if hints else ""
    raise DatasetFormatError(
        "GC10-DET is not in the expected YOLO layout.\n"
        "Expected either:\n"
        "  data/gc10-det/train/images + train/labels, val/images + val/labels, test/images + test/labels\n"
        "or a flat layout:\n"
        "  data/gc10-det/images + labels\n"
        f"{hint_text}\n"
        "Please convert annotations to YOLO txt files first: one label file per image, "
        "with rows formatted as 'class_id x_center y_center width height' using normalized coordinates."
    )


def collect_split_stats(data_dir: Path) -> tuple[dict[str, dict[str, int]], list[tuple[Path, Path, str]]]:
    splits = ["train", "val", "test"]
    if not all((data_dir / split).exists() for split in splits):
        splits = ["."]

    stats: dict[str, dict[str, int]] = {}
    labeled_pairs: list[tuple[Path, Path, str]] = []

    for split in splits:
        root = data_dir if split == "." else data_dir / split
        images_dir = root / "images"
        labels_dir = root / "labels"
        images = list_images(images_dir)
        labels = sorted(labels_dir.glob("*.txt")) if labels_dir.exists() else []
        split_name = "all" if split == "." else split
        stats[split_name] = {"images": len(images), "labels": len(labels)}

        for image_path in images:
            label_path = labels_dir / f"{image_path.stem}.txt"
            if label_path.exists() and label_path.stat().st_size > 0:
                labeled_pairs.append((image_path, label_path, split_name))

    return stats, labeled_pairs


def validate_image_label_match(data_dir: Path) -> None:
    splits = ["train", "val", "test"]
    if not all((data_dir / split).exists() for split in splits):
        splits = ["."]

    problems = []
    for split in splits:
        root = data_dir if split == "." else data_dir / split
        images_dir = root / "images"
        labels_dir = root / "labels"
        images = list_images(images_dir)
        labels = sorted(labels_dir.glob("*.txt")) if labels_dir.exists() else []

        image_stems = {path.stem for path in images}
        label_stems = {path.stem for path in labels}
        missing_labels = sorted(image_stems - label_stems)
        extra_labels = sorted(label_stems - image_stems)
        split_name = "all" if split == "." else split

        if missing_labels:
            examples = ", ".join(missing_labels[:5])
            problems.append(
                f"{split_name}: {len(missing_labels)} image(s) do not have matching label txt files. "
                f"Examples: {examples}"
            )
        if extra_labels:
            examples = ", ".join(extra_labels[:5])
            problems.append(
                f"{split_name}: {len(extra_labels)} label txt file(s) do not have matching images. "
                f"Examples: {examples}"
            )

    if problems:
        raise DatasetFormatError(
            "Image/label files do not match one-to-one.\n"
            + "\n".join(f"- {problem}" for problem in problems)
            + "\nEach image must have a same-stem .txt file under the corresponding labels/ directory."
        )


def parse_yolo_label(label_path: Path, num_classes: int) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    for line_no, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise DatasetFormatError(
                f"Invalid YOLO label at {label_path}:{line_no}. "
                "Expected 5 fields: class_id x_center y_center width height."
            )
        try:
            class_id = int(parts[0])
            x_center, y_center, width, height = map(float, parts[1:])
        except ValueError as exc:
            raise DatasetFormatError(
                f"Invalid numeric value at {label_path}:{line_no}. "
                "YOLO labels must contain numeric class and normalized bbox coordinates."
            ) from exc

        if class_id < 0 or class_id >= num_classes:
            raise DatasetFormatError(
                f"Class id {class_id} at {label_path}:{line_no} is outside names range 0-{num_classes - 1}."
            )
        if not all(0.0 <= value <= 1.0 for value in (x_center, y_center, width, height)):
            raise DatasetFormatError(
                f"Non-normalized bbox at {label_path}:{line_no}. "
                "YOLO requires x_center, y_center, width, height in [0, 1]."
            )
        if width <= 0 or height <= 0:
            raise DatasetFormatError(f"Invalid bbox size at {label_path}:{line_no}: width/height must be > 0.")
        boxes.append((class_id, x_center, y_center, width, height))
    return boxes


def draw_sample(image_path: Path, label_path: Path, names: list[str], output_path: Path) -> None:
    try:
        image = Image.open(image_path).convert("RGB")
    except OSError as exc:
        raise DatasetFormatError(f"Could not read image: {image_path}")
    draw = ImageDraw.Draw(image)

    width, height = image.size
    boxes = parse_yolo_label(label_path, len(names))
    for class_id, x_center, y_center, box_w, box_h in boxes:
        x1 = int((x_center - box_w / 2) * width)
        y1 = int((y_center - box_h / 2) * height)
        x2 = int((x_center + box_w / 2) * width)
        y2 = int((y_center + box_h / 2) * height)
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, width - 1), min(y2, height - 1)

        color = (255, 180, 0)
        label = names[class_id]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        text_bbox = draw.textbbox((x1, y1), label)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        label_y = max(y1 - text_h - 4, 0)
        draw.rectangle((x1, label_y, x1 + text_w + 4, label_y + text_h + 4), fill=color)
        draw.text((x1 + 2, label_y + 2), label, fill=(0, 0, 0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def main() -> int:
    args = parse_args()
    random.seed(args.seed)

    try:
        require_yolo_layout(args.data_dir)
        names = read_names(args.data_dir)
        stats, labeled_pairs = collect_split_stats(args.data_dir)

        print(f"Dataset root: {args.data_dir}")
        print(f"Classes ({len(names)}): {names}")
        for split, split_stats in stats.items():
            print(f"{split}: images={split_stats['images']}, labels={split_stats['labels']}")

        total_images = sum(item["images"] for item in stats.values())
        total_labels = sum(item["labels"] for item in stats.values())
        print(f"Total: images={total_images}, labels={total_labels}")

        if total_images == 0:
            raise DatasetFormatError("No images found. Put images under images/ folders before running checks.")
        if total_labels == 0:
            raise DatasetFormatError("No label txt files found. Convert annotations to YOLO labels first.")
        validate_image_label_match(args.data_dir)
        if not labeled_pairs:
            raise DatasetFormatError("No non-empty image/label pairs found for visualization.")

        selected = random.sample(labeled_pairs, k=min(args.samples, len(labeled_pairs)))
        for idx, (image_path, label_path, split) in enumerate(selected, start=1):
            out_path = args.output_dir / f"{idx:02d}_{split}_{image_path.stem}.jpg"
            draw_sample(image_path, label_path, names, out_path)
            print(f"Saved sample: {out_path}")

        print("Dataset check completed.")
        return 0
    except DatasetFormatError as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
