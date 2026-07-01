"""Check Kaggle Severstal dataset structure and visualize RLE masks."""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from PIL import Image

from severstal_utils import (
    CLASS_NAMES,
    build_binary_mask_for_image,
    build_image_records,
    colorize_mask,
    create_fixed_split_records,
    decode_multiclass_mask,
    group_rows_by_image,
    image_shape,
    is_non_empty_rle,
    overlay_image_mask,
    read_split_csv,
    read_train_csv,
    validate_no_split_leakage,
    write_split_csv,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Check Severstal train.csv and visualize RLE masks.")
    parser.add_argument("--data-root", type=Path, default=root / "data" / "severstal")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "sample_masks",
    )
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    return parser.parse_args()


def list_images(images_dir: Path) -> list[Path]:
    return sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def resolve_image_path(images_dir: Path, image_id: str) -> Path | None:
    exact_path = images_dir / image_id
    if exact_path.exists():
        return exact_path

    stem = Path(image_id).stem
    for suffix in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def validate_structure(data_root: Path) -> tuple[Path, Path]:
    images_dir = data_root / "train_images"
    csv_path = data_root / "train.csv"
    missing = []
    if not data_root.exists():
        missing.append(str(data_root))
    if not images_dir.exists():
        missing.append(str(images_dir))
    if not csv_path.exists():
        missing.append(str(csv_path))

    if missing:
        raise FileNotFoundError(
            "Severstal dataset is not ready. Expected Kaggle format:\n"
            "  data/severstal/train_images/\n"
            "  data/severstal/train.csv\n"
            "Missing:\n  " + "\n  ".join(missing)
        )
    return images_dir, csv_path


def summarize_rows(rows: list[dict[str, str]], image_files: list[Path]) -> dict[str, object]:
    image_ids_from_files = {path.name for path in image_files}
    grouped = group_rows_by_image(rows)
    defective_image_ids = {
        image_id
        for image_id, image_rows in grouped.items()
        if any(is_non_empty_rle(row.get("EncodedPixels")) for row in image_rows)
    }

    class_counts = {}
    class_image_counts = {}
    for class_id, class_name in CLASS_NAMES.items():
        class_rows = [
            row
            for row in rows
            if str(row.get("ClassId", "")).strip() == str(class_id)
            and is_non_empty_rle(row.get("EncodedPixels"))
        ]
        class_counts[class_name] = len(class_rows)
        class_image_counts[class_name] = len({row["ImageId"] for row in class_rows})

    defective_in_folder = {
        image_id
        for image_id in defective_image_ids
        if image_id in image_ids_from_files or Path(image_id).stem in {path.stem for path in image_files}
    }
    return {
        "total_images": len(image_files),
        "csv_images": len(grouped),
        "defective_images": len(defective_image_ids),
        "defective_images_present": len(defective_in_folder),
        "non_defective_images": max(len(image_files) - len(defective_in_folder), 0),
        "class_counts": class_counts,
        "class_image_counts": class_image_counts,
        "grouped": grouped,
        "defective_image_ids": defective_image_ids,
    }


def split_paths(data_root: Path) -> tuple[Path, Path]:
    splits_dir = data_root / "splits"
    return splits_dir / "train_split.csv", splits_dir / "val_split.csv"


def load_or_create_splits(
    data_root: Path,
    image_files: list[Path],
    rows_by_image: dict[str, list[dict[str, str]]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]], bool]:
    train_split_path, val_split_path = split_paths(data_root)
    if train_split_path.exists() and val_split_path.exists():
        train_records = read_split_csv(train_split_path)
        val_records = read_split_csv(val_split_path)
        return train_records, val_records, False

    records = build_image_records(image_files, rows_by_image)
    train_records, val_records = create_fixed_split_records(records, val_ratio=val_ratio, seed=seed)
    write_split_csv(train_split_path, train_records)
    write_split_csv(val_split_path, val_records)
    return train_records, val_records, True


def summarize_split(records: list[dict[str, str]]) -> dict[str, object]:
    total = len(records)
    defective = sum(int(record["has_defect"]) for record in records)
    non_defective = total - defective
    class_counts = {
        class_name: sum(int(record[class_name]) for record in records)
        for class_name in CLASS_NAMES.values()
    }
    return {
        "total": total,
        "defective": defective,
        "non_defective": non_defective,
        "defective_ratio": defective / total if total else 0.0,
        "non_defective_ratio": non_defective / total if total else 0.0,
        "class_counts": class_counts,
    }


def write_summary(
    output_dir: Path,
    summary: dict[str, object],
    train_summary: dict[str, object],
    val_summary: dict[str, object],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir.parent / "dataset_summary.csv"
    class_counts = summary["class_counts"]
    class_image_counts = summary["class_image_counts"]

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["total_images_in_train_images", summary["total_images"]])
        writer.writerow(["unique_images_in_train_csv", summary["csv_images"]])
        writer.writerow(["defective_images_in_train_csv", summary["defective_images"]])
        writer.writerow(["defective_images_present_in_train_images", summary["defective_images_present"]])
        writer.writerow(["non_defective_images_in_train_images", summary["non_defective_images"]])
        writer.writerow(["train_images", train_summary["total"]])
        writer.writerow(["val_images", val_summary["total"]])
        writer.writerow(["train_defective_images", train_summary["defective"]])
        writer.writerow(["train_non_defective_images", train_summary["non_defective"]])
        writer.writerow(["train_defective_ratio", f"{train_summary['defective_ratio']:.6f}"])
        writer.writerow(["train_non_defective_ratio", f"{train_summary['non_defective_ratio']:.6f}"])
        writer.writerow(["val_defective_images", val_summary["defective"]])
        writer.writerow(["val_non_defective_images", val_summary["non_defective"]])
        writer.writerow(["val_defective_ratio", f"{val_summary['defective_ratio']:.6f}"])
        writer.writerow(["val_non_defective_ratio", f"{val_summary['non_defective_ratio']:.6f}"])
        writer.writerow([])
        writer.writerow(["class", "non_empty_rle_rows", "unique_defective_images"])
        for class_name in CLASS_NAMES.values():
            writer.writerow([class_name, class_counts[class_name], class_image_counts[class_name]])
        writer.writerow([])
        writer.writerow(["split", "class", "images_with_class"])
        for split_name, split_summary in [("train", train_summary), ("val", val_summary)]:
            split_class_counts = split_summary["class_counts"]
            for class_name in CLASS_NAMES.values():
                writer.writerow([split_name, class_name, split_class_counts[class_name]])


def visualize_samples(
    images_dir: Path,
    output_dir: Path,
    grouped: dict[str, list[dict[str, str]]],
    defective_image_ids: set[str],
    max_samples: int,
    seed: int,
) -> int:
    candidates = []
    for image_id in sorted(defective_image_ids):
        image_path = resolve_image_path(images_dir, image_id)
        if image_path is not None:
            candidates.append((image_id, image_path))

    if not candidates:
        print("No defective image files were found for visualization.")
        return 0

    rng = random.Random(seed)
    samples = rng.sample(candidates, k=min(max_samples, len(candidates)))
    output_dir.mkdir(parents=True, exist_ok=True)

    for index, (image_id, image_path) in enumerate(samples, start=1):
        shape = image_shape(image_path)
        image_rows = grouped[image_id]
        class_mask = decode_multiclass_mask(image_rows, shape=shape)
        binary_mask = build_binary_mask_for_image(image_rows, shape=shape)
        safe_name = Path(image_id).stem
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image.save(output_dir / f"{index:02d}_{safe_name}_original.jpg", quality=92)
            overlay_image_mask(image, binary_mask).save(
                output_dir / f"{index:02d}_{safe_name}_binary_overlay.jpg",
                quality=92,
            )

        Image.fromarray(colorize_mask(class_mask)).save(output_dir / f"{index:02d}_{safe_name}_class_mask.png")
        Image.fromarray((binary_mask * 255).astype("uint8")).save(
            output_dir / f"{index:02d}_{safe_name}_binary_mask.png"
        )
        for class_id, class_name in CLASS_NAMES.items():
            Image.fromarray((class_mask[:, :, class_id - 1] * 255).astype("uint8")).save(
                output_dir / f"{index:02d}_{safe_name}_{class_name}.png"
            )

    return len(samples)


def main() -> int:
    args = parse_args()
    try:
        images_dir, csv_path = validate_structure(args.data_root)
        image_files = list_images(images_dir)
        if not image_files:
            raise FileNotFoundError(f"No image files found in {images_dir}")
        rows = read_train_csv(csv_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    summary = summarize_rows(rows, image_files)
    rows_by_image = summary["grouped"]
    try:
        train_records, val_records, created_splits = load_or_create_splits(
            data_root=args.data_root,
            image_files=image_files,
            rows_by_image=rows_by_image,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    leakage = validate_no_split_leakage(train_records, val_records)
    if leakage:
        print(f"ERROR: train/val split leakage detected for ImageId: {sorted(leakage)[:10]}")
        return 1

    train_summary = summarize_split(train_records)
    val_summary = summarize_split(val_records)
    write_summary(args.output_dir, summary, train_summary, val_summary)
    saved = visualize_samples(
        images_dir=images_dir,
        output_dir=args.output_dir,
        grouped=rows_by_image,
        defective_image_ids=summary["defective_image_ids"],
        max_samples=args.max_samples,
        seed=args.seed,
    )

    print("Severstal dataset check finished.")
    print(f"Data root: {args.data_root}")
    print(f"Total images in train_images: {summary['total_images']}")
    print(f"Unique images in train.csv: {summary['csv_images']}")
    print(f"Defective images in train.csv: {summary['defective_images']}")
    print(f"Non-defective images in train_images: {summary['non_defective_images']}")
    for class_name in CLASS_NAMES.values():
        count = summary["class_counts"][class_name]
        image_count = summary["class_image_counts"][class_name]
        print(f"{class_name}: {count} non-empty RLE rows, {image_count} images")
    train_split_path, val_split_path = split_paths(args.data_root)
    print(f"Split files: {'created' if created_splits else 'reused'}")
    print(f"Train split: {train_split_path}")
    print(f"Val split: {val_split_path}")
    print(f"Train images: {train_summary['total']}")
    print(
        f"Train defective/non-defective: {train_summary['defective']}/"
        f"{train_summary['non_defective']} "
        f"({train_summary['defective_ratio']:.4f}/{train_summary['non_defective_ratio']:.4f})"
    )
    for class_name in CLASS_NAMES.values():
        print(f"Train {class_name}: {train_summary['class_counts'][class_name]}")
    print(f"Val images: {val_summary['total']}")
    print(
        f"Val defective/non-defective: {val_summary['defective']}/"
        f"{val_summary['non_defective']} "
        f"({val_summary['defective_ratio']:.4f}/{val_summary['non_defective_ratio']:.4f})"
    )
    for class_name in CLASS_NAMES.values():
        print(f"Val {class_name}: {val_summary['class_counts'][class_name]}")
    print("Train/val ImageId leakage: none")
    print(f"Saved mask visualizations: {saved}")
    print(f"Output directory: {args.output_dir}")
    print(f"Summary CSV: {args.output_dir.parent / 'dataset_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
