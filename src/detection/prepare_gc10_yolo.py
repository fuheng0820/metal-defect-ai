"""Convert the downloaded GC10-DET VOC XML layout into YOLO train/val/test files."""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path


CLASS_NAMES = [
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


@dataclass(frozen=True)
class Sample:
    xml_path: Path
    image_path: Path
    output_stem: str
    labels: list[str]
    primary_class: int


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare GC10-DET VOC XML annotations as YOLO detection data.")
    parser.add_argument(
        "--source",
        type=Path,
        default=project_root() / "data" / "raw" / "GC10-DET",
        help="Extracted GC10-DET folder.",
    )
    parser.add_argument("--output", type=Path, default=project_root() / "data" / "gc10-det")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Clear existing YOLO data under output first.")
    return parser.parse_args()


def class_id_from_name(name: str, folder: str) -> int:
    prefix = name.split("_", 1)[0]
    if prefix.isdigit():
        index = int(prefix)
        if 1 <= index <= len(CLASS_NAMES):
            return index - 1

    if folder.isdigit():
        index = int(folder)
        if 1 <= index <= len(CLASS_NAMES):
            return index - 1

    raise ValueError(f"Cannot infer GC10 class id from object name={name!r}, folder={folder!r}")


def index_images(source: Path) -> dict[str, list[Path]]:
    image_index: dict[str, list[Path]] = {}
    for folder in source.iterdir():
        if not (folder.is_dir() and folder.name.isdigit()):
            continue
        for image_path in folder.glob("*.jpg"):
            image_index.setdefault(image_path.name, []).append(image_path)
    return image_index


def choose_image(filename: str, xml_folder: str, object_class_ids: list[int], image_index: dict[str, list[Path]]) -> Path:
    candidates = image_index.get(filename, [])
    if not candidates:
        raise FileNotFoundError(f"No image found for XML filename: {filename}")

    if xml_folder.isdigit():
        preferred = [path for path in candidates if path.parent.name == xml_folder]
        if preferred:
            return preferred[0]

    for class_id in object_class_ids:
        preferred = [path for path in candidates if path.parent.name == str(class_id + 1)]
        if preferred:
            return preferred[0]

    return sorted(candidates, key=lambda p: str(p))[0]


def parse_sample(xml_path: Path, image_index: dict[str, list[Path]]) -> Sample:
    root = ET.parse(xml_path).getroot()
    filename = root.findtext("filename")
    xml_folder = root.findtext("folder", "")
    size = root.find("size")
    if filename is None or size is None:
        raise ValueError(f"Invalid XML missing filename/size: {xml_path}")

    width = float(size.findtext("width", "0"))
    height = float(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in XML: {xml_path}")

    labels: list[str] = []
    class_ids: list[int] = []
    for obj in root.findall("object"):
        name = obj.findtext("name", "")
        class_id = class_id_from_name(name, xml_folder)
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Object missing bndbox in XML: {xml_path}")

        xmin = max(float(box.findtext("xmin", "0")), 0.0)
        ymin = max(float(box.findtext("ymin", "0")), 0.0)
        xmax = min(float(box.findtext("xmax", "0")), width)
        ymax = min(float(box.findtext("ymax", "0")), height)
        if xmax <= xmin or ymax <= ymin:
            raise ValueError(f"Invalid bbox in XML: {xml_path}")

        x_center = ((xmin + xmax) / 2.0) / width
        y_center = ((ymin + ymax) / 2.0) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height
        labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")
        class_ids.append(class_id)

    if not labels:
        raise ValueError(f"No objects found in XML: {xml_path}")

    image_path = choose_image(filename, xml_folder, class_ids, image_index)
    return Sample(
        xml_path=xml_path,
        image_path=image_path,
        output_stem=xml_path.stem,
        labels=labels,
        primary_class=class_ids[0],
    )


def safe_clear_output(output: Path) -> None:
    root = project_root().resolve()
    output_resolved = output.resolve()
    if not output_resolved.is_relative_to(root):
        raise RuntimeError(f"Refusing to clear output outside project root: {output_resolved}")

    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            target = output_resolved / split / kind
            if target.exists():
                shutil.rmtree(target)
            target.mkdir(parents=True, exist_ok=True)


def split_samples(samples: list[Sample], train_ratio: float, val_ratio: float, seed: int) -> dict[str, list[Sample]]:
    by_class: dict[int, list[Sample]] = {idx: [] for idx in range(len(CLASS_NAMES))}
    for sample in samples:
        by_class[sample.primary_class].append(sample)

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for class_samples in by_class.values():
        rng.shuffle(class_samples)
        total = len(class_samples)
        train_n = int(total * train_ratio)
        val_n = int(total * val_ratio)
        splits["train"].extend(class_samples[:train_n])
        splits["val"].extend(class_samples[train_n : train_n + val_n])
        splits["test"].extend(class_samples[train_n + val_n :])

    for split_samples_ in splits.values():
        rng.shuffle(split_samples_)
    return splits


def write_yolo_dataset(splits: dict[str, list[Sample]], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "names.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")

    for split, samples in splits.items():
        images_dir = output / split / "images"
        labels_dir = output / split / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for sample in samples:
            suffix = sample.image_path.suffix.lower()
            image_out = images_dir / f"{sample.output_stem}{suffix}"
            label_out = labels_dir / f"{sample.output_stem}.txt"
            shutil.copy2(sample.image_path, image_out)
            label_out.write_text("\n".join(sample.labels) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if not args.source.exists():
        print(f"ERROR: source folder not found: {args.source}")
        return 1

    xml_dir = args.source / "lable"
    if not xml_dir.exists():
        print(f"ERROR: expected VOC XML folder not found: {xml_dir}")
        return 1

    if args.overwrite:
        safe_clear_output(args.output)
    else:
        for split in ("train", "val", "test"):
            (args.output / split / "images").mkdir(parents=True, exist_ok=True)
            (args.output / split / "labels").mkdir(parents=True, exist_ok=True)

    image_index = index_images(args.source)
    xml_paths = sorted(xml_dir.glob("*.xml"))
    samples = []
    skipped = []
    for xml_path in xml_paths:
        try:
            samples.append(parse_sample(xml_path, image_index))
        except ValueError as exc:
            if "No objects found" in str(exc):
                skipped.append(xml_path.name)
                continue
            raise
    splits = split_samples(samples, args.train_ratio, args.val_ratio, args.seed)
    write_yolo_dataset(splits, args.output)

    print(f"Converted XML files: {len(xml_paths)}")
    if skipped:
        print(f"Skipped empty XML files: {len(skipped)}")
        for name in skipped:
            print(f"  {name}")
    print(f"YOLO samples written: {sum(len(items) for items in splits.values())}")
    for split, items in splits.items():
        print(f"{split}: {len(items)}")
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
