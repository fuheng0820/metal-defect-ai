"""Prepare local GC10-DET data into the platform YOLO dataset layout.

Supported inputs:
- Already-labeled YOLO dataset with data.yaml/images/labels.
- Raw GC10-DET VOC/XML layout with lable/*.xml and image folders 1..10.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

try:
    from scripts.check_yolo_dataset import (
        DEFAULT_DATASET_DIR,
        EXPECTED_GC10_CLASSES,
        IMAGE_EXTENSIONS,
        check_dataset,
    )
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from check_yolo_dataset import DEFAULT_DATASET_DIR, EXPECTED_GC10_CLASSES, IMAGE_EXTENSIONS, check_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = PROJECT_ROOT / "storage" / "outputs" / "dataset_reports" / "prepare_gc10_summary.json"
SPLITS = ["train", "val", "test"]


@dataclass(frozen=True)
class ConvertedSample:
    image_path: Path
    output_stem: str
    labels: list[str]
    primary_class_id: int


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare GC10-DET data for YOLOv8n training.")
    parser.add_argument("--source", required=True, help="Source GC10-DET directory.")
    parser.add_argument("--output", default=str(DEFAULT_DATASET_DIR), help="Output dataset directory.")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--copy", action="store_true", help="Accepted for compatibility; files are copied by default.")
    parser.add_argument("--overwrite", action="store_true", help="Clear output images/labels before writing.")
    parser.add_argument("--seed", type=int, default=20260706)
    args = parser.parse_args()

    summary = prepare_dataset(
        source=Path(args.source),
        output=Path(args.output),
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        overwrite=args.overwrite,
        seed=args.seed,
    )
    print_summary(summary)
    return 0


def prepare_dataset(
    source: Path,
    output: Path = DEFAULT_DATASET_DIR,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    overwrite: bool = False,
    seed: int = 20260706,
) -> dict[str, Any]:
    """Prepare GC10-DET into storage/datasets/yolo_defect."""
    source = source.resolve()
    output = output.resolve()
    summary: dict[str, Any] = {
        "status": "not_started",
        "created_at": _now(),
        "source": str(source),
        "output": str(output),
        "message": "",
        "copied_images": 0,
        "copied_labels": 0,
        "splits": {},
        "summary_path": str(SUMMARY_PATH),
    }

    if not source.exists():
        summary.update({"status": "missing_source", "message": f"source 目录不存在：{source}"})
        return _write_summary(summary)

    if overwrite:
        _clear_output_dataset(output)
    output.mkdir(parents=True, exist_ok=True)
    _write_data_yaml(output)

    if _looks_like_yolo_dataset(source):
        summary.update(
            _prepare_from_yolo_source(
                source=source,
                output=output,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
            )
        )
    elif _looks_like_gc10_xml_source(source):
        summary.update(
            _prepare_from_gc10_xml_source(
                source=source,
                output=output,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                seed=seed,
            )
        )
    else:
        summary.update(
            {
                "status": "unsupported_format",
                "message": (
                    "当前仅支持已标注 YOLO 格式 GC10-DET 数据，或当前项目识别到的 "
                    "GC10-DET VOC/XML 结构（lable/*.xml + 1..10/*.jpg）。"
                ),
            }
        )
        return _write_summary(summary)

    output_report = check_dataset(output)
    summary["output_report"] = output_report
    if summary.get("status") == "completed":
        summary["message"] = "GC10-DET 数据已整理到平台目录。请先检查报告和标签预览，再开始训练。"
    return _write_summary(summary)


def print_summary(summary: dict[str, Any]) -> None:
    print("GC10-DET YOLO 数据整理")
    print("=" * 60)
    print(f"状态: {summary['status']}")
    print(f"source: {summary['source']}")
    print(f"output: {summary['output']}")
    print(f"message: {summary.get('message', '')}")
    print(f"copied_images: {summary.get('copied_images', 0)}")
    print(f"copied_labels: {summary.get('copied_labels', 0)}")
    print(f"summary: {summary.get('summary_path')}")
    if summary.get("skipped_xml"):
        print(f"skipped_xml: {len(summary['skipped_xml'])}")
    if summary.get("class_distribution"):
        print("class_distribution:")
        for name, count in summary["class_distribution"].items():
            print(f"- {name}: {count}")


def _prepare_from_yolo_source(
    source: Path,
    output: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, Any]:
    source_report = check_dataset(source, report_path=None)
    if source_report.get("nc") != 10 or source_report.get("names") != EXPECTED_GC10_CLASSES:
        return {
            "status": "invalid_classes",
            "message": "source data.yaml 必须严格匹配 GC10-DET 10 类顺序，且不能包含 surface_defect。",
            "source_report": source_report,
        }

    split_map = _collect_source_splits(source, source_report)
    if not split_map:
        split_map = _split_flat_yolo_dataset(source, train_ratio, val_ratio, test_ratio)
    if not split_map:
        return {
            "status": "no_images",
            "message": "未在 source 中发现可整理的 YOLO 图片。请检查 images/ 和 labels/ 目录。",
            "source_report": source_report,
        }

    copied_images, copied_labels, split_summaries = _copy_split_pairs(split_map, output)
    return {
        "status": "completed",
        "input_format": "yolo",
        "copied_images": copied_images,
        "copied_labels": copied_labels,
        "splits": split_summaries,
    }


def _prepare_from_gc10_xml_source(
    source: Path,
    output: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, Any]:
    image_index = _index_raw_images(source)
    xml_paths = sorted((source / "lable").glob("*.xml"))
    samples: list[ConvertedSample] = []
    skipped_xml: list[str] = []
    class_counter: Counter[str] = Counter()

    for xml_path in xml_paths:
        try:
            sample = _parse_gc10_xml_sample(xml_path, image_index)
        except ValueError as exc:
            if "No objects found" in str(exc):
                skipped_xml.append(xml_path.name)
                continue
            raise
        samples.append(sample)
        for label in sample.labels:
            class_id = int(label.split()[0])
            class_counter[EXPECTED_GC10_CLASSES[class_id]] += 1

    if not samples:
        return {
            "status": "no_samples",
            "message": "GC10 XML 中未解析到有效目标样本。",
            "skipped_xml": skipped_xml,
        }

    split_samples = _split_converted_samples(samples, train_ratio, val_ratio, test_ratio, seed)
    copied_images = 0
    copied_labels = 0
    split_summaries: dict[str, Any] = {}
    for split, items in split_samples.items():
        image_out = output / "images" / split
        label_out = output / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        for sample in items:
            suffix = sample.image_path.suffix.lower()
            shutil.copy2(sample.image_path, image_out / f"{sample.output_stem}{suffix}")
            (label_out / f"{sample.output_stem}.txt").write_text("\n".join(sample.labels) + "\n", encoding="utf-8")
            copied_images += 1
            copied_labels += 1
        split_summaries[split] = {"images": len(items), "labels": len(items)}

    return {
        "status": "completed",
        "input_format": "gc10_voc_xml",
        "converted_xml": len(xml_paths),
        "skipped_xml": skipped_xml,
        "copied_images": copied_images,
        "copied_labels": copied_labels,
        "splits": split_summaries,
        "class_distribution": {name: int(class_counter.get(name, 0)) for name in EXPECTED_GC10_CLASSES},
    }


def _looks_like_yolo_dataset(source: Path) -> bool:
    return (source / "data.yaml").exists() and (
        (source / "labels").exists() or any((source / split / "labels").exists() for split in SPLITS)
    )


def _looks_like_gc10_xml_source(source: Path) -> bool:
    return (source / "lable").exists() and any((source / str(index)).exists() for index in range(1, 11))


def _write_data_yaml(output: Path) -> None:
    data = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 10,
        "names": EXPECTED_GC10_CLASSES,
    }
    with (output / "data.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, allow_unicode=True, sort_keys=False)


def _collect_source_splits(source: Path, source_report: dict[str, Any]) -> dict[str, list[tuple[Path, Path | None]]]:
    split_map: dict[str, list[tuple[Path, Path | None]]] = {}
    for split, item in (source_report.get("splits") or {}).items():
        image_dir = Path(item.get("image_dir") or "")
        label_dir = Path(item.get("label_dir") or "")
        if not image_dir.exists():
            continue
        pairs = []
        for image_path in _list_images(image_dir):
            label_path = label_dir / f"{image_path.stem}.txt"
            pairs.append((image_path, label_path if label_path.exists() else None))
        if pairs:
            split_map[split] = pairs
    return split_map


def _split_flat_yolo_dataset(
    source: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, list[tuple[Path, Path | None]]]:
    image_dir = source / "images"
    label_dir = source / "labels"
    if not image_dir.exists() or not label_dir.exists():
        return {}
    images = _list_images(image_dir)
    split_images = _split_items(images, train_ratio, val_ratio, test_ratio, seed=20260706)
    return {
        split: [(image_path, label_dir / f"{image_path.stem}.txt") for image_path in split_image_paths]
        for split, split_image_paths in split_images.items()
    }


def _copy_split_pairs(split_map: dict[str, list[tuple[Path, Path | None]]], output: Path) -> tuple[int, int, dict[str, Any]]:
    copied_images = 0
    copied_labels = 0
    split_summaries: dict[str, Any] = {}
    for split, pairs in split_map.items():
        image_out = output / "images" / split
        label_out = output / "labels" / split
        image_out.mkdir(parents=True, exist_ok=True)
        label_out.mkdir(parents=True, exist_ok=True)
        split_image_count = 0
        split_label_count = 0
        for image_path, label_path in pairs:
            shutil.copy2(image_path, image_out / image_path.name)
            copied_images += 1
            split_image_count += 1
            if label_path and label_path.exists():
                shutil.copy2(label_path, label_out / f"{image_path.stem}.txt")
                copied_labels += 1
                split_label_count += 1
        split_summaries[split] = {"images": split_image_count, "labels": split_label_count}
    return copied_images, copied_labels, split_summaries


def _index_raw_images(source: Path) -> dict[str, list[Path]]:
    image_index: dict[str, list[Path]] = {}
    for folder in source.iterdir():
        if not (folder.is_dir() and folder.name.isdigit()):
            continue
        for image_path in folder.iterdir():
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                image_index.setdefault(image_path.name, []).append(image_path)
    return image_index


def _parse_gc10_xml_sample(xml_path: Path, image_index: dict[str, list[Path]]) -> ConvertedSample:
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
        class_id = _class_id_from_gc10_name(name, xml_folder)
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

    image_path = _choose_raw_image(filename, xml_folder, class_ids, image_index)
    return ConvertedSample(image_path=image_path, output_stem=xml_path.stem, labels=labels, primary_class_id=class_ids[0])


def _class_id_from_gc10_name(name: str, folder: str) -> int:
    prefix = name.split("_", 1)[0]
    if prefix.isdigit():
        index = int(prefix)
        if 1 <= index <= len(EXPECTED_GC10_CLASSES):
            return index - 1
    if folder.isdigit():
        index = int(folder)
        if 1 <= index <= len(EXPECTED_GC10_CLASSES):
            return index - 1
    raise ValueError(f"Cannot infer GC10 class id from object name={name!r}, folder={folder!r}")


def _choose_raw_image(filename: str, xml_folder: str, class_ids: list[int], image_index: dict[str, list[Path]]) -> Path:
    candidates = image_index.get(filename, [])
    if not candidates:
        raise ValueError(f"No image found for XML filename: {filename}")
    if xml_folder.isdigit():
        preferred = [path for path in candidates if path.parent.name == xml_folder]
        if preferred:
            return preferred[0]
    for class_id in class_ids:
        preferred = [path for path in candidates if path.parent.name == str(class_id + 1)]
        if preferred:
            return preferred[0]
    return sorted(candidates, key=lambda path: str(path))[0]


def _split_converted_samples(
    samples: list[ConvertedSample],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, list[ConvertedSample]]:
    by_class: dict[int, list[ConvertedSample]] = {index: [] for index in range(len(EXPECTED_GC10_CLASSES))}
    for sample in samples:
        by_class[sample.primary_class_id].append(sample)

    rng = random.Random(seed)
    splits: dict[str, list[ConvertedSample]] = {"train": [], "val": [], "test": []}
    for class_samples in by_class.values():
        rng.shuffle(class_samples)
        split_items = _split_items(class_samples, train_ratio, val_ratio, test_ratio, seed)
        for split, items in split_items.items():
            splits[split].extend(items)
    for items in splits.values():
        rng.shuffle(items)
    return splits


def _split_items(items: list[Any], train_ratio: float, val_ratio: float, test_ratio: float, seed: int) -> dict[str, list[Any]]:
    items = list(items)
    random.Random(seed).shuffle(items)
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio <= 0:
        train_ratio, val_ratio, test_ratio = 0.8, 0.1, 0.1
        total_ratio = 1.0
    train_ratio, val_ratio, test_ratio = train_ratio / total_ratio, val_ratio / total_ratio, test_ratio / total_ratio
    train_end = int(len(items) * train_ratio)
    val_end = train_end + int(len(items) * val_ratio)
    splits = {
        "train": items[:train_end],
        "val": items[train_end:val_end],
        "test": items[val_end:],
    }
    if len(items) >= 3 and not splits["val"]:
        splits["val"].append(splits["train"].pop())
    if len(items) >= 3 and not splits["test"]:
        splits["test"].append(splits["train"].pop())
    return splits


def _list_images(image_dir: Path) -> list[Path]:
    if not image_dir.exists():
        return []
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def _clear_output_dataset(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for child_name in ["images", "labels"]:
        child = output / child_name
        if child.exists():
            shutil.rmtree(child)
    data_yaml = output / "data.yaml"
    if data_yaml.exists():
        data_yaml.unlink()


def _write_summary(summary: dict[str, Any]) -> dict[str, Any]:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


if __name__ == "__main__":
    raise SystemExit(main())
