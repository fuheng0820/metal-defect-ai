"""Render GC10-DET YOLO label previews for quick visual QA."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageDraw

try:
    from scripts.check_yolo_dataset import DEFAULT_DATASET_DIR, EXPECTED_GC10_CLASSES, IMAGE_EXTENSIONS
except ModuleNotFoundError:  # pragma: no cover - direct script execution
    from check_yolo_dataset import DEFAULT_DATASET_DIR, EXPECTED_GC10_CLASSES, IMAGE_EXTENSIONS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "storage" / "outputs" / "label_preview"


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize YOLO labels for GC10-DET 10 classes.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR), help="YOLO dataset root directory.")
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--num", type=int, default=20)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_DIR), help="Output preview directory.")
    args = parser.parse_args()

    summary = visualize_labels(Path(args.dataset), args.split, int(args.num), Path(args.output))
    print_summary(summary)
    return 0


def visualize_labels(dataset: Path, split: str = "train", num: int = 20, output: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Any]:
    dataset = dataset.resolve()
    output = output.resolve()
    warnings: list[str] = []
    class_counter: Counter[str] = Counter()
    summary: dict[str, Any] = {
        "status": "not_started",
        "checked_at": _now(),
        "dataset": str(dataset),
        "split": split,
        "sampled_images": 0,
        "rendered_images": 0,
        "missing_label_count": 0,
        "bad_label_count": 0,
        "class_distribution_in_sample": {name: 0 for name in EXPECTED_GC10_CLASSES},
        "output_dir": str(output),
        "warnings": warnings,
    }

    if not dataset.exists():
        summary.update(
            {
                "status": "missing_dataset",
                "message": "当前未检测到 GC10-DET YOLO 数据集，请按 storage/datasets/yolo_defect/ 结构准备数据。",
            }
        )
        return _write_summary(summary, output)

    data = _read_yaml(dataset / "data.yaml")
    image_dir = _split_path(dataset, data.get(split), default=f"images/{split}")
    label_dir = _label_dir_for_split(dataset, image_dir, split)
    image_paths = _list_images(image_dir)
    if not image_paths:
        summary.update(
            {
                "status": "missing_images",
                "message": f"未在 {image_dir} 找到 {split} 图片。",
            }
        )
        return _write_summary(summary, output)

    sample = image_paths[:]
    random.Random(20260706).shuffle(sample)
    sample = sample[: max(num, 0)]
    output.mkdir(parents=True, exist_ok=True)

    rendered = 0
    missing_label_count = 0
    bad_label_count = 0
    for image_path in sample:
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_label_count += 1
            warnings.append(f"label 缺失：{label_path}")
            continue

        try:
            with Image.open(image_path) as raw_image:
                image = raw_image.convert("RGB")
        except Exception as exc:  # noqa: BLE001
            bad_label_count += 1
            warnings.append(f"图片读取失败：{image_path}，{exc}")
            continue

        draw = ImageDraw.Draw(image)
        valid_box_count = 0
        for line_number, line in enumerate(label_path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
            parsed = _parse_label_line(line)
            if parsed is None:
                bad_label_count += 1
                warnings.append(f"bbox 非法：{label_path}:{line_number}")
                continue
            class_id, x_center, y_center, width, height = parsed
            if class_id >= len(EXPECTED_GC10_CLASSES):
                bad_label_count += 1
                warnings.append(f"class id 越界：{label_path}:{line_number} -> {class_id}")
                continue
            class_name = EXPECTED_GC10_CLASSES[class_id]
            class_counter[class_name] += 1
            _draw_box(draw, image.size, class_name, x_center, y_center, width, height)
            valid_box_count += 1

        if valid_box_count == 0 and label_path.read_text(encoding="utf-8", errors="ignore").strip():
            continue
        image.save(output / f"{split}_{image_path.stem}_preview.jpg", quality=92)
        rendered += 1

    summary.update(
        {
            "status": "completed",
            "message": "标签可视化预览已生成。",
            "sampled_images": len(sample),
            "rendered_images": rendered,
            "missing_label_count": missing_label_count,
            "bad_label_count": bad_label_count,
            "class_distribution_in_sample": {name: int(class_counter.get(name, 0)) for name in EXPECTED_GC10_CLASSES},
        }
    )
    return _write_summary(summary, output)


def print_summary(summary: dict[str, Any]) -> None:
    print("GC10-DET YOLO 标签可视化")
    print("=" * 60)
    print(f"状态: {summary['status']}")
    print(f"数据集: {summary['dataset']}")
    print(f"split: {summary['split']}")
    print(f"sampled_images: {summary['sampled_images']}")
    print(f"rendered_images: {summary['rendered_images']}")
    print(f"missing_label_count: {summary['missing_label_count']}")
    print(f"bad_label_count: {summary['bad_label_count']}")
    print(f"output_dir: {summary['output_dir']}")
    for warning in summary.get("warnings", [])[:30]:
        print(f"WARNING: {warning}")
    if len(summary.get("warnings", [])) > 30:
        print(f"WARNING: 还有 {len(summary['warnings']) - 30} 条 warning，详见 summary JSON。")


def _draw_box(
    draw: ImageDraw.ImageDraw,
    image_size: tuple[int, int],
    class_name: str,
    x_center: float,
    y_center: float,
    width: float,
    height: float,
) -> None:
    img_w, img_h = image_size
    x1 = int((x_center - width / 2) * img_w)
    y1 = int((y_center - height / 2) * img_h)
    x2 = int((x_center + width / 2) * img_w)
    y2 = int((y_center + height / 2) * img_h)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w - 1, x2), min(img_h - 1, y2)
    draw.rectangle([x1, y1, x2, y2], outline=(16, 112, 255), width=3)
    label_width = max(90, len(class_name) * 8)
    draw.rectangle([x1, max(0, y1 - 20), min(img_w - 1, x1 + label_width), y1], fill=(16, 112, 255))
    draw.text((x1 + 4, max(0, y1 - 17)), class_name, fill=(255, 255, 255))


def _parse_label_line(line: str) -> tuple[int, float, float, float, float] | None:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    try:
        class_id = int(float(parts[0]))
        x_center, y_center, width, height = [float(value) for value in parts[1:]]
    except ValueError:
        return None
    if class_id < 0:
        return None
    if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < width <= 1 and 0 < height <= 1):
        return None
    return class_id, x_center, y_center, width, height


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return data if isinstance(data, dict) else {}


def _split_path(dataset_dir: Path, raw_value: Any, default: str) -> Path:
    value = str(raw_value or default)
    path = Path(value)
    if path.is_absolute():
        return path
    return dataset_dir / path


def _label_dir_for_split(dataset_dir: Path, image_dir: Path, split: str) -> Path:
    candidates = [
        dataset_dir / "labels" / split,
        image_dir.parent / "labels",
        dataset_dir / split / "labels",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _list_images(image_dir: Path) -> list[Path]:
    if not image_dir.exists():
        return []
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def _write_summary(summary: dict[str, Any], output: Path) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=True)
    summary_path = output / "label_preview_summary.json"
    summary["summary_path"] = str(summary_path)
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


if __name__ == "__main__":
    raise SystemExit(main())
