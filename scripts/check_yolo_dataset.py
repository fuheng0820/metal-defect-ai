"""Check a local GC10-DET YOLO dataset without crashing on incomplete data."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "storage" / "datasets" / "yolo_defect"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "storage" / "outputs" / "dataset_reports" / "dataset_check_report.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ["train", "val", "test"]
EXPECTED_GC10_CLASSES = [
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Check GC10-DET YOLO dataset structure and labels.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_DIR), help="YOLO dataset root directory.")
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH), help="JSON report output path.")
    args = parser.parse_args()

    report = check_dataset(Path(args.dataset), Path(args.report))
    print_report(report)
    return 0


def check_dataset(dataset_dir: Path, report_path: Path | None = DEFAULT_REPORT_PATH) -> dict[str, Any]:
    """Return a structured dataset report and optionally write it to JSON."""
    dataset_dir = dataset_dir.resolve()
    issues: list[str] = []
    warnings: list[str] = []
    suggestions: list[str] = []
    split_reports: dict[str, Any] = {}
    class_counter: Counter[str] = Counter()
    total_boxes = 0
    total_small_objects = 0

    if not dataset_dir.exists():
        report = {
            "status": "missing_dataset",
            "checked_at": _now(),
            "dataset_dir": str(dataset_dir),
            "data_yaml": str(dataset_dir / "data.yaml"),
            "data_yaml_exists": False,
            "nc": 0,
            "names": [],
            "names_match_gc10": False,
            "contains_surface_defect": False,
            "issues": [f"当前未检测到 YOLO 数据集：{dataset_dir}"],
            "warnings": [],
            "suggestions": ["请按 storage/datasets/yolo_defect/ 结构准备 GC10-DET 数据。"],
            "splits": {},
            "class_distribution": {name: 0 for name in EXPECTED_GC10_CLASSES},
            "total_boxes": 0,
            "small_object_count": 0,
            "small_object_ratio": 0.0,
        }
        return _write_report(report, report_path)

    data_yaml = dataset_dir / "data.yaml"
    data = _read_yaml(data_yaml, issues, suggestions)
    names = _parse_names(data.get("names"))
    nc = _parse_nc(data.get("nc"), names)
    contains_surface_defect = "surface_defect" in names
    names_match = names == EXPECTED_GC10_CLASSES

    if nc != 10:
        issues.append(f"data.yaml 中 nc 应为 10，当前为 {nc}。")
        suggestions.append("请将 nc 设置为 10，并使用 GC10-DET 官方 10 类。")
    if not names_match:
        issues.append("data.yaml 中 names 与 GC10-DET 10 类正式顺序不一致。")
        suggestions.append("请按固定顺序配置 names：" + ", ".join(EXPECTED_GC10_CLASSES))
    if contains_surface_defect:
        warnings.append("surface_defect 仅用于 U-Net fallback，不应出现在 GC10-DET YOLOv8n 训练类别中。")

    for split in SPLITS:
        image_dir = _split_path(dataset_dir, data.get(split), default=f"images/{split}")
        label_dir = _label_dir_for_split(dataset_dir, image_dir, split)
        split_report = _check_split(split, image_dir, label_dir, nc, issues, warnings, suggestions)
        split_reports[split] = split_report
        total_boxes += int(split_report["box_count"])
        total_small_objects += int(split_report["small_object_count"])
        class_counter.update(split_report["class_distribution"])

    class_distribution = {name: int(class_counter.get(name, 0)) for name in EXPECTED_GC10_CLASSES}
    small_object_ratio = total_small_objects / total_boxes if total_boxes else 0.0
    status = "ok" if not issues else "incomplete"

    report = {
        "status": status,
        "checked_at": _now(),
        "dataset_dir": str(dataset_dir),
        "data_yaml": str(data_yaml),
        "data_yaml_exists": data_yaml.exists(),
        "nc": nc,
        "names": names,
        "expected_names": EXPECTED_GC10_CLASSES,
        "names_match_gc10": names_match,
        "contains_surface_defect": contains_surface_defect,
        "issues": _deduplicate(issues),
        "warnings": _deduplicate(warnings),
        "suggestions": _deduplicate(suggestions),
        "splits": split_reports,
        "class_distribution": class_distribution,
        "total_boxes": total_boxes,
        "small_object_count": total_small_objects,
        "small_object_ratio": small_object_ratio,
    }
    return _write_report(report, report_path)


def print_report(report: dict[str, Any]) -> None:
    print("GC10-DET YOLO 数据集检查报告")
    print("=" * 60)
    print(f"状态: {report['status']}")
    print(f"数据集目录: {report['dataset_dir']}")
    print(f"data.yaml: {'存在' if report.get('data_yaml_exists') else '不存在'}")
    print(f"nc: {report.get('nc', 0)}")
    print(f"names 匹配 GC10-DET 10 类: {report.get('names_match_gc10')}")
    print(f"类别名称: {', '.join(report.get('names') or []) or 'N/A'}")
    print(f"总目标框: {report.get('total_boxes', 0)}")
    print(f"小目标比例: {report.get('small_object_ratio', 0.0):.4f}")
    print("")

    for split, item in (report.get("splits") or {}).items():
        print(f"[{split}]")
        print(f"  图片目录: {item['image_dir']}")
        print(f"  标签目录: {item['label_dir']}")
        print(f"  图片数量: {item['image_count']}")
        print(f"  标签文件数量: {item['label_count']}")
        print(f"  缺失标签图片数量: {item['missing_label_count']}")
        print(f"  空标签文件数量: {item['empty_label_count']}")
        print(f"  坏标签数量: {item['bad_label_count']}")
        print(f"  坏图片数量: {item['bad_image_count']}")
        print(f"  目标框数量: {item['box_count']}")
        print(f"  小目标数量: {item['small_object_count']}")
        print("")

    if report.get("class_distribution"):
        print("类别分布:")
        for name, count in report["class_distribution"].items():
            print(f"- {name}: {count}")
        print("")

    if report.get("issues"):
        print("发现问题:")
        for issue in report["issues"]:
            print(f"- {issue}")
        print("")

    if report.get("warnings"):
        print("Warning:")
        for warning in report["warnings"]:
            print(f"- {warning}")
        print("")

    if report.get("suggestions"):
        print("修复建议:")
        for suggestion in report["suggestions"]:
            print(f"- {suggestion}")
    elif report["status"] == "ok":
        print("未发现明显结构或标签问题。")

    if report.get("report_path"):
        print(f"\nJSON 报告: {report['report_path']}")


def _read_yaml(data_yaml: Path, issues: list[str], suggestions: list[str]) -> dict[str, Any]:
    if not data_yaml.exists():
        issues.append(f"缺少 data.yaml：{data_yaml}")
        suggestions.append("请创建 data.yaml，并配置 train/val/test、nc 和 names。")
        return {}
    try:
        with data_yaml.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
    except Exception as exc:  # noqa: BLE001
        issues.append(f"data.yaml 读取失败：{exc}")
        suggestions.append("请检查 data.yaml 格式是否为合法 YAML。")
        return {}
    return data if isinstance(data, dict) else {}


def _parse_names(raw_names: Any) -> list[str]:
    if isinstance(raw_names, list):
        return [str(name) for name in raw_names]
    if isinstance(raw_names, dict):
        try:
            keys = sorted(raw_names, key=lambda item: int(item))
        except (TypeError, ValueError):
            keys = sorted(raw_names)
        return [str(raw_names[key]) for key in keys]
    return []


def _parse_nc(raw_nc: Any, names: list[str]) -> int:
    try:
        return int(raw_nc)
    except (TypeError, ValueError):
        return len(names)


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


def _check_split(
    split: str,
    image_dir: Path,
    label_dir: Path,
    nc: int,
    issues: list[str],
    warnings: list[str],
    suggestions: list[str],
) -> dict[str, Any]:
    image_paths = _list_images(image_dir)
    label_paths = sorted(label_dir.glob("*.txt")) if label_dir.exists() else []
    missing_labels = 0
    empty_labels = 0
    bad_labels = 0
    bad_images = 0
    box_count = 0
    small_object_count = 0
    class_counter: Counter[str] = Counter()

    if not image_dir.exists():
        issues.append(f"{split} 图片目录不存在：{image_dir}")
        suggestions.append(f"请创建 {image_dir} 并放入 {split} 图片。")
    if not label_dir.exists():
        issues.append(f"{split} 标签目录不存在：{label_dir}")
        suggestions.append(f"请创建 {label_dir} 并放入与图片同名的 .txt 标签。")

    if image_dir.exists() and not image_paths:
        issues.append(f"{split} 图片数量为 0。")
        suggestions.append(f"请向 {image_dir} 添加图片。")

    for image_path in image_paths:
        if not _image_is_readable(image_path):
            bad_images += 1
            issues.append(f"坏图片：{image_path}")
        label_path = label_dir / f"{image_path.stem}.txt"
        if not label_path.exists():
            missing_labels += 1
            continue
        parsed = _check_label_file(label_path, nc)
        bad_labels += parsed["bad_label_count"]
        empty_labels += 1 if parsed["is_empty"] else 0
        box_count += parsed["box_count"]
        small_object_count += parsed["small_object_count"]
        class_counter.update(parsed["class_distribution"])

    if missing_labels:
        issues.append(f"{split} 存在 {missing_labels} 张图片缺少同名标签文件。")
        suggestions.append(f"请确保 labels/{split}/ 中每张图片都有同名 .txt 标签。")
    if bad_labels:
        issues.append(f"{split} 存在 {bad_labels} 条非法标签。")
        suggestions.append("YOLO 标签格式应为：class_id x_center y_center width height，类别 id 为 0-9，坐标需在 0-1 内。")
    if empty_labels:
        warnings.append(f"{split} 存在 {empty_labels} 个空标签文件。请确认这些图片是否为无缺陷负样本。")

    return {
        "image_dir": str(image_dir),
        "label_dir": str(label_dir),
        "image_count": len(image_paths),
        "label_count": len(label_paths),
        "missing_label_count": missing_labels,
        "empty_label_count": empty_labels,
        "bad_label_count": bad_labels,
        "bad_image_count": bad_images,
        "box_count": box_count,
        "small_object_count": small_object_count,
        "small_object_ratio": small_object_count / box_count if box_count else 0.0,
        "class_distribution": {name: int(class_counter.get(name, 0)) for name in EXPECTED_GC10_CLASSES},
    }


def _list_images(image_dir: Path) -> list[Path]:
    if not image_dir.exists():
        return []
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def _image_is_readable(image_path: Path) -> bool:
    try:
        with Image.open(image_path) as image:
            image.verify()
    except Exception:  # noqa: BLE001
        return False
    return True


def _check_label_file(label_path: Path, nc: int) -> dict[str, Any]:
    text = label_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return {
            "is_empty": True,
            "bad_label_count": 0,
            "box_count": 0,
            "small_object_count": 0,
            "class_distribution": {},
        }

    bad_label_count = 0
    box_count = 0
    small_object_count = 0
    class_counter: Counter[str] = Counter()

    for line in text.splitlines():
        parsed = _parse_label_line(line, nc)
        if parsed is None:
            bad_label_count += 1
            continue
        class_id, _, _, width, height = parsed
        box_count += 1
        if width * height < 0.01:
            small_object_count += 1
        if 0 <= class_id < len(EXPECTED_GC10_CLASSES):
            class_counter[EXPECTED_GC10_CLASSES[class_id]] += 1

    return {
        "is_empty": False,
        "bad_label_count": bad_label_count,
        "box_count": box_count,
        "small_object_count": small_object_count,
        "class_distribution": dict(class_counter),
    }


def _parse_label_line(line: str, nc: int) -> tuple[int, float, float, float, float] | None:
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    class_id_raw, *bbox_raw = parts
    try:
        class_id = int(float(class_id_raw))
        x_center, y_center, width, height = [float(value) for value in bbox_raw]
    except ValueError:
        return None
    if class_id < 0 or class_id >= min(nc or 10, 10):
        return None
    if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < width <= 1 and 0 < height <= 1):
        return None
    return class_id, x_center, y_center, width, height


def _write_report(report: dict[str, Any], report_path: Path | None) -> dict[str, Any]:
    if report_path is None:
        return report
    report_path = report_path.resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report["report_path"] = str(report_path)
    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    return report


def _deduplicate(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            result.append(item)
            seen.add(item)
    return result


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


if __name__ == "__main__":
    raise SystemExit(main())
