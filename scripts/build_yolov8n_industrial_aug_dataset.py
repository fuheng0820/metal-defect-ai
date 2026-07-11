"""Build an industrial trial augmentation set for GC10 YOLOv8n training.

The source validation and test splits are copied unchanged. Only train images
receive offline photometric and light geometry augmentation. Every augmented
YOLO bbox is checked before the sample is accepted.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "storage" / "datasets" / "yolo_defect"
DEFAULT_OUTPUT = PROJECT_ROOT / "storage" / "datasets" / "yolo_defect_industrial_aug"
RARE_CLASS_IDS = {7, 8, 9}  # rolled_pit, crease, waist_folding
EXPECTED_NAMES = [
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
    parser = argparse.ArgumentParser(description="Create YOLOv8n industrial augmentation dataset.")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--normal-copies", type=int, default=1)
    parser.add_argument("--rare-extra-copies", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    summary = build_augmented_dataset(
        source_dir=_resolve_path(args.source),
        output_dir=_resolve_path(args.output),
        seed=int(args.seed),
        normal_copies=int(args.normal_copies),
        rare_extra_copies=int(args.rare_extra_copies),
        overwrite=bool(args.overwrite),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary.get("status") == "completed" else 1


def build_augmented_dataset(
    source_dir: Path = DEFAULT_SOURCE,
    output_dir: Path = DEFAULT_OUTPUT,
    seed: int = 20260706,
    normal_copies: int = 1,
    rare_extra_copies: int = 2,
    overwrite: bool = False,
) -> dict[str, Any]:
    rng = random.Random(seed)
    source_data = source_dir / "data.yaml"
    if not source_data.exists():
        return {"status": "missing_source", "message": f"Missing source data.yaml: {source_data}"}

    data = _read_yaml(source_data)
    names = data.get("names") or []
    if names != EXPECTED_NAMES:
        return {
            "status": "invalid_classes",
            "message": "GC10 class names do not match the expected 10-class order.",
            "names": names,
        }

    if output_dir.exists() and overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "status": "completed",
        "source_dir": str(source_dir),
        "output_dir": str(output_dir),
        "seed": seed,
        "normal_copies": normal_copies,
        "rare_extra_copies": rare_extra_copies,
        "bbox_rules": {
            "center_range": "[0, 1]",
            "width_height_range": "[0.001, 1]",
            "max_boundary": "clipped to image boundary",
            "min_area_retention": 0.5,
            "class_id_unchanged": True,
        },
        "splits": {},
        "rejected_augmented_samples": 0,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    for split in ("train", "val", "test"):
        split_stats = _copy_split(source_dir, output_dir, split)
        summary["splits"][split] = split_stats

    train_stats = _augment_train_split(
        source_dir=source_dir,
        output_dir=output_dir,
        rng=rng,
        normal_copies=normal_copies,
        rare_extra_copies=rare_extra_copies,
    )
    summary["splits"]["train"].update(train_stats)
    summary["rejected_augmented_samples"] = train_stats["rejected_augmented_samples"]

    _write_data_yaml(output_dir)
    summary_path = output_dir / "augmentation_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


def _copy_split(source_dir: Path, output_dir: Path, split: str) -> dict[str, int]:
    src_images = source_dir / "images" / split
    src_labels = source_dir / "labels" / split
    dst_images = output_dir / "images" / split
    dst_labels = output_dir / "labels" / split
    copied_images = 0
    copied_labels = 0
    for image_path in sorted(src_images.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        shutil.copy2(image_path, dst_images / image_path.name)
        copied_images += 1
        label_path = src_labels / f"{image_path.stem}.txt"
        if label_path.exists():
            shutil.copy2(label_path, dst_labels / label_path.name)
            copied_labels += 1
    return {"original_images": copied_images, "original_labels": copied_labels}


def _augment_train_split(
    source_dir: Path,
    output_dir: Path,
    rng: random.Random,
    normal_copies: int,
    rare_extra_copies: int,
) -> dict[str, int]:
    src_images = source_dir / "images" / "train"
    src_labels = source_dir / "labels" / "train"
    dst_images = output_dir / "images" / "train"
    dst_labels = output_dir / "labels" / "train"
    created = 0
    rejected = 0
    rare_source_images = 0

    for image_path in sorted(src_images.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        label_path = src_labels / f"{image_path.stem}.txt"
        labels = _read_labels(label_path)
        if not labels:
            continue
        is_rare = any(int(row[0]) in RARE_CLASS_IDS for row in labels)
        copies = normal_copies + (rare_extra_copies if is_rare else 0)
        if is_rare:
            rare_source_images += 1
        image = _read_image_unicode(image_path)
        if image is None:
            continue
        for index in range(copies):
            result = _try_augment(image, labels, rng)
            if result is None:
                rejected += 1
                continue
            aug_image, aug_labels = result
            aug_stem = f"{image_path.stem}_indaug_{index + 1:02d}"
            _write_image_unicode(dst_images / f"{aug_stem}.jpg", aug_image)
            _write_labels(dst_labels / f"{aug_stem}.txt", aug_labels)
            created += 1

    return {
        "augmented_images": created,
        "rare_source_images": rare_source_images,
        "rejected_augmented_samples": rejected,
    }


def _try_augment(
    image: np.ndarray,
    labels: list[tuple[int, float, float, float, float]],
    rng: random.Random,
    max_attempts: int = 10,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]] | None:
    height, width = image.shape[:2]
    for _ in range(max_attempts):
        angle = rng.uniform(-5.0, 5.0)
        scale = rng.uniform(0.8, 1.2)
        tx = rng.uniform(-0.1, 0.1) * width
        ty = rng.uniform(-0.1, 0.1) * height
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
        matrix[0, 2] += tx
        matrix[1, 2] += ty
        warped = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        transformed = _transform_labels(labels, matrix, width, height)
        if transformed is None:
            continue
        return _apply_photometric(warped, rng), transformed
    return None


def _transform_labels(
    labels: list[tuple[int, float, float, float, float]],
    matrix: np.ndarray,
    image_width: int,
    image_height: int,
) -> list[tuple[int, float, float, float, float]] | None:
    transformed: list[tuple[int, float, float, float, float]] = []
    for class_id, xc, yc, bw, bh in labels:
        x1 = (xc - bw / 2.0) * image_width
        y1 = (yc - bh / 2.0) * image_height
        x2 = (xc + bw / 2.0) * image_width
        y2 = (yc + bh / 2.0) * image_height
        original_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        corners = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]], dtype=np.float32)
        points = corners @ matrix.T
        nx1 = float(np.clip(points[:, 0].min(), 0, image_width))
        ny1 = float(np.clip(points[:, 1].min(), 0, image_height))
        nx2 = float(np.clip(points[:, 0].max(), 0, image_width))
        ny2 = float(np.clip(points[:, 1].max(), 0, image_height))
        new_width = max(0.0, nx2 - nx1)
        new_height = max(0.0, ny2 - ny1)
        new_area = new_width * new_height
        if original_area <= 0 or new_area < original_area * 0.5:
            return None
        nxc = ((nx1 + nx2) / 2.0) / image_width
        nyc = ((ny1 + ny2) / 2.0) / image_height
        nbw = new_width / image_width
        nbh = new_height / image_height
        if not _valid_yolo_box(nxc, nyc, nbw, nbh):
            return None
        transformed.append((class_id, nxc, nyc, nbw, nbh))
    return transformed


def _apply_photometric(image: np.ndarray, rng: random.Random) -> np.ndarray:
    output = image.copy()
    gamma = rng.uniform(0.75, 1.35)
    table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
    output = cv2.LUT(output, table)

    if rng.random() < 0.6:
        lab = cv2.cvtColor(output, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        clip_limit = rng.uniform(1.2, 2.4)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        lab = cv2.merge((clahe.apply(l_channel), a_channel, b_channel))
        output = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if rng.random() < 0.5:
        sigma = rng.uniform(2.0, 8.0)
        noise = rng.normalvariate(0, sigma)
        noise_array = np.random.default_rng(rng.randrange(1, 2**31)).normal(noise, sigma, output.shape)
        output = np.clip(output.astype(np.float32) + noise_array, 0, 255).astype(np.uint8)

    if rng.random() < 0.3:
        output = cv2.GaussianBlur(output, (3, 3), 0)
    return output


def _valid_yolo_box(xc: float, yc: float, width: float, height: float) -> bool:
    return (
        0.0 <= xc <= 1.0
        and 0.0 <= yc <= 1.0
        and 0.001 <= width <= 1.0
        and 0.001 <= height <= 1.0
        and math.isfinite(xc)
        and math.isfinite(yc)
        and math.isfinite(width)
        and math.isfinite(height)
    )


def _read_image_unicode(path: Path) -> np.ndarray | None:
    """Read images from Windows paths that may contain non-ASCII characters."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _write_image_unicode(path: Path, image: np.ndarray) -> None:
    """Write images to Windows paths that may contain non-ASCII characters."""
    success, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not success:
        raise OSError(f"Failed to encode image: {path}")
    encoded.tofile(str(path))


def _read_labels(path: Path) -> list[tuple[int, float, float, float, float]]:
    labels: list[tuple[int, float, float, float, float]] = []
    if not path.exists():
        return labels
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        labels.append((int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return labels


def _write_labels(path: Path, labels: list[tuple[int, float, float, float, float]]) -> None:
    lines = [f"{class_id} {xc:.6f} {yc:.6f} {width:.6f} {height:.6f}" for class_id, xc, yc, width, height in labels]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_data_yaml(output_dir: Path) -> None:
    data = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 10,
        "names": EXPECTED_NAMES,
    }
    (output_dir / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return data if isinstance(data, dict) else {}


def _resolve_path(value: str | Path) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
