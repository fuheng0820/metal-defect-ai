"""Utilities for Severstal Steel Defect Detection masks."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image


NUM_CLASSES = 4
DEFAULT_IMAGE_SHAPE = (256, 1600)  # height, width in the Kaggle Severstal dataset
CLASS_NAMES = {
    1: "defect_1",
    2: "defect_2",
    3: "defect_3",
    4: "defect_4",
}
CLASS_COLORS = {
    1: (230, 57, 70),
    2: (46, 134, 193),
    3: (39, 174, 96),
    4: (243, 156, 18),
}
SPLIT_COLUMNS = ["ImageId", "has_defect", "defect_1", "defect_2", "defect_3", "defect_4"]


def is_non_empty_rle(encoded_pixels: str | None) -> bool:
    if encoded_pixels is None:
        return False
    value = str(encoded_pixels).strip()
    return value != "" and value.lower() != "nan"


def rle_decode(encoded_pixels: str | None, shape: tuple[int, int] = DEFAULT_IMAGE_SHAPE) -> np.ndarray:
    """Decode Kaggle RLE into a binary mask with shape (height, width)."""
    mask = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if not is_non_empty_rle(encoded_pixels):
        return mask.reshape(shape, order="F")

    tokens = [int(token) for token in str(encoded_pixels).strip().split()]
    starts = np.asarray(tokens[0::2], dtype=np.int64) - 1
    lengths = np.asarray(tokens[1::2], dtype=np.int64)
    ends = starts + lengths
    for start, end in zip(starts, ends):
        mask[start:end] = 1
    return mask.reshape(shape, order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode a binary mask into Kaggle RLE format."""
    pixels = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(str(value) for value in runs)


def read_train_csv(csv_path: Path) -> list[dict[str, str]]:
    """Read Severstal train.csv and normalize rows to ImageId, ClassId, EncodedPixels."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        fieldnames = set(reader.fieldnames)
        rows: list[dict[str, str]] = []
        for row in reader:
            if {"ImageId", "ClassId", "EncodedPixels"}.issubset(fieldnames):
                image_id = str(row.get("ImageId", "")).strip()
                class_id = str(row.get("ClassId", "")).strip()
                encoded = str(row.get("EncodedPixels", "") or "").strip()
            elif {"ImageId_ClassId", "EncodedPixels"}.issubset(fieldnames):
                image_class = str(row.get("ImageId_ClassId", "")).strip()
                if "_" not in image_class:
                    raise ValueError(f"Invalid ImageId_ClassId value: {image_class}")
                image_id, class_id = image_class.rsplit("_", 1)
                encoded = str(row.get("EncodedPixels", "") or "").strip()
            else:
                raise ValueError(
                    "Expected train.csv columns ImageId, ClassId, EncodedPixels "
                    "or ImageId_ClassId, EncodedPixels."
                )
            rows.append({"ImageId": image_id, "ClassId": class_id, "EncodedPixels": encoded})
    return rows


def group_rows_by_image(rows: Iterable[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["ImageId"], []).append(row)
    return grouped


def get_rows_for_image(rows_by_image: dict[str, list[dict[str, str]]], image_id: str) -> list[dict[str, str]]:
    """Return annotation rows for an image id, matching either full name or stem."""
    if image_id in rows_by_image:
        return rows_by_image[image_id]
    image_stem = Path(image_id).stem
    if image_stem in rows_by_image:
        return rows_by_image[image_stem]
    for row_image_id, rows in rows_by_image.items():
        if Path(row_image_id).stem == image_stem:
            return rows
    return []


def image_shape(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        width, height = image.size
    return height, width


def decode_multiclass_mask(
    rows: Iterable[dict[str, str]],
    shape: tuple[int, int] = DEFAULT_IMAGE_SHAPE,
    num_classes: int = NUM_CLASSES,
) -> np.ndarray:
    """Decode rows for one image into a H x W x C uint8 mask."""
    mask = np.zeros((shape[0], shape[1], num_classes), dtype=np.uint8)
    for row in rows:
        try:
            class_id = int(row["ClassId"])
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= class_id <= num_classes:
            mask[:, :, class_id - 1] = np.maximum(
                mask[:, :, class_id - 1],
                rle_decode(row.get("EncodedPixels"), shape=shape),
            )
    return mask


def binary_mask_from_multiclass(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 2:
        return (mask > 0).astype(np.uint8)
    return (mask.max(axis=2) > 0).astype(np.uint8)


def merge_class_masks_to_binary(class_mask: np.ndarray) -> np.ndarray:
    """Merge defect_1..defect_4 masks into one binary defect mask with OR logic.

    Any pixel marked as 1 in any Severstal defect class becomes 1 in the output.
    Background pixels stay 0.
    """
    if class_mask.ndim == 2:
        return (class_mask > 0).astype(np.uint8)
    if class_mask.ndim != 3:
        raise ValueError(f"Expected 2D or 3D mask, got shape {class_mask.shape}")
    return np.any(class_mask[:, :, :NUM_CLASSES] > 0, axis=2).astype(np.uint8)


def build_binary_mask_for_image(
    rows: Iterable[dict[str, str]],
    shape: tuple[int, int] = DEFAULT_IMAGE_SHAPE,
) -> np.ndarray:
    """Decode four Severstal class masks and merge them into one binary mask.

    Each class RLE is decoded separately. The final binary mask is the OR union:
    binary[y, x] = 1 if defect_1 OR defect_2 OR defect_3 OR defect_4 is present.
    """
    class_mask = decode_multiclass_mask(rows, shape=shape, num_classes=NUM_CLASSES)
    return merge_class_masks_to_binary(class_mask)


def build_image_records(
    image_files: Iterable[Path],
    rows_by_image: dict[str, list[dict[str, str]]],
) -> list[dict[str, str]]:
    """Build per-image multi-hot labels used by fixed train/val split CSV files."""
    records: list[dict[str, str]] = []
    for image_path in sorted(image_files, key=lambda path: path.name):
        rows = get_rows_for_image(rows_by_image, image_path.name)
        flags = {class_name: 0 for class_name in CLASS_NAMES.values()}
        for row in rows:
            if not is_non_empty_rle(row.get("EncodedPixels")):
                continue
            try:
                class_id = int(row["ClassId"])
            except (KeyError, TypeError, ValueError):
                continue
            class_name = CLASS_NAMES.get(class_id)
            if class_name is not None:
                flags[class_name] = 1
        record = {
            "ImageId": image_path.name,
            "has_defect": str(int(any(flags.values()))),
        }
        for class_name in CLASS_NAMES.values():
            record[class_name] = str(flags[class_name])
        records.append(record)
    return records


def split_record_key(record: dict[str, str]) -> tuple[int, int, int, int, int]:
    return tuple(int(record[column]) for column in SPLIT_COLUMNS[1:])


def create_fixed_split_records(
    records: list[dict[str, str]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Create a deterministic approximate multi-label stratified train/val split."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")
    if len(records) < 2:
        raise ValueError("Need at least 2 images to create train/val split.")

    rng = random.Random(seed)
    target_val = max(1, min(len(records) - 1, round(len(records) * val_ratio)))
    grouped: dict[tuple[int, int, int, int, int], list[dict[str, str]]] = {}
    for record in sorted(records, key=lambda item: item["ImageId"]):
        grouped.setdefault(split_record_key(record), []).append(record)

    train_records: list[dict[str, str]] = []
    val_records: list[dict[str, str]] = []
    for key in sorted(grouped):
        group = grouped[key][:]
        rng.shuffle(group)
        group_val_count = int(len(group) * val_ratio)
        if len(group) > 1:
            group_val_count = min(group_val_count, len(group) - 1)
        else:
            group_val_count = 0
        val_records.extend(group[:group_val_count])
        train_records.extend(group[group_val_count:])

    if len(val_records) < target_val:
        candidates = train_records[:]
        rng.shuffle(candidates)
        for candidate in candidates:
            if len(val_records) >= target_val:
                break
            train_records.remove(candidate)
            val_records.append(candidate)
    elif len(val_records) > target_val:
        rng.shuffle(val_records)
        while len(val_records) > target_val:
            train_records.append(val_records.pop())

    train_records = sorted(train_records, key=lambda item: item["ImageId"])
    val_records = sorted(val_records, key=lambda item: item["ImageId"])
    return train_records, val_records


def write_split_csv(path: Path, records: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SPLIT_COLUMNS)
        writer.writeheader()
        writer.writerows(records)


def read_split_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or not set(SPLIT_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"Split CSV must contain columns: {', '.join(SPLIT_COLUMNS)}")
        return [{column: str(row.get(column, "")).strip() for column in SPLIT_COLUMNS} for row in reader]


def validate_no_split_leakage(
    train_records: Iterable[dict[str, str]],
    val_records: Iterable[dict[str, str]],
) -> set[str]:
    train_ids = {record["ImageId"] for record in train_records}
    val_ids = {record["ImageId"] for record in val_records}
    return train_ids.intersection(val_ids)


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a binary or 4-channel mask to an RGB color mask."""
    if mask.ndim == 2:
        colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
        colored[mask > 0] = CLASS_COLORS[1]
        return colored

    colored = np.zeros((*mask.shape[:2], 3), dtype=np.uint8)
    for class_id in range(1, min(mask.shape[2], NUM_CLASSES) + 1):
        colored[mask[:, :, class_id - 1] > 0] = CLASS_COLORS[class_id]
    return colored


def overlay_image_mask(image: Image.Image | np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Return an RGB image with the mask overlaid."""
    if isinstance(image, Image.Image):
        image_array = np.asarray(image.convert("RGB"), dtype=np.float32)
    else:
        image_array = np.asarray(image, dtype=np.float32)
        if image_array.ndim == 2:
            image_array = np.repeat(image_array[:, :, None], 3, axis=2)

    color_mask = colorize_mask(mask).astype(np.float32)
    active = color_mask.max(axis=2) > 0
    blended = image_array.copy()
    blended[active] = (1.0 - alpha) * blended[active] + alpha * color_mask[active]
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def save_mask_overlay(image_path: Path, mask: np.ndarray, output_path: Path, alpha: float = 0.45) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        overlay = overlay_image_mask(image, mask, alpha=alpha)
    overlay.save(output_path, quality=92)
