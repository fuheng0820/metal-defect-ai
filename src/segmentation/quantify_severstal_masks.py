"""Quantify predicted Severstal defect masks."""

from __future__ import annotations

import argparse
import csv
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image


CSV_FIELDNAMES = [
    "image_id",
    "predicted_area_pixels",
    "predicted_area_ratio",
    "connected_component_count",
    "max_component_area",
    "max_component_bbox_width",
    "max_component_bbox_height",
    "elongation_ratio",
]


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Quantify predicted Severstal binary masks.")
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "predictions",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "defect_quantification.csv",
    )
    return parser.parse_args()


def load_binary_mask(mask_path: Path) -> np.ndarray:
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L"), dtype=np.uint8)
    return (mask > 0).astype(np.uint8)


def connected_components(mask: np.ndarray) -> list[dict[str, float]]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[dict[str, float]] = []
    neighbors = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ]

    ys, xs = np.where(mask > 0)
    for start_y, start_x in zip(ys, xs):
        if visited[start_y, start_x]:
            continue
        queue: deque[tuple[int, int]] = deque([(int(start_y), int(start_x))])
        visited[start_y, start_x] = True
        area = 0
        min_y = max_y = int(start_y)
        min_x = max_x = int(start_x)

        while queue:
            y, x = queue.popleft()
            area += 1
            min_y = min(min_y, y)
            max_y = max(max_y, y)
            min_x = min(min_x, x)
            max_x = max(max_x, x)

            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))

        bbox_width = max_x - min_x + 1
        bbox_height = max_y - min_y + 1
        components.append(
            {
                "area": float(area),
                "bbox_width": float(bbox_width),
                "bbox_height": float(bbox_height),
            }
        )
    return components


def image_id_from_mask_path(mask_path: Path) -> str:
    suffix = "_pred_mask"
    stem = mask_path.stem
    if stem.endswith(suffix):
        return stem[: -len(suffix)]
    return stem


def quantify_mask(mask_path: Path) -> dict[str, float | str]:
    mask = load_binary_mask(mask_path)
    components = connected_components(mask)
    total_area = int(mask.sum())
    image_area = int(mask.size)
    largest = max(components, key=lambda item: item["area"], default=None)
    max_component_bbox_width = float(largest["bbox_width"]) if largest else 0.0
    max_component_bbox_height = float(largest["bbox_height"]) if largest else 0.0
    shorter_side = min(max_component_bbox_width, max_component_bbox_height)
    longer_side = max(max_component_bbox_width, max_component_bbox_height)
    elongation_ratio = longer_side / max(shorter_side, 1.0) if largest else 0.0
    return {
        "image_id": image_id_from_mask_path(mask_path),
        "predicted_area_pixels": float(total_area),
        "predicted_area_ratio": float(total_area / max(image_area, 1)),
        "connected_component_count": float(len(components)),
        "max_component_area": float(largest["area"]) if largest else 0.0,
        "max_component_bbox_width": max_component_bbox_width,
        "max_component_bbox_height": max_component_bbox_height,
        "elongation_ratio": float(elongation_ratio),
    }


def main() -> int:
    args = parse_args()
    mask_paths = sorted(args.prediction_dir.glob("*_pred_mask.png"))
    if not mask_paths:
        print(
            "ERROR: No predicted masks found. Run prediction first:\n"
            "  python src/segmentation/predict_unet_severstal.py\n"
            f"Expected masks in: {args.prediction_dir}"
        )
        return 1

    rows = [quantify_mask(path) for path in mask_paths]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=CSV_FIELDNAMES,
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Quantified {len(rows)} predicted masks.")
    print(f"Saved CSV: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
