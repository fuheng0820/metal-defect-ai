"""Pixel-scale quantification for binary defect masks."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


NEIGHBOR_OFFSETS_8 = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
]


def normalize_mask(mask: Any) -> np.ndarray:
    """Convert a mask-like object to a 2D uint8 binary array."""
    if mask is None:
        raise ValueError("mask cannot be None")
    array = np.asarray(mask if not isinstance(mask, Image.Image) else mask.convert("L"))
    if array.size == 0:
        raise ValueError("mask cannot be empty")
    array = np.squeeze(array)
    if array.ndim == 3:
        array = np.max(array[..., :3], axis=2)
    if array.ndim != 2:
        raise ValueError(f"mask must be 2D after normalization, got {array.shape}")
    return (array > 0).astype(np.uint8)


def quantify_mask(mask: Any) -> dict[str, Any]:
    """Return area ratio, component count, max component area, bbox, and aspect ratio."""
    binary_mask = normalize_mask(mask)
    height, width = binary_mask.shape
    total_pixel_count = max(int(height * width), 1)
    defect_pixel_count = int(binary_mask.sum())
    components = _connected_components(binary_mask)
    max_component = max(components, key=lambda item: item["area"], default=None)

    if max_component is None:
        bbox = [0, 0, 0, 0]
        max_area = 0
        bbox_width = 0
        bbox_height = 0
    else:
        bbox = max_component["bbox"]
        max_area = int(max_component["area"])
        bbox_width = int(max_component["bbox_width"])
        bbox_height = int(max_component["bbox_height"])

    short_side = min(bbox_width, bbox_height)
    long_side = max(bbox_width, bbox_height)
    aspect_ratio = float(long_side / short_side) if short_side > 0 else 0.0

    return {
        "area_ratio": float(defect_pixel_count / total_pixel_count),
        "defect_count": int(len(components)),
        "max_area_px": max_area,
        "length_px": int(long_side),
        "aspect_ratio": aspect_ratio,
        "bbox": bbox,
        "bbox_width": bbox_width,
        "bbox_height": bbox_height,
        "mask_width": int(width),
        "mask_height": int(height),
        "defect_pixel_count": defect_pixel_count,
    }


def quantify_mask_in_bbox(mask: Any, bbox: list[int] | tuple[int, int, int, int]) -> dict[str, Any]:
    """Quantify mask evidence inside one original-image-coordinate bbox."""
    binary_mask = normalize_mask(mask)
    height, width = binary_mask.shape
    if len(bbox) != 4:
        raise ValueError("bbox must contain [x1, y1, x2, y2]")
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    x1, x2 = sorted((max(0, min(x1, width)), max(0, min(x2, width))))
    y1, y2 = sorted((max(0, min(y1, height)), max(0, min(y2, height))))
    if x2 <= x1 or y2 <= y1:
        return {
            **quantify_mask(np.zeros((1, 1), dtype=np.uint8)),
            "area_ratio": 0.0,
            "mask_evidence": False,
            "quantification_bbox": [x1, y1, x2, y2],
        }

    region = binary_mask[y1:y2, x1:x2]
    features = quantify_mask(region)
    component_bbox = features.get("bbox", [0, 0, 0, 0])
    if features.get("defect_count", 0):
        features["bbox"] = [component_bbox[0] + x1, component_bbox[1] + y1, component_bbox[2] + x1, component_bbox[3] + y1]
    features["area_ratio"] = float(features.get("defect_pixel_count", 0) / max(width * height, 1))
    features["mask_evidence"] = bool(features.get("defect_count", 0))
    features["quantification_bbox"] = [x1, y1, x2, y2]
    return features


def _connected_components(binary_mask: np.ndarray) -> list[dict[str, Any]]:
    height, width = binary_mask.shape
    visited = np.zeros((height, width), dtype=bool)
    components: list[dict[str, Any]] = []

    for start_y, start_x in np.argwhere(binary_mask == 1):
        y = int(start_y)
        x = int(start_x)
        if visited[y, x]:
            continue

        stack = [(y, x)]
        visited[y, x] = True
        area = 0
        min_y = max_y = y
        min_x = max_x = x

        while stack:
            current_y, current_x = stack.pop()
            area += 1
            min_y = min(min_y, current_y)
            max_y = max(max_y, current_y)
            min_x = min(min_x, current_x)
            max_x = max(max_x, current_x)

            for offset_y, offset_x in NEIGHBOR_OFFSETS_8:
                next_y = current_y + offset_y
                next_x = current_x + offset_x
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and not visited[next_y, next_x]
                    and binary_mask[next_y, next_x] == 1
                ):
                    visited[next_y, next_x] = True
                    stack.append((next_y, next_x))

        components.append(
            {
                "area": int(area),
                "bbox": [int(min_x), int(min_y), int(max_x), int(max_y)],
                "bbox_width": int(max_x - min_x + 1),
                "bbox_height": int(max_y - min_y + 1),
            }
        )

    return components
