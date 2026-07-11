"""Geometry quantification helpers for binary defect masks."""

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
    """Convert a PIL image, array, or nested list into a binary uint8 mask."""
    if mask is None:
        raise ValueError("mask cannot be None")

    if isinstance(mask, Image.Image):
        array = np.asarray(mask)
    else:
        array = np.asarray(mask)

    if array.size == 0:
        raise ValueError("mask cannot be empty")

    array = np.squeeze(array)

    if array.ndim == 2:
        gray = array
    elif array.ndim == 3:
        gray = _extract_effective_channel(array)
    else:
        raise ValueError(f"mask must be a 2D mask or 3D image array, got shape {array.shape}")

    if gray.ndim != 2 or gray.shape[0] == 0 or gray.shape[1] == 0:
        raise ValueError(f"mask must resolve to a non-empty 2D array, got shape {gray.shape}")

    return (gray > 0).astype(np.uint8)


def quantify_mask(mask: Any) -> dict[str, int | float]:
    """Extract pixel-scale geometry metrics from a binary defect mask."""
    binary_mask = normalize_mask(mask)
    mask_height, mask_width = binary_mask.shape
    total_pixel_count = int(mask_height * mask_width)
    defect_pixel_count = int(binary_mask.sum())
    predicted_area_ratio = (
        float(defect_pixel_count / total_pixel_count) if total_pixel_count else 0.0
    )

    components = _find_connected_components(binary_mask)

    max_component_area = 0
    max_component_bbox_width = 0
    max_component_bbox_height = 0

    for component in components:
        if component["area"] > max_component_area:
            max_component_area = component["area"]
            max_component_bbox_width = component["bbox_width"]
            max_component_bbox_height = component["bbox_height"]

    short_side = min(max_component_bbox_width, max_component_bbox_height)
    long_side = max(max_component_bbox_width, max_component_bbox_height)
    elongation_ratio = float(long_side / short_side) if short_side > 0 else 0.0

    return {
        "predicted_area_ratio": predicted_area_ratio,
        "connected_component_count": len(components),
        "max_component_area": int(max_component_area),
        "max_component_bbox_width": int(max_component_bbox_width),
        "max_component_bbox_height": int(max_component_bbox_height),
        "elongation_ratio": elongation_ratio,
        "mask_height": int(mask_height),
        "mask_width": int(mask_width),
        "defect_pixel_count": defect_pixel_count,
    }


def summarize_quantification(features: dict[str, Any]) -> str:
    """Summarize pixel-scale quantification results in cautious Chinese."""
    area_ratio = _as_float(features.get("predicted_area_ratio"))
    component_count = _as_int(features.get("connected_component_count"))
    max_component_area = _as_int(features.get("max_component_area"))
    return (
        f"预测 mask 中缺陷面积占比为 {area_ratio * 100:.2f}%，"
        f"共识别 {component_count} 个连通域，"
        f"最大连通域面积为 {max_component_area} px²。"
        "所有几何量均为像素尺度结果。"
    )


def _extract_effective_channel(array: np.ndarray) -> np.ndarray:
    """Resolve common HWC and CHW mask images to one 2D intensity plane."""
    if array.shape[-1] in {1, 3, 4}:
        channel_last = array
    elif array.shape[0] in {1, 3, 4}:
        channel_last = np.moveaxis(array, 0, -1)
    else:
        raise ValueError(
            "3D mask must use 1, 3, or 4 channels in channel-first or channel-last layout; "
            f"got shape {array.shape}"
        )

    channel_count = channel_last.shape[-1]
    if channel_count == 1:
        return channel_last[..., 0]

    rgb_plane = np.max(channel_last[..., :3], axis=2)
    if channel_count == 4 and not np.any(rgb_plane):
        return channel_last[..., 3]
    return rgb_plane


def _find_connected_components(binary_mask: np.ndarray) -> list[dict[str, int]]:
    height, width = binary_mask.shape
    visited = np.zeros((height, width), dtype=bool)
    components: list[dict[str, int]] = []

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
                "bbox_width": int(max_x - min_x + 1),
                "bbox_height": int(max_y - min_y + 1),
            }
        )

    return components


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _as_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0
