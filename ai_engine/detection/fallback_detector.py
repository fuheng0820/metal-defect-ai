"""Explicit fallback inference for platform flow tests.

This module is only used when the real local model is unavailable or when a
future mode is selected before its engine is implemented. It marks every result
as mock so it cannot be confused with model output.
"""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

from ai_engine.risk.rule_engine import calculate_rule_risk


def run_mock_detection(image: Image.Image, reason: str, mode: str = "fast") -> dict[str, Any]:
    """Return deterministic placeholder artifacts for end-to-end UI/API testing."""
    width, height = image.size
    x1 = max(0, int(width * 0.30))
    y1 = max(0, int(height * 0.40))
    x2 = min(width - 1, int(width * 0.72))
    y2 = min(height - 1, int(height * 0.52))
    bbox_width = max(x2 - x1 + 1, 1)
    bbox_height = max(y2 - y1 + 1, 1)
    area = bbox_width * bbox_height
    area_ratio = area / max(width * height, 1)
    aspect_ratio = max(bbox_width, bbox_height) / max(min(bbox_width, bbox_height), 1)
    features = {
        "area_ratio": area_ratio,
        "defect_count": 1,
        "max_area_px": area,
        "length_px": max(bbox_width, bbox_height),
        "aspect_ratio": aspect_ratio,
        "bbox": [x1, y1, x2, y2],
        "mask_width": width,
        "mask_height": height,
        "defect_pixel_count": area,
    }
    risk_result = calculate_rule_risk(features, defect_class="mock_defect")
    suggestion = "当前为 fallback mock 结果，仅用于验证平台流程；请接入真实模型后再用于复检判断。"

    return {
        "success": True,
        "mode": f"mock_{mode}",
        "is_mock": True,
        "message": f"真实推理不可用，已返回明确标记的 fallback mock 结果。原因：{reason}",
        "pred_mask": _placeholder_mask(image.size),
        "overlay_image": _placeholder_overlay(image, [x1, y1, x2, y2]),
        "heatmap_image": _placeholder_heatmap(image, [x1, y1, x2, y2]),
        "features": features,
        "risk_result": risk_result,
        "defects": [
            {
                "defect_id": "D001",
                "defect_class": "mock_defect",
                "confidence": 0.0,
                "bbox": [x1, y1, x2, y2],
                "area_ratio": area_ratio,
                "defect_count": 1,
                "max_area_px": area,
                "length_px": max(bbox_width, bbox_height),
                "aspect_ratio": aspect_ratio,
                "risk_score": risk_result.get("risk_score", 0.0),
                "risk_level": risk_result.get("risk_level", "low"),
                "suggestion": suggestion,
            }
        ],
    }


def _placeholder_mask(size: tuple[int, int]) -> Image.Image:
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    draw.text((12, 12), "MOCK", fill=255)
    return mask


def _placeholder_overlay(image: Image.Image, bbox: list[int]) -> Image.Image:
    overlay = image.convert("RGB").copy()
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(bbox, outline=(255, 193, 7), width=4)
    draw.text((max(bbox[0], 8), max(bbox[1] - 18, 8)), "MOCK FALLBACK", fill=(255, 193, 7))
    return overlay


def _placeholder_heatmap(image: Image.Image, bbox: list[int]) -> Image.Image:
    heatmap = image.convert("RGB").copy()
    draw = ImageDraw.Draw(heatmap, "RGBA")
    draw.rectangle(bbox, fill=(255, 64, 64, 90), outline=(255, 64, 64, 180), width=4)
    draw.text((max(bbox[0], 8), max(bbox[3] + 8, 8)), "MOCK HEATMAP", fill=(255, 64, 64, 255))
    return heatmap

