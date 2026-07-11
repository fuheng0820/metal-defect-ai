"""Lightweight image quality metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def assess_image_quality(image: Image.Image) -> dict[str, Any]:
    """Estimate brightness, contrast, and a simple sharpness proxy."""
    rgb_image = image.convert("RGB")
    gray = np.asarray(rgb_image.convert("L"), dtype=np.float32)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    horizontal_diff = np.diff(gray, axis=1)
    vertical_diff = np.diff(gray, axis=0)
    sharpness = float(np.var(horizontal_diff) + np.var(vertical_diff))
    quality_level = "good" if contrast >= 25 and sharpness >= 30 else "review"
    return {
        "width": rgb_image.width,
        "height": rgb_image.height,
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "quality_level": quality_level,
    }

