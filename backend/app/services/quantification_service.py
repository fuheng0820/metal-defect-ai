"""Backend wrapper for geometry quantification."""

from __future__ import annotations

from typing import Any

from ai_engine.quantification.geometry import quantify_mask


def quantify_defect_mask(mask: Any) -> dict[str, Any]:
    return quantify_mask(mask)

