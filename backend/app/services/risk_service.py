"""Backend wrapper for rule risk scoring."""

from __future__ import annotations

from typing import Any

from ai_engine.risk.rule_engine import calculate_rule_risk


def score_defect_risk(features: dict[str, Any], defect_class: str = "surface_defect") -> dict[str, Any]:
    return calculate_rule_risk(features, defect_class=defect_class)

