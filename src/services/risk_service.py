"""Heuristic reinspection risk scoring for quantified defect masks."""

from __future__ import annotations

from typing import Any


RISK_LEVEL_ZH = {
    "low": "低风险",
    "medium": "中风险",
    "high": "高风险",
}


def calculate_risk(features: dict[str, Any]) -> dict[str, Any]:
    """Calculate heuristic risk for reinspection priority from mask features."""
    predicted_area_ratio = _clamp(_as_float(features.get("predicted_area_ratio")), 0.0, 1.0)
    connected_component_count = max(_as_float(features.get("connected_component_count")), 0.0)
    max_component_area = max(_as_float(features.get("max_component_area")), 0.0)
    mask_width = max(_as_float(features.get("mask_width")), 0.0)
    mask_height = max(_as_float(features.get("mask_height")), 0.0)
    elongation_ratio = max(_as_float(features.get("elongation_ratio")), 0.0)

    area_factor = min(predicted_area_ratio / 0.10, 1.0)
    component_factor = min(connected_component_count / 10.0, 1.0)

    total_area = mask_width * mask_height
    max_component_denominator = total_area * 0.05
    max_component_factor = (
        min(max_component_area / max_component_denominator, 1.0)
        if max_component_denominator > 0
        else 0.0
    )

    elongation_factor = min(max((elongation_ratio - 1.0) / 9.0, 0.0), 1.0)

    risk_score = (
        0.40 * area_factor
        + 0.20 * component_factor
        + 0.25 * max_component_factor
        + 0.15 * elongation_factor
    )
    risk_score = _clamp(risk_score, 0.0, 1.0)
    risk_level = _risk_level_from_score(risk_score)

    risk_factors = {
        "area_factor": area_factor,
        "component_factor": component_factor,
        "max_component_factor": max_component_factor,
        "elongation_factor": elongation_factor,
    }

    reasons = _risk_reasons(risk_score, risk_factors)

    return {
        "risk_score": float(risk_score),
        "risk_level": risk_level,
        "risk_reason": ";".join(reasons),
        "risk_factors": risk_factors,
    }


def risk_level_to_zh(risk_level: str) -> str:
    """Translate a risk level code to Chinese display text."""
    return RISK_LEVEL_ZH.get(str(risk_level).strip().lower(), "未知风险")


def explain_risk_result(risk_result: dict[str, Any]) -> str:
    """Explain the heuristic risk result with project boundary language."""
    risk_level = risk_level_to_zh(str(risk_result.get("risk_level", "")))
    return (
        f"该样品的启发式复检优先级为{risk_level}。"
        "该风险等级由预测缺陷面积占比、连通域数量、最大连通域面积和延展性指标综合计算得到。"
        "该结果仅用于辅助复检优先级排序，不等同于工业判废标准，建议结合人工复检进一步验证。"
    )


def _risk_level_from_score(risk_score: float) -> str:
    if risk_score < 0.33:
        return "low"
    if risk_score < 0.66:
        return "medium"
    return "high"


def _risk_reasons(risk_score: float, risk_factors: dict[str, float]) -> list[str]:
    if risk_score < 0.10:
        return ["low predicted defect burden"]

    reasons: list[str] = []
    if risk_factors["area_factor"] >= 0.5:
        reasons.append("high predicted area ratio")
    if risk_factors["component_factor"] >= 0.5:
        reasons.append("many connected components")
    if risk_factors["max_component_factor"] >= 0.5:
        reasons.append("large maximum component")
    if risk_factors["elongation_factor"] >= 0.5:
        reasons.append("elongated defect morphology")

    if not reasons:
        reasons.append("low predicted defect burden")
    return reasons


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))
