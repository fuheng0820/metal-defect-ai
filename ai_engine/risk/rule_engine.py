"""Deterministic rule risk scoring for reinspection priority."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RISK_CONFIG_PATH = PROJECT_ROOT / "configs" / "risk_config.yaml"

DEFAULT_CONFIG = {
    "weights": {
        "area_ratio": 0.35,
        "defect_count_norm": 0.20,
        "aspect_ratio_norm": 0.25,
        "class_severity": 0.20,
        "anomaly_score": 0.15,
    },
    "normalization": {
        "defect_count_max": 10,
        "aspect_ratio_max": 10,
    },
    "thresholds": {
        "low_max": 0.33,
        "medium_max": 0.66,
    },
    "class_severity": {
        "punching_hole": 0.85,
        "welding_line": 0.70,
        "crescent_gap": 0.75,
        "water_spot": 0.40,
        "oil_spot": 0.40,
        "silk_spot": 0.50,
        "inclusion": 0.80,
        "rolled_pit": 0.75,
        "crease": 0.70,
        "waist_folding": 0.80,
        "surface_defect": 0.50,
        "mock_defect": 0.35,
    },
}


def calculate_rule_risk(
    features: dict[str, Any],
    defect_class: str = "surface_defect",
    anomaly_score: Any = None,
) -> dict[str, Any]:
    """Calculate rule risk and include anomaly_score when it is available."""
    config = _load_config()
    weights = {**DEFAULT_CONFIG["weights"], **(config.get("weights") or {})}
    normalization = {**DEFAULT_CONFIG["normalization"], **(config.get("normalization") or {})}
    thresholds = {**DEFAULT_CONFIG["thresholds"], **(config.get("thresholds") or {})}
    severity_map = {**DEFAULT_CONFIG["class_severity"], **(config.get("class_severity") or {})}

    area_ratio = _clamp(_as_float(features.get("area_ratio")), 0.0, 1.0)
    defect_count = max(_as_float(features.get("defect_count")), 0.0)
    aspect_ratio = max(_as_float(features.get("aspect_ratio")), 0.0)
    count_norm = _clamp(defect_count / max(_as_float(normalization.get("defect_count_max")), 1.0), 0.0, 1.0)
    aspect_norm = _clamp(
        max(aspect_ratio - 1.0, 0.0) / max(_as_float(normalization.get("aspect_ratio_max")) - 1.0, 1.0),
        0.0,
        1.0,
    )
    class_severity = _clamp(_as_float(severity_map.get(defect_class, severity_map.get("surface_defect", 0.50))), 0.0, 1.0)
    has_anomaly_score = anomaly_score is not None
    normalized_anomaly_score = _clamp(_as_float(anomaly_score), 0.0, 1.0) if has_anomaly_score else 0.0

    active_weight_keys = ["area_ratio", "defect_count_norm", "aspect_ratio_norm", "class_severity"]
    if has_anomaly_score:
        active_weight_keys.append("anomaly_score")
    raw_weight_total = sum(max(_as_float(weights.get(key)), 0.0) for key in active_weight_keys)
    normalized_weights = {
        key: max(_as_float(weights.get(key)), 0.0) / raw_weight_total if raw_weight_total else 0.0
        for key in active_weight_keys
    }
    risk_score = (
        normalized_weights["area_ratio"] * area_ratio
        + normalized_weights["defect_count_norm"] * count_norm
        + normalized_weights["aspect_ratio_norm"] * aspect_norm
        + normalized_weights["class_severity"] * class_severity
        + (normalized_weights.get("anomaly_score", 0.0) * normalized_anomaly_score if has_anomaly_score else 0.0)
    )
    risk_score = _clamp(risk_score, 0.0, 1.0)
    risk_level = _level_from_score(risk_score, thresholds)

    return {
        "risk_score": float(risk_score),
        "risk_level": risk_level,
        "risk_factors": {
            "area_ratio": area_ratio,
            "defect_count_norm": count_norm,
            "aspect_ratio_norm": aspect_norm,
            "class_severity": class_severity,
            "anomaly_score": normalized_anomaly_score if has_anomaly_score else None,
            "anomaly_score_contribution": (
                normalized_weights.get("anomaly_score", 0.0) * normalized_anomaly_score if has_anomaly_score else 0.0
            ),
            "effective_weights": normalized_weights,
        },
        "formula": (
            "S = w1 * area_ratio + w2 * defect_count_norm + w3 * aspect_ratio_norm "
            "+ w4 * class_severity + w5 * anomaly_score"
        ),
        "anomaly_note": (
            "PatchCore anomaly_score 已参与风险评分。"
            if has_anomaly_score
            else "PatchCore 未启用，未知异常分数未参与风险评分。"
        ),
        "suggestion": _suggestion_for_level(risk_level),
    }


def _load_config() -> dict[str, Any]:
    if not RISK_CONFIG_PATH.exists():
        return DEFAULT_CONFIG
    with RISK_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        loaded = yaml.safe_load(config_file) or {}
    return loaded if isinstance(loaded, dict) else DEFAULT_CONFIG


def _level_from_score(risk_score: float, thresholds: dict[str, Any]) -> str:
    if risk_score < _as_float(thresholds.get("low_max")):
        return "low"
    if risk_score < _as_float(thresholds.get("medium_max")):
        return "medium"
    return "high"


def _suggestion_for_level(risk_level: str) -> str:
    if risk_level == "high":
        return "建议优先人工复检，必要时结合显微观察、重复成像或批次记录核查。"
    if risk_level == "medium":
        return "建议人工复检，重点关注线状缺陷区域和最大缺陷区域。"
    return "建议按常规流程复核，当前结果不能替代人工判断。"


def _as_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))
