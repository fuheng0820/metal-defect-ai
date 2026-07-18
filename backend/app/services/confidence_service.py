"""Pure, configurable engineering confidence assessment rules."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from statistics import mean
from typing import Any

import yaml

from backend.app.schemas.confidence import (
    ConfidenceAssessmentV1,
    ConfidenceComponent,
    ConfidenceComponents,
    ConfidenceReason,
    DetectionConfidenceSummary,
)
from backend.app.schemas.inspection_result import InspectionResultV1
from backend.app.utils.paths import PROJECT_ROOT


CONFIG_PATH = PROJECT_ROOT / "configs" / "confidence_config.yaml"
ACTION_RANK = {"none": 0, "caution": 1, "review": 2, "block": 3}
PRIORITY_RANK = {None: 0, "low": 1, "medium": 2, "high": 3, "urgent": 4}
REASON_TEXT = {
    "QUALITY_WARNING": ("输入图像存在基础质量警告。", "warning"),
    "QUALITY_REJECTED": ("输入图像未通过基础质量门控。", "block"),
    "QUALITY_UNKNOWN": ("输入图像质量证据不足。", "warning"),
    "DETECTION_NOT_EXECUTED": ("检测模型本次未执行。", "block"),
    "DETECTION_FAILED": ("检测模型执行失败。", "block"),
    "DETECTION_UNAVAILABLE": ("检测模型或权重不可用。", "block"),
    "NO_DETECTIONS": ("检测模型已成功执行但没有输出检测框；该结果不能自动解释为正常产品。", "warning"),
    "LOW_DETECTION_CONFIDENCE": ("至少一个检测框低于暂定低置信度阈值。", "warning"),
    "SEVERE_LOW_CONFIDENCE": ("至少一个检测框低于暂定严重低置信度阈值。", "review"),
    "CONFIDENCE_MISSING": ("部分检测实例缺少模型置信度。", "warning"),
    "CONFIDENCE_MISSING_EXCESSIVE": ("缺失模型置信度的实例超过暂定容许范围。", "review"),
    "SEGMENTATION_NOT_EXECUTED": ("分割模型本次未运行，不能据此推断不存在缺陷区域。", "warning"),
    "SEGMENTATION_FAILED": ("分割模型执行失败，像素级辅助证据不可用。", "review"),
    "SEGMENTATION_UNAVAILABLE": ("分割模型或权重不可用。", "warning"),
    "SEGMENTATION_PROVISIONAL": ("分割证据来自跨数据集 U-Net，仅可作为 provisional 辅助信息。", "warning"),
    "MODEL_VERSION_MISSING": ("检测模型版本信息缺失。", "warning"),
    "RISK_REVIEW_REQUIRED": ("风险模块已建议人工复核；该信号表示严重程度排序，不是模型概率。", "review"),
    "HIGH_RISK_RESULT": ("当前结果为高风险，高风险不等同于低模型置信度，但会提高复核优先级。", "info"),
    "ANOMALY_EVIDENCE_UNAVAILABLE": ("PatchCore 异常检测证据当前不可用。", "warning"),
    "RESULT_STRUCTURE_INVALID": ("检测结果状态或结构不足以形成有效自动结论。", "block"),
}


@lru_cache(maxsize=1)
def load_confidence_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        raise RuntimeError(f"Confidence configuration not found: {CONFIG_PATH.name}")
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        validate_confidence_config(config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Invalid confidence configuration: {exc}") from exc
    return config


def validate_confidence_config(config: dict[str, Any]) -> None:
    required = ("assessment_version", "config_version", "detection", "quality", "segmentation", "model_availability", "risk", "anomaly", "weights", "priority")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"missing keys: {', '.join(missing)}")
    detection = config["detection"]
    severe = float(detection.get("severe_low_confidence_threshold", -1))
    low = float(detection.get("low_confidence_threshold", -1))
    if not 0 <= severe <= low <= 1:
        raise ValueError("detection thresholds must satisfy 0 <= severe <= low <= 1")
    if not 0 <= float(detection.get("allowed_missing_ratio", -1)) <= 1:
        raise ValueError("allowed_missing_ratio must be in [0, 1]")
    if int(detection.get("allowed_missing_count", -1)) < 0:
        raise ValueError("allowed_missing_count must be non-negative")
    score_fields = (
        ("quality", "pass_score"), ("quality", "warning_score"),
        ("segmentation", "succeeded_validated_score"),
        ("segmentation", "succeeded_provisional_score"),
        ("segmentation", "not_executed_score"),
    )
    for section, key in score_fields:
        if not 0 <= float(config[section].get(key, -1)) <= 100:
            raise ValueError(f"{section}.{key} must be in [0, 100]")
    weights = {key: float(value) for key, value in config["weights"].items()}
    if any(value < 0 for value in weights.values()) or sum(weights.values()) <= 0:
        raise ValueError("component weights must be non-negative with a positive sum")
    for section in ("detection", "quality", "segmentation", "model_availability", "risk", "anomaly"):
        for key, value in config[section].items():
            if key.endswith("_action") and value not in ACTION_RANK:
                raise ValueError(f"invalid action {section}.{key}: {value}")


def assess_inspection_confidence(
    result: InspectionResultV1,
    config: dict[str, Any] | None = None,
    *,
    assessment_source: str = "unknown",
    assessed_at: datetime | None = None,
) -> ConfidenceAssessmentV1:
    """Assess engineering confidence without mutating the result or calling external systems."""
    cfg = config or load_confidence_config()
    validate_confidence_config(cfg)
    reasons: list[str] = []
    actions: list[str] = []

    detection = _detection_component(result, cfg, reasons, actions)
    quality = _quality_component(result, cfg, reasons, actions)
    segmentation = _segmentation_component(result, cfg, reasons, actions)
    availability = _availability_component(result, cfg, reasons, actions)
    risk = _risk_component(result, cfg, reasons, actions)
    anomaly = _anomaly_component(result, cfg, reasons, actions)

    if result.status == "failed" or result.errors:
        _add(reasons, actions, "RESULT_STRUCTURE_INVALID", "block")
    final_action = max(actions or ["none"], key=lambda item: ACTION_RANK[item])
    status, decision = {
        "block": ("blocked", "block"),
        "review": ("review_required", "review"),
        "caution": ("caution", "allow_with_warning"),
        "none": ("reliable", "allow"),
    }[final_action]
    components = ConfidenceComponents(
        detection_confidence=detection,
        image_quality=quality,
        segmentation_evidence=segmentation,
        model_availability=availability,
        risk_signal=risk,
        anomaly_evidence=anomaly,
    )
    score = None if final_action == "block" else _weighted_score(components, cfg["weights"])
    reason_models = [_reason(code) for code in reasons]
    warnings = [item.message for item in reason_models if item.severity in {"warning", "review"}]
    warnings.append("该分数是未校准的工程规则结果，不是统计学置信区间、正确概率或产品合格概率。")
    return ConfidenceAssessmentV1(
        assessment_version=str(cfg["assessment_version"]),
        assessed_at=assessed_at or result.created_at or datetime(1970, 1, 1, tzinfo=timezone.utc),
        assessment_source=assessment_source,
        config_version=str(cfg["config_version"]),
        config_digest=confidence_config_digest(cfg),
        status=status,
        score=score,
        decision=decision,
        components=components,
        reasons=reason_models,
        warnings=warnings,
        review_priority=_priority(final_action, reasons, result, cfg),
        provisional=True,
    )


def confidence_config_digest(config: dict[str, Any] | None = None) -> str:
    """Return a stable, path-free digest of the effective confidence configuration."""
    cfg = config or load_confidence_config()
    validate_confidence_config(cfg)
    canonical = json.dumps(cfg, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


def attach_confidence_assessment(
    result: InspectionResultV1,
    *,
    assessment_source: str,
    config: dict[str, Any] | None = None,
) -> InspectionResultV1:
    """Return a copy containing confidence and a merged review recommendation."""
    assessment = assess_inspection_confidence(
        result,
        config,
        assessment_source=assessment_source,
        assessed_at=datetime.now(timezone.utc),
    )
    review = result.review.model_copy(deep=True)
    if assessment.decision in {"review", "block"}:
        review.required = True
        reason_codes = [item.code for item in assessment.reasons]
        if assessment.decision == "block":
            reason_codes.append("CONFIDENCE_AUTOMATION_BLOCKED")
        review.reasons = _stable_unique([*review.reasons, *reason_codes])
        review.priority = _higher_priority(review.priority, assessment.review_priority)
        if review.status == "not_required":
            review.status = "unknown"
    return result.model_copy(update={"confidence": assessment, "review": review}, deep=True)


def _stable_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _higher_priority(current: str | None, candidate: str | None) -> str | None:
    current_rank = PRIORITY_RANK.get(current, 0)
    candidate_rank = PRIORITY_RANK.get(candidate, 0)
    return candidate if candidate_rank > current_rank else current


def _detection_component(result: InspectionResultV1, cfg: dict[str, Any], reasons: list[str], actions: list[str]) -> DetectionConfidenceSummary:
    run = result.model_runs.detection
    if run.status != "succeeded" or not run.executed:
        return DetectionConfidenceSummary(available=False, status=run.status, score=None, message="检测置信度不可评估。", reason_codes=[])
    if not result.defects:
        _add(reasons, actions, "NO_DETECTIONS", cfg["detection"]["no_detections_action"])
        return DetectionConfidenceSummary(available=True, status="no_detections", score=None, value={"detection_executed": True}, message="模型成功执行但没有检测框。", reason_codes=["NO_DETECTIONS"])
    values = [item.confidence for item in result.defects if item.confidence is not None]
    missing = len(result.defects) - len(values)
    low_threshold = float(cfg["detection"]["low_confidence_threshold"])
    severe_threshold = float(cfg["detection"]["severe_low_confidence_threshold"])
    low_count = sum(value < low_threshold for value in values)
    severe_count = sum(value < severe_threshold for value in values)
    codes: list[str] = []
    if severe_count:
        _add(reasons, actions, "SEVERE_LOW_CONFIDENCE", cfg["detection"]["severe_low_confidence_action"]); codes.append("SEVERE_LOW_CONFIDENCE")
    elif low_count:
        _add(reasons, actions, "LOW_DETECTION_CONFIDENCE", cfg["detection"]["low_confidence_action"]); codes.append("LOW_DETECTION_CONFIDENCE")
    if missing:
        missing_ratio = missing / len(result.defects)
        excessive = missing > int(cfg["detection"]["allowed_missing_count"]) or missing_ratio > float(cfg["detection"]["allowed_missing_ratio"])
        code = "CONFIDENCE_MISSING_EXCESSIVE" if excessive else "CONFIDENCE_MISSING"
        action_key = "excessive_missing_action" if excessive else "tolerated_missing_action"
        _add(reasons, actions, code, cfg["detection"][action_key]); codes.append(code)
    status = "review" if any(code in codes for code in ("SEVERE_LOW_CONFIDENCE", "CONFIDENCE_MISSING_EXCESSIVE")) else ("caution" if codes else "reliable")
    return DetectionConfidenceSummary(
        available=bool(values), status=status, score=round(mean(values) * 100, 2) if values else None,
        value={"thresholds_are_provisional": True}, message="检测框置信度摘要；未进行概率校准。",
        reason_codes=codes, count=len(result.defects), min_confidence=min(values) if values else None,
        max_confidence=max(values) if values else None, mean_confidence=mean(values) if values else None,
        low_confidence_count=low_count, severe_low_confidence_count=severe_count, missing_confidence_count=missing,
    )


def _quality_component(result: InspectionResultV1, cfg: dict[str, Any], reasons: list[str], actions: list[str]) -> ConfidenceComponent:
    quality = result.quality
    if quality.gate_decision == "reject" or quality.status == "reject":
        _add(reasons, actions, "QUALITY_REJECTED", cfg["quality"]["reject_action"])
        return _component(True, "rejected", 0, quality.status, "输入质量被基础门控拒绝。", ["QUALITY_REJECTED"])
    if quality.status == "warning" or quality.gate_decision == "allow_with_warning":
        _add(reasons, actions, "QUALITY_WARNING", cfg["quality"]["warning_action"])
        return _component(True, "caution", cfg["quality"]["warning_score"], quality.status, "输入质量允许但存在警告。", ["QUALITY_WARNING"])
    if quality.status == "pass" and quality.gate_decision in {"allow", "unknown"}:
        return _component(True, "reliable", cfg["quality"]["pass_score"], quality.status, "基础输入质量检查通过。")
    _add(reasons, actions, "QUALITY_UNKNOWN", "caution")
    return _component(False, "unknown", None, quality.status, "输入质量证据不足。", ["QUALITY_UNKNOWN"])


def _segmentation_component(result: InspectionResultV1, cfg: dict[str, Any], reasons: list[str], actions: list[str]) -> ConfidenceComponent:
    run = result.model_runs.segmentation
    if run.status == "succeeded" and run.executed:
        segmenter_identity = f"{run.model_id or ''} {run.model_name or ''}".lower()
        provisional = (
            "unet" in segmenter_identity
            or any("provisional" in warning.lower() or "跨数据集" in warning for warning in [*result.warnings, *run.warnings])
        )
        if provisional:
            _add(reasons, actions, "SEGMENTATION_PROVISIONAL", cfg["segmentation"]["provisional_action"])
            return _component(True, "provisional", cfg["segmentation"]["succeeded_provisional_score"], True, "分割已执行，但仅作为跨数据集辅助证据。", ["SEGMENTATION_PROVISIONAL"])
        return _component(True, "available", cfg["segmentation"]["succeeded_validated_score"], True, "分割已执行；该证据仅辅助区域量化，不证明检测类别正确。")
    if run.status == "failed":
        _add(reasons, actions, "SEGMENTATION_FAILED", cfg["segmentation"]["failed_action"])
        return _component(False, "failed", 0, False, "分割执行失败。", ["SEGMENTATION_FAILED"])
    code = "SEGMENTATION_UNAVAILABLE" if run.status == "unavailable" else "SEGMENTATION_NOT_EXECUTED"
    _add(reasons, actions, code, cfg["segmentation"]["not_executed_action"])
    return _component(False, run.status, cfg["segmentation"]["not_executed_score"], False, "分割辅助证据本次不可用。", [code])


def _availability_component(result: InspectionResultV1, cfg: dict[str, Any], reasons: list[str], actions: list[str]) -> ConfidenceComponent:
    run = result.model_runs.detection
    codes: list[str] = []
    code = None
    action = None
    if run.status == "failed": code, action = "DETECTION_FAILED", cfg["model_availability"]["detection_failed_action"]
    elif run.status == "unavailable": code, action = "DETECTION_UNAVAILABLE", cfg["model_availability"]["detection_unavailable_action"]
    elif run.status == "not_executed" or not run.executed: code, action = "DETECTION_NOT_EXECUTED", cfg["model_availability"]["detection_not_executed_action"]
    if code:
        _add(reasons, actions, code, action); codes.append(code)
        return _component(False, run.status, 0, False, "核心检测模型未形成有效执行结果。", codes)
    if not run.model_version:
        _add(reasons, actions, "MODEL_VERSION_MISSING", "caution"); codes.append("MODEL_VERSION_MISSING")
    return _component(True, "complete" if not codes else "caution", 100 if not codes else 85, True, "核心检测模型执行完整性。", codes)


def _risk_component(result: InspectionResultV1, cfg: dict[str, Any], reasons: list[str], actions: list[str]) -> ConfidenceComponent:
    codes: list[str] = []
    if result.risk.review_required:
        _add(reasons, actions, "RISK_REVIEW_REQUIRED", cfg["risk"]["review_required_action"]); codes.append("RISK_REVIEW_REQUIRED")
    if result.risk.level == cfg["risk"]["high_level"]:
        _add(reasons, actions, "HIGH_RISK_RESULT", "none"); codes.append("HIGH_RISK_RESULT")
    return _component(True, "review" if result.risk.review_required else "available", 100, {"level": result.risk.level, "review_required": result.risk.review_required}, "风险仅用于严重程度与复核优先级，不重算可信度概率。", codes)


def _anomaly_component(result: InspectionResultV1, cfg: dict[str, Any], reasons: list[str], actions: list[str]) -> ConfidenceComponent:
    if not result.anomaly.executed:
        _add(reasons, actions, "ANOMALY_EVIDENCE_UNAVAILABLE", cfg["anomaly"]["not_executed_action"])
        return _component(False, "not_executed", None, None, "异常检测证据不可用，不据此判断样本是否属于已知分布。", ["ANOMALY_EVIDENCE_UNAVAILABLE"])
    return _component(True, "available", None, result.anomaly.anomaly_score, "异常检测已执行；本规则不重新解释异常分数。")


def _weighted_score(components: ConfidenceComponents, weights: dict[str, Any]) -> float | None:
    total = 0.0
    used = 0.0
    for name, component in components:
        weight = float(weights.get(name, 0))
        if weight <= 0 or component.score is None:
            continue
        total += weight * component.score
        used += weight
    return round(total / used, 2) if used else None


def _priority(action: str, reasons: list[str], result: InspectionResultV1, cfg: dict[str, Any]) -> str | None:
    if action == "block": return str(cfg["priority"]["block"])
    if action != "review": return None
    if "SEVERE_LOW_CONFIDENCE" in reasons: return str(cfg["priority"]["severe_low_confidence"])
    if "RISK_REVIEW_REQUIRED" in reasons: return str(cfg["priority"]["risk_review_required"])
    if result.risk.level == cfg["risk"]["high_level"]: return str(cfg["priority"]["high_risk_with_review"])
    return str(cfg["priority"]["default_review"])


def _component(available: bool, status: str, score: Any, value: Any, message: str, codes: list[str] | None = None) -> ConfidenceComponent:
    return ConfidenceComponent(available=available, status=status, score=float(score) if score is not None else None, value=value, message=message, reason_codes=codes or [])


def _add(reasons: list[str], actions: list[str], code: str, action: str) -> None:
    if code not in reasons: reasons.append(code)
    if action not in ACTION_RANK: raise ValueError(f"invalid confidence action: {action}")
    actions.append(action)


def _reason(code: str) -> ConfidenceReason:
    message, severity = REASON_TEXT[code]
    return ConfidenceReason(code=code, message=message, severity=severity)
