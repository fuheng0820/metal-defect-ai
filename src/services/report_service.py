"""Deterministic report templates for realtime inspection results."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from .risk_service import risk_level_to_zh


RISK_REASON_ZH = {
    "low predicted defect burden": "低预测缺陷负担",
    "high predicted area ratio": "较高缺陷面积占比",
    "many connected components": "多连通域缺陷",
    "large maximum component": "大尺寸主缺陷区域",
    "elongated defect morphology": "细长缺陷形貌",
}


def translate_risk_reason(risk_reason: str) -> str:
    """Translate semicolon-separated risk reasons into Chinese."""
    reasons = [reason.strip() for reason in str(risk_reason or "").split(";") if reason.strip()]
    if not reasons:
        return "暂无明确风险来源"
    return "；".join(RISK_REASON_ZH.get(reason, reason) for reason in reasons)


def build_material_interpretation(
    features: dict[str, Any],
    risk_result: dict[str, Any],
) -> str:
    """Build cautious material interpretation from quantified features and risk result."""
    risk_level = str(risk_result.get("risk_level", "")).lower()
    reasons = _reason_set(risk_result)

    if risk_level == "high":
        sentences = ["该样品预测缺陷负担较高，可能对应更高复检优先级。"]
    elif risk_level == "medium":
        sentences = ["该样品存在一定预测缺陷负担，建议安排人工复核。"]
    else:
        sentences = ["该样品当前预测缺陷负担较低，但仍需结合人工复核确认。"]

    if "elongated defect morphology" in reasons:
        sentences.append("细长形貌可能提示局部应力集中敏感性增加，建议进一步验证。")
    if reasons.intersection({"high predicted area ratio", "large maximum component"}):
        sentences.append("较大缺陷区域可能提示局部表面完整性下降，并可能形成腐蚀敏感区。")
    if "many connected components" in reasons:
        sentences.append("多处离散缺陷可能提示表面缺陷分布较分散，需要结合复检确认。")

    area_ratio = _as_float(features.get("predicted_area_ratio"))
    component_count = _as_int(features.get("connected_component_count"))
    sentences.append(
        f"当前解释仅基于预测 mask 的像素尺度量化结果：缺陷面积占比约 {area_ratio * 100:.2f}%，"
        f"连通域数量为 {component_count}。"
    )
    sentences.append("该结果不能用于预测材料强度、疲劳寿命或腐蚀速率，建议结合人工复检进一步验证。")
    return "".join(sentences)


def build_process_risk_hint(
    features: dict[str, Any],
    risk_result: dict[str, Any],
) -> str:
    """Build cautious process-risk hints without deterministic attribution."""
    reasons = _reason_set(risk_result)
    hints: list[str] = []

    if "elongated defect morphology" in reasons:
        hints.append(
            "细长缺陷形貌可能与表面划伤、输送摩擦、辊面状态或异物接触有关，建议结合现场记录进一步排查。"
        )
    if "many connected components" in reasons:
        hints.append(
            "多连通域缺陷可能提示表面污染、氧化皮残留、局部处理不均或成像噪声影响，需要结合现场记录排查。"
        )
    if reasons.intersection({"high predicted area ratio", "large maximum component"}):
        hints.append(
            "较高面积占比或大尺寸主缺陷区域可能提示局部表面处理异常、夹杂压入、氧化皮脱落或局部损伤，但需进一步验证。"
        )

    if not hints:
        hints.append("当前预测缺陷负担较低，仍建议结合常规质检记录确认表面状态。")

    hints.append("仅凭图像无法确定真实工艺原因。")
    hints.append("真实工艺原因需要结合生产参数、设备状态、批次记录和人工显微复检。")
    return "".join(hints)


def build_reinspection_suggestion(
    features: dict[str, Any],
    risk_result: dict[str, Any],
) -> str:
    """Build reinspection suggestions from risk level and reasons."""
    risk_level = str(risk_result.get("risk_level", "")).lower()
    reasons = _reason_set(risk_result)

    if risk_level == "high":
        suggestions = ["建议优先人工复检，必要时结合显微观察、重复成像或批次记录核查。"]
    elif risk_level == "medium":
        suggestions = ["建议在后续质检流程中重点关注，并人工复核缺陷区域。"]
    else:
        suggestions = ["建议常规复核，通常无需加急，但不能完全替代人工判断。"]

    if "elongated defect morphology" in reasons:
        suggestions.append("建议检查线状区域的连续性和边界。")
    if "many connected components" in reasons:
        suggestions.append("建议确认是否存在噪声、污染或多处真实缺陷。")
    if reasons.intersection({"high predicted area ratio", "large maximum component"}):
        suggestions.append("建议复核最大缺陷区域。")

    return "".join(suggestions)


def build_boundary_statement() -> str:
    """Return fixed boundary statements for realtime inspection reports."""
    return (
        "本结果用于辅助质检和复检优先级排序。"
        "不等同于企业最终接收或拒收依据。"
        "不预测材料强度、疲劳寿命或腐蚀速率。"
        "不做确定性工艺追溯。"
        "几何量来自预测 mask，未提供标尺时仅为像素尺度或归一化面积占比。"
    )


def build_realtime_report(
    inspection_id: str,
    image_metadata: dict[str, Any],
    features: dict[str, Any],
    risk_result: dict[str, Any],
) -> dict[str, Any]:
    """Build a realtime inspection report data structure without writing files."""
    safe_metadata = _to_jsonable(image_metadata or {})
    safe_features = _to_jsonable(features or {})
    safe_risk_result = _to_jsonable(risk_result or {})

    risk_level = str(safe_risk_result.get("risk_level", ""))
    risk_reason = str(safe_risk_result.get("risk_reason", ""))

    report = {
        "inspection_id": inspection_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "image_width": safe_metadata.get("width"),
        "image_height": safe_metadata.get("height"),
        "original_filename": safe_metadata.get("original_filename"),
        "predicted_area_ratio": safe_features.get("predicted_area_ratio"),
        "connected_component_count": safe_features.get("connected_component_count"),
        "max_component_area": safe_features.get("max_component_area"),
        "max_component_bbox_width": safe_features.get("max_component_bbox_width"),
        "max_component_bbox_height": safe_features.get("max_component_bbox_height"),
        "elongation_ratio": safe_features.get("elongation_ratio"),
        "mask_width": safe_features.get("mask_width"),
        "mask_height": safe_features.get("mask_height"),
        "defect_pixel_count": safe_features.get("defect_pixel_count"),
        "risk_score": safe_risk_result.get("risk_score"),
        "risk_level": risk_level,
        "risk_level_zh": risk_level_to_zh(risk_level),
        "risk_reason": risk_reason,
        "risk_reason_zh": translate_risk_reason(risk_reason),
        "risk_factors": safe_risk_result.get("risk_factors", {}),
    }
    report["material_interpretation"] = build_material_interpretation(safe_features, safe_risk_result)
    report["process_risk_hint"] = build_process_risk_hint(safe_features, safe_risk_result)
    report["reinspection_suggestion"] = build_reinspection_suggestion(safe_features, safe_risk_result)
    report["boundary_statement"] = build_boundary_statement()
    return report


def build_realtime_markdown_report(report: dict[str, Any]) -> str:
    """Render realtime report data as Markdown text for later download."""
    area_ratio = _as_float(report.get("predicted_area_ratio"))
    risk_score = _as_float(report.get("risk_score"))
    risk_factors = report.get("risk_factors") or {}

    lines = [
        "# MaterialInspect AI 辅助质检报告",
        "",
        "## 1. 样品信息",
        f"- 检测编号: {_value(report, 'inspection_id')}",
        f"- 检测时间: {_value(report, 'created_at')}",
        f"- 原始文件名: {_value(report, 'original_filename')}",
        f"- 图像尺寸: {_value(report, 'image_width')} x {_value(report, 'image_height')} pixel",
        "",
        "## 2. 缺陷量化结果",
        f"- 缺陷面积占比: {area_ratio * 100:.2f}% ({area_ratio:.6f})",
        f"- 缺陷像素数: {_value(report, 'defect_pixel_count')} px²",
        f"- 连通域数量: {_value(report, 'connected_component_count')}",
        f"- 最大连通域面积: {_value(report, 'max_component_area')} px²",
        f"- 最大连通域外接框宽度: {_value(report, 'max_component_bbox_width')} pixel",
        f"- 最大连通域外接框高度: {_value(report, 'max_component_bbox_height')} pixel",
        f"- 延展性指标: {_format_float(report.get('elongation_ratio'), digits=4)}",
        "",
        "## 3. 风险评估",
        f"- 风险分数: {risk_score:.4f}",
        f"- 风险等级: {_value(report, 'risk_level_zh')} ({_value(report, 'risk_level')})",
        f"- 主要风险来源: {_value(report, 'risk_reason_zh')}",
        "- 风险因子:",
        f"  - area_factor: {_format_float(_dict_get(risk_factors, 'area_factor'), digits=4)}",
        f"  - component_factor: {_format_float(_dict_get(risk_factors, 'component_factor'), digits=4)}",
        f"  - max_component_factor: {_format_float(_dict_get(risk_factors, 'max_component_factor'), digits=4)}",
        f"  - elongation_factor: {_format_float(_dict_get(risk_factors, 'elongation_factor'), digits=4)}",
        "",
        "## 4. 材料学解释",
        _value(report, "material_interpretation"),
        "",
        "## 5. 工艺风险提示",
        _value(report, "process_risk_hint"),
        "",
        "## 6. 复检建议",
        _value(report, "reinspection_suggestion"),
        "",
        "## 7. 边界声明",
        _value(report, "boundary_statement"),
        "",
    ]
    return "\n".join(lines)


def _reason_set(risk_result: dict[str, Any]) -> set[str]:
    risk_reason = str(risk_result.get("risk_reason", ""))
    return {reason.strip() for reason in risk_reason.split(";") if reason.strip()}


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _dict_get(data: Any, key: str) -> Any:
    return data.get(key) if isinstance(data, dict) else None


def _value(data: dict[str, Any], key: str, default: str = "N/A") -> str:
    value = data.get(key)
    if value is None:
        return default
    return str(value)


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


def _format_float(value: Any, digits: int = 2) -> str:
    return f"{_as_float(value):.{digits}f}"
