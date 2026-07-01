"""Markdown export helpers for single-sample inspection reports."""

from __future__ import annotations

from datetime import datetime
from typing import Any


RISK_REASON_ZH = {
    "elongated defect morphology": "细长缺陷形貌",
    "many connected components": "多连通域缺陷",
    "high predicted area ratio": "较高缺陷面积占比",
    "large maximum component": "大尺寸主缺陷区域",
    "low predicted defect burden": "低预测缺陷负担",
}


def _value(row: dict[str, Any], key: str, default: str = "") -> str:
    value = row.get(key, default)
    if value is None:
        return default
    return str(value)


def _format_float(row: dict[str, Any], key: str, digits: int = 4) -> str:
    value = row.get(key)
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return _value(row, key, "N/A")


def _format_int(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return _value(row, key, "N/A")


def _format_risk_reason(risk_reason: str) -> str:
    reasons = [reason.strip() for reason in str(risk_reason).split(";") if reason.strip()]
    translated = [RISK_REASON_ZH.get(reason, reason) for reason in reasons]
    return "；".join(translated) if translated else "暂无明确风险来源"


def _summary_for_risk_level(risk_level: str, risk_reason: str) -> str:
    level = str(risk_level).strip().lower()
    reason_text = _format_risk_reason(risk_reason)
    if level == "high":
        base = "当前样品预测为高风险，建议优先安排人工复检，并结合显微观察或工艺记录确认。"
    elif level == "medium":
        base = "当前样品预测为中风险，建议在后续质检流程中优先关注。"
    else:
        base = "当前样品预测风险较低，建议按常规流程复核。"
    return f"{base}主要风险来源：{reason_text}。"


def build_markdown_report(row: dict[str, Any]) -> str:
    """Build a Markdown auxiliary inspection report from one report row."""
    image_id = _value(row, "image_id", "unknown")
    risk_level = _value(row, "risk_level", "unknown").lower()
    risk_reason = _value(row, "risk_reason", "")
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        "# MaterialInspect AI 辅助质检报告",
        "",
        "## 基本信息",
        "",
        f"- image_id: {image_id}",
        f"- 报告生成时间: {generated_at}",
        "- 展示模式: 离线结果展示 / Offline Result Review",
        "",
        "## 量化指标",
        "",
        f"- 缺陷面积占比 Area Ratio: {_format_float(row, 'predicted_area_ratio')}",
        f"- 连通域数量 Components: {_format_int(row, 'connected_component_count')}",
        f"- 最大连通域面积 Max Component Area: {_format_int(row, 'max_component_area')}",
        f"- 最大框宽度 BBox Width: {_format_int(row, 'max_component_bbox_width')}",
        f"- 最大框高度 BBox Height: {_format_int(row, 'max_component_bbox_height')}",
        f"- 延展性指标 Elongation: {_format_float(row, 'elongation_ratio')}",
        f"- 风险分数 Risk Score: {_format_float(row, 'risk_score')}",
        f"- 风险等级 Risk Level: {risk_level}",
        f"- 主要风险来源 Risk Reason: {_format_risk_reason(risk_reason)}",
        "",
        "## 样品结论摘要",
        "",
        _summary_for_risk_level(risk_level, risk_reason),
        "",
        "## 材料解释",
        "",
        _value(row, "material_interpretation", "暂无材料解释。"),
        "",
        "## 工艺风险提示",
        "",
        _value(row, "process_risk_hint", "暂无工艺风险提示。"),
        "",
        "## 复检建议",
        "",
        _value(row, "reinspection_suggestion", "暂无复检建议。"),
        "",
        "## 边界声明",
        "",
        "- 本报告用于辅助质检和复检优先级排序。",
        "- 本报告不等同于工业判废标准。",
        "- 本报告不预测材料强度、疲劳寿命或腐蚀速率。",
        "- 本报告不做确定性工艺追溯。",
        "- 当前几何参数来自预测 mask，单位为像素尺度。",
        "- 若需真实物理尺寸，需要图像标尺、成像分辨率或企业标定数据。",
        "",
        "## 文件路径说明",
        "",
        "当前系统读取的结果来源：",
        "",
        "- results/severstal_segmentation_baseline/inspection_report.csv",
        "- results/severstal_segmentation_baseline/predictions/",
        "",
    ]
    return "\n".join(lines)
