"""HTML report templates with fixed, cautious material-risk language."""

from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "configs" / "knowledge_base.yaml"
BOUNDARY_SENTENCE = "该风险等级用于辅助复检优先级判断，不等同于国家标准、行业判废标准或企业最终质检结论。"
GC10_CLASS_TEXT = (
    "punching_hole、welding_line、crescent_gap、water_spot、oil_spot、"
    "silk_spot、inclusion、rolled_pit、crease、waist_folding"
)


def generate_report_html(
    record_id: str,
    image_name: str,
    model_name: str,
    detector_used: str,
    segmenter_used: str,
    anomaly_detector_used: str | None,
    yolo_available: bool,
    deeplabv3plus_available: bool,
    patchcore_available: bool,
    fallback_used: bool,
    anomaly_used: bool,
    anomaly_score: Any,
    anomaly_level: Any,
    quantification_status: str,
    model_info: dict[str, Any],
    image_url: str,
    result_image_url: str,
    mask_image_url: str,
    heatmap_image_url: str,
    quality: dict[str, Any],
    defects: list[dict[str, Any]],
    is_mock: bool = False,
    engine_message: str = "",
) -> str:
    """Render a deterministic HTML inspection report."""
    primary_defect = defects[0] if defects else {}
    defect_class = str(primary_defect.get("defect_class") or "surface_defect")
    knowledge = _knowledge_for_defect(defect_class)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    risk_level = str(primary_defect.get("risk_level") or "low")
    mock_notice = (
        "<p class='warning'>当前报告来自 fallback mock 结果，仅用于验证平台流程，不代表真实模型推理。</p>"
        if is_mock
        else ""
    )
    fallback_notice = (
        "<p class='warning'>当前结果来自 U-Net fallback，仅输出 surface_defect 通用疑似缺陷区域，"
        "主要用于区域定位和几何量化，不代表 GC10-DET 10 类具体缺陷判定。</p>"
        if fallback_used
        else ""
    )
    model_usage = _model_usage_section(
        detector_used=detector_used,
        segmenter_used=segmenter_used,
        anomaly_detector_used=anomaly_detector_used,
        yolo_available=yolo_available,
        deeplabv3plus_available=deeplabv3plus_available,
        patchcore_available=patchcore_available,
        fallback_used=fallback_used,
        anomaly_used=anomaly_used,
        anomaly_score=anomaly_score,
        anomaly_level=anomaly_level,
        quantification_status=quantification_status,
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>MaterialInspect AI 检测报告 - {escape(record_id)}</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; color: #172033; margin: 32px; line-height: 1.6; }}
    h1 {{ font-size: 26px; margin-bottom: 4px; }}
    h2 {{ border-bottom: 1px solid #d8dee9; font-size: 18px; margin-top: 28px; padding-bottom: 6px; }}
    table {{ border-collapse: collapse; width: 100%; }}
    th, td {{ border: 1px solid #d8dee9; padding: 8px 10px; text-align: left; }}
    th {{ background: #f3f6fb; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
    .grid img {{ border: 1px solid #d8dee9; max-width: 100%; }}
    .risk {{ font-weight: 700; text-transform: uppercase; }}
    .warning {{ background: #fff7ed; border-left: 4px solid #f97316; padding: 10px 12px; }}
    .boundary {{ background: #f8fafc; border-left: 4px solid #64748b; padding: 10px 12px; }}
  </style>
</head>
<body>
  <h1>MaterialInspect AI 辅助质检报告</h1>
  <p>报告生成时间：{escape(generated_at)}</p>
  {mock_notice}
  {fallback_notice}
  <h2>1. 基本信息</h2>
  <table>
    <tr><th>记录编号</th><td>{escape(record_id)}</td></tr>
    <tr><th>图片名称</th><td>{escape(image_name)}</td></tr>
    <tr><th>使用模型</th><td>{escape(model_name)}</td></tr>
    <tr><th>detector_used</th><td>{escape(detector_used)}</td></tr>
    <tr><th>segmenter_used</th><td>{escape(segmenter_used)}</td></tr>
    <tr><th>anomaly_detector_used</th><td>{escape(str(anomaly_detector_used or 'N/A'))}</td></tr>
    <tr><th>yolo_available</th><td>{escape(str(yolo_available).lower())}</td></tr>
    <tr><th>deeplabv3plus_available</th><td>{escape(str(deeplabv3plus_available).lower())}</td></tr>
    <tr><th>patchcore_available</th><td>{escape(str(patchcore_available).lower())}</td></tr>
    <tr><th>fallback_used</th><td>{escape(str(fallback_used).lower())}</td></tr>
    <tr><th>anomaly_used</th><td>{escape(str(anomaly_used).lower())}</td></tr>
    <tr><th>anomaly_score</th><td>{_fmt(anomaly_score)}</td></tr>
    <tr><th>anomaly_level</th><td>{escape(str(anomaly_level or 'N/A'))}</td></tr>
    <tr><th>quantification_status</th><td>{escape(quantification_status)}</td></tr>
    <tr><th>检测器</th><td>{escape(str(model_info.get("detector", "N/A")))}</td></tr>
    <tr><th>分割器</th><td>{escape(str(model_info.get("segmenter", "N/A")))}</td></tr>
    <tr><th>异常检测器</th><td>{escape(str(model_info.get("anomaly_detector", "N/A")))}</td></tr>
    <tr><th>推理说明</th><td>{escape(engine_message)}</td></tr>
  </table>

  <h2>2. 模型使用说明</h2>
  {model_usage}

  <h2>3. 图像质量</h2>
  <table>
    <tr><th>宽度</th><td>{escape(str(quality.get("width", "N/A")))}</td></tr>
    <tr><th>高度</th><td>{escape(str(quality.get("height", "N/A")))}</td></tr>
    <tr><th>亮度</th><td>{_fmt(quality.get("brightness"))}</td></tr>
    <tr><th>对比度</th><td>{_fmt(quality.get("contrast"))}</td></tr>
    <tr><th>清晰度估计</th><td>{_fmt(quality.get("sharpness"))}</td></tr>
    <tr><th>质量等级</th><td>{escape(str(quality.get("quality_level", "unknown")))}</td></tr>
  </table>

  <h2>4. AI 检测结果</h2>
  <div class="grid">
    <div><p>原图</p><img src="{escape(image_url)}" /></div>
    <div><p>检测框图</p><img src="{escape(result_image_url)}" /></div>
    <div><p>mask 叠加图</p><img src="{escape(mask_image_url)}" /></div>
    <div><p>异常热力图</p><img src="{escape(heatmap_image_url)}" /></div>
  </div>

  <h2>5. 几何参数</h2>
  {_defects_table(defects)}

  <h2>6. 风险等级</h2>
  <p class="risk">{escape(risk_level)}</p>
  <p>{escape(str(primary_defect.get("anomaly_note") or "PatchCore 未启用，未知异常分数未参与风险评分。"))}</p>
  <p>{escape(str(primary_defect.get("suggestion") or "建议结合人工复检进一步确认。"))}</p>

  <h2>7. 材料学解释</h2>
  <p>{escape(str(knowledge.get("material_impact", "该缺陷可能提示局部表面完整性变化，建议进一步验证。")))}</p>

  <h2>8. 工艺风险提示</h2>
  <p>{escape(str(knowledge.get("process_risk", "该图像特征可能提示工艺波动，但仅凭图像无法确定真实工艺原因，建议结合现场记录进一步验证。")))}</p>

  <h2>9. 复检建议</h2>
  <p>{escape(str(knowledge.get("reinspection", "建议人工复检并结合生产批次、设备状态和现场质检记录进一步确认。")))}</p>

  <h2>10. 边界说明</h2>
  <p class="boundary">{BOUNDARY_SENTENCE} 涉及工艺原因时，本报告仅使用“可能”“提示”“建议进一步验证”等谨慎措辞，不作确定性因果判断。</p>
</body>
</html>"""


def _defects_table(defects: list[dict[str, Any]]) -> str:
    if not defects:
        return "<p>当前预测 mask 未检出明显缺陷区域，仍建议结合人工复核确认。</p>"

    rows = []
    for defect in defects:
        rows.append(
            "<tr>"
            f"<td>{escape(str(defect.get('defect_id', '')))}</td>"
            f"<td>{escape(str(defect.get('defect_class', '')))}</td>"
            f"<td>{_fmt(defect.get('confidence'))}</td>"
            f"<td>{escape(str(defect.get('bbox', '')))}</td>"
            f"<td>{_fmt(defect.get('area_ratio'))}</td>"
            f"<td>{escape(str(defect.get('defect_count', '')))}</td>"
            f"<td>{escape(str(defect.get('max_area_px', '')))}</td>"
            f"<td>{escape(str(defect.get('length_px', '')))}</td>"
            f"<td>{_fmt(defect.get('aspect_ratio'))}</td>"
            f"<td>{_fmt(defect.get('risk_score'))}</td>"
            f"<td>{escape(str(defect.get('risk_level', '')))}</td>"
            "</tr>"
        )
    return (
        "<table><tr><th>ID</th><th>缺陷类别</th><th>置信度</th><th>bbox</th>"
        "<th>面积占比</th><th>缺陷数量</th><th>最大区域</th><th>长度</th>"
        "<th>长宽比</th><th>风险分数</th><th>风险等级</th></tr>"
        + "".join(rows)
        + "</table>"
    )


def _model_usage_section(
    detector_used: str,
    segmenter_used: str,
    anomaly_detector_used: str | None,
    yolo_available: bool,
    deeplabv3plus_available: bool,
    patchcore_available: bool,
    fallback_used: bool,
    anomaly_used: bool,
    anomaly_score: Any,
    anomaly_level: Any,
    quantification_status: str,
) -> str:
    lines: list[str] = ["<ul>"]
    if yolo_available:
        lines.append(
            f"<li>缺陷类别、检测框和置信度由 {escape(detector_used)} 输出。"
            f"当前类别体系为 GC10-DET 10 类：{GC10_CLASS_TEXT}。"
            "surface_defect 仅为 U-Net fallback 的通用疑似缺陷区域类别。</li>"
        )
    if fallback_used or detector_used == "UNetFallback":
        lines.append(
            "<li>当前结果来自 U-Net fallback，仅输出 surface_defect 通用疑似缺陷区域，"
            "主要用于区域定位和基础几何量化，不代表 GC10-DET 10 类具体缺陷判定。</li>"
        )

    if segmenter_used == "DeepLabV3Plus" and deeplabv3plus_available:
        lines.append("<li>缺陷 mask 由 DeepLabV3+ ResNet50 生成，该模型用于细小划痕、裂纹状和边界敏感缺陷分割。</li>")
    else:
        lines.append(
            "<li>当前 mask 来自 U-Net fallback。该模式可用于疑似缺陷区域定位和基础几何量化，"
            "但对细小划痕、弱对比线状缺陷可能存在漏分割或边界不连续。</li>"
        )

    if quantification_status == "provisional_unet_cross_dataset":
        lines.append(
            "<li>当前几何量化来自 Severstal U-Net 的辅助 mask，并已映射到原图坐标。"
            "该分割模型尚未在 GC10-DET 上完成独立验证，量化结果仅用于辅助复检排序。</li>"
        )
    elif quantification_status == "unavailable":
        lines.append("<li>当前没有可用的像素级 mask，报告不提供像素级几何量化或基于其得出的风险结论。</li>")

    if patchcore_available and anomaly_used:
        lines.append(
            "<li>PatchCore 用于判断图像区域是否偏离正常表面纹理分布，结果用于未知异常提示，不等同于具体缺陷类别判定。"
            f"当前 anomaly_score={_fmt(anomaly_score)}，anomaly_level={escape(str(anomaly_level or 'N/A'))}。</li>"
        )
    else:
        lines.append("<li>当前未加载 PatchCore 异常检测模型，本报告未包含未知异常检测结果。</li>")

    lines.append(f"<li>{BOUNDARY_SENTENCE}</li>")
    lines.append("</ul>")
    return "".join(lines)


def _knowledge_for_defect(defect_class: str) -> dict[str, Any]:
    if not KNOWLEDGE_BASE_PATH.exists():
        return {}
    with KNOWLEDGE_BASE_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    defects = data.get("defects") if isinstance(data, dict) else {}
    if not isinstance(defects, dict):
        return {}
    return defects.get(defect_class) or defects.get("surface_defect") or {}


def _fmt(value: Any) -> str:
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "N/A"
