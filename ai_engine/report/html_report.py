"""HTML template that consumes only InspectionReportViewModel."""

from __future__ import annotations

from datetime import datetime
from html import escape
from typing import Any

from backend.app.schemas.report_view import InspectionReportViewModel, ReportDefect


BOUNDARY_SENTENCE = "该风险等级用于辅助复检优先级判断，不等同于国家标准、行业判废标准或企业最终质检结论。"


def generate_report_html(view: InspectionReportViewModel) -> str:
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>MaterialInspect AI 检测报告 - {_text(view.record.record_id)}</title>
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
  <h1>{_text(view.title)}</h1>
  <p>报告生成时间：{_text(generated_at)}</p>
  {_notices(view.warnings)}

  <h2>1. 检测基本信息</h2>
  <table>
    <tr><th>记录编号</th><td>{_text(view.record.record_id)}</td></tr>
    <tr><th>批次编号</th><td>{_value(view.record.batch_id)}</td></tr>
    <tr><th>图片名称</th><td>{_value(view.image.filename)}</td></tr>
    <tr><th>处理模式</th><td>{_value(view.record.processing_mode)}</td></tr>
    <tr><th>检测时间</th><td>{_value(view.record.created_at)}</td></tr>
  </table>

  <h2>2. 输入图像质量</h2>
  <p class="boundary">当前仅提供基础图像指标，不代表已完成工业级图像质量门控。</p>
  {_quality_table(view)}
  {_quality_v1_section(view)}

  <h2>3. 模型执行状态</h2>
  <table>
    <tr><th>检测模型</th><td>{_value(view.detection_model.name)}</td><td>{_text(view.detection_model.status_label)}</td></tr>
    <tr><th>分割模型</th><td>{_value(view.segmentation_model.name)}</td><td>{_text(view.segmentation_model.status_label)}</td></tr>
    <tr><th>异常检测模型</th><td>{_value(view.anomaly_model.name)}</td><td>{_text(view.anomaly_model.status_label)}</td></tr>
  </table>

  <h2>4. 缺陷识别结果</h2>
  {_defect_identity_table(view.defects)}

  <h2>5. 缺陷几何量化</h2>
  <p>图像级缺陷实例数：{_reliable(view.quantification.defect_count)}</p>
  <p>测量基础：{_basis(view.quantification.measurement_basis)}</p>
  {_geometry_table(view.defects)}

  <h2>6. 异常检测状态</h2>
  {_anomaly_section(view)}

  <h2>7. 风险辅助评估</h2>
  <p class="risk">风险等级：{_value(view.risk.level)}</p>
  <p>风险分数：{_reliable(view.risk.score)}</p>
  <p>{_value(view.risk.suggestion, "建议结合人工复检进一步确认。")}</p>
  {"<p class='warning'>本结果为启发式风险评估，仅用于辅助人工复核优先级判断，不属于国家标准、行业判废标准或企业最终质量结论。</p>" if view.risk.provisional else ""}

  <h2>8. 材料影响解释</h2>
  <p>{_text(view.knowledge.material_interpretation)}</p>

  <h2>9. 工艺风险提示</h2>
  <p>{_text(view.knowledge.process_risk_hint)}</p>

  <h2>10. 人工复核建议</h2>
  {_review_section(view)}
  <p>{_text(view.knowledge.reinspection_suggestion)}</p>

  <h2>11. 方法边界与局限</h2>
  {_limitations(view.limitations)}

  <h2>12. 产物图像</h2>
  <div class="grid">
    {_image("原图", view.artifacts.original_image)}
    {_image("检测框图", view.artifacts.result_overlay)}
    {_image("分割掩膜", view.artifacts.segmentation_mask)}
    {_image("分割可视化", view.artifacts.visualization_heatmap)}
    {_image("异常检测热图", view.artifacts.anomaly_heatmap) if view.anomaly.executed else ""}
  </div>
</body>
</html>"""


def _quality_table(view: InspectionReportViewModel) -> str:
    if not view.quality.evaluated:
        return "<p>图像质量本次未评估。</p>"
    issues = "、".join(escape(item) for item in view.quality.issues) or "未记录明确问题"
    return f"""<table>
      <tr><th>宽度</th><td>{_reliable(view.image.width, "px")}</td></tr>
      <tr><th>高度</th><td>{_reliable(view.image.height, "px")}</td></tr>
      <tr><th>亮度</th><td>{_reliable(view.quality.brightness)}</td></tr>
      <tr><th>对比度</th><td>{_reliable(view.quality.contrast)}</td></tr>
      <tr><th>清晰度代理值</th><td>{_reliable(view.quality.sharpness)}</td></tr>
      <tr><th>基础状态</th><td>{_text(view.quality.status)}</td></tr>
      <tr><th>问题</th><td>{issues}</td></tr>
    </table>"""


def _quality_v1_section(view: InspectionReportViewModel) -> str:
    """Render optional V1 evidence without allowing this block to break a report."""
    if not view.quality.v1_available:
        return "<p>图像质量 V1：本记录未提供新版质量证据。</p>"
    try:
        metrics = view.quality.v1_metrics
        metric_rows = "".join(
            f"<tr><th>{_text(label)}</th><td>{_reliable(metrics.get(key))}</td></tr>"
            for key, label in (
                ("mean_brightness", "平均亮度（0–255）"),
                ("contrast_std", "灰度对比度标准差"),
                ("sharpness_laplacian_variance", "Laplacian variance"),
                ("entropy", "灰度熵（bit/pixel）"),
                ("clipped_dark_ratio", "暗端裁切比例"),
                ("clipped_bright_ratio", "亮端裁切比例"),
                ("near_uniform_ratio", "近似均匀比例"),
                ("edge_density", "边缘密度"),
            )
        )
        issues = "".join(
            "<li><strong>{}</strong>：{}；blocking={}</li>".format(
                _text(item.get("code")), _text(item.get("message")), _text(item.get("blocking", False))
            )
            for item in view.quality.v1_issues
        ) or "<li>未记录 V1 质量问题。</li>"
        actions = "".join(f"<li>{_text(item)}</li>" for item in view.quality.v1_recommended_actions) or "<li>无额外建议。</li>"
        enforcement_note = (
            "当前质量门控处于 shadow 模式；即使 V1 建议 block_inference，本次也不会自动阻断推理。"
            if view.quality.enforcement_mode == "shadow"
            else "当前启用 technical_only enforcement；本记录未触发技术性阻断，经验阈值仍为 provisional。"
        )
        return f"""<h3>图像质量 V1（非阻断证据）</h3>
        <p class="warning">{_text(enforcement_note)}质量 pass 不代表检测可靠或产品合格；质量 reject 也不是产品不合格结论。</p>
        <table>
          <tr><th>状态</th><td>{_value(view.quality.v1_status)}</td></tr>
          <tr><th>建议决策</th><td>{_value(view.quality.v1_decision)}</td></tr>
          <tr><th>Provisional</th><td>{_text(view.quality.v1_provisional)}</td></tr>
          <tr><th>Profile</th><td>{_value(view.quality.v1_profile)}</td></tr>
          <tr><th>Evaluator / Config</th><td>{_value(view.quality.v1_evaluator_version)} / {_value(view.quality.v1_config_version)}</td></tr>
          <tr><th>Enforcement</th><td>mode={_value(view.quality.enforcement_mode)}；scope={_value(view.quality.enforcement_scope)}；applied={_text(view.quality.enforcement_applied)}；inference_blocked={_text(view.quality.inference_blocked)}；block_recommended={_text(view.quality.block_recommended)}；reason={_value(view.quality.enforcement_reason)}</td></tr>
          {metric_rows}
        </table>
        <p>结构化 issues：</p><ul>{issues}</ul>
        <p>建议动作：</p><ul>{actions}</ul>"""
    except Exception:
        return "<p class='warning'>图像质量 V1 区块生成失败；主检测报告仍然有效，请查看结构化结果或运行日志。</p>"


def _defect_identity_table(defects: list[ReportDefect]) -> str:
    if not defects:
        return "<p>检测模型已运行，但未发现已知缺陷实例；该结果不替代人工确认。</p>"
    rows = "".join(
        f"<tr><td>{_text(item.defect_id)}</td><td>{_text(item.class_name)}</td>"
        f"<td>{_reliable(item.confidence)}</td><td>{_value(item.bbox_xyxy)}</td>"
        f"<td>{_value(item.risk_level)}</td></tr>"
        for item in defects
    )
    return f"<table><tr><th>ID</th><th>类别</th><th>置信度</th><th>bbox（xyxy px）</th><th>风险</th></tr>{rows}</table>"


def _geometry_table(defects: list[ReportDefect]) -> str:
    if not defects:
        return "<p>暂无可靠量化数据。</p>"
    rows = "".join(
        f"<tr><td>{_text(item.defect_id)}</td><td>{_ratio(item.geometry.area_ratio)}</td>"
        f"<td>{_reliable(item.geometry.connected_component_count)}</td>"
        f"<td>{_reliable(item.geometry.largest_component_area_px, 'px²')}</td>"
        f"<td>{_reliable(item.geometry.length_px, 'px')}</td>"
        f"<td>{_reliable(item.geometry.aspect_ratio)}</td></tr>"
        for item in defects
    )
    return (
        "<table><tr><th>ID</th><th>面积占比</th><th>框内连通区域数</th>"
        "<th>最大连通区域面积</th><th>长度</th><th>长宽比</th></tr>" + rows + "</table>"
    )


def _anomaly_section(view: InspectionReportViewModel) -> str:
    if not view.anomaly.executed:
        return "<p>异常检测本次未运行。</p>"
    conclusion = "" if view.anomaly.is_anomalous is None else f"<p>异常判断：{'是' if view.anomaly.is_anomalous else '否'}</p>"
    return f"<p>状态：{_text(view.anomaly.status_label)}</p><p>异常分数：{_reliable(view.anomaly.score)}</p>{conclusion}"


def _review_section(view: InspectionReportViewModel) -> str:
    if not view.review.required:
        return "<p>当前结构化结果未标记强制人工复核；仍建议结合实际质检流程确认。</p>"
    reasons = "、".join(escape(item) for item in view.review.reasons) or "模型结果需要进一步确认"
    return f"<p class='warning'>建议人工复核。原因：{reasons}；优先级：{_value(view.review.priority)}</p>"


def _limitations(items: list[str]) -> str:
    values = items or [BOUNDARY_SENTENCE]
    return "<ul>" + "".join(f"<li>{_text(item)}</li>" for item in values) + "</ul>"


def _notices(items: list[str]) -> str:
    return "".join(f"<p class='warning'>{_text(item)}</p>" for item in items)


def _image(label: str, url: str | None) -> str:
    return f'<div><p>{_text(label)}</p><img src="{_text(url)}" alt="{_text(label)}" /></div>' if url else ""


def _basis(value: str) -> str:
    return {"pixel": "像素尺度（px/px²）", "normalized": "归一化尺度"}.get(value, "暂无可靠量化数据")


def _ratio(value: float | None) -> str:
    return f"{value * 100:.2f}%" if value is not None else "暂无可靠量化数据"


def _reliable(value: Any, unit: str = "") -> str:
    if value is None:
        return "暂无可靠量化数据"
    suffix = f" {unit}" if unit else ""
    return f"{escape(str(value))}{suffix}"


def _value(value: Any, fallback: str = "暂无可靠数据") -> str:
    return _text(value) if value is not None and value != "" else escape(fallback)


def _text(value: Any) -> str:
    return escape(str(value))
