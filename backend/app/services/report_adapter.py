"""Map InspectionResultV1 to the presentation-only HTML report model."""

from __future__ import annotations

from typing import Any

import yaml

from backend.app.schemas.inspection_result import InspectionResultV1
from backend.app.schemas.report_view import (
    InspectionReportViewModel,
    ReportAnomaly,
    ReportArtifacts,
    ReportDefect,
    ReportGeometry,
    ReportImage,
    ReportKnowledge,
    ReportModelRun,
    ReportQuality,
    ReportQuantification,
    ReportRecord,
    ReportReview,
    ReportRisk,
)
from backend.app.utils.paths import PROJECT_ROOT


KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "configs" / "knowledge_base.yaml"
STATUS_LABELS = {
    "succeeded": "运行成功",
    "failed": "运行失败",
    "unavailable": "模型不可用",
    "not_executed": "本次未运行",
    "unknown": "状态未知",
}
RISK_BOUNDARY = "本结果为启发式风险评估，仅用于辅助人工复核优先级判断，不属于国家标准、行业判废标准或企业最终质量结论。"
SEGMENTATION_LIMITATION = "分割结果用于辅助区域量化，存在跨数据集泛化限制，需谨慎解释。"


def build_report_view_model(result: InspectionResultV1) -> InspectionReportViewModel:
    quality_v1 = result.quality.quality_assessment_v1
    defects = [
        ReportDefect(
            defect_id=item.defect_id,
            class_name=item.class_name,
            confidence=item.confidence,
            bbox_xyxy=list(item.bbox_xyxy.coordinates) if item.bbox_xyxy else None,
            geometry=ReportGeometry(
                area_ratio=item.geometry.area_ratio,
                length_px=item.geometry.length_px,
                aspect_ratio=item.geometry.aspect_ratio,
                connected_component_count=item.geometry.connected_component_count,
                largest_component_area_px=item.geometry.largest_component_area_px,
                measurement_basis=item.geometry.measurement_basis,
            ),
            risk_score=item.risk.score,
            risk_level=item.risk.level,
        )
        for item in result.defects
    ]
    defect_class = defects[0].class_name if defects else None
    warnings = list(result.warnings)
    limitations = ["当前几何量化主要采用像素或归一化尺度；未提供真实标尺时不输出物理尺寸。"]
    if result.risk.provisional:
        limitations.append(RISK_BOUNDARY)
    if result.model_runs.segmentation.executed:
        limitations.append(SEGMENTATION_LIMITATION)
    if not result.anomaly.executed:
        limitations.append("PatchCore 异常检测本次未运行，报告不包含未知异常分数、异常结论或异常热图。")
    if quality_v1 is not None:
        limitations.extend([
            "图像质量 V1 当前仅执行 technical_only 门控；本记录未触发技术性阻断，经验阈值仍为 provisional。",
            "图像质量 pass 不代表检测结果可靠，也不代表产品合格。",
            "图像质量 reject 是采集质量门控建议，不是产品不合格结论。",
            "当前质量阈值为 provisional，尚未完成生产校准。",
        ])
    return InspectionReportViewModel(
        record=ReportRecord(
            record_id=result.record_id or "unknown",
            batch_id=result.batch_id,
            created_at=result.created_at.isoformat(timespec="seconds") if result.created_at else None,
            processing_mode=result.processing_mode,
        ),
        image=ReportImage(filename=result.image.filename, width=result.image.width, height=result.image.height),
        quality=ReportQuality(
            evaluated=result.quality.evaluated,
            status=result.quality.status,
            brightness=_metric(result.quality.metrics, "brightness"),
            contrast=_metric(result.quality.metrics, "contrast"),
            sharpness=_metric(result.quality.metrics, "sharpness"),
            issues=result.quality.issues,
            v1_available=quality_v1 is not None,
            v1_status=quality_v1.status if quality_v1 else None,
            v1_decision=quality_v1.decision if quality_v1 else None,
            v1_provisional=quality_v1.provisional if quality_v1 else None,
            v1_profile=_quality_v1_profile(quality_v1),
            v1_evaluator_version=quality_v1.evaluator_version if quality_v1 else None,
            v1_config_version=str(quality_v1.thresholds.get("config_version")) if quality_v1 and quality_v1.thresholds.get("config_version") is not None else None,
            v1_evaluated_at=quality_v1.evaluated_at.isoformat() if quality_v1 else None,
            v1_metrics=quality_v1.metrics.model_dump(mode="json") if quality_v1 else {},
            v1_issues=[item.model_dump(mode="json") for item in quality_v1.issues] if quality_v1 else [],
            v1_recommended_actions=list(quality_v1.recommended_actions) if quality_v1 else [],
            enforcement_mode=str(quality_v1.extensions.get("enforcement_mode")) if quality_v1 else None,
            enforcement_scope=str(quality_v1.extensions.get("enforcement_scope")) if quality_v1 else None,
            enforcement_applied=bool(quality_v1.extensions.get("enforcement_applied", False)) if quality_v1 else False,
            inference_blocked=bool(quality_v1.extensions.get("inference_blocked", False)) if quality_v1 else False,
            block_recommended=bool(quality_v1.extensions.get("block_recommended", False)) if quality_v1 else False,
            enforcement_reason=str(quality_v1.extensions.get("enforcement_reason")) if quality_v1 and quality_v1.extensions.get("enforcement_reason") else None,
        ),
        detection_model=_model_run(result.model_runs.detection),
        segmentation_model=_model_run(result.model_runs.segmentation),
        anomaly_model=_model_run(result.model_runs.anomaly),
        defects=defects,
        quantification=ReportQuantification(
            defect_count=result.quantification.defect_count,
            defect_area_ratio=result.quantification.defect_area_ratio,
            largest_defect_area_px=result.quantification.largest_defect_area_px,
            max_length_px=result.quantification.max_length_px,
            measurement_basis=result.quantification.measurement_basis,
        ),
        anomaly=ReportAnomaly(
            executed=result.anomaly.executed,
            status_label=STATUS_LABELS.get(result.anomaly.status, "状态未知"),
            score=result.anomaly.anomaly_score if result.anomaly.executed else None,
            is_anomalous=result.anomaly.is_anomalous if result.anomaly.executed else None,
            message=result.anomaly.message,
        ),
        risk=ReportRisk(
            score=result.risk.score,
            level=result.risk.level,
            suggestion=result.risk.suggestion,
            provisional=result.risk.provisional,
        ),
        review=ReportReview(
            required=result.review.required,
            reasons=result.review.reasons,
            priority=result.review.priority,
            status=result.review.status,
        ),
        knowledge=_knowledge(defect_class),
        artifacts=ReportArtifacts(
            original_image=_public_url(result.artifacts.original_image),
            result_overlay=_public_url(result.artifacts.result_overlay),
            segmentation_mask=_public_url(result.artifacts.segmentation_mask),
            visualization_heatmap=_public_url(result.artifacts.visualization_heatmap),
            anomaly_heatmap=_public_url(result.artifacts.anomaly_heatmap) if result.anomaly.executed else None,
        ),
        warnings=warnings,
        limitations=limitations,
    )


def _quality_v1_profile(value: Any) -> str | None:
    if value is None:
        return None
    profile = value.extensions.get("threshold_profile") or value.thresholds.get("profile")
    return str(profile) if profile else None


def build_minimal_fallback_view(raw: dict[str, Any], record_id: str, image_name: str) -> InspectionReportViewModel:
    """Last-resort report when V1 normalization fails; never invent measurements."""
    return InspectionReportViewModel(
        record=ReportRecord(record_id=record_id, processing_mode=str(raw.get("mode") or "unknown")),
        image=ReportImage(filename=image_name),
        detection_model=ReportModelRun(name=str(raw.get("detector_used") or "unknown"), status="unknown", status_label="状态未知"),
        segmentation_model=ReportModelRun(name=str(raw.get("segmenter_used") or "unknown"), status="unknown", status_label="状态未知"),
        anomaly_model=ReportModelRun(status="not_executed", status_label="本次未运行"),
        anomaly=ReportAnomaly(executed=False, status_label="本次未运行"),
        risk=ReportRisk(provisional=True),
        knowledge=_knowledge(None),
        artifacts=ReportArtifacts(
            original_image=_safe_url(raw.get("image_url")),
            result_overlay=_safe_url(raw.get("result_image_url")),
            segmentation_mask=_safe_url(raw.get("mask_image_url")),
            visualization_heatmap=_safe_url(raw.get("heatmap_image_url")),
        ),
        warnings=["版本化报告数据构建失败，本报告仅保留可确认的基础信息。"],
        limitations=[RISK_BOUNDARY, SEGMENTATION_LIMITATION, "PatchCore 异常检测本次未运行。"],
    )


def _model_run(run: Any) -> ReportModelRun:
    return ReportModelRun(
        name=run.model_name,
        status=run.status,
        status_label=STATUS_LABELS.get(run.status, "状态未知"),
        executed=run.executed,
        warnings=run.warnings,
    )


def _knowledge(defect_class: str | None) -> ReportKnowledge:
    items: dict[str, Any] = {}
    if KNOWLEDGE_BASE_PATH.exists():
        with KNOWLEDGE_BASE_PATH.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        if isinstance(data, dict) and isinstance(data.get("defects"), dict):
            items = data["defects"]
    item = items.get(defect_class) if defect_class else None
    if not isinstance(item, dict):
        return ReportKnowledge(
            defect_class=defect_class,
            material_interpretation="当前缺陷类别不确定，仅凭图像无法确认具体材料影响，建议结合人工复检和必要的材料表征进一步验证。",
            process_risk_hint="当前图像结果不足以确定具体工艺成因，可能提示表面状态或成像条件变化，建议结合生产记录进一步验证。",
            reinspection_suggestion="建议人工复核疑似区域，并结合批次、设备状态和现场质检记录进一步确认。",
        )
    return ReportKnowledge(
        defect_class=defect_class,
        material_interpretation=_cautious(item.get("material_impact"), "该图像特征可能提示局部表面状态变化，建议进一步验证。"),
        process_risk_hint=_cautious(item.get("process_risk"), "该图像特征可能提示工艺波动，但无法仅凭图像确定成因，建议进一步验证。"),
        reinspection_suggestion=_cautious(item.get("reinspection"), "建议人工复检并结合现场记录进一步确认。"),
    )


def _cautious(value: Any, fallback: str) -> str:
    text = str(value or fallback).strip()
    if any(word in text for word in ("可能", "提示", "建议", "需结合", "进一步验证")):
        return text
    return f"该图像特征可能与以下情况相关：{text} 建议结合现场信息进一步验证。"


def _metric(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _public_url(artifact: Any) -> str | None:
    return _safe_url(artifact.url) if artifact else None


def _safe_url(value: Any) -> str | None:
    value = str(value or "").strip()
    return value if value.startswith(("/storage/", "http://", "https://")) else None
