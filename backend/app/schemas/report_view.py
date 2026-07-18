"""Presentation-only model consumed by the HTML inspection report template."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ReportModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReportRecord(ReportModel):
    record_id: str
    batch_id: str | None = None
    created_at: str | None = None
    processing_mode: str | None = None


class ReportImage(ReportModel):
    filename: str | None = None
    width: int | None = None
    height: int | None = None


class ReportQuality(ReportModel):
    evaluated: bool = False
    status: str = "not_evaluated"
    brightness: float | None = None
    contrast: float | None = None
    sharpness: float | None = None
    issues: list[str] = Field(default_factory=list)
    v1_available: bool = False
    v1_status: str | None = None
    v1_decision: str | None = None
    v1_provisional: bool | None = None
    v1_profile: str | None = None
    v1_evaluator_version: str | None = None
    v1_config_version: str | None = None
    v1_evaluated_at: str | None = None
    v1_metrics: dict[str, object] = Field(default_factory=dict)
    v1_issues: list[dict[str, object]] = Field(default_factory=list)
    v1_recommended_actions: list[str] = Field(default_factory=list)
    enforcement_mode: str | None = None
    enforcement_scope: str | None = None
    enforcement_applied: bool = False
    inference_blocked: bool = False
    block_recommended: bool = False
    enforcement_reason: str | None = None


class ReportModelRun(ReportModel):
    name: str | None = None
    status: str = "unknown"
    status_label: str = "状态未知"
    executed: bool = False
    warnings: list[str] = Field(default_factory=list)


class ReportGeometry(ReportModel):
    area_ratio: float | None = None
    length_px: float | None = None
    aspect_ratio: float | None = None
    connected_component_count: int | None = None
    largest_component_area_px: float | None = None
    measurement_basis: str = "unknown"


class ReportDefect(ReportModel):
    defect_id: str
    class_name: str
    confidence: float | None = None
    bbox_xyxy: list[float] | None = None
    geometry: ReportGeometry = Field(default_factory=ReportGeometry)
    risk_score: float | None = None
    risk_level: str | None = None


class ReportQuantification(ReportModel):
    defect_count: int | None = None
    defect_area_ratio: float | None = None
    largest_defect_area_px: float | None = None
    max_length_px: float | None = None
    measurement_basis: str = "unknown"


class ReportAnomaly(ReportModel):
    executed: bool = False
    status_label: str = "本次未运行"
    score: float | None = None
    is_anomalous: bool | None = None
    message: str | None = None


class ReportRisk(ReportModel):
    score: float | None = None
    level: str | None = None
    suggestion: str | None = None
    provisional: bool = True


class ReportReview(ReportModel):
    required: bool = False
    reasons: list[str] = Field(default_factory=list)
    priority: str | None = None
    status: str = "unknown"


class ReportKnowledge(ReportModel):
    defect_class: str | None = None
    material_interpretation: str
    process_risk_hint: str
    reinspection_suggestion: str


class ReportArtifacts(ReportModel):
    original_image: str | None = None
    result_overlay: str | None = None
    segmentation_mask: str | None = None
    visualization_heatmap: str | None = None
    anomaly_heatmap: str | None = None


class InspectionReportViewModel(ReportModel):
    title: str = "MaterialInspect AI 辅助质检报告"
    record: ReportRecord
    image: ReportImage = Field(default_factory=ReportImage)
    quality: ReportQuality = Field(default_factory=ReportQuality)
    detection_model: ReportModelRun = Field(default_factory=ReportModelRun)
    segmentation_model: ReportModelRun = Field(default_factory=ReportModelRun)
    anomaly_model: ReportModelRun = Field(default_factory=ReportModelRun)
    defects: list[ReportDefect] = Field(default_factory=list)
    quantification: ReportQuantification = Field(default_factory=ReportQuantification)
    anomaly: ReportAnomaly = Field(default_factory=ReportAnomaly)
    risk: ReportRisk = Field(default_factory=ReportRisk)
    review: ReportReview = Field(default_factory=ReportReview)
    knowledge: ReportKnowledge
    artifacts: ReportArtifacts = Field(default_factory=ReportArtifacts)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
