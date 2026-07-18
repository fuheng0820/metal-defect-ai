"""Versioned domain schema for normalized inspection results."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.schemas.confidence import ConfidenceAssessmentV1
from backend.app.schemas.image_quality import ImageQualityAssessmentV1

ExecutionStatus = Literal["not_executed", "succeeded", "failed", "unavailable", "unknown"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArtifactReference(StrictModel):
    url: str | None = None
    path: str | None = None
    kind: str | None = None


class ImageInfo(StrictModel):
    image_id: str | None = None
    filename: str | None = None
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    image_mode: str | None = None
    source_path: str | None = None
    source_url: str | None = None


class QualityCheck(StrictModel):
    name: str
    status: Literal["pass", "warning", "fail", "unavailable"]
    value: Any = None
    threshold: Any = None
    message: str


class ImageQuality(StrictModel):
    assessment_version: str | None = None
    status: Literal["pass", "warning", "reject", "unknown", "not_evaluated"] = "not_evaluated"
    score: float | None = Field(default=None, ge=0, le=100)
    gate_decision: Literal["allow", "allow_with_warning", "reject", "unknown"] = "unknown"
    metrics: dict[str, Any] = Field(default_factory=dict)
    checks: list[QualityCheck] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    recommendation: str | None = None
    evaluated: bool = False
    provisional: bool = True
    evaluation_time_ms: float | None = Field(default=None, ge=0)
    # Additive dual-write slot for the Task 10A contract. Existing fields remain
    # authoritative until a later task explicitly connects the new policy.
    quality_assessment_v1: ImageQualityAssessmentV1 | None = None


class ModelRun(StrictModel):
    enabled: bool | None = None
    executed: bool = False
    model_id: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    weights_path: str | None = None
    status: ExecutionStatus = "unknown"
    duration_ms: float | None = Field(default=None, ge=0)
    warnings: list[str] = Field(default_factory=list)


class ModelRuns(StrictModel):
    detection: ModelRun = Field(default_factory=ModelRun)
    segmentation: ModelRun = Field(default_factory=ModelRun)
    anomaly: ModelRun = Field(default_factory=ModelRun)


class BoundingBoxXYXY(StrictModel):
    coordinates: tuple[float, float, float, float]
    coordinate_space: Literal["pixel", "normalized"] = "pixel"

    @field_validator("coordinates")
    @classmethod
    def validate_coordinates(cls, value: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if not all(math.isfinite(item) for item in value):
            raise ValueError("bbox coordinates must be finite")
        x1, y1, x2, y2 = value
        if min(value) < 0 or x2 < x1 or y2 < y1:
            raise ValueError("bbox must be non-negative xyxy coordinates")
        return value


class Geometry(StrictModel):
    area_px: float | None = Field(default=None, ge=0)
    area_ratio: float | None = Field(default=None, ge=0, le=1)
    length_px: float | None = Field(default=None, ge=0)
    width_px: float | None = Field(default=None, ge=0)
    aspect_ratio: float | None = Field(default=None, ge=0)
    connected_component_count: int | None = Field(default=None, ge=0)
    largest_component_area_px: float | None = Field(default=None, ge=0)
    measurement_basis: Literal["pixel", "normalized", "unknown"] = "unknown"
    extensions: dict[str, Any] = Field(default_factory=dict)


class RiskResult(StrictModel):
    score: float | None = Field(default=None, ge=0, le=1)
    level: str | None = None
    factors: dict[str, Any] = Field(default_factory=dict)
    suggestion: str | None = None
    rule_version: str | None = None
    provisional: bool = True
    review_required: bool = False


class SegmentationReference(StrictModel):
    mask_artifact: ArtifactReference | None = None
    evidence: bool | None = None


class DefectInstance(StrictModel):
    defect_id: str
    class_id: int | None = Field(default=None, ge=0)
    class_name: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    bbox_xyxy: BoundingBoxXYXY | None = None
    segmentation: SegmentationReference | None = None
    geometry: Geometry = Field(default_factory=Geometry)
    risk: RiskResult = Field(default_factory=RiskResult)
    source_model: str | None = None
    extensions: dict[str, Any] = Field(default_factory=dict)


class QuantificationSummary(StrictModel):
    defect_count: int | None = Field(default=None, ge=0)
    total_defect_area_px: float | None = Field(default=None, ge=0)
    defect_area_ratio: float | None = Field(default=None, ge=0, le=1)
    largest_defect_area_px: float | None = Field(default=None, ge=0)
    max_length_px: float | None = Field(default=None, ge=0)
    measurement_basis: Literal["pixel", "normalized", "unknown"] = "unknown"


class AnomalyResult(StrictModel):
    enabled: bool | None = None
    executed: bool = False
    anomaly_score: float | None = Field(default=None, ge=0)
    threshold: float | None = Field(default=None, ge=0)
    is_anomalous: bool | None = None
    heatmap_artifact: ArtifactReference | None = None
    status: ExecutionStatus = "not_executed"
    message: str | None = None
    provisional: bool = True

    @model_validator(mode="after")
    def reject_unexecuted_outputs(self) -> "AnomalyResult":
        if not self.executed and any(value is not None for value in (self.anomaly_score, self.is_anomalous, self.heatmap_artifact)):
            raise ValueError("unexecuted anomaly detection cannot contain generated outputs")
        return self


class ReviewReservation(StrictModel):
    required: bool = False
    priority: str | None = None
    reasons: list[str] = Field(default_factory=list)
    status: Literal["not_required", "pending", "in_review", "completed", "unknown"] = "unknown"
    final_label: str | None = None
    reviewer: str | None = None
    reviewed_at: datetime | None = None


class ArtifactSet(StrictModel):
    original_image: ArtifactReference | None = None
    result_overlay: ArtifactReference | None = None
    segmentation_mask: ArtifactReference | None = None
    anomaly_heatmap: ArtifactReference | None = None
    visualization_heatmap: ArtifactReference | None = None
    html_report: ArtifactReference | None = None
    pdf_report: ArtifactReference | None = None


class InspectionResultV1(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    record_id: str | None = None
    request_id: str | None = None
    batch_id: str | None = None
    created_at: datetime | None = None
    status: Literal["succeeded", "failed", "partial", "unknown"] = "unknown"
    processing_mode: str | None = None
    image: ImageInfo = Field(default_factory=ImageInfo)
    quality: ImageQuality = Field(default_factory=ImageQuality)
    model_runs: ModelRuns = Field(default_factory=ModelRuns)
    defects: list[DefectInstance] = Field(default_factory=list)
    quantification: QuantificationSummary = Field(default_factory=QuantificationSummary)
    anomaly: AnomalyResult = Field(default_factory=AnomalyResult)
    risk: RiskResult = Field(default_factory=RiskResult)
    confidence: ConfidenceAssessmentV1 | None = None
    review: ReviewReservation = Field(default_factory=ReviewReservation)
    artifacts: ArtifactSet = Field(default_factory=ArtifactSet)
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    extensions: dict[str, Any] = Field(default_factory=dict)
