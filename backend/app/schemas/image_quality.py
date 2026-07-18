"""Versioned, inference-agnostic image-quality gate contract."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

QualityStatus = Literal["pass", "warning", "reject", "unavailable", "failed"]
QualityDecision = Literal["allow_inference", "allow_with_review", "block_inference", "unavailable"]
IssueSeverity = Literal["info", "warning", "error"]

ImageQualityIssueCode = Literal[
    "IMAGE_DECODE_FAILED",
    "IMAGE_EMPTY",
    "IMAGE_TOO_SMALL",
    "IMAGE_TOO_LARGE",
    "IMAGE_ASPECT_RATIO_OUT_OF_RANGE",
    "IMAGE_UNSUPPORTED_CHANNELS",
    "IMAGE_LOW_BRIGHTNESS",
    "IMAGE_HIGH_BRIGHTNESS",
    "IMAGE_LOW_CONTRAST",
    "IMAGE_BLURRED",
    "IMAGE_DARK_CLIPPING",
    "IMAGE_BRIGHT_CLIPPING",
    "IMAGE_NEAR_UNIFORM",
    "IMAGE_LOW_INFORMATION",
    "IMAGE_ALPHA_EXCESSIVE",
    "IMAGE_FILE_TOO_LARGE",
    "IMAGE_METADATA_INCOMPLETE",
    "IMAGE_QUALITY_EVALUATION_FAILED",
]


class QualityContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ImageQualityMetricsV1(QualityContractModel):
    """Canonical metrics. Intensities are measured on an 8-bit [0, 255] scale."""

    width_px: int | None = Field(default=None, ge=0)
    height_px: int | None = Field(default=None, ge=0)
    aspect_ratio: float | None = Field(default=None, ge=0)
    file_size_bytes: int | None = Field(default=None, ge=0)
    mean_brightness: float | None = Field(default=None, ge=0, le=255)
    brightness_percentile_low: float | None = Field(default=None, ge=0, le=255)
    brightness_percentile_high: float | None = Field(default=None, ge=0, le=255)
    contrast_std: float | None = Field(default=None, ge=0)
    dynamic_range: float | None = Field(default=None, ge=0, le=255)
    sharpness_laplacian_variance: float | None = Field(default=None, ge=0)
    entropy: float | None = Field(default=None, ge=0)
    clipped_dark_ratio: float | None = Field(default=None, ge=0, le=1)
    clipped_bright_ratio: float | None = Field(default=None, ge=0, le=1)
    near_uniform_ratio: float | None = Field(default=None, ge=0, le=1)
    edge_density: float | None = Field(default=None, ge=0, le=1)
    grayscale_fraction: float | None = Field(default=None, ge=0, le=1)
    alpha_fraction: float | None = Field(default=None, ge=0, le=1)
    decode_success: bool | None = None
    channel_count: int | None = Field(default=None, ge=0)
    bit_depth: int | None = Field(default=None, ge=1)


class ImageMetadataV1(QualityContractModel):
    filename: str | None = None
    content_type: str | None = None
    image_format: str | None = None
    color_mode: str | None = None
    frame_count: int | None = Field(default=None, ge=0)
    source: str | None = None


class ImageQualityIssueV1(QualityContractModel):
    code: ImageQualityIssueCode
    severity: IssueSeverity
    metric: str | None = None
    observed_value: Any = None
    threshold: Any = None
    operator: Literal["<", "<=", ">", ">=", "==", "!=", "outside", "invalid", "unavailable"]
    message: str
    blocking: bool = False
    recommended_action: str

    @model_validator(mode="after")
    def blocking_issue_must_be_error(self) -> "ImageQualityIssueV1":
        if self.blocking and self.severity != "error":
            raise ValueError("blocking issues must use error severity")
        return self


class ImageQualityAssessmentV1(QualityContractModel):
    schema_version: Literal["1.0"] = "1.0"
    status: QualityStatus
    decision: QualityDecision
    metrics: ImageQualityMetricsV1 = Field(default_factory=ImageQualityMetricsV1)
    issues: list[ImageQualityIssueV1] = Field(default_factory=list)
    thresholds: dict[str, Any] = Field(default_factory=dict)
    image_metadata: ImageMetadataV1 = Field(default_factory=ImageMetadataV1)
    acquisition_warnings: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    evaluator_version: str
    provisional: bool = True
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_status_decision_contract(self) -> "ImageQualityAssessmentV1":
        expected: dict[str, QualityDecision] = {
            "pass": "allow_inference",
            "warning": "allow_with_review",
            "reject": "block_inference",
            "unavailable": "unavailable",
            "failed": "unavailable",
        }
        if self.decision != expected[self.status]:
            raise ValueError(f"status {self.status!r} requires decision {expected[self.status]!r}")
        if any(issue.blocking for issue in self.issues) and self.status != "reject":
            raise ValueError("an assessment with a blocking issue must be rejected")
        if self.status == "reject" and not any(issue.blocking for issue in self.issues):
            raise ValueError("reject requires at least one blocking issue")
        if self.status == "pass" and any(issue.severity in {"warning", "error"} for issue in self.issues):
            raise ValueError("pass cannot contain warning or error issues")
        if self.status == "warning" and not any(issue.severity in {"warning", "error"} for issue in self.issues):
            raise ValueError("warning requires at least one warning or error issue")
        return self
