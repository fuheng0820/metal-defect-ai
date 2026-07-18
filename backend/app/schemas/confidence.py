"""Versioned engineering confidence assessment domain models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ConfidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConfidenceReason(ConfidenceModel):
    code: str
    message: str
    severity: Literal["info", "warning", "review", "block"]


class ConfidenceComponent(ConfidenceModel):
    available: bool
    status: str
    score: float | None = Field(default=None, ge=0, le=100)
    value: Any = None
    message: str
    reason_codes: list[str] = Field(default_factory=list)


class DetectionConfidenceSummary(ConfidenceComponent):
    count: int = Field(default=0, ge=0)
    min_confidence: float | None = Field(default=None, ge=0, le=1)
    max_confidence: float | None = Field(default=None, ge=0, le=1)
    mean_confidence: float | None = Field(default=None, ge=0, le=1)
    low_confidence_count: int = Field(default=0, ge=0)
    severe_low_confidence_count: int = Field(default=0, ge=0)
    missing_confidence_count: int = Field(default=0, ge=0)


class ConfidenceComponents(ConfidenceModel):
    detection_confidence: DetectionConfidenceSummary
    image_quality: ConfidenceComponent
    segmentation_evidence: ConfidenceComponent
    model_availability: ConfidenceComponent
    risk_signal: ConfidenceComponent
    anomaly_evidence: ConfidenceComponent


class ConfidenceAssessmentV1(ConfidenceModel):
    assessment_version: Literal["1.0"] = "1.0"
    assessed_at: datetime
    assessment_source: Literal["persisted", "runtime_derived", "unknown"] = "unknown"
    config_version: str
    config_digest: str
    evaluated: bool = True
    status: Literal["reliable", "caution", "review_required", "blocked", "unknown"]
    score: float | None = Field(default=None, ge=0, le=100)
    decision: Literal["allow", "allow_with_warning", "review", "block"]
    components: ConfidenceComponents
    reasons: list[ConfidenceReason] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    review_priority: Literal["low", "medium", "high", "urgent"] | None = None
    provisional: bool = True
