"""Human review workflow request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ReviewStatus = Literal["pending", "in_review", "completed", "cancelled"]
ReviewPriority = Literal["low", "medium", "high", "urgent"]
ReviewSource = Literal["confidence", "risk", "manual", "combined"]
ReviewOutcome = Literal["confirmed", "corrected", "unresolved", "rejected"]


class ReviewModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateReviewTaskRequest(ReviewModel):
    manual: bool = False
    priority: ReviewPriority | None = None
    reasons: list[str] | None = Field(default=None, max_length=100)
    actor_id: str | None = Field(default=None, max_length=128)


class ReviewActionRequest(ReviewModel):
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int | None = Field(default=None, ge=1)


class DefectReviewV1(ReviewModel):
    defect_id: str = Field(min_length=1, max_length=256)
    decision: Literal["confirmed", "corrected", "false_positive", "unresolved"]
    original_class: str = Field(min_length=1, max_length=256)
    final_class: str | None = Field(default=None, max_length=256)
    note: str | None = Field(default=None, max_length=2000)

    @model_validator(mode="after")
    def validate_decision_fields(self) -> "DefectReviewV1":
        final_class = (self.final_class or "").strip()
        if self.decision == "corrected" and not final_class:
            raise ValueError("defect decision=corrected 时必须提供 final_class。")
        if self.decision == "false_positive" and final_class:
            raise ValueError("defect decision=false_positive 时 final_class 必须为空。")
        return self


class ReviewConclusionV1(ReviewModel):
    schema_version: Literal["1.0"] = "1.0"
    record_decision: ReviewOutcome
    defect_reviews: list[DefectReviewV1] = Field(default_factory=list, max_length=1000)
    overall_note: str = Field(default="", max_length=4000)
    reviewed_at: datetime | None = None
    provisional: Literal[False] = False
    warnings: list[str] = Field(default_factory=list, max_length=100)


class CompleteReviewTaskRequest(ReviewActionRequest):
    conclusion: ReviewConclusionV1 | None = None
    outcome: ReviewOutcome | None = None
    review_note: str | None = Field(default=None, max_length=4000)
    final_label: str | None = Field(default=None, max_length=256)

    @model_validator(mode="after")
    def validate_structured_or_legacy(self) -> "CompleteReviewTaskRequest":
        if self.conclusion is not None:
            if any(value is not None for value in (self.outcome, self.review_note, self.final_label)):
                raise ValueError("conclusion 不能与旧 outcome/final_label/review_note 字段混用。")
            return self
        if self.outcome is None or not (self.review_note or "").strip():
            raise ValueError("旧完成请求必须提供 outcome 和 review_note。")
        if self.outcome == "corrected" and not (self.final_label or "").strip():
            raise ValueError("outcome=corrected 时必须提供 final_label。")
        return self


class CancelReviewTaskRequest(ReviewActionRequest):
    cancel_reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_cancel_reason(self) -> "CancelReviewTaskRequest":
        if not self.cancel_reason.strip():
            raise ValueError("cancel_reason 去除首尾空格后不得为空。")
        return self


class ReviewTask(ReviewModel):
    review_id: str
    record_id: str
    status: ReviewStatus
    priority: ReviewPriority
    reasons: list[str]
    source: ReviewSource
    assigned_to: str | None = None
    created_at: str
    updated_at: str
    started_at: str | None = None
    completed_at: str | None = None
    outcome: ReviewOutcome | None = None
    final_label: str | None = None
    legacy_final_label: str | None = None
    review_note: str | None = None
    conclusion: ReviewConclusionV1 | None = None
    cancel_reason: str | None = None
    warnings: list[str] = Field(default_factory=list)
    row_version: int


class ReviewEvent(ReviewModel):
    event_id: str
    review_id: str
    event_type: Literal["CREATED", "STARTED", "COMPLETED", "CANCELLED"]
    from_status: ReviewStatus | None = None
    to_status: ReviewStatus | None = None
    actor_id: str | None = None
    payload: dict[str, Any]
    created_at: str
