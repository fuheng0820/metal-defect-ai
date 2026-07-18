"""Schemas for reviewed case candidates and their audit actions."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


CandidateStatus = Literal["pending_review", "approved", "rejected", "archived"]
CandidateType = Literal[
    "confirmed_case", "corrected_case", "false_positive_case",
    "unresolved_case", "rejected_sample", "mixed_case",
]
TrainingEligibility = Literal["eligible", "conditionally_eligible", "not_eligible", "unknown"]
TaskEligibility = Literal["eligible", "conditional", "not_eligible", "unknown"]
ClassValidationStatus = Literal["validated", "unvalidated", "unknown", "invalid"]


class CandidateModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateCaseCandidateRequest(CandidateModel):
    actor_id: str | None = Field(default=None, max_length=128)


class ApproveCaseCandidateRequest(CandidateModel):
    approval_note: str = Field(min_length=1, max_length=4000)
    normalized_classes: dict[str, str] | None = Field(default=None, max_length=1000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @field_validator("approval_note")
    @classmethod
    def validate_note(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("approval_note 去除首尾空格后不得为空。")
        return value

    @field_validator("normalized_classes")
    @classmethod
    def validate_class_mapping(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        cleaned = {str(key).strip(): str(item).strip() for key, item in value.items()}
        if any(not key or not item or len(key) > 256 or len(item) > 256 for key, item in cleaned.items()):
            raise ValueError("normalized_classes 的类别名不得为空。")
        return cleaned


class RejectCaseCandidateRequest(CandidateModel):
    rejection_reason: str = Field(min_length=1, max_length=4000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @field_validator("rejection_reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("rejection_reason 去除首尾空格后不得为空。")
        return value


class ArchiveCaseCandidateRequest(CandidateModel):
    archive_note: str | None = Field(default=None, max_length=4000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)


class CaseCandidate(CandidateModel):
    candidate_id: str
    record_id: str
    review_id: str
    status: CandidateStatus
    candidate_type: CandidateType
    material_type: str | None = None
    process_type: str | None = None
    source_model_id: str | None = None
    source_model_version: str | None = None
    image_id: str | None = None
    image_url: str | None = None
    original_prediction: dict[str, Any]
    review_conclusion: dict[str, Any]
    training_eligibility: TrainingEligibility
    task_eligibility: dict[str, TaskEligibility]
    eligibility_reasons: list[str]
    class_summary: dict[str, Any]
    normalized_class: str | None = None
    normalized_classes: dict[str, str] | None = None
    class_validation_status: ClassValidationStatus
    class_validation_message: str | None = None
    approval_note: str | None = None
    rejection_reason: str | None = None
    archive_note: str | None = None
    created_at: str
    updated_at: str
    approved_at: str | None = None
    rejected_at: str | None = None
    archived_at: str | None = None
    row_version: int


class CaseCandidateEvent(CandidateModel):
    event_id: str
    candidate_id: str
    event_type: Literal["CREATED", "APPROVED", "REJECTED", "ARCHIVED"]
    from_status: CandidateStatus | None = None
    to_status: CandidateStatus | None = None
    actor_id: str | None = None
    payload: dict[str, Any]
    created_at: str
