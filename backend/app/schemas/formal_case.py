"""Schemas for durable formal-case assets and auditable state changes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


CaseStatus = Literal["draft", "published", "archived"]
CaseType = Literal[
    "confirmed_case", "corrected_case", "false_positive_case",
    "unresolved_case", "rejected_sample", "mixed_case",
]
EvidenceStatus = Literal["sufficient", "partial", "insufficient", "unknown"]
TrainingRelevance = Literal["recommended", "conditional", "not_recommended", "unknown"]


class FormalCaseModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateFormalCaseRequest(FormalCaseModel):
    actor_id: str | None = Field(default=None, max_length=128)


class UpdateFormalCaseRequest(FormalCaseModel):
    title: str | None = Field(default=None, max_length=500)
    material_type: str | None = Field(default=None, max_length=256)
    material_grade: str | None = Field(default=None, max_length=256)
    process_type: str | None = Field(default=None, max_length=256)
    batch_id: str | None = Field(default=None, max_length=256)
    equipment_info: str | None = Field(default=None, max_length=2000)
    change_note: str = Field(min_length=1, max_length=4000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_update(self) -> "UpdateFormalCaseRequest":
        if not self.change_note.strip():
            raise ValueError("change_note 去除首尾空格后不得为空。")
        editable = {"title", "material_type", "material_grade", "process_type", "batch_id", "equipment_info"}
        if not (self.model_fields_set & editable):
            raise ValueError("至少提供一个可更新的案例元数据字段。")
        return self


class PublishFormalCaseRequest(FormalCaseModel):
    publish_note: str = Field(min_length=1, max_length=4000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_note(self) -> "PublishFormalCaseRequest":
        if not self.publish_note.strip():
            raise ValueError("publish_note 去除首尾空格后不得为空。")
        return self


class ArchiveFormalCaseRequest(FormalCaseModel):
    archive_reason: str = Field(min_length=1, max_length=4000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_reason(self) -> "ArchiveFormalCaseRequest":
        if not self.archive_reason.strip():
            raise ValueError("archive_reason 去除首尾空格后不得为空。")
        return self


class FormalCase(FormalCaseModel):
    case_id: str
    candidate_id: str
    record_id: str
    review_id: str
    case_version: int
    status: CaseStatus
    case_type: CaseType
    title: str | None = None
    material_type: str | None = None
    material_grade: str | None = None
    process_type: str | None = None
    batch_id: str | None = None
    equipment_info: str | None = None
    final_class_summary: dict[str, Any]
    defect_summary: dict[str, Any]
    geometry_summary: dict[str, Any]
    quality_summary: dict[str, Any]
    risk_summary: dict[str, Any]
    confidence_summary: dict[str, Any]
    model_summary: dict[str, Any]
    source_image_ref: str | None = None
    artifact_refs: dict[str, Any]
    review_conclusion: dict[str, Any]
    candidate_summary: dict[str, Any]
    task_eligibility: dict[str, Any]
    evidence_status: EvidenceStatus
    training_relevance: TrainingRelevance
    created_at: str
    updated_at: str
    published_at: str | None = None
    archived_at: str | None = None
    row_version: int


class FormalCaseVersion(FormalCaseModel):
    version_id: str
    case_id: str
    case_version: int
    snapshot: dict[str, Any]
    change_note: str
    actor_id: str | None = None
    created_at: str


class FormalCaseEvent(FormalCaseModel):
    event_id: str
    case_id: str
    event_type: Literal["CASE_CREATED", "CASE_UPDATED", "CASE_PUBLISHED", "CASE_ARCHIVED"]
    from_status: CaseStatus | None = None
    to_status: CaseStatus | None = None
    case_version: int
    actor_id: str | None = None
    payload: dict[str, Any]
    created_at: str
