"""PatchCore whole-image sample review contracts."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


SourceType = Literal[
    "production_capture", "laboratory_capture", "formal_case",
    "public_dataset", "legacy_upload", "synthetic_test",
]
WholeImageLabel = Literal["good", "anomaly", "uncertain"]
IntendedUsage = Literal[
    "training_good", "validation_good", "validation_anomaly",
    "test_good", "test_anomaly", "holdout", "excluded", "unassigned",
]


class PatchCoreSampleModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SubmitPatchCoreSampleReviewRequest(PatchCoreSampleModel):
    whole_image_label: WholeImageLabel
    intended_usage: IntendedUsage = "unassigned"
    review_note: str = Field(min_length=1, max_length=4000)
    known_anomaly_class: str | None = Field(default=None, max_length=256)
    anomaly_is_local: bool | None = None
    confirmed_manual_whole_image_review: bool = False
    confirmed_not_based_on_model_absence: bool = False
    confirmed_not_based_on_instance_false_positive: bool = False
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_label_fields(self) -> "SubmitPatchCoreSampleReviewRequest":
        if not self.review_note.strip():
            raise ValueError("review_note去除首尾空格后不得为空。")
        if not self.confirmed_manual_whole_image_review:
            raise ValueError("必须确认本次结论来自整图人工审核。")
        if self.whole_image_label == "good" and not (
            self.confirmed_not_based_on_model_absence and self.confirmed_not_based_on_instance_false_positive
        ):
            raise ValueError("good结论必须确认不以模型无检测或实例误检为依据。")
        if self.whole_image_label != "anomaly" and (self.known_anomaly_class or self.anomaly_is_local is not None):
            raise ValueError("known_anomaly_class和anomaly_is_local仅用于anomaly标签。")
        return self


class ExcludePatchCoreSampleRequest(PatchCoreSampleModel):
    reason: str = Field(min_length=1, max_length=2000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_reason(self) -> "ExcludePatchCoreSampleRequest":
        if not self.reason.strip():
            raise ValueError("排除原因不得为空。")
        return self


class ArchivePatchCoreSampleRequest(PatchCoreSampleModel):
    note: str = Field(min_length=1, max_length=2000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_note(self) -> "ArchivePatchCoreSampleRequest":
        if not self.note.strip():
            raise ValueError("归档说明不得为空。")
        return self


class RequestPatchCoreSampleRereviewRequest(PatchCoreSampleModel):
    reason: str = Field(min_length=1, max_length=2000)
    actor_id: str | None = Field(default=None, max_length=128)
    expected_row_version: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_reason(self) -> "RequestPatchCoreSampleRereviewRequest":
        if not self.reason.strip():
            raise ValueError("重新审核原因不得为空。")
        return self
