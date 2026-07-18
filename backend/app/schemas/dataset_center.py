"""Validated API contracts for Dataset Center V1."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


TaskType = Literal["classification", "detection", "segmentation", "anomaly_detection"]
DatasetPurpose = Literal["experiment", "benchmark", "production_candidate"]
SplitName = Literal["train", "validation", "threshold_calibration", "test", "holdout", "excluded"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class DatasetCreate(StrictModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)
    task_type: TaskType
    material_scope: list[str] = Field(default_factory=list, max_length=100)
    source_type: str = Field(min_length=1, max_length=80)
    license_status: str = Field(min_length=1, max_length=80)
    defect_taxonomy_version: str = Field(default="unversioned", min_length=1, max_length=120)
    created_by: str = Field(default="admin", min_length=1, max_length=120)
    extensions: dict[str, Any] = Field(default_factory=dict)


class DatasetUpdate(StrictModel):
    expected_row_version: int = Field(ge=1)
    description: str | None = Field(default=None, max_length=4000)
    material_scope: list[str] | None = Field(default=None, max_length=100)
    defect_taxonomy_version: str | None = Field(default=None, min_length=1, max_length=120)
    extensions: dict[str, Any] | None = None
    actor: str = Field(default="admin", min_length=1, max_length=120)


class VersionCreate(StrictModel):
    version: str = Field(min_length=1, max_length=80)
    purpose: DatasetPurpose
    parent_version_id: str | None = Field(default=None, max_length=128)
    preprocessing_config: dict[str, Any] = Field(default_factory=dict)
    augmentation_policy: dict[str, Any] = Field(default_factory=dict)
    provisional: bool = True
    actor: str = Field(default="admin", min_length=1, max_length=120)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_production_status(self) -> "VersionCreate":
        if self.purpose == "production_candidate" and self.provisional:
            raise ValueError("production_candidate cannot be provisional")
        return self


class ImportRequest(StrictModel):
    source: Literal["gc10", "severstal", "ksdd2_reviewed", "formal_cases", "review_conclusions", "controlled_manifest"]
    manifest_name: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    limit: int = Field(default=100, ge=1, le=5000)
    actor: str = Field(default="admin", min_length=1, max_length=120)
    preview_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def require_manifest_name(self) -> "ImportRequest":
        if self.source == "controlled_manifest" and not self.manifest_name:
            raise ValueError("manifest_name is required for controlled_manifest")
        if self.source != "controlled_manifest" and self.manifest_name:
            raise ValueError("manifest_name is only valid for controlled_manifest")
        return self


class SplitRequest(StrictModel):
    expected_row_version: int = Field(ge=1)
    ratios: dict[SplitName, float]
    seed: int = 20260717
    algorithm_version: str = Field(default="group-stratified-v1", pattern=r"^[A-Za-z0-9_.-]{1,80}$")
    isolate_batch: bool = False
    stratify_by: Literal["none", "primary_label"] = "primary_label"
    actor: str = Field(default="admin", min_length=1, max_length=120)

    @field_validator("ratios")
    @classmethod
    def validate_ratios(cls, value: dict[str, float]) -> dict[str, float]:
        if not value or any(ratio < 0 or ratio > 1 for ratio in value.values()):
            raise ValueError("ratios must contain values between zero and one")
        if abs(sum(value.values()) - 1.0) > 1e-9:
            raise ValueError("split ratios must sum to one")
        if "excluded" in value:
            raise ValueError("excluded is assigned by validation, not requested as a target ratio")
        return value


class VersionAction(StrictModel):
    expected_row_version: int = Field(ge=1)
    actor: str = Field(default="admin", min_length=1, max_length=120)
    production_warning_policy: Literal["reject", "allow"] = "reject"


class ArchiveRequest(StrictModel):
    expected_row_version: int = Field(ge=1)
    actor: str = Field(default="admin", min_length=1, max_length=120)
