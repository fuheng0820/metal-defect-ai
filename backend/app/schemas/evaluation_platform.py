"""Strict public schemas for independent model evaluation and candidates."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.schemas.training_center import reject_unsafe_tree


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class EvaluationConfig(StrictModel):
    evaluator_version: Literal["evaluation-v1"] = "evaluation-v1"
    batch_size: int = Field(default=4, ge=1, le=256)
    device_preference: Literal["cpu", "cuda", "auto"] = "auto"
    precision: Literal["fp32", "fp16", "bf16", "mixed"] = "fp32"
    num_workers: int = Field(default=0, ge=0, le=64)
    save_failure_cases: bool = True
    maximum_failure_cases: int = Field(default=50, ge=0, le=500)
    save_prediction_samples: bool = True
    threshold_policy: Literal["registered", "calibration", "none"] = "registered"
    bootstrap_enabled: bool = False
    bootstrap_iterations: int = Field(default=1000, ge=100, le=10000)
    random_seed: int = Field(default=73, ge=0, le=2_147_483_647)


class EvaluationCreate(StrictModel):
    source_run_id: str = Field(min_length=3, max_length=128)
    source_artifact_id: str = Field(min_length=3, max_length=128)
    evaluation_dataset_version_id: str = Field(min_length=3, max_length=128)
    evaluation_split: Literal["validation", "test", "holdout"]
    threshold_dataset_version_id: str | None = Field(default=None, min_length=3, max_length=128)
    threshold_split: Literal["validation", "threshold_calibration"] | None = None
    config: EvaluationConfig = Field(default_factory=EvaluationConfig)
    created_by: str | None = Field(default=None, max_length=120)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def secure(self) -> "EvaluationCreate":
        reject_unsafe_tree(self.extensions, "extensions")
        if bool(self.threshold_dataset_version_id) != bool(self.threshold_split):
            raise ValueError("threshold dataset and split must be supplied together")
        return self


class VersionedAction(StrictModel):
    expected_row_version: int = Field(ge=1)
    actor_id: str | None = Field(default=None, max_length=120)
    request_id: str | None = Field(default=None, max_length=128)
    review_note: str | None = Field(default=None, max_length=2000)


class CandidateCreate(StrictModel):
    evaluation_id: str = Field(min_length=3, max_length=128)
    source_artifact_id: str = Field(min_length=3, max_length=128)
    candidate_version: str = Field(min_length=1, max_length=120, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:+-]*$")
    purpose: Literal["experiment", "benchmark", "production_candidate"]
    created_by: str | None = Field(default=None, max_length=120)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def secure(self) -> "CandidateCreate":
        reject_unsafe_tree(self.extensions, "extensions")
        return self
