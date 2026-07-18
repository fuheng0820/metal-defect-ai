"""Strict Training Center V1 control API and non-executable configuration schemas."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


TaskType = Literal["classification", "detection", "segmentation", "anomaly_detection"]
Purpose = Literal["experiment", "benchmark", "production_candidate"]
Priority = Literal["low", "normal", "high", "urgent"]
SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+-]{0,127}$")
FORBIDDEN_KEY_PARTS = ("command", "script", "module", "python", "shell", "environment", "api_key", "authorization", "secret", "token", "password", "path", "ssh")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def reject_unsafe_tree(value: Any, key: str = "config") -> None:
    lowered = key.lower()
    if any(part in lowered for part in FORBIDDEN_KEY_PARTS):
        raise ValueError(f"forbidden configuration field: {key}")
    if isinstance(value, dict):
        for child_key, child_value in value.items():
            reject_unsafe_tree(child_value, str(child_key))
    elif isinstance(value, list):
        for child in value:
            reject_unsafe_tree(child, key)
    elif isinstance(value, str):
        normalized = value.replace("\\", "/")
        if normalized.startswith("/") or re.match(r"^[A-Za-z]:/", normalized) or "../" in normalized or value.startswith(("$", "`")):
            raise ValueError("absolute paths, traversal, and executable substitutions are forbidden")


class RequestedResources(StrictModel):
    device_type: Literal["cpu", "cuda", "auto"] = "auto"
    gpu_count: int = Field(default=1, ge=0, le=1)
    minimum_gpu_memory_mb: int = Field(default=0, ge=0, le=262144)
    cpu_cores: int = Field(default=2, ge=1, le=256)
    system_memory_mb: int = Field(default=4096, ge=512, le=2_097_152)
    disk_space_mb: int = Field(default=4096, ge=256, le=10_485_760)
    max_runtime_seconds: int = Field(default=86400, ge=60, le=2_592_000)
    allow_cpu_fallback: bool = True

    @model_validator(mode="after")
    def match_device_and_gpu(self) -> "RequestedResources":
        if self.device_type == "cpu" and self.gpu_count != 0:
            raise ValueError("cpu requests must use gpu_count=0")
        if self.device_type == "cuda" and self.gpu_count != 1:
            raise ValueError("cuda requests must use gpu_count=1")
        return self


class CommonTrainingConfig(StrictModel):
    schema_version: Literal["training-config-v1"] = "training-config-v1"
    task_type: TaskType
    model_family: str
    base_model: str = Field(min_length=1, max_length=128)
    image_size: int = Field(ge=32, le=4096)
    batch_size: int = Field(ge=1, le=256)
    epochs: int = Field(ge=1, le=2000)
    seed: int = Field(ge=0, le=2_147_483_647)
    device_preference: Literal["cpu", "cuda", "auto"] = "auto"
    precision: Literal["fp32", "fp16", "bf16", "mixed"] = "mixed"
    num_workers: int = Field(default=0, ge=0, le=64)
    checkpoint_policy: dict[str, Any] = Field(default_factory=lambda: {"save_best": True, "save_last": True})
    evaluation_policy: dict[str, Any] = Field(default_factory=lambda: {"evaluate_validation": True, "evaluate_test_after_training": False})
    extensions: dict[str, Any] = Field(default_factory=lambda: {"defaults_status": "project_baseline_provisional"})

    @field_validator("model_family", "base_model")
    @classmethod
    def safe_identifier(cls, value: str) -> str:
        if not SAFE_NAME.fullmatch(value):
            raise ValueError("model identifiers must be registry names, not paths")
        return value

    @model_validator(mode="after")
    def secure_nested_values(self) -> "CommonTrainingConfig":
        reject_unsafe_tree(self.checkpoint_policy, "checkpoint_policy")
        reject_unsafe_tree(self.evaluation_policy, "evaluation_policy")
        reject_unsafe_tree(self.extensions, "extensions")
        return self


class YoloTrainingConfig(CommonTrainingConfig):
    task_type: Literal["detection"]
    model_family: Literal["yolo"]
    pretrained_source: str = Field(default="yolo11n", min_length=1, max_length=128)
    optimizer: Literal["SGD", "Adam", "AdamW", "auto"] = "SGD"
    learning_rate: float = Field(default=0.0025, gt=0, le=1)
    weight_decay: float = Field(default=0.0005, ge=0, le=1)
    warmup_epochs: float = Field(default=3, ge=0, le=100)
    patience: int = Field(default=50, ge=0, le=1000)
    augmentation: dict[str, Any] = Field(default_factory=dict)
    confidence_for_validation: float | None = Field(default=None, ge=0, le=1)
    iou_for_validation: float | None = Field(default=None, ge=0, le=1)

    @field_validator("pretrained_source")
    @classmethod
    def validate_pretrained_source(cls, value: str) -> str:
        if not SAFE_NAME.fullmatch(value):
            raise ValueError("pretrained_source must be a registered identifier")
        return value

    @model_validator(mode="after")
    def secure_augmentation(self) -> "YoloTrainingConfig":
        reject_unsafe_tree(self.augmentation, "augmentation")
        return self


class DeepLabTrainingConfig(CommonTrainingConfig):
    task_type: Literal["segmentation"]
    model_family: Literal["deeplabv3plus"]
    backbone: Literal["resnet50", "resnet101"] = "resnet50"
    pretrained_source: str = "imagenet"
    optimizer: Literal["SGD", "Adam", "AdamW"] = "AdamW"
    learning_rate: float = Field(default=0.001, gt=0, le=1)
    weight_decay: float = Field(default=0.0001, ge=0, le=1)
    loss: Literal["cross_entropy", "dice", "dice_ce", "focal"] = "dice_ce"
    class_weights: list[float] | None = None
    crop_size: int = Field(default=512, ge=32, le=4096)
    augmentation: dict[str, Any] = Field(default_factory=dict)
    patience: int = Field(default=20, ge=0, le=1000)
    output_stride: Literal[8, 16] = 16
    ignore_index: int = Field(default=255, ge=-1, le=65535)
    gradient_clipping: float | None = Field(default=1.0, gt=0, le=1000)
    mixed_precision: bool = True

    @model_validator(mode="after")
    def secure_segmentation_config(self) -> "DeepLabTrainingConfig":
        if self.class_weights is not None and any(value <= 0 or value > 1000 for value in self.class_weights):
            raise ValueError("class_weights must be positive bounded values")
        reject_unsafe_tree(self.augmentation, "augmentation")
        return self


class PatchCoreTrainingConfig(CommonTrainingConfig):
    task_type: Literal["anomaly_detection"]
    model_family: Literal["patchcore"]
    backbone: Literal["resnet18", "wide_resnet50_2"] = "resnet18"
    layers: list[Literal["layer1", "layer2", "layer3"]] = Field(default_factory=lambda: ["layer2", "layer3"], min_length=1, max_length=3)
    input_size: int = Field(default=256, ge=32, le=2048)
    coreset_ratio: float = Field(default=0.1, gt=0, le=1)
    embedding_dimension: int = Field(default=1024, ge=16, le=8192)
    distance_metric: Literal["euclidean", "cosine"] = "euclidean"
    threshold_calibration_policy: Literal["validation_f1", "validation_youden", "fixed_provisional"] = "validation_f1"
    pixel_evaluation_enabled: bool = True


CONFIG_MODELS = {
    ("detection", "yolo"): YoloTrainingConfig,
    ("segmentation", "deeplabv3plus"): DeepLabTrainingConfig,
    ("anomaly_detection", "patchcore"): PatchCoreTrainingConfig,
}


def normalize_training_config(task_type: str, model_family: str, config: dict[str, Any]) -> dict[str, Any]:
    model = CONFIG_MODELS.get((task_type, model_family))
    if model is None:
        raise ValueError("unsupported task_type/model_family adapter")
    normalized = model.model_validate(config).model_dump(mode="json")
    reject_unsafe_tree(normalized)
    return normalized


class TrainingJobCreate(StrictModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)
    task_type: TaskType
    dataset_version_id: str = Field(min_length=3, max_length=128)
    model_family: str = Field(min_length=1, max_length=80)
    base_model: str = Field(min_length=1, max_length=128)
    purpose: Purpose
    config: dict[str, Any]
    requested_resources: RequestedResources = Field(default_factory=RequestedResources)
    requested_by: str = Field(default="", max_length=120)
    priority: Priority = "normal"
    max_attempts: int = Field(default=1, ge=1, le=10)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def reject_executable_fields(self) -> "TrainingJobCreate":
        if not SAFE_NAME.fullmatch(self.base_model) or not SAFE_NAME.fullmatch(self.model_family):
            raise ValueError("base_model and model_family must be registered identifiers")
        reject_unsafe_tree(self.extensions, "extensions")
        return self


class TrainingJobUpdate(StrictModel):
    expected_row_version: int = Field(ge=1)
    name: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=4000)
    config: dict[str, Any] | None = None
    requested_resources: RequestedResources | None = None
    priority: Priority | None = None
    max_attempts: int | None = Field(default=None, ge=1, le=10)
    extensions: dict[str, Any] | None = None
    actor_id: str = Field(default="admin", min_length=1, max_length=120)


class JobAction(StrictModel):
    expected_row_version: int = Field(ge=1)
    actor_id: str = Field(default="", max_length=120)
    request_id: str | None = Field(default=None, max_length=128)


class RunRetryAction(StrictModel):
    expected_job_row_version: int = Field(ge=1)
    requested_by: str = Field(default="", max_length=120)
    note: str | None = Field(default=None, max_length=1000)
    request_id: str | None = Field(default=None, max_length=128)
    requested_resources: RequestedResources | None = None


class RunResumeAction(RunRetryAction):
    checkpoint_id: str = Field(min_length=3, max_length=128)
    target_total_epochs: int | None = Field(default=None, ge=1, le=2000)
