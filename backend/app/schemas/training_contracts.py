"""Pure V1 contracts for the future training platform.

This module intentionally has no database, filesystem, subprocess, or model side effects.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import Enum
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{2,127}$")


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, use_enum_values=True)


class TaskType(str, Enum):
    CLASSIFICATION = "classification"
    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    ANOMALY_DETECTION = "anomaly_detection"


class DatasetStatus(str, Enum):
    DRAFT = "draft"
    ACTIVE = "active"
    ARCHIVED = "archived"


class DatasetItemStatus(str, Enum):
    CANDIDATE = "candidate"
    ELIGIBLE = "eligible"
    EXCLUDED = "excluded"
    ARCHIVED = "archived"


class DatasetVersionStatus(str, Enum):
    BUILDING = "building"
    VALIDATING = "validating"
    FROZEN = "frozen"
    INVALID = "invalid"
    ARCHIVED = "archived"


class DatasetSplitStatus(str, Enum):
    BUILDING = "building"
    FROZEN = "frozen"
    ARCHIVED = "archived"


class TrainingJobStatus(str, Enum):
    DRAFT = "draft"
    QUEUED = "queued"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class TrainingRunStatus(str, Enum):
    QUEUED = "queued"
    PREPARING = "preparing"
    RUNNING = "running"
    EVALUATING = "evaluating"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    INTERRUPTED = "interrupted"
    ORPHANED = "orphaned"


class EvaluationStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    INVALID = "invalid"


class CandidateStatus(str, Enum):
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    ARCHIVED = "archived"


class ReleaseStatus(str, Enum):
    STAGED = "staged"
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    ROLLED_BACK = "rolled_back"
    FAILED = "failed"


class WorkerStatus(str, Enum):
    AVAILABLE = "available"
    BUSY = "busy"
    DRAINING = "draining"
    OFFLINE = "offline"


class LeaseStatus(str, Enum):
    ACTIVE = "active"
    RELEASED = "released"
    EXPIRED = "expired"
    REVOKED = "revoked"


class TrainingEventType(str, Enum):
    JOB_QUEUED = "JOB_QUEUED"
    RUN_CLAIMED = "RUN_CLAIMED"
    DATASET_VERIFIED = "DATASET_VERIFIED"
    ENVIRONMENT_VERIFIED = "ENVIRONMENT_VERIFIED"
    TRAINING_STARTED = "TRAINING_STARTED"
    EPOCH_COMPLETED = "EPOCH_COMPLETED"
    CHECKPOINT_SAVED = "CHECKPOINT_SAVED"
    EVALUATION_STARTED = "EVALUATION_STARTED"
    EVALUATION_COMPLETED = "EVALUATION_COMPLETED"
    RUN_SUCCEEDED = "RUN_SUCCEEDED"
    RUN_FAILED = "RUN_FAILED"
    CANCEL_REQUESTED = "CANCEL_REQUESTED"
    RUN_CANCELLED = "RUN_CANCELLED"
    RUN_INTERRUPTED = "RUN_INTERRUPTED"
    RUN_ORPHANED = "RUN_ORPHANED"


class PromotionStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    ARCHIVED = "archived"


class AuditFields(ContractModel):
    created_at: datetime
    updated_at: datetime
    row_version: int = Field(default=1, ge=1)
    created_by: str
    updated_by: str
    source: str

    @model_validator(mode="after")
    def validate_timestamps(self) -> "AuditFields":
        if self.updated_at < self.created_at:
            raise ValueError("updated_at cannot be earlier than created_at")
        return self


class Dataset(AuditFields):
    dataset_id: str
    name: str
    description: str | None = None
    task_type: TaskType
    material_scope: list[str] = Field(default_factory=list)
    defect_taxonomy_version: str
    source_type: str
    license_status: str
    owner: str
    status: DatasetStatus = DatasetStatus.DRAFT
    latest_version_id: str | None = None
    extensions: dict[str, Any] = Field(default_factory=dict)


class DatasetItem(AuditFields):
    item_id: str
    dataset_id: str
    status: DatasetItemStatus = DatasetItemStatus.CANDIDATE
    source_entity_type: str
    source_entity_id: str
    original_asset_id: str
    image_sha256: str
    perceptual_hash: str | None = None
    annotation_sha256: str | None = None
    label_type: str
    class_labels: list[str] = Field(default_factory=list)
    bbox_annotations: list[dict[str, Any]] = Field(default_factory=list)
    mask_annotations: list[dict[str, Any]] = Field(default_factory=list)
    whole_image_label: str | None = None
    quality_status: str
    review_status: str
    license_status: str
    lineage_group: str
    batch_id: str | None = None
    case_id: str | None = None
    material_type: str | None = None
    process_type: str | None = None
    camera_id: str | None = None
    capture_time: datetime | None = None
    eligibility: Literal["eligible", "conditionally_eligible", "not_eligible", "unknown"]
    exclusion_reasons: list[str] = Field(default_factory=list)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("image_sha256", "annotation_sha256")
    @classmethod
    def validate_hash(cls, value: str | None) -> str | None:
        if value is not None and not SHA256_PATTERN.fullmatch(value):
            raise ValueError("hash must be lowercase SHA-256")
        return value

    @model_validator(mode="after")
    def validate_eligibility(self) -> "DatasetItem":
        if self.license_status in {"license_unknown", "unknown", "unverified"} and self.eligibility == "eligible":
            raise ValueError("unknown-license items cannot be formally eligible")
        if self.status == DatasetItemStatus.ELIGIBLE and self.eligibility != "eligible":
            raise ValueError("eligible status requires eligible eligibility")
        return self


class DatasetVersion(AuditFields):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, use_enum_values=True, frozen=True)

    dataset_version_id: str
    dataset_id: str
    version: str
    task_type: TaskType
    manifest_sha256: str
    item_count: int = Field(ge=0)
    class_distribution: dict[str, int] = Field(default_factory=dict)
    split_summary: dict[str, int] = Field(default_factory=dict)
    source_summary: dict[str, int] = Field(default_factory=dict)
    quality_summary: dict[str, int] = Field(default_factory=dict)
    license_summary: dict[str, int] = Field(default_factory=dict)
    taxonomy_version: str
    preprocessing_config: dict[str, Any] = Field(default_factory=dict)
    augmentation_policy: dict[str, Any] = Field(default_factory=dict)
    split_seed: int
    split_algorithm_version: str
    status: DatasetVersionStatus
    frozen_at: datetime | None = None
    frozen_by: str | None = None
    parent_version_id: str | None = None
    purpose: str
    provisional: bool = True
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("manifest_sha256")
    @classmethod
    def validate_manifest_hash(cls, value: str) -> str:
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("manifest_sha256 must be lowercase SHA-256")
        return value

    @model_validator(mode="after")
    def validate_frozen_fields(self) -> "DatasetVersion":
        if self.status == DatasetVersionStatus.FROZEN and (not self.frozen_at or not self.frozen_by):
            raise ValueError("frozen versions require frozen_at and frozen_by")
        if sum(self.split_summary.values()) != self.item_count:
            raise ValueError("split_summary must equal item_count")
        return self


class DatasetSplit(AuditFields):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, use_enum_values=True, frozen=True)

    split_id: str
    dataset_version_id: str
    name: Literal["train", "validation", "threshold_calibration", "test", "holdout"]
    status: DatasetSplitStatus
    item_count: int = Field(ge=0)
    manifest_sha256: str
    isolation_policy: dict[str, Any] = Field(default_factory=dict)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("manifest_sha256")
    @classmethod
    def validate_manifest_hash(cls, value: str) -> str:
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("manifest_sha256 must be lowercase SHA-256")
        return value


class RequestedResources(ContractModel):
    device_type: Literal["cpu", "cuda", "mps"] = "cuda"
    gpu_count: int = Field(default=1, ge=0, le=8)
    min_gpu_memory_bytes: int | None = Field(default=None, ge=0)
    cpu_cores: int = Field(default=2, ge=1)
    memory_bytes: int | None = Field(default=None, ge=0)


class TrainingJob(AuditFields):
    job_id: str
    task_type: TaskType
    dataset_version_id: str
    model_family: str
    base_model: str | None = None
    config_snapshot: dict[str, Any]
    requested_resources: RequestedResources
    requested_by: str
    priority: int = Field(default=50, ge=0, le=100)
    status: TrainingJobStatus = TrainingJobStatus.DRAFT
    cancel_requested: bool = False
    queued_at: datetime | None = None
    purpose: str
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_queue_fields(self) -> "TrainingJob":
        if self.status == TrainingJobStatus.QUEUED and self.queued_at is None:
            raise ValueError("queued jobs require queued_at")
        if find_forbidden_config_keys(self.config_snapshot):
            raise ValueError("config_snapshot contains forbidden execution or secret keys")
        return self


class TrainingRun(AuditFields):
    run_id: str
    job_id: str
    attempt: int = Field(ge=1)
    worker_id: str | None = None
    status: TrainingRunStatus = TrainingRunStatus.QUEUED
    started_at: datetime | None = None
    finished_at: datetime | None = None
    heartbeat_at: datetime | None = None
    device: str | None = None
    environment_snapshot: dict[str, Any] = Field(default_factory=dict)
    git_commit: str
    random_seed: int
    config_snapshot: dict[str, Any]
    dataset_manifest_sha256: str
    resume_from_run_id: str | None = None
    exit_code: int | None = None
    error_code: str | None = None
    error_summary: str | None = None
    metrics_summary: dict[str, Any] = Field(default_factory=dict)
    output_directory: str | None = None
    artifact_manifest_sha256: str | None = None
    provisional: bool = True
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("dataset_manifest_sha256", "artifact_manifest_sha256")
    @classmethod
    def validate_hash(cls, value: str | None) -> str | None:
        if value is not None and not SHA256_PATTERN.fullmatch(value):
            raise ValueError("manifest hash must be lowercase SHA-256")
        return value

    @field_validator("output_directory")
    @classmethod
    def validate_output_directory(cls, value: str | None) -> str | None:
        return validate_relative_path(value)

    @model_validator(mode="after")
    def validate_terminal_fields(self) -> "TrainingRun":
        terminal = {TrainingRunStatus.SUCCEEDED, TrainingRunStatus.FAILED, TrainingRunStatus.CANCELLED, TrainingRunStatus.INTERRUPTED, TrainingRunStatus.ORPHANED}
        if self.status in terminal and self.finished_at is None:
            raise ValueError("terminal runs require finished_at")
        if self.status == TrainingRunStatus.FAILED and not self.error_code:
            raise ValueError("failed runs require error_code")
        if find_forbidden_config_keys(self.config_snapshot):
            raise ValueError("config_snapshot contains forbidden execution or secret keys")
        return self


class TrainingArtifact(AuditFields):
    artifact_id: str
    run_id: str
    status: Literal["available", "quarantined", "archived", "deleted"] = "available"
    artifact_type: Literal[
        "checkpoint", "best_weights", "last_weights", "optimizer_state", "training_log",
        "metrics_json", "curve_image", "confusion_matrix", "prediction_sample",
        "exported_model", "label_map", "config_snapshot", "environment_snapshot",
        "dataset_manifest", "evaluation_report",
    ]
    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    public_visibility: Literal["private", "internal", "public"] = "private"
    retention_policy: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("relative_path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        return validate_relative_path(value) or ""

    @field_validator("sha256")
    @classmethod
    def validate_hash(cls, value: str) -> str:
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("sha256 must be lowercase SHA-256")
        return value


class EvaluationRun(AuditFields):
    evaluation_id: str
    model_artifact_id: str
    dataset_version_id: str
    task_type: TaskType
    split: Literal["validation", "threshold_calibration", "test", "holdout"]
    threshold_config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    per_class_metrics: dict[str, Any] = Field(default_factory=dict)
    confusion_matrix: dict[str, Any] | None = None
    failure_cases: list[dict[str, Any]] = Field(default_factory=list)
    evaluator_version: str
    environment_snapshot: dict[str, Any] = Field(default_factory=dict)
    status: EvaluationStatus
    validated: bool = False
    limitations: list[str] = Field(default_factory=list)
    extensions: dict[str, Any] = Field(default_factory=dict)


class ModelCandidate(AuditFields):
    candidate_id: str
    run_id: str
    evaluation_id: str
    model_family: str
    task_type: TaskType
    status: CandidateStatus = CandidateStatus.PENDING_REVIEW
    promotion_eligibility: Literal["eligible", "blocked", "unknown"]
    blocking_reasons: list[str] = Field(default_factory=list)
    comparison_baseline_model_id: str | None = None
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    review_note: str | None = None
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_review(self) -> "ModelCandidate":
        if self.status in {CandidateStatus.APPROVED, CandidateStatus.REJECTED} and (not self.reviewed_by or not self.reviewed_at):
            raise ValueError("reviewed candidates require reviewed_by and reviewed_at")
        if self.promotion_eligibility == "blocked" and not self.blocking_reasons:
            raise ValueError("blocked candidates require blocking_reasons")
        return self


class ModelRelease(AuditFields):
    release_id: str
    candidate_id: str
    version: str
    target_environment: str
    status: ReleaseStatus = ReleaseStatus.STAGED
    released_at: datetime | None = None
    released_by: str | None = None
    rollback_target_release_id: str | None = None
    activation_result: dict[str, Any] = Field(default_factory=dict)
    health_check_result: dict[str, Any] = Field(default_factory=dict)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_release(self) -> "ModelRelease":
        if self.status in {ReleaseStatus.ACTIVE, ReleaseStatus.SUPERSEDED, ReleaseStatus.ROLLED_BACK} and (not self.released_at or not self.released_by):
            raise ValueError("released states require released_at and released_by")
        if self.status == ReleaseStatus.ROLLED_BACK and not self.rollback_target_release_id:
            raise ValueError("rolled_back releases require rollback_target_release_id")
        return self


class WorkerNode(AuditFields):
    worker_id: str
    hostname_alias: str
    operating_system: str
    device_type: Literal["cpu", "cuda", "mps"]
    gpu_name: str | None = None
    gpu_memory_bytes: int | None = Field(default=None, ge=0)
    cuda_version: str | None = None
    capabilities: list[str] = Field(default_factory=list)
    status: WorkerStatus
    last_heartbeat: datetime
    max_concurrent_jobs: int = Field(default=1, ge=1)
    extensions: dict[str, Any] = Field(default_factory=dict)


class ResourceLease(AuditFields):
    lease_id: str
    worker_id: str
    run_id: str
    resource_type: Literal["gpu", "cpu", "memory"]
    resource_identifier: str
    acquired_at: datetime
    expires_at: datetime
    released_at: datetime | None = None
    status: LeaseStatus = LeaseStatus.ACTIVE
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_expiry(self) -> "ResourceLease":
        if self.expires_at <= self.acquired_at:
            raise ValueError("expires_at must be later than acquired_at")
        if self.status == LeaseStatus.RELEASED and self.released_at is None:
            raise ValueError("released leases require released_at")
        return self


class TrainingEvent(AuditFields):
    event_id: str
    run_id: str
    status: Literal["recorded"] = "recorded"
    event_type: TrainingEventType
    sequence: int = Field(ge=1)
    level: Literal["debug", "info", "warning", "error"] = "info"
    occurred_at: datetime
    progress: float | None = Field(default=None, ge=0, le=1)
    epoch: int | None = Field(default=None, ge=0)
    step: int | None = Field(default=None, ge=0)
    metrics: dict[str, Any] = Field(default_factory=dict)
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)
    actor: str
    worker_id: str | None = None


class PromotionDecision(AuditFields):
    decision_id: str
    candidate_id: str
    status: PromotionStatus = PromotionStatus.PENDING
    decision: Literal["approve", "reject", "request_changes"] | None = None
    blocking_reasons: list[str] = Field(default_factory=list)
    comparison_summary: dict[str, Any] = Field(default_factory=dict)
    decided_by: str | None = None
    decided_at: datetime | None = None
    note: str | None = None
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_decision(self) -> "PromotionDecision":
        if self.status in {PromotionStatus.APPROVED, PromotionStatus.REJECTED} and (not self.decision or not self.decided_by or not self.decided_at):
            raise ValueError("completed promotion decisions require decision audit fields")
        return self


class CommonTrainingConfig(ContractModel):
    task_type: TaskType
    dataset_version_id: str
    model_family: str
    pretrained_source: str | None = None
    image_size: int | tuple[int, int]
    batch_size: int = Field(ge=1)
    epochs: int = Field(ge=1)
    optimizer: str
    learning_rate: float = Field(gt=0)
    scheduler: str | None = None
    weight_decay: float = Field(default=0, ge=0)
    warmup: float = Field(default=0, ge=0)
    early_stopping: dict[str, Any] = Field(default_factory=dict)
    seed: int
    num_workers: int = Field(default=0, ge=0)
    device: Literal["auto", "cpu", "cuda", "cuda:0", "mps"] = "auto"
    precision: Literal["fp32", "fp16", "bf16", "amp"] = "fp32"
    augmentation: dict[str, Any] = Field(default_factory=dict)
    checkpoint_policy: dict[str, Any] = Field(default_factory=dict)
    evaluation_policy: dict[str, Any] = Field(default_factory=dict)

    @field_validator("pretrained_source")
    @classmethod
    def validate_pretrained_source(cls, value: str | None) -> str | None:
        if value is not None and not SAFE_ID_PATTERN.fullmatch(value):
            raise ValueError("pretrained_source must be an approved catalog identifier, not a path")
        return value

    @model_validator(mode="after")
    def validate_nested_policies(self) -> "CommonTrainingConfig":
        payload = {
            "augmentation": self.augmentation,
            "checkpoint_policy": self.checkpoint_policy,
            "evaluation_policy": self.evaluation_policy,
        }
        if find_forbidden_config_keys(payload):
            raise ValueError("training policy contains forbidden execution, path, or secret values")
        return self


class YoloDetectionConfig(CommonTrainingConfig):
    task_type: Literal[TaskType.DETECTION] = TaskType.DETECTION
    model_family: Literal["yolo"] = "yolo"
    confidence_threshold: float | None = Field(default=None, ge=0, le=1)
    iou_threshold: float | None = Field(default=None, ge=0, le=1)


class DeepLabSegmentationConfig(CommonTrainingConfig):
    task_type: Literal[TaskType.SEGMENTATION] = TaskType.SEGMENTATION
    model_family: Literal["deeplabv3plus"] = "deeplabv3plus"
    encoder: str = "resnet50"
    loss: list[str] = Field(default_factory=lambda: ["cross_entropy", "dice"])


class PatchCoreTrainingConfig(CommonTrainingConfig):
    task_type: Literal[TaskType.ANOMALY_DETECTION] = TaskType.ANOMALY_DETECTION
    model_family: Literal["patchcore"] = "patchcore"
    backbone: str = "resnet18"
    feature_layers: list[str]
    coreset_sampling_ratio: float = Field(gt=0, le=1)
    threshold_calibration_split: Literal["threshold_calibration"] = "threshold_calibration"


class ClassificationTrainingConfig(CommonTrainingConfig):
    task_type: Literal[TaskType.CLASSIFICATION] = TaskType.CLASSIFICATION
    model_family: str
    class_count: int = Field(ge=2)


class SplitAssignment(ContractModel):
    item_id: str
    split: Literal["train", "validation", "threshold_calibration", "test", "holdout"]
    lineage_group: str
    perceptual_duplicate_group: str | None = None
    batch_id: str | None = None
    source_dataset: str | None = None
    case_id: str | None = None
    material_process_group: str | None = None
    camera_line_group: str | None = None


class SplitIsolationPolicy(ContractModel):
    isolate_batch: bool = True
    isolate_source_dataset: bool = False
    isolate_material_process: bool = False
    isolate_camera_line: bool = False


JOB_TRANSITIONS: dict[str, set[str]] = {
    "draft": {"queued", "blocked", "cancelled"},
    "blocked": {"queued", "cancelled"},
    "queued": {"cancelled"},
    "cancelled": set(),
}

RUN_TRANSITIONS: dict[str, set[str]] = {
    "queued": {"preparing", "cancelling", "cancelled", "failed"},
    "preparing": {"running", "cancelling", "failed", "interrupted", "orphaned"},
    "running": {"evaluating", "succeeded", "cancelling", "failed", "interrupted", "orphaned"},
    "evaluating": {"succeeded", "cancelling", "failed", "interrupted", "orphaned"},
    "cancelling": {"cancelled", "failed", "interrupted", "orphaned"},
    "succeeded": set(), "failed": set(), "cancelled": set(), "interrupted": set(), "orphaned": set(),
}

DATASET_VERSION_TRANSITIONS: dict[str, set[str]] = {
    "building": {"validating", "invalid"},
    "validating": {"frozen", "invalid"},
    "frozen": {"archived"},
    "invalid": {"archived"},
    "archived": set(),
}

CANDIDATE_TRANSITIONS: dict[str, set[str]] = {
    "pending_review": {"approved", "rejected", "archived"},
    "approved": {"archived"}, "rejected": {"archived"}, "archived": set(),
}

RELEASE_TRANSITIONS: dict[str, set[str]] = {
    "staged": {"active", "failed"},
    "active": {"superseded", "rolled_back", "failed"},
    "superseded": {"rolled_back"},
    "rolled_back": set(), "failed": set(),
}


def assert_transition(machine: str, current: str | Enum, target: str | Enum) -> None:
    maps = {
        "training_job": JOB_TRANSITIONS,
        "training_run": RUN_TRANSITIONS,
        "dataset_version": DATASET_VERSION_TRANSITIONS,
        "model_candidate": CANDIDATE_TRANSITIONS,
        "model_release": RELEASE_TRANSITIONS,
    }
    if machine not in maps:
        raise ValueError(f"unknown state machine: {machine}")
    current_value = current.value if isinstance(current, Enum) else str(current)
    target_value = target.value if isinstance(target, Enum) else str(target)
    allowed = maps[machine].get(current_value)
    if allowed is None or target_value not in allowed:
        raise ValueError(f"illegal {machine} transition: {current_value} -> {target_value}")


def find_split_leakage(assignments: list[SplitAssignment], policy: SplitIsolationPolicy | None = None) -> list[dict[str, Any]]:
    policy = policy or SplitIsolationPolicy()
    keys = ["item_id", "lineage_group", "perceptual_duplicate_group", "case_id"]
    if policy.isolate_batch:
        keys.append("batch_id")
    if policy.isolate_source_dataset:
        keys.append("source_dataset")
    if policy.isolate_material_process:
        keys.append("material_process_group")
    if policy.isolate_camera_line:
        keys.append("camera_line_group")
    leaks: list[dict[str, Any]] = []
    for key in keys:
        owners: dict[str, set[str]] = {}
        for item in assignments:
            value = getattr(item, key)
            if value:
                owners.setdefault(str(value), set()).add(str(item.split))
        leaks.extend(
            {"group_type": key, "group_value": value, "splits": sorted(splits)}
            for value, splits in owners.items() if len(splits) > 1
        )
    return leaks


def find_resource_lease_conflicts(leases: list[ResourceLease]) -> list[dict[str, str]]:
    active: dict[tuple[str, str, str], ResourceLease] = {}
    conflicts: list[dict[str, str]] = []
    for lease in leases:
        if lease.status != LeaseStatus.ACTIVE:
            continue
        key = (lease.worker_id, lease.resource_type, lease.resource_identifier)
        previous = active.get(key)
        if previous and previous.run_id != lease.run_id:
            conflicts.append({"lease_id": lease.lease_id, "conflicts_with": previous.lease_id, "resource": ":".join(key)})
        else:
            active[key] = lease
    return conflicts


def validate_resume_compatibility(previous: TrainingRun, resumed: TrainingRun) -> None:
    if resumed.resume_from_run_id != previous.run_id:
        raise ValueError("resume_from_run_id must identify the previous run")
    if resumed.run_id == previous.run_id or resumed.attempt <= previous.attempt:
        raise ValueError("resume must create a new run with a later attempt")
    if resumed.job_id != previous.job_id:
        raise ValueError("resume must remain attached to the same job")
    if resumed.dataset_manifest_sha256 != previous.dataset_manifest_sha256:
        raise ValueError("resume cannot change the frozen dataset manifest")


def required_evaluation_metrics(task_type: TaskType | str) -> set[str]:
    task = task_type.value if isinstance(task_type, Enum) else str(task_type)
    return {
        "detection": {"precision", "recall", "map50", "map50_95", "per_class_ap", "confusion_matrix"},
        "segmentation": {"iou", "dice", "pixel_precision", "pixel_recall", "per_class_iou"},
        "anomaly_detection": {
            "image_auroc", "image_auprc", "pixel_auroc", "pixel_auprc",
            "threshold_calibration", "specificity", "region_overlap", "independent_test",
        },
        "classification": {"accuracy", "precision", "recall", "f1", "confusion_matrix"},
    }.get(task, set())


def validate_relative_path(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    if not normalized or path.is_absolute() or ".." in path.parts or re.match(r"^[A-Za-z]:", normalized):
        raise ValueError("path must be a managed relative path")
    return path.as_posix()


def find_forbidden_config_keys(value: Any, prefix: str = "") -> list[str]:
    forbidden = {
        "api_key", "apikey", "token", "secret", "password", "command", "shell",
        "script_path", "dataset_path", "weights_path", "artifact_path", "output_directory",
        "environment_variables", "env",
    }
    found: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if str(key).lower() in forbidden:
                found.append(path)
            found.extend(find_forbidden_config_keys(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(find_forbidden_config_keys(item, f"{prefix}[{index}]"))
    elif isinstance(value, str) and (value.startswith(("/", "\\\\")) or re.match(r"^[A-Za-z]:[\\/]", value)):
        found.append(prefix or "<value>")
    return found
