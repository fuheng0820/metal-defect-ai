"""Strict, read-only input contract for a future evidence-grounded AI agent."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.schemas.inspection_result import InspectionResultV1


EvidenceType = Literal[
    "direct_field", "derived_summary", "human_review", "artifact",
    "audit_event", "system_status", "experimental_result",
]
SourceEntity = Literal[
    "inspection_result", "review_task", "review_conclusion", "case_candidate",
    "formal_case", "case_event", "report", "patchcore_experiment_model",
    "patchcore_experiment_run", "system_health", "operation_log",
]
EvidenceConfidenceLevel = Literal["high", "medium", "low", "unknown"]


class AgentContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=("model_dump",))


class EvidenceConfidence(AgentContractModel):
    """Provenance strength, never a probability or statistical confidence."""

    level: EvidenceConfidenceLevel = "unknown"
    basis: Literal["direct_field", "derived_summary", "human_review", "system_observation", "unknown"] = "unknown"
    is_probability: Literal[False] = False
    note: str | None = Field(default=None, max_length=500)


class EvidenceRef(AgentContractModel):
    evidence_id: str = Field(pattern=r"^EV_[A-Za-z0-9_.:-]{3,120}$")
    evidence_type: EvidenceType
    source_entity: SourceEntity
    source_id: str = Field(min_length=1, max_length=160)
    field_path: str = Field(pattern=r"^\$([.\[][A-Za-z0-9_\-\]\[.]+)?$", max_length=500)
    display_label: str = Field(min_length=1, max_length=200)
    value_summary: str = Field(min_length=1, max_length=1000)
    artifact_url: str | None = Field(default=None, max_length=2000)
    created_at: datetime | None = None
    confidence: EvidenceConfidence = Field(default_factory=EvidenceConfidence)
    limitations: list[str] = Field(default_factory=list, max_length=50)
    sensitive: Literal[False] = False
    available: bool = True

    @field_validator("artifact_url")
    @classmethod
    def validate_artifact_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not _is_public_url(value):
            raise ValueError("artifact_url must be a public URL, never a server filesystem path")
        return value

    @model_validator(mode="after")
    def reject_private_value_summary(self) -> "EvidenceRef":
        path_tokens = {token.lower() for token in re.findall(r"[A-Za-z0-9_]+", self.field_path)}
        forbidden_tokens = _RAW_FIELDS | _PRIVATE_PATH_FIELDS
        if path_tokens & forbidden_tokens:
            raise ValueError("field_path cannot reference a raw JSON or private path field")
        _assert_public_value(
            {
                "source_id": self.source_id,
                "display_label": self.display_label,
                "value_summary": self.value_summary,
                "limitations": self.limitations,
            },
            "evidence_ref",
        )
        return self


class EvidenceBackedSummary(AgentContractModel):
    evidence_ids: list[str] = Field(min_length=1, max_length=200)
    limitations: list[str] = Field(default_factory=list, max_length=100)


class ConfidenceSummaryV1(EvidenceBackedSummary):
    status: Literal["reliable", "caution", "review_required", "blocked", "unknown"]
    decision: Literal["allow", "allow_with_warning", "review", "block", "unknown"]
    score: float | None = Field(default=None, ge=0, le=100)
    assessment_source: Literal["persisted", "runtime_derived", "unknown"] = "unknown"
    review_priority: Literal["low", "medium", "high", "urgent"] | None = None
    reason_codes: list[str] = Field(default_factory=list, max_length=100)
    provisional: bool = True
    score_semantics: Literal["uncalibrated_engineering_rule_not_probability"] = "uncalibrated_engineering_rule_not_probability"


class RiskSummaryV1(EvidenceBackedSummary):
    score: float | None = Field(default=None, ge=0, le=1)
    level: str | None = Field(default=None, max_length=100)
    review_required: bool = False
    provisional: bool = True
    factor_labels: list[str] = Field(default_factory=list, max_length=100)
    score_semantics: Literal["heuristic_review_priority_not_product_acceptance"] = "heuristic_review_priority_not_product_acceptance"


class ReviewSummaryV1(EvidenceBackedSummary):
    review_id: str
    record_id: str
    status: Literal["pending", "in_review", "completed", "cancelled"]
    priority: Literal["low", "medium", "high", "urgent"]
    source: Literal["confidence", "risk", "manual", "combined"]
    record_decision: Literal["confirmed", "corrected", "unresolved", "rejected"] | None = None
    defect_decision_counts: dict[str, int] = Field(default_factory=dict)
    reviewed_at: datetime | None = None
    human_authored: bool = False


class CaseSummaryV1(EvidenceBackedSummary):
    case_id: str
    record_id: str
    review_id: str
    candidate_id: str
    case_version: int = Field(ge=1)
    status: Literal["draft", "published", "archived"]
    case_type: str
    evidence_status: Literal["sufficient", "partial", "insufficient", "unknown"]
    training_relevance: Literal["recommended", "conditional", "not_recommended", "unknown"]
    final_class_summary: dict[str, Any] = Field(default_factory=dict)
    authoritative_standard: Literal[False] = False


class PatchCoreSummaryV1(EvidenceBackedSummary):
    run_id: str
    model_id: str
    status: Literal["running", "succeeded", "failed"]
    anomaly_score: float | None = Field(default=None, ge=0)
    threshold: float | None = Field(default=None, ge=0)
    is_above_threshold: bool | None = None
    provisional: bool = True
    model_validated: bool = False
    model_active: bool = False
    source_dataset: str | None = None
    target_domain_match: Literal["matched", "mismatched", "unknown"] = "unknown"
    score_semantics: Literal["raw_patch_distance_not_probability_or_unknown_defect_label"] = "raw_patch_distance_not_probability_or_unknown_defect_label"


class ReportSummaryV1(EvidenceBackedSummary):
    report_id: str | None = None
    record_id: str
    available: bool
    artifact_url: str | None = None
    created_at: datetime | None = None
    report_kind: Literal["html", "pdf", "unknown"] = "unknown"

    @field_validator("artifact_url")
    @classmethod
    def validate_report_url(cls, value: str | None) -> str | None:
        if value is not None and not _is_public_url(value):
            raise ValueError("report artifact must use a public URL")
        return value


class SystemStatusV1(EvidenceBackedSummary):
    status: Literal["ok", "degraded", "unavailable", "unknown"]
    database_available: bool | None = None
    active_detector_id: str | None = None
    detector_available: bool | None = None
    segmenter_available: bool | None = None
    active_patchcore_id: str | None = None
    observed_at: datetime


class DataFreshnessV1(AgentContractModel):
    assembled_at: datetime
    source_observed_at: dict[str, datetime | None] = Field(default_factory=dict)
    stale: bool = False
    notes: list[str] = Field(default_factory=list, max_length=100)


class AccessScopeV1(AgentContractModel):
    mode: Literal["read_only"] = "read_only"
    database_write: Literal[False] = False
    external_side_effects: Literal[False] = False
    llm_enabled: Literal[False] = False
    allowed_sources: list[SourceEntity] = Field(default_factory=list, max_length=50)
    denied_raw_fields: list[str] = Field(
        default_factory=lambda: [
            "result_json", "result_v1_json", "payload_json", "snapshot_json",
            "report_path", "artifact_path", "weights_path", "source_path",
            "image_path", "dataset_path", "operation_logs.detail",
        ]
    )


class AgentContextV1(AgentContractModel):
    context_version: Literal["1.0"] = "1.0"
    request_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=4000)
    selected_record_id: str | None = Field(default=None, max_length=160)
    selected_review_id: str | None = Field(default=None, max_length=160)
    selected_case_id: str | None = Field(default=None, max_length=160)
    selected_experiment_run_id: str | None = Field(default=None, max_length=160)
    inspection_result: InspectionResultV1 | None = None
    confidence_summary: ConfidenceSummaryV1 | None = None
    risk_summary: RiskSummaryV1 | None = None
    review_summary: ReviewSummaryV1 | None = None
    case_summary: CaseSummaryV1 | None = None
    patchcore_summary: PatchCoreSummaryV1 | None = None
    report_summary: ReportSummaryV1 | None = None
    system_status: SystemStatusV1 | None = None
    evidence_refs: list[EvidenceRef] = Field(default_factory=list, max_length=1000)
    warnings: list[str] = Field(default_factory=list, max_length=200)
    data_freshness: DataFreshnessV1
    access_scope: AccessScopeV1 = Field(default_factory=AccessScopeV1)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def enforce_evidence_and_privacy(self) -> "AgentContextV1":
        evidence_ids = [item.evidence_id for item in self.evidence_refs]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("evidence_id values must be unique")
        evidence_set = set(evidence_ids)
        summaries = (
            self.confidence_summary, self.risk_summary, self.review_summary,
            self.case_summary, self.patchcore_summary, self.report_summary,
            self.system_status,
        )
        for summary in summaries:
            if summary is not None and not set(summary.evidence_ids).issubset(evidence_set):
                raise ValueError("every summary evidence_id must resolve to evidence_refs")
            if summary is not None:
                _assert_public_value(summary.model_dump(mode="json"), summary.__class__.__name__)
        if self.inspection_result is not None:
            if not self.selected_record_id or self.inspection_result.record_id != self.selected_record_id:
                raise ValueError("inspection_result.record_id must match selected_record_id")
            if not any(item.source_entity == "inspection_result" and item.source_id == self.selected_record_id for item in self.evidence_refs):
                raise ValueError("inspection_result requires at least one matching EvidenceRef")
            _assert_public_inspection(self.inspection_result)
        if self.review_summary is not None and self.review_summary.review_id != self.selected_review_id:
            raise ValueError("review_summary.review_id must match selected_review_id")
        if self.case_summary is not None and self.case_summary.case_id != self.selected_case_id:
            raise ValueError("case_summary.case_id must match selected_case_id")
        if self.patchcore_summary is not None and self.patchcore_summary.run_id != self.selected_experiment_run_id:
            raise ValueError("patchcore_summary.run_id must match selected_experiment_run_id")
        _assert_public_value(self.query, "query")
        _assert_public_value(self.warnings, "warnings")
        _assert_public_value(self.data_freshness.model_dump(mode="json"), "data_freshness")
        _assert_public_value(self.extensions, "extensions")
        return self


_ABSOLUTE_PATH = re.compile(r"(?:^|\s)(?:[A-Za-z]:[\\/]|\\\\|/(?:home|tmp|var|Users|root|opt|srv|mnt)/)")
_PRIVATE_PREFIXES = ("\\\\", "/home/", "/tmp/", "/var/", "/Users/")
_RAW_FIELDS = {"result_json", "result_v1_json", "payload_json", "snapshot_json", "metadata_json", "metrics_json"}
_PRIVATE_PATH_FIELDS = {
    "path", "source_path", "weights_path", "artifact_path", "report_path",
    "image_path", "dataset_path", "dataset_root", "directory", "temp_path",
}


def _assert_public_inspection(result: InspectionResultV1) -> None:
    if result.image.source_path is not None:
        raise ValueError("inspection_result.image.source_path must be removed")
    for run in result.model_runs.model_dump().values():
        if run.get("weights_path") is not None:
            raise ValueError("inspection_result model weights_path must be removed")
    for artifact in result.artifacts.model_dump().values():
        if isinstance(artifact, dict) and artifact.get("path") is not None:
            raise ValueError("inspection_result artifact paths must be removed")
    _assert_public_value(result.model_dump(mode="json"), "inspection_result")


def _assert_public_value(value: Any, location: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            if lowered in _RAW_FIELDS:
                raise ValueError(f"raw database field is forbidden at {location}.{key}")
            if lowered in _PRIVATE_PATH_FIELDS and item not in (None, ""):
                raise ValueError(f"private path field is forbidden at {location}.{key}")
            _assert_public_value(item, f"{location}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_public_value(item, f"{location}[{index}]")
        return
    if isinstance(value, str):
        stripped = value.strip()
        if _is_public_url(stripped):
            return
        if _ABSOLUTE_PATH.search(value) or stripped.startswith(_PRIVATE_PREFIXES):
            raise ValueError(f"server absolute path is forbidden at {location}")


def _is_public_url(value: str) -> bool:
    if _ABSOLUTE_PATH.search(value) or value.startswith(_PRIVATE_PREFIXES):
        return False
    return value.startswith(("/storage/", "/api/", "http://", "https://"))
