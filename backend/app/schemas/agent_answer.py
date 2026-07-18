"""Evidence-constrained structured output for the read-only analysis agent."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.app.schemas.agent_context import EvidenceRef


ClaimType = Literal["factual", "derived", "advisory", "unavailable", "conflicting"]
ClaimSeverity = Literal["info", "low", "medium", "high", "critical"]
ActionType = Literal[
    "inspect_image",
    "verify_metadata",
    "repeat_acquisition",
    "request_human_review",
    "consult_process_engineer",
    "compare_case",
    "no_action_available",
]


class AgentAnswerModel(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=("model_dump",))


class AgentClaimV1(AgentAnswerModel):
    claim_id: str = Field(pattern=r"^CLM_[A-Za-z0-9_.:-]{3,120}$")
    text: str = Field(min_length=1, max_length=2000)
    claim_type: ClaimType
    evidence_ids: list[str] = Field(default_factory=list, max_length=100)
    limitations: list[str] = Field(default_factory=list, max_length=50)
    requires_human_review: bool = False
    topic: str = Field(min_length=1, max_length=100)
    severity: ClaimSeverity | None = None

    @model_validator(mode="after")
    def enforce_claim_evidence(self) -> "AgentClaimV1":
        if self.claim_type in {"factual", "derived"} and not self.evidence_ids:
            raise ValueError("factual and derived claims require evidence")
        if self.claim_type == "conflicting" and len(set(self.evidence_ids)) < 2:
            raise ValueError("conflicting claims require at least two evidence refs")
        if self.claim_type in {"derived", "advisory", "unavailable", "conflicting"} and not self.limitations:
            raise ValueError(f"{self.claim_type} claims require explicit limitations")
        _assert_safe_text(self.text, "claim.text")
        _assert_safe_text(self.topic, "claim.topic")
        for value in self.limitations:
            _assert_safe_text(value, "claim.limitations")
        return self


class RecommendedActionV1(AgentAnswerModel):
    action_id: str = Field(pattern=r"^ACT_[A-Za-z0-9_.:-]{3,120}$")
    text: str = Field(min_length=1, max_length=1000)
    priority: Literal["low", "medium", "high", "urgent"]
    evidence_ids: list[str] = Field(min_length=1, max_length=100)
    action_type: ActionType
    requires_human_confirmation: Literal[True] = True
    limitations: list[str] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def enforce_safe_action(self) -> "RecommendedActionV1":
        _assert_safe_text(self.text, "action.text")
        for value in self.limitations:
            _assert_safe_text(value, "action.limitations")
        return self


class AgentAnswerV1(AgentAnswerModel):
    answer_version: Literal["1.0"] = "1.0"
    request_id: str = Field(min_length=1, max_length=128)
    status: Literal["completed", "partial", "unavailable", "refused", "failed"]
    summary: str = Field(min_length=1, max_length=2000)
    claims: list[AgentClaimV1] = Field(default_factory=list, max_length=100)
    recommended_actions: list[RecommendedActionV1] = Field(default_factory=list, max_length=20)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list, max_length=500)
    limitations: list[str] = Field(default_factory=list, max_length=100)
    requires_human_review: bool = False
    provider: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=200)
    prompt_version: str = Field(min_length=1, max_length=100)
    evidence_coverage: float = Field(ge=0, le=1)
    generated_at: datetime
    latency_ms: float = Field(ge=0)
    fallback_used: bool
    warnings: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("summary")
    @classmethod
    def validate_summary(cls, value: str) -> str:
        _assert_safe_text(value, "answer.summary")
        return value

    @field_validator("request_id", "provider", "model", "prompt_version")
    @classmethod
    def validate_metadata_text(cls, value: str) -> str:
        _assert_safe_text(value, "answer metadata")
        return value

    @model_validator(mode="after")
    def validate_evidence_graph(self) -> "AgentAnswerV1":
        evidence_ids = [item.evidence_id for item in self.evidence_refs]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError("answer evidence refs must be unique")
        available = set(evidence_ids)
        for item in [*self.claims, *self.recommended_actions]:
            if not set(item.evidence_ids).issubset(available):
                raise ValueError("claim/action references evidence absent from answer")
        for value in [*self.limitations, *self.warnings]:
            _assert_safe_text(value, "answer metadata")
        return self


_ABSOLUTE_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|tmp|var|Users|root|opt|srv|mnt)/)")
_API_KEY = re.compile(r"(?:sk-[A-Za-z0-9_-]{12,}|api[_ -]?key\s*[:=]\s*\S+)", re.IGNORECASE)
_HTML = re.compile(r"<\s*/?\s*(?:script|iframe|object|embed|html|body)\b", re.IGNORECASE)


def _assert_safe_text(value: str, location: str) -> None:
    if _ABSOLUTE_PATH.search(value):
        raise ValueError(f"absolute path is forbidden in {location}")
    if _API_KEY.search(value):
        raise ValueError(f"API key material is forbidden in {location}")
    if _HTML.search(value):
        raise ValueError(f"HTML/script is forbidden in {location}")
