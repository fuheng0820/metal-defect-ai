"""Public request contract for read-only agent analysis."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class AgentAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    record_id: str | None = Field(default=None, max_length=160)
    review_id: str | None = Field(default=None, max_length=160)
    case_id: str | None = Field(default=None, max_length=160)
    experiment_run_id: str | None = Field(default=None, max_length=160)
    include_system_status: bool = False

    @field_validator("query")
    @classmethod
    def reject_sensitive_query_content(cls, value: str) -> str:
        value = value.strip()
        forbidden = (
            re.search(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|tmp|var|Users|root|opt|srv|mnt)/)", value),
            re.search(r"(?:sk-[A-Za-z0-9_-]{12,}|api[_ -]?key\s*[:=]\s*\S+)", value, re.IGNORECASE),
            re.search(r"<\s*/?\s*(?:script|iframe|object|embed|html|body)\b", value, re.IGNORECASE),
            re.search(r"\b(?:result_json|result_v1_json|payload_json|snapshot_json|report_path)\b", value, re.IGNORECASE),
        )
        if any(forbidden):
            raise ValueError("query contains a forbidden path, secret, HTML, or raw database field")
        return value

    @field_validator("record_id", "review_id", "case_id", "experiment_run_id")
    @classmethod
    def validate_identifier(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or not re.fullmatch(r"[A-Za-z0-9_.:-]+", value):
            raise ValueError("entity IDs may contain only letters, digits, underscore, dot, colon, and hyphen")
        return value

    @model_validator(mode="after")
    def require_scope(self) -> "AgentAnalyzeRequest":
        if not any((self.record_id, self.review_id, self.case_id, self.experiment_run_id, self.include_system_status)):
            raise ValueError("at least one entity ID or include_system_status=true is required")
        return self


class AgentAnswerApiResponse(BaseModel):
    success: bool
    message: str
    data: "AgentAnswerV1"


from backend.app.schemas.agent_answer import AgentAnswerV1  # noqa: E402

AgentAnswerApiResponse.model_rebuild()
