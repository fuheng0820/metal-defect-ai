"""Safe agent configuration loading; secrets are environment-only."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.utils.paths import PROJECT_ROOT


CONFIG_PATH = PROJECT_ROOT / "configs" / "agent_config.yaml"


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["disabled", "optional", "required"] = "optional"
    provider: Literal["openai_compatible"] = "openai_compatible"
    base_url: str = Field(default="", max_length=2000)
    model: str = Field(default="none", min_length=1, max_length=200)
    timeout_seconds: float = Field(default=60, ge=0.1, le=180)
    connect_timeout_seconds: float = Field(default=10, ge=0.1, le=60)
    read_timeout_seconds: float = Field(default=60, ge=0.1, le=180)
    max_context_chars: int = Field(default=24000, ge=4000, le=200000)
    max_output_tokens: int = Field(default=1800, ge=128, le=16000)
    temperature: float = Field(default=0.1, ge=0, le=1)
    response_format: Literal["json_object"] = "json_object"
    verify_ssl: bool = True
    allow_external_provider: bool = False
    fallback_enabled: bool = True
    max_concurrency: int = Field(default=2, ge=1, le=16)
    max_retries: Literal[0] = 0
    max_response_bytes: int = Field(default=131072, ge=4096, le=1048576)
    max_evidence_refs: int = Field(default=250, ge=1, le=500)
    log_prompt_metadata: bool = True
    retain_full_prompt: Literal[False] = False
    retain_full_response: Literal[False] = False
    evidence_required: Literal[True] = True
    minimum_evidence_coverage: float = Field(default=0.8, ge=0, le=1)
    system_prompt_version: Literal["materialinspect-readonly-v2.1"] = "materialinspect-readonly-v2.1"
    base_url_env: str = Field(default="MATERIALINSPECT_AGENT_BASE_URL", pattern=r"^[A-Z][A-Z0-9_]{2,100}$")
    api_key_env: str = Field(default="MATERIALINSPECT_AGENT_API_KEY", pattern=r"^[A-Z][A-Z0-9_]{2,100}$")
    model_env: str = Field(default="MATERIALINSPECT_AGENT_MODEL", pattern=r"^[A-Z][A-Z0-9_]{2,100}$")

    @model_validator(mode="after")
    def enforce_provider_boundary(self) -> "AgentConfig":
        if self.mode == "required" and self.fallback_enabled:
            raise ValueError("required mode must set fallback_enabled=false")
        return self


@lru_cache(maxsize=1)
def load_agent_config() -> AgentConfig:
    return load_agent_config_from(CONFIG_PATH)


def load_agent_config_from(path: str | Path) -> AgentConfig:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError("agent configuration is unavailable") from exc
    if not isinstance(raw, dict):
        raise RuntimeError("agent configuration must be an object")
    return AgentConfig.model_validate(raw)


def provider_runtime_values(config: AgentConfig) -> tuple[str, str, str]:
    """Return base URL, key, and model without logging or persisting them."""
    return (
        os.getenv("DEEPSEEK_BASE_URL", "").strip()
        or os.getenv(config.base_url_env, "").strip()
        or config.base_url.strip(),
        os.getenv("DEEPSEEK_API_KEY", "").strip() or os.getenv(config.api_key_env, "").strip(),
        os.getenv("DEEPSEEK_MODEL", "").strip()
        or os.getenv(config.model_env, "").strip()
        or config.model,
    )
