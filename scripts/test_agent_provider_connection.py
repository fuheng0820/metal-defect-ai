"""Safe live-provider check. Never accepts or prints credentials or raw payloads."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

from pydantic import ValidationError


from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ai.agent import service
from backend.app.ai.agent.config import load_agent_config
from backend.app.ai.agent.provider import AgentProviderServiceError, ProviderRequest
from backend.app.schemas.agent_answer import AgentAnswerV1
from backend.app.schemas.agent_request import AgentAnalyzeRequest
from backend.app.services import patchcore_experiment_service, record_service


ENV_NAMES = (
    "MATERIALINSPECT_AGENT_API_KEY",
    "MATERIALINSPECT_AGENT_BASE_URL",
    "MATERIALINSPECT_AGENT_MODEL",
)


class IsolatedFailureProvider:
    name = "isolated_failure_test"

    async def generate_answer(self, request: ProviderRequest) -> dict[str, Any]:
        raise AgentProviderServiceError("isolated fallback test")


def environment_presence() -> dict[str, bool]:
    return {
        "api_key_configured": ENV_NAMES[0] in os.environ,
        "base_url_configured": ENV_NAMES[1] in os.environ,
        "model_configured": ENV_NAMES[2] in os.environ,
    }


def validate_answer(answer: AgentAnswerV1) -> dict[str, Any]:
    try:
        AgentAnswerV1.model_validate(answer.model_dump(mode="json"))
        schema_valid = True
    except ValidationError:
        schema_valid = False
    evidence_ids = {item.evidence_id for item in answer.evidence_refs}
    references_valid = all(
        set(item.evidence_ids).issubset(evidence_ids)
        for item in [*answer.claims, *answer.recommended_actions]
    )
    final_semantics_valid = all(service._unsafe_reason(item.text, action=False) is None for item in answer.claims)
    diagnostics = service.last_provider_response_diagnostics()
    return {
        "provider_reachable": not answer.fallback_used,
        "model": answer.model,
        "http_status_class": status_class(answer),
        "agent_answer_v1_valid": schema_valid,
        "evidence_references_valid": references_valid,
        "semantic_filter_valid": (
            diagnostics["semantic_filter_valid"] if diagnostics else final_semantics_valid
        ),
        "evidence_coverage": answer.evidence_coverage,
        "provider_evidence_coverage": diagnostics["evidence_coverage"] if diagnostics else None,
        "provider_schema_valid": diagnostics["schema_valid"] if diagnostics else None,
        "fallback_triggered": answer.fallback_used,
        "latency_ms": answer.latency_ms,
        "response_diagnostics": diagnostics,
    }


def status_class(answer: AgentAnswerV1) -> str:
    if not answer.fallback_used:
        return "provider_success"
    mapping = (
        ("provider_not_configured", "configuration_missing_fallback"),
        ("provider_external_not_allowed", "external_provider_disabled_fallback"),
        ("provider_timeout", "timeout_fallback"),
        ("provider_rate_limited", "rate_limit_fallback"),
        ("provider_authentication_failed", "authentication_fallback"),
        ("provider_invalid_response", "invalid_response_fallback"),
        ("provider_response_safety_rejected", "safety_rejection_fallback"),
        ("provider_service_error", "service_error_fallback"),
    )
    for warning, label in mapping:
        if warning in answer.warnings:
            return label
    return "deterministic_fallback"


async def run() -> int:
    presence = environment_presence()
    config = load_agent_config()
    records = record_service.search_records(page=1, page_size=1)["items"]
    runs = patchcore_experiment_service.list_runs(limit=1)["items"]
    if not records or not runs:
        print(json.dumps({**presence, "connection_test": "not_run", "reason": "required_context_missing"}))
        return 2

    requests = {
        "record": AgentAnalyzeRequest(
            query="总结这条检测记录，并说明哪些内容需要人工确认。",
            record_id=records[0]["record_id"],
        ),
        "experiment": AgentAnalyzeRequest(
            query="这个PatchCore实验结果代表什么，能否用于生产？",
            experiment_run_id=runs[0]["run_id"],
        ),
        "system": AgentAnalyzeRequest(query="当前系统是否适合比赛演示？", include_system_status=True),
    }
    results: dict[str, Any] = {}
    for name, request in requests.items():
        answer = await service.analyze(request, config_override=config)
        results[name] = validate_answer(answer)

    runtime = service.provider_status(config)
    fallback_answer = await service.analyze(
        requests["record"],
        provider_override=IsolatedFailureProvider(),
        config_override=config.model_copy(update={"mode": "optional", "fallback_enabled": True}),
    )
    fallback = validate_answer(fallback_answer)
    output = {
        **presence,
        "provider_type": runtime["provider_name"],
        "configured": runtime["configured"],
        "reachable": runtime["reachable"],
        "model": runtime["model"],
        "contexts": results,
        "isolated_fallback": fallback,
    }
    print(json.dumps(output, ensure_ascii=False, separators=(",", ":")))
    return 0


def main() -> int:
    if len(sys.argv) != 1:
        print(json.dumps({"connection_test": "not_run", "reason": "command_line_arguments_not_supported"}))
        return 2
    try:
        return asyncio.run(run())
    except Exception:
        print(json.dumps({
            **environment_presence(),
            "connection_test": "failed",
            "reason": "safe_provider_check_failed",
        }))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
