"""Safe DeepSeek connectivity diagnostic; never prints credentials or payloads."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Awaitable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ai.agent import service
from backend.app.ai.agent.config import load_agent_config, provider_runtime_values
from backend.app.ai.agent.provider import (
    AgentProviderAuthenticationError,
    AgentProviderBillingError,
    AgentProviderConnectionError,
    AgentProviderConnectTimeout,
    AgentProviderDNSFailure,
    AgentProviderError,
    AgentProviderInvalidResponse,
    AgentProviderRateLimited,
    AgentProviderReadTimeout,
    AgentProviderSecurityError,
    AgentProviderServiceError,
    AgentProviderTLSError,
    ProviderRequest,
)
from backend.app.ai.agent.providers.openai_compatible import OpenAICompatibleProvider
from backend.app.schemas.agent_request import AgentAnalyzeRequest
from backend.app.services import record_service


DIAGNOSTIC_MODEL = "deepseek-v4-flash"


def _classification(exc: BaseException) -> str:
    if isinstance(exc, AgentProviderDNSFailure):
        return "dns_failure"
    if isinstance(exc, AgentProviderTLSError):
        return "tls_failure"
    if isinstance(exc, AgentProviderConnectTimeout):
        return "connect_timeout"
    if isinstance(exc, AgentProviderReadTimeout):
        return "read_timeout"
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return "total_timeout"
    if isinstance(exc, AgentProviderAuthenticationError):
        return "authentication_401"
    if isinstance(exc, AgentProviderBillingError):
        return "balance_402"
    if isinstance(exc, AgentProviderRateLimited):
        return "rate_limit_429"
    if isinstance(exc, AgentProviderInvalidResponse):
        return "invalid_json_or_response"
    if isinstance(exc, AgentProviderSecurityError):
        return "http_4xx_rejected"
    if isinstance(exc, AgentProviderConnectionError):
        return "connection_failure"
    if isinstance(exc, AgentProviderServiceError):
        return "http_5xx_or_service_failure"
    if isinstance(exc, AgentProviderError):
        return "provider_failure"
    return "diagnostic_failure"


async def _probe(awaitable: Awaitable[Any], *, timeout: float) -> tuple[dict[str, Any], bool]:
    started = time.perf_counter()
    try:
        await asyncio.wait_for(awaitable, timeout=timeout)
    except BaseException as exc:  # converted to a fixed safe classification; never printed
        return {
            "status_class": _classification(exc),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "model": DIAGNOSTIC_MODEL,
        }, False
    return {
        "status_class": "success_2xx",
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "model": DIAGNOSTIC_MODEL,
    }, True


def _agent_status(answer: Any) -> str:
    mapping = (
        ("provider_timeout", "read_or_total_timeout_fallback"),
        ("provider_rate_limited", "rate_limit_429_fallback"),
        ("provider_authentication_failed", "authentication_401_fallback"),
        ("provider_invalid_response", "invalid_json_or_response_fallback"),
        ("provider_service_error", "connection_billing_or_service_fallback"),
        ("provider_response_safety_rejected", "response_safety_fallback"),
    )
    if not answer.fallback_used:
        return "provider_success"
    for warning, status in mapping:
        if warning in answer.warnings:
            return status
    return "deterministic_fallback"


async def run() -> int:
    config = load_agent_config()
    base_url, api_key, _ = provider_runtime_values(config)
    if not base_url or not api_key:
        unavailable = {"status_class": "configuration_missing", "latency_ms": 0.0, "model": DIAGNOSTIC_MODEL}
        print(json.dumps({
            "model": DIAGNOSTIC_MODEL,
            "models": unavailable,
            "chat_completions": unavailable,
            "agent_record": {**unavailable, "fallback_triggered": True},
            "thinking_disabled": True,
        }, separators=(",", ":")))
        return 2

    provider = OpenAICompatibleProvider(
        base_url=base_url,
        api_key=api_key,
        timeout_seconds=config.timeout_seconds,
        connect_timeout_seconds=config.connect_timeout_seconds,
        read_timeout_seconds=config.read_timeout_seconds,
        verify_ssl=config.verify_ssl,
    )
    models, models_ok = await _probe(provider.fetch_models(), timeout=config.timeout_seconds)
    chat_request = ProviderRequest(
        query="connectivity",
        system_prompt=(
            'Output exactly one valid JSON object and nothing else. '
            'Example JSON: {"status":"ok"}.'
        ),
        prompt_payload={"instruction": "Return JSON only", "required_output": {"status": "ok"}},
        model=DIAGNOSTIC_MODEL,
        max_output_tokens=128,
        temperature=0,
        response_format="json_object",
        max_response_bytes=16384,
    )
    chat, chat_ok = await _probe(provider.generate_answer(chat_request), timeout=config.timeout_seconds)

    agent_result: dict[str, Any]
    records = record_service.search_records(page=1, page_size=1)["items"]
    if chat_ok and records:
        agent_config = config.model_copy(update={"model": DIAGNOSTIC_MODEL})
        started = time.perf_counter()
        answer = await service.analyze(
            AgentAnalyzeRequest(query="总结当前检测记录。", record_id=records[0]["record_id"]),
            provider_override=provider,
            config_override=agent_config,
        )
        agent_result = {
            "status_class": _agent_status(answer),
            "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            "model": DIAGNOSTIC_MODEL,
            "fallback_triggered": answer.fallback_used,
        }
    else:
        agent_result = {
            "status_class": "not_run_after_chat_failure" if not chat_ok else "record_unavailable",
            "latency_ms": 0.0,
            "model": DIAGNOSTIC_MODEL,
            "fallback_triggered": True,
        }

    print(json.dumps({
        "model": DIAGNOSTIC_MODEL,
        "models": models,
        "chat_completions": chat,
        "agent_record": agent_result,
        "thinking_disabled": True,
    }, ensure_ascii=False, separators=(",", ":")))
    return 0 if models_ok and chat_ok and not agent_result["fallback_triggered"] else 1


def main() -> int:
    if len(sys.argv) != 1:
        print(json.dumps({
            "model": DIAGNOSTIC_MODEL,
            "status_class": "command_line_arguments_not_supported",
        }, separators=(",", ":")))
        return 2
    try:
        return asyncio.run(run())
    except BaseException:
        print(json.dumps({
            "model": DIAGNOSTIC_MODEL,
            "status_class": "safe_diagnostic_failed",
        }, separators=(",", ":")))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
