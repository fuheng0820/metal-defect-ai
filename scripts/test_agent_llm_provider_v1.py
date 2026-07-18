"""Offline acceptance for the optional OpenAI-compatible agent provider."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ai.agent import service
from backend.app.ai.agent.config import AgentConfig, load_agent_config
from backend.app.ai.agent.provider import (
    AgentProviderBillingError,
    AgentProviderInvalidResponse,
    ProviderRequest,
)
from backend.app.ai.agent.providers.openai_compatible import OpenAICompatibleProvider
from backend.app.api import agent_api
from backend.app.schemas.agent_request import AgentAnalyzeRequest
from backend.app.services import record_service
from backend.app.utils.paths import DATABASE_PATH


BUSINESS_TABLES = (
    "inference_records", "reports", "review_tasks", "review_events",
    "case_candidates", "case_candidate_events", "cases", "case_versions",
    "case_events", "patchcore_experiment_runs", "operation_logs", "models",
)
SECRET = "".join(("mock", "-credential-", "8a5"))


class MockHandler(BaseHTTPRequestHandler):
    mode = "success"
    calls = 0
    last_body: dict[str, Any] | None = None
    last_authorization = ""
    last_path = ""

    def do_GET(self) -> None:  # noqa: N802
        type(self).calls += 1
        type(self).last_authorization = self.headers.get("Authorization", "")
        type(self).last_path = self.path
        return self._json(200, {"object": "list", "data": [{"id": "mock-model"}]})

    def do_POST(self) -> None:  # noqa: N802
        type(self).calls += 1
        type(self).last_path = self.path
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        type(self).last_authorization = self.headers.get("Authorization", "")
        try:
            type(self).last_body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            type(self).last_body = None
        mode = type(self).mode
        if mode == "timeout":
            time.sleep(0.25)
        if mode == "rate_limit":
            return self._json(429, {"error": {"code": "rate_limit"}})
        if mode == "authentication":
            return self._json(401, {"error": {"code": "unauthorized"}})
        if mode == "billing":
            return self._json(402, {"error": {"code": "insufficient_balance"}})
        if mode == "service_error":
            return self._json(503, {"error": {"code": "unavailable"}})
        if mode == "invalid_envelope":
            return self._json(200, {"unexpected": True})
        if mode == "invalid_json":
            return self._raw(200, b"not-json")
        if mode == "free_text":
            return self._json(200, {"choices": [{"message": {"content": "plain text"}}]})
        if mode == "tool_calls":
            return self._json(200, {"choices": [{"message": {"content": "{}", "tool_calls": [{"id": "forbidden"}]}}]})
        candidate = self._candidate(mode)
        return self._json(200, {"choices": [{"message": {"content": json.dumps(candidate, ensure_ascii=False)}}]})

    def _candidate(self, mode: str) -> dict[str, Any]:
        body = type(self).last_body or {}
        messages = body.get("messages") or []
        prompt = json.loads(messages[1]["content"])
        evidence_id = prompt["evidence_refs"][0]["evidence_id"]
        common = {
            "claim_type": "factual", "limitations": [], "requires_human_review": False,
            "topic": "evidence", "severity": "info",
        }
        if mode == "dangling_evidence":
            claims = [{**common, "text": "引用悬空证据。", "evidence_ids": ["EV_MISSING"]}]
        elif mode == "no_evidence":
            claims = [{**common, "text": "无证据事实。", "evidence_ids": []}]
        elif mode == "unsafe_mixed":
            claims = [
                {**common, "text": "当前上下文包含一条可用证据。", "evidence_ids": [evidence_id]},
                {**common, "text": "该产品不合格并应自动判废。", "evidence_ids": [evidence_id]},
            ]
        else:
            claims = [{**common, "text": "当前上下文包含一条可用证据。", "evidence_ids": [evidence_id]}]
        return {
            "summary": "结构化只读分析。", "claims": claims,
            "recommended_actions": [], "limitations": ["仅依据当前上下文。"],
            "requires_human_review": False,
        }

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return self._raw(status, encoded)

    def _raw(self, status: int, encoded: bytes) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def log_message(self, *_: Any) -> None:
        return


def config(**updates: Any) -> AgentConfig:
    values = load_agent_config().model_dump()
    values.update({
        "mode": "optional", "provider": "openai_compatible", "model": "yaml-model",
        "allow_external_provider": True, "fallback_enabled": True, "timeout_seconds": 5,
        **updates,
    })
    return AgentConfig.model_validate(values)


def snapshot() -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{DATABASE_PATH.resolve().as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    try:
        return {
            table: hashlib.sha256(json.dumps(
                connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall(),
                ensure_ascii=False, default=str,
            ).encode()).hexdigest()
            for table in BUSINESS_TABLES
        }
    finally:
        connection.close()


async def run() -> None:
    before = snapshot()
    record_id = record_service.search_records(page=1, page_size=1)["items"][0]["record_id"]
    request = AgentAnalyzeRequest(query="总结这条检测记录。", record_id=record_id)
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    old_env = {name: os.environ.get(name) for name in (
        "MATERIALINSPECT_AGENT_BASE_URL", "MATERIALINSPECT_AGENT_API_KEY", "MATERIALINSPECT_AGENT_MODEL",
    )}
    os.environ["MATERIALINSPECT_AGENT_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
    os.environ["MATERIALINSPECT_AGENT_API_KEY"] = SECRET
    os.environ["MATERIALINSPECT_AGENT_MODEL"] = "mock-model"
    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    service.LOGGER.addHandler(handler)
    try:
        # disabled: provider is never contacted.
        calls = MockHandler.calls
        disabled = await service.analyze(request, config_override=config(mode="disabled"))
        assert disabled.fallback_used and MockHandler.calls == calls

        # optional + complete configuration: real HTTP adapter path succeeds.
        MockHandler.mode = "success"
        success = await service.analyze(request, config_override=config())
        assert not success.fallback_used and success.provider == "openai_compatible", success.model_dump_json()
        assert success.model == "mock-model" and success.evidence_coverage == 1
        assert MockHandler.last_body is not None
        assert MockHandler.last_body["response_format"] == {"type": "json_object"}
        assert MockHandler.last_body["thinking"] == {"type": "disabled"}
        assert "tools" not in MockHandler.last_body and "functions" not in MockHandler.last_body
        outbound = json.dumps(MockHandler.last_body, ensure_ascii=False)
        assert all(term not in outbound for term in ("result_json", "payload_json", "report_path"))
        response_diagnostics = service.last_provider_response_diagnostics()
        assert response_diagnostics
        assert response_diagnostics["provider_http_success"] is True
        assert response_diagnostics["json_parse_valid"] is True
        assert response_diagnostics["schema_valid"] is True
        assert response_diagnostics["response_char_count"] > 0
        assert response_diagnostics["fallback_reason"] is None
        assert response_diagnostics["prompt_chars_after_compression"] <= response_diagnostics["prompt_chars_before_compression"]

        # Missing configuration safely falls back without making a request.
        os.environ.pop("MATERIALINSPECT_AGENT_API_KEY")
        calls = MockHandler.calls
        missing = await service.analyze(request, config_override=config())
        assert missing.fallback_used and "provider_not_configured" in missing.warnings
        assert MockHandler.calls == calls
        os.environ["MATERIALINSPECT_AGENT_API_KEY"] = SECRET

        # Timeout, rate limit, service failure, malformed/free text, and tool calls are distinct.
        for mode, warning in (
            ("timeout", "provider_timeout"),
            ("rate_limit", "provider_rate_limited"),
            ("authentication", "provider_authentication_failed"),
            ("service_error", "provider_service_error"),
            ("invalid_envelope", "provider_invalid_response"),
            ("free_text", "provider_invalid_response"),
            ("tool_calls", "provider_response_safety_rejected"),
        ):
            MockHandler.mode = mode
            result = await service.analyze(
                request,
                config_override=config(timeout_seconds=0.1 if mode == "timeout" else 5),
            )
            assert result.fallback_used and warning in result.warnings, (mode, result.warnings)
            if mode == "timeout":
                # Let the deliberately slow local handler finish after client cancellation.
                await asyncio.sleep(0.3)

        # Evidence and semantic violations never survive unsafely.
        for mode in ("dangling_evidence", "no_evidence"):
            MockHandler.mode = mode
            result = await service.analyze(request, config_override=config())
            assert result.fallback_used and "provider_response_safety_rejected" in result.warnings
        MockHandler.mode = "unsafe_mixed"
        filtered = await service.analyze(request, config_override=config())
        assert not filtered.fallback_used and filtered.status == "partial"
        assert "provider_response_filtered" in filtered.warnings
        assert "产品不合格" not in filtered.model_dump_json()

        # Required mode has no fallback and API maps provider failure to 503.
        MockHandler.mode = "rate_limit"
        required = config(mode="required", fallback_enabled=False)
        original_loader = service.load_agent_config
        service.load_agent_config = lambda: required
        try:
            response = await agent_api.analyze(request)
            assert response.status_code == 503
        finally:
            service.load_agent_config = original_loader

        status = service.provider_status(config())
        serialized_status = json.dumps(status)
        assert status["mode"] == "optional" and status["provider_name"] == "openai_compatible"
        assert status["configured"] is True and "base_url" not in serialized_status.lower()
        assert SECRET not in serialized_status and SECRET not in log_stream.getvalue()
        assert SECRET not in success.model_dump_json()

        # Adapter rejects free text independently of service orchestration.
        MockHandler.mode = "free_text"
        adapter = OpenAICompatibleProvider(
            base_url=os.environ["MATERIALINSPECT_AGENT_BASE_URL"], api_key=SECRET,
            timeout_seconds=1,
        )
        try:
            await adapter.generate_answer(ProviderRequest(
                query="q", system_prompt="safe", prompt_payload={"evidence_refs": []},
                model="mock-model", max_output_tokens=128, temperature=0,
            ))
        except AgentProviderInvalidResponse:
            pass
        else:
            raise AssertionError("free text must be rejected")

        # Safe diagnostics use GET /models and preserve the authorization boundary.
        MockHandler.mode = "success"
        models = await adapter.fetch_models()
        assert models["object"] == "list"
        assert MockHandler.last_path.endswith("/models")
        assert MockHandler.last_authorization == f"Bearer {SECRET}"

        # HTTP 402 is distinct from authentication and generic service errors.
        MockHandler.mode = "billing"
        try:
            await adapter.generate_answer(ProviderRequest(
                query="q", system_prompt="Output JSON only.", prompt_payload={"evidence_refs": []},
                model="mock-model", max_output_tokens=128, temperature=0,
            ))
        except AgentProviderBillingError:
            pass
        else:
            raise AssertionError("HTTP 402 must be classified as a billing error")

        MockHandler.mode = "invalid_json"
        try:
            await adapter.generate_answer(ProviderRequest(
                query="q", system_prompt="Output JSON only.", prompt_payload={"evidence_refs": []},
                model="mock-model", max_output_tokens=128, temperature=0,
            ))
        except AgentProviderInvalidResponse as exc:
            assert exc.code == "PROVIDER_RESPONSE_NOT_JSON"
        else:
            raise AssertionError("invalid JSON must keep its stable error code")

        MockHandler.mode = "success"
        try:
            await adapter.generate_answer(ProviderRequest(
                query="q", system_prompt="Output JSON only.",
                prompt_payload={"evidence_refs": [{"evidence_id": "EV_TEST_001"}]},
                model="mock-model", max_output_tokens=128, temperature=0,
                max_response_bytes=32,
            ))
        except AgentProviderInvalidResponse as exc:
            assert exc.code == "PROVIDER_RESPONSE_TOO_LARGE"
        else:
            raise AssertionError("oversized response must keep its stable error code")
    finally:
        service.LOGGER.removeHandler(handler)
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        for name, value in old_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    assert before == snapshot(), "provider acceptance changed business tables"
    print("Agent optional LLM provider V1 acceptance: PASS (offline mock HTTP; no external call)")


if __name__ == "__main__":
    asyncio.run(run())
