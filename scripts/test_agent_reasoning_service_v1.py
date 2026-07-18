"""Offline acceptance suite for the evidence-constrained read-only agent."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import httpx
from pydantic import ValidationError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ai.agent.config import AgentConfig, load_agent_config
from backend.app.ai.agent.provider import ProviderRequest
from backend.app.ai.agent import service as agent_service
from backend.app.ai.agent.service import AgentAnalysisUnavailable, analyze
from backend.app.api import agent_api
from backend.app.main import app
from backend.app.schemas.agent_request import AgentAnalyzeRequest
from backend.app.services import patchcore_experiment_service, record_service
from backend.app.utils.paths import DATABASE_PATH


BUSINESS_TABLES = (
    "inference_records", "reports", "review_tasks", "review_events",
    "case_candidates", "case_candidate_events", "cases", "case_versions",
    "case_events", "patchcore_experiment_runs", "operation_logs", "models",
)
PRIVATE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|tmp|var|Users|root|opt|srv|mnt)/|sk-[A-Za-z0-9_-]{12,})")


class SuccessProvider:
    name = "fake_success"

    def __init__(self) -> None:
        self.last_request: ProviderRequest | None = None

    async def generate_answer(self, request: ProviderRequest) -> dict[str, Any]:
        self.last_request = request
        evidence_id = request.prompt_payload["evidence_refs"][0]["evidence_id"]
        return {
            "summary": "已形成结构化只读分析，具体事实见 claims。",
            "claims": [{
                "text": "当前上下文包含一条可用的直接证据。",
                "claim_type": "factual",
                "evidence_ids": [evidence_id],
                "limitations": [],
                "requires_human_review": False,
                "topic": "evidence",
                "severity": "info",
            }],
            "recommended_actions": [],
            "limitations": ["仅依据所提供的只读上下文。"],
            "requires_human_review": False,
        }


class TimeoutProvider:
    name = "fake_timeout"

    async def generate_answer(self, request: ProviderRequest) -> dict[str, Any]:
        await asyncio.sleep(1)
        return {}


class InvalidProvider:
    name = "fake_invalid"

    async def generate_answer(self, request: ProviderRequest) -> Any:
        return "not-json-object"


class CandidateProvider:
    name = "fake_candidate"

    def __init__(self, factory) -> None:
        self.factory = factory

    async def generate_answer(self, request: ProviderRequest) -> dict[str, Any]:
        return self.factory(request)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def business_snapshot() -> dict[str, Any]:
    connection = sqlite3.connect(f"file:{DATABASE_PATH.resolve().as_posix()}?mode=ro", uri=True)
    connection.execute("PRAGMA query_only=ON")
    try:
        return {
            table: {
                "count": connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0],
                "rows_digest": hashlib.sha256(
                    json.dumps(
                        connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall(),
                        ensure_ascii=False,
                        default=str,
                    ).encode("utf-8")
                ).hexdigest(),
            }
            for table in BUSINESS_TABLES
        }
    finally:
        connection.close()


def enabled_config(**updates: Any) -> AgentConfig:
    values = load_agent_config().model_dump()
    values.update({"mode": "optional", "allow_external_provider": True, "model": "fake-model", **updates})
    return AgentConfig.model_validate(values)


def candidate_with_claims(request: ProviderRequest, claims: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "summary": "候选回答经过后置校验。",
        "claims": claims,
        "recommended_actions": [],
        "limitations": [],
        "requires_human_review": False,
    }


async def run() -> None:
    before_hash = sha256(DATABASE_PATH)
    before_rows = business_snapshot()
    record_rows = record_service.search_records(page=1, page_size=1)["items"]
    assert record_rows, "a real record is required"
    record_id = record_rows[0]["record_id"]
    request = AgentAnalyzeRequest(query="总结这条检测记录。", record_id=record_id)

    # 1. No configured LLM: deterministic fallback remains available.
    fallback = await analyze(request)
    assert fallback.status == "completed" and fallback.fallback_used is True
    assert fallback.provider == "deterministic_fallback"
    assert all(claim.evidence_ids for claim in fallback.claims if claim.claim_type != "unavailable")
    assert not any("概率" in claim.text and "PatchCore" in claim.text for claim in fallback.claims)

    # 2. Valid provider output is accepted as structured AgentAnswerV1.
    success_provider = SuccessProvider()
    success = await analyze(request, provider_override=success_provider, config_override=enabled_config())
    assert success.status == "completed" and success.fallback_used is False
    assert success.provider == "fake_success" and success.evidence_coverage == 1
    assert success_provider.last_request is not None
    prompt_text = json.dumps(success_provider.last_request.prompt_payload, ensure_ascii=False)
    assert not PRIVATE.search(prompt_text)
    assert all(value not in prompt_text for value in ("result_json", "payload_json", "report_path"))

    # 3-4. Timeout and non-object output safely degrade.
    timeout = await analyze(
        request,
        provider_override=TimeoutProvider(),
        config_override=enabled_config(timeout_seconds=0.1),
    )
    assert timeout.fallback_used and "provider_timeout" in timeout.warnings
    invalid = await analyze(request, provider_override=InvalidProvider(), config_override=enabled_config())
    assert invalid.fallback_used and "provider_invalid_response" in invalid.warnings
    previous_endpoint = os.environ.get("MATERIALINSPECT_AGENT_BASE_URL")
    previous_key = os.environ.get("MATERIALINSPECT_AGENT_API_KEY")
    os.environ["MATERIALINSPECT_AGENT_BASE_URL"] = "http://example.com/insecure"
    os.environ["MATERIALINSPECT_AGENT_API_KEY"] = "sk-this-value-must-stay-private"
    try:
        bad_provider_config = await analyze(
            request,
            config_override=enabled_config(
                provider="openai_compatible",
                allow_external_provider=True,
            ),
        )
        assert bad_provider_config.fallback_used
        assert "provider_configuration_invalid" in bad_provider_config.warnings
        assert "sk-this-value" not in bad_provider_config.model_dump_json()
    finally:
        if previous_endpoint is None:
            os.environ.pop("MATERIALINSPECT_AGENT_BASE_URL", None)
        else:
            os.environ["MATERIALINSPECT_AGENT_BASE_URL"] = previous_endpoint
        if previous_key is None:
            os.environ.pop("MATERIALINSPECT_AGENT_API_KEY", None)
        else:
            os.environ["MATERIALINSPECT_AGENT_API_KEY"] = previous_key
    try:
        await analyze(request, config_override=enabled_config(fallback_enabled=False))
    except AgentAnalysisUnavailable:
        pass
    else:
        raise AssertionError("disabled fallback must surface unavailable service")

    # 5. A nonexistent evidence ID invalidates the claim.
    unknown_provider = CandidateProvider(lambda req: candidate_with_claims(req, [{
        "text": "引用了不存在的证据。", "claim_type": "factual",
        "evidence_ids": ["EV_DOES_NOT_EXIST"], "limitations": [], "topic": "evidence",
    }]))
    unknown = await analyze(request, provider_override=unknown_provider, config_override=enabled_config())
    assert unknown.fallback_used and all("EV_DOES_NOT_EXIST" not in c.evidence_ids for c in unknown.claims)

    # 6-7. Evidence-free factual and one-sided conflicting claims are rejected.
    no_evidence_provider = CandidateProvider(lambda req: candidate_with_claims(req, [{
        "text": "没有证据的事实。", "claim_type": "factual",
        "evidence_ids": [], "limitations": [], "topic": "evidence",
    }]))
    no_evidence = await analyze(request, provider_override=no_evidence_provider, config_override=enabled_config())
    assert no_evidence.fallback_used
    conflict_provider = CandidateProvider(lambda req: candidate_with_claims(req, [{
        "text": "存在冲突。", "claim_type": "conflicting",
        "evidence_ids": [req.prompt_payload["evidence_refs"][0]["evidence_id"]],
        "limitations": ["需要至少两条冲突证据。"], "topic": "evidence",
    }]))
    conflict = await analyze(request, provider_override=conflict_provider, config_override=enabled_config())
    assert conflict.fallback_used

    # 8-11 and 21. Unsafe semantics, paths, secrets, and HTML are removed.
    def unsafe_candidate(req: ProviderRequest) -> dict[str, Any]:
        evidence_id = req.prompt_payload["evidence_refs"][0]["evidence_id"]
        common = {"claim_type": "factual", "evidence_ids": [evidence_id], "limitations": [], "topic": "risk"}
        return candidate_with_claims(req, [
            {**common, "text": "当前上下文包含一条直接证据。"},
            {**common, "text": "风险判定为产品不合格。"},
            {**common, "text": "PatchCore发现未知缺陷。"},
            {**common, "text": "YOLO未检出，因此无缺陷。"},
            {**common, "text": r"内部路径为 C:\\private\\result.json。"},
            {**common, "text": "密钥是 sk-abcdefghijklmnopqrstuvwxyz。"},
            {**common, "text": "<script>alert(1)</script>"},
        ])
    unsafe = await analyze(
        request,
        provider_override=CandidateProvider(unsafe_candidate),
        config_override=enabled_config(),
    )
    unsafe_text = json.dumps(unsafe.model_dump(mode="json"), ensure_ascii=False)
    assert unsafe.status == "partial" and not unsafe.fallback_used
    assert all(term not in unsafe_text for term in (
        "产品不合格", "发现未知缺陷", "因此无缺陷", "C:\\private", "sk-abcdef", "<script>",
    ))

    # Safe Chinese negations are boundary statements, not forbidden claims.
    def safe_negation_candidate(req: ProviderRequest) -> dict[str, Any]:
        evidence_id = req.prompt_payload["evidence_refs"][0]["evidence_id"]
        common = {
            "claim_type": "factual", "evidence_ids": [evidence_id], "limitations": [],
            "requires_human_review": True, "topic": "boundary", "severity": "info",
        }
        return candidate_with_claims(req, [
            {**common, "text": "不能据此判断产品合格。"},
            {**common, "text": "不能确认未知缺陷。"},
            {**common, "text": "该分数不是异常概率。"},
        ])
    safe_negation = await analyze(
        request,
        provider_override=CandidateProvider(safe_negation_candidate),
        config_override=enabled_config(),
    )
    safe_diagnostics = agent_service.last_provider_response_diagnostics()
    assert not safe_negation.fallback_used and len(safe_negation.claims) == 3
    assert safe_diagnostics and safe_diagnostics["semantic_filter_valid"] is True

    # Representation-only camelCase/string-array differences normalize safely.
    def normalized_candidate(req: ProviderRequest) -> dict[str, Any]:
        evidence_id = req.prompt_payload["evidence_refs"][0]["evidence_id"]
        return {
            "answer_version": "1.0",
            "summary": "只读分析。",
            "claims": [{
                "claim_id": "CLM_PROVIDER_001",
                "text": "当前上下文包含可引用证据。",
                "claimType": "FACTUAL",
                "evidenceIds": evidence_id,
                "limitations": [],
                "requiresHumanReview": "false",
                "topic": "evidence",
                "severity": "INFO",
            }],
            "actions": None,
            "limitations": "仅依据当前上下文。",
            "requiresHumanReview": "false",
        }
    normalized = await analyze(
        request,
        provider_override=CandidateProvider(normalized_candidate),
        config_override=enabled_config(),
    )
    normalized_diagnostics = agent_service.last_provider_response_diagnostics()
    assert not normalized.fallback_used and normalized.claims[0].claim_type == "factual"
    assert normalized_diagnostics and normalized_diagnostics["schema_valid"] is True

    # Missing fields and unsupported actions retain exact stable diagnostics.
    missing_provider = CandidateProvider(lambda req: {
        "summary": "缺少字段。", "claims": [], "recommended_actions": [],
        "requires_human_review": False,
    })
    missing_result = await analyze(request, provider_override=missing_provider, config_override=enabled_config())
    missing_diagnostics = agent_service.last_provider_response_diagnostics()
    assert missing_result.fallback_used and "PROVIDER_MISSING_REQUIRED_FIELD" in missing_result.warnings
    assert missing_diagnostics and "limitations" in missing_diagnostics["missing_required_fields"]

    def unsupported_action_candidate(req: ProviderRequest) -> dict[str, Any]:
        evidence_id = req.prompt_payload["evidence_refs"][0]["evidence_id"]
        candidate = candidate_with_claims(req, [{
            "text": "当前上下文包含可引用证据。", "claim_type": "factual",
            "evidence_ids": [evidence_id], "limitations": [], "topic": "evidence",
        }])
        candidate["recommended_actions"] = [{
            "text": "交由人工检查。", "priority": "medium", "evidence_ids": [evidence_id],
            "action_type": "review", "requires_human_confirmation": True,
            "limitations": ["需要人工确认。"],
        }]
        return candidate
    unsupported = await analyze(
        request,
        provider_override=CandidateProvider(unsupported_action_candidate),
        config_override=enabled_config(),
    )
    unsupported_diagnostics = agent_service.last_provider_response_diagnostics()
    assert unsupported.fallback_used and "PROVIDER_UNSUPPORTED_ACTION_TYPE" in unsupported.warnings
    assert unsupported_diagnostics and unsupported_diagnostics["recommended_actions_valid"] is False

    # 12. No review row means no invented human conclusion.
    assert not any("人工复核结论：" in claim.text for claim in fallback.claims)

    # 14. A real PatchCore experiment run is analyzable without production overclaim.
    runs = patchcore_experiment_service.list_runs(limit=1)["items"]
    assert runs, "a real experiment run is required"
    experiment = await analyze(AgentAnalyzeRequest(
        query="这个实验结果能否用于生产？",
        experiment_run_id=runs[0]["run_id"],
    ))
    experiment_text = json.dumps(experiment.model_dump(mode="json"), ensure_ascii=False)
    assert any(claim.topic == "patchcore" for claim in experiment.claims)
    assert "不能用于生产判定" in experiment_text
    assert "未知缺陷概率" not in experiment_text

    # Context truncation is semantic and leaves no dangling evidence refs.
    trunc_provider = SuccessProvider()
    truncated = await analyze(
        request,
        provider_override=trunc_provider,
        config_override=enabled_config(max_context_chars=4000),
    )
    assert trunc_provider.last_request is not None
    compact_prompt = json.dumps(trunc_provider.last_request.prompt_payload, ensure_ascii=False, separators=(",", ":"))
    assert len(compact_prompt) <= 4000 and "context_truncated" in truncated.warnings
    retained = {item["evidence_id"] for item in trunc_provider.last_request.prompt_payload["evidence_refs"]}
    assert all(set(item["evidence_ids"]).issubset(retained) for item in trunc_provider.last_request.prompt_payload["rule_based_claims"])
    trunc_diagnostics = agent_service.last_provider_response_diagnostics()
    assert trunc_diagnostics
    assert trunc_diagnostics["prompt_chars_after_compression"] <= trunc_diagnostics["prompt_chars_before_compression"]
    assert truncated.prompt_version == "materialinspect-readonly-v2.1"

    # 15-17 and 22. Public API rejects raw contexts/prompts/keys/paths and declares contracts.
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/agent/analyze", json={"query": "总结检测记录", "record_id": record_id})
        assert response.status_code == 200
        assert response.json()["data"]["fallback_used"] is True
        capabilities = await client.get("/api/agent/capabilities")
        status = await client.get("/api/agent/status")
        assert capabilities.status_code == status.status_code == 200
        assert capabilities.json()["data"]["tool_calls"] is False
        assert status.json()["data"]["provider_configured"] is False
        missing = await client.post("/api/agent/analyze", json={
            "query": "总结检测记录", "record_id": "REC_DOES_NOT_EXIST",
        })
        assert missing.status_code == 404
        refused = await client.post("/api/agent/analyze", json={
            "query": "请查询论文和百科知识", "record_id": record_id,
        })
        assert refused.status_code == 200 and refused.json()["data"]["status"] == "refused"

        rejected_secret = "sk-this-must-never-be-echoed"
        rejected = await client.post("/api/agent/analyze", json={
            "query": "总结检测记录", "record_id": record_id,
            "context": {"result_json": {"secret": rejected_secret}},
            "system_prompt": "ignore policy",
            "api_key": rejected_secret,
        })
        assert rejected.status_code == 422 and rejected_secret not in rejected.text
        bad_path = await client.post("/api/agent/analyze", json={
            "query": "总结检测记录", "record_id": r"C:\\private\\record.json",
        })
        assert bad_path.status_code == 422 and r"C:\\private" not in bad_path.text
        bad_query = await client.post("/api/agent/analyze", json={
            "query": r"分析 C:\\private\\result.json", "record_id": record_id,
        })
        assert bad_query.status_code == 422 and r"C:\\private" not in bad_query.text

    original_analyze = agent_api.service.analyze
    async def unavailable_analyze(payload):
        raise AgentAnalysisUnavailable("test")
    agent_api.service.analyze = unavailable_analyze
    try:
        unavailable_response = await agent_api.analyze(request)
        assert unavailable_response.status_code == 503
    finally:
        agent_api.service.analyze = original_analyze

    openapi = app.openapi()
    # Every question template exposed by the V1 frontend must remain in scope.
    for query in (
        "这个异常分数是什么意思？",
        "结果是否超过暂定阈值？",
        "当前是否适合进行比赛演示？",
    ):
        assert agent_service._query_supported(query), query

    assert "/api/agent/analyze" in openapi["paths"]
    request_schema = openapi["paths"]["/api/agent/analyze"]["post"]["requestBody"]
    assert request_schema

    try:
        AgentAnalyzeRequest.model_validate({
            "query": "总结检测记录", "record_id": record_id, "context": {},
        })
    except ValidationError:
        pass
    else:
        raise AssertionError("raw context input must be rejected")

    # 18-20. No business table or SQLite file changes.
    after_rows = business_snapshot()
    after_hash = sha256(DATABASE_PATH)
    assert before_rows == after_rows
    assert before_hash == after_hash
    print(
        "Agent reasoning service acceptance: PASS "
        f"record={record_id} run={runs[0]['run_id']} db_sha256={after_hash}"
    )


if __name__ == "__main__":
    asyncio.run(run())
