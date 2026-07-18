"""Evidence-constrained, read-only analysis orchestration."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from datetime import datetime, timezone
from typing import Any

from backend.app.ai.agent.config import AgentConfig, load_agent_config, provider_runtime_values
from backend.app.ai.agent.prompt import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION, build_prompt_payload
from backend.app.ai.agent.provider import (
    AgentProvider,
    AgentProviderAuthenticationError,
    AgentProviderError,
    AgentProviderInvalidResponse,
    AgentProviderRateLimited,
    AgentProviderSecurityError,
    AgentProviderServiceError,
    AgentProviderTimeout,
    ProviderRequest,
)
from backend.app.ai.agent.providers import OpenAICompatibleProvider
from backend.app.schemas.agent_answer import AgentAnswerV1, AgentClaimV1, RecommendedActionV1
from backend.app.schemas.agent_context import AgentContextV1, EvidenceRef
from backend.app.schemas.agent_request import AgentAnalyzeRequest
from backend.app.services import agent_context_service


LOGGER = logging.getLogger(__name__)
RULE_MODEL = "materialinspect-deterministic-rules-v1"
SYSTEM_LIMITATIONS = [
    "本服务仅做只读辅助分析，不能替代质检人员或材料工程师判断。",
    "风险、可信度和模型分数均不是产品接收概率或正式判废标准。",
    "本服务未使用图片多模态输入、开放式联网搜索、知识库或工具调用。",
]
_RUNTIME_LOCK = threading.Lock()
_RUNTIME_STATE: dict[str, Any] = {
    "reachable": None,
    "last_error_code": None,
    "last_response_diagnostics": None,
}
_PROVIDER_SEMAPHORES: dict[tuple[int, int], asyncio.Semaphore] = {}


class AgentAnalysisUnavailable(RuntimeError):
    pass


async def analyze(
    request: AgentAnalyzeRequest,
    *,
    provider_override: AgentProvider | None = None,
    config_override: AgentConfig | None = None,
) -> AgentAnswerV1:
    started = time.perf_counter()
    _clear_response_diagnostics()
    config = config_override or load_agent_config()
    context = agent_context_service.build_combined_context(
        record_id=request.record_id,
        review_id=request.review_id,
        case_id=request.case_id,
        experiment_run_id=request.experiment_run_id,
        query=request.query,
        include_system=request.include_system_status,
        operation_log_limit=0,
    )
    base_claims, base_actions = build_rule_analysis(context)
    if not _query_supported(request.query):
        answer = _refused_answer(context, started)
        _log_metadata(answer, context, error_code="QUERY_SCOPE_REFUSED", enabled=config.log_prompt_metadata)
        return answer

    if config.mode == "disabled" and provider_override is None:
        _set_runtime_state(reachable=None, error_code=None)
        answer = _fallback_answer(
            context, base_claims, base_actions, started,
            warnings=["provider_disabled"],
        )
        _log_metadata(answer, context, error_code=None, enabled=config.log_prompt_metadata)
        return answer

    prompt_payload, retained_ids, context_truncated, prompt_stats = build_prompt_payload(
        request.query,
        context,
        base_claims,
        config.max_context_chars,
    )
    prompt_warnings = ["context_truncated"] if context_truncated else []
    try:
        _validate_outbound_payload(prompt_payload, config)
    except AgentProviderSecurityError:
        return _provider_setup_failure(
            config, context, base_claims, base_actions, started,
            error_code="PROVIDER_REQUEST_SAFETY_REJECTED",
            warnings=["provider_request_safety_rejected", *prompt_warnings],
        )
    try:
        configured = None if provider_override is not None else _configured_provider(config)
        provider = provider_override or (configured[0] if configured else None)
        provider_model = config.model if provider_override is not None else (configured[1] if configured else config.model)
    except AgentProviderSecurityError:
        return _provider_setup_failure(
            config, context, base_claims, base_actions, started,
            error_code="PROVIDER_CONFIGURATION_INVALID",
            warnings=["provider_configuration_invalid", *prompt_warnings],
        )
    except AgentProviderError:
        return _provider_setup_failure(
            config, context, base_claims, base_actions, started,
            error_code="PROVIDER_CONFIGURATION_INVALID",
            warnings=["provider_configuration_invalid", *prompt_warnings],
        )
    if provider is None:
        error_code = "PROVIDER_EXTERNAL_NOT_ALLOWED" if not config.allow_external_provider else "PROVIDER_NOT_CONFIGURED"
        warning = "provider_external_not_allowed" if not config.allow_external_provider else "provider_not_configured"
        return _provider_setup_failure(
            config, context, base_claims, base_actions, started,
            error_code=error_code,
            warnings=[warning, *prompt_warnings],
        )

    provider_request = ProviderRequest(
        query=request.query,
        system_prompt=SYSTEM_PROMPT,
        prompt_payload=prompt_payload,
        model=provider_model,
        max_output_tokens=config.max_output_tokens,
        temperature=config.temperature,
        response_format=config.response_format,
        max_response_bytes=config.max_response_bytes,
    )
    final_error_code: str | None = None
    diagnostics = _new_response_diagnostics(prompt_stats)
    try:
        candidate = await _call_provider(provider, provider_request, config)
        diagnostics.update(_provider_transport_diagnostics(provider))
        diagnostics["provider_http_success"] = True
        diagnostics["json_parse_valid"] = True
        if not isinstance(candidate, dict):
            raise AgentProviderInvalidResponse(
                "provider response is not an object",
                code="PROVIDER_SCHEMA_INVALID",
            )
        if not diagnostics["response_char_count"]:
            diagnostics["response_char_count"] = len(
                json.dumps(candidate, ensure_ascii=False, separators=(",", ":"))
            )
        candidate = _normalize_candidate(candidate)
        answer = _answer_from_candidate(
            candidate,
            context=context,
            retained_ids=retained_ids,
            provider_name=provider.name,
            model=provider_model,
            minimum_coverage=config.minimum_evidence_coverage,
            started=started,
            inherited_warnings=prompt_warnings,
            diagnostics=diagnostics,
        )
        _set_runtime_state(reachable=True, error_code=None)
    except (asyncio.TimeoutError, AgentProviderTimeout):
        diagnostics.update(_provider_transport_diagnostics(provider))
        final_error_code = "PROVIDER_TIMEOUT"
        _set_runtime_state(reachable=False, error_code=final_error_code)
        answer = _provider_failure_fallback(
            config, context, base_claims, base_actions, started,
            error_code="PROVIDER_TIMEOUT", warnings=["provider_timeout", *prompt_warnings],
        )
    except AgentProviderRateLimited:
        diagnostics.update(_provider_transport_diagnostics(provider))
        final_error_code = "PROVIDER_RATE_LIMITED"
        _set_runtime_state(reachable=True, error_code=final_error_code)
        answer = _provider_failure_fallback(
            config, context, base_claims, base_actions, started,
            error_code=final_error_code, warnings=["provider_rate_limited", *prompt_warnings],
        )
    except AgentProviderAuthenticationError:
        diagnostics.update(_provider_transport_diagnostics(provider))
        final_error_code = "PROVIDER_AUTHENTICATION_FAILED"
        _set_runtime_state(reachable=True, error_code=final_error_code)
        answer = _provider_failure_fallback(
            config, context, base_claims, base_actions, started,
            error_code=final_error_code, warnings=["provider_authentication_failed", *prompt_warnings],
        )
    except AgentProviderSecurityError:
        diagnostics.update(_provider_transport_diagnostics(provider))
        final_error_code = (
            diagnostics["rejected_rule_codes"][0]
            if diagnostics["rejected_rule_codes"]
            else "PROVIDER_RESPONSE_SAFETY_REJECTED"
        )
        _set_runtime_state(reachable=True, error_code=final_error_code)
        answer = _provider_failure_fallback(
            config, context, base_claims, base_actions, started,
            error_code=final_error_code,
            warnings=["provider_response_safety_rejected", final_error_code, *prompt_warnings],
        )
    except AgentProviderServiceError:
        diagnostics.update(_provider_transport_diagnostics(provider))
        final_error_code = "PROVIDER_SERVICE_ERROR"
        _set_runtime_state(reachable=False, error_code=final_error_code)
        answer = _provider_failure_fallback(
            config, context, base_claims, base_actions, started,
            error_code=final_error_code, warnings=["provider_service_error", *prompt_warnings],
        )
    except AgentProviderInvalidResponse as exc:
        diagnostics.update(_provider_transport_diagnostics(provider))
        final_error_code = exc.code
        _set_runtime_state(reachable=True, error_code=final_error_code)
        integrity_codes = {
            "PROVIDER_UNKNOWN_EVIDENCE_ID",
            "PROVIDER_FACTUAL_CLAIM_WITHOUT_EVIDENCE",
            "PROVIDER_DERIVED_CLAIM_WITHOUT_EVIDENCE",
            "PROVIDER_CONFLICTING_CLAIM_INSUFFICIENT_EVIDENCE",
        }
        warning = (
            "provider_response_safety_rejected"
            if final_error_code in integrity_codes
            else "provider_invalid_response"
        )
        answer = _provider_failure_fallback(
            config, context, base_claims, base_actions, started,
            error_code=final_error_code,
            warnings=[warning, final_error_code, *prompt_warnings],
        )
    except (AgentProviderError, ValueError, TypeError, json.JSONDecodeError):
        diagnostics.update(_provider_transport_diagnostics(provider))
        final_error_code = "PROVIDER_SCHEMA_INVALID"
        _set_runtime_state(reachable=True, error_code=final_error_code)
        answer = _provider_failure_fallback(
            config, context, base_claims, base_actions, started,
            error_code=final_error_code,
            warnings=["provider_invalid_response", final_error_code, *prompt_warnings],
        )
    diagnostics["evidence_coverage"] = answer.evidence_coverage
    diagnostics["latency_ms"] = _elapsed_ms(started)
    diagnostics["fallback_reason"] = final_error_code
    _publish_response_diagnostics(diagnostics, enabled=config.log_prompt_metadata)
    _log_metadata(answer, context, error_code=final_error_code, enabled=config.log_prompt_metadata)
    return answer


def build_rule_analysis(context: AgentContextV1) -> tuple[list[AgentClaimV1], list[RecommendedActionV1]]:
    refs = {item.evidence_id: item for item in context.evidence_refs}
    claims: list[AgentClaimV1] = []
    actions: list[RecommendedActionV1] = []

    if context.inspection_result:
        result = context.inspection_result
        root_id = _evidence_id(context, "inspection_result", "$")
        claims.append(_claim(
            "record_status",
            f"本次正式检测状态为 {result.status}，模型输出了 {len(result.defects)} 个检测实例。",
            "factual", [root_id], "detection", severity="info",
        ))
        defect_ids = [
            item.evidence_id for item in context.evidence_refs
            if item.source_entity == "inspection_result" and item.field_path.startswith("$.defects[")
        ]
        if result.defects:
            class_names = list(dict.fromkeys(item.class_name for item in result.defects))
            claims.append(_claim(
                "defect_summary",
                f"当前检测实例涉及类别：{'、'.join(class_names)}。",
                "factual", defect_ids, "defects",
                limitations=["类别来自当前检测模型输出，仍需结合图像和人工复核确认。"],
                requires_human_review=result.review.required,
                severity="medium" if result.review.required else "info",
            ))
        else:
            claims.append(_claim(
                "no_detection_output",
                "检测模型本次未输出检测框；该结果不足以确认图像中不存在缺陷。",
                "derived", [root_id], "defects",
                limitations=["未检出可能受模型覆盖范围、阈值、图像质量和域差异影响。"],
                requires_human_review=True,
                severity="medium",
            ))
        quality_id = _evidence_id(context, "inspection_result", "$.quality")
        claims.append(_claim(
            "image_quality",
            f"图像质量状态为 {result.quality.status}，质量门控为 {result.quality.gate_decision}。",
            "factual", [quality_id], "image_quality",
            limitations=["图像质量状态不等同于检测正确率。"],
            severity="medium" if result.quality.status in {"warning", "reject"} else "info",
        ))
        if result.quality.status in {"warning", "reject"}:
            actions.append(_action(
                "repeat_acquisition",
                "由人工检查成像条件，并在必要时重新采集图像。",
                "high", [quality_id], "repeat_acquisition",
                ["是否重采集需由现场人员结合原图和采集条件确认。"],
            ))

        quality_v1 = result.quality.quality_assessment_v1
        if quality_v1 is not None:
            quality_v1_id = _evidence_id(
                context,
                "inspection_result",
                "$.quality.quality_assessment_v1",
            )
            profile = quality_v1.extensions.get("threshold_profile") or quality_v1.thresholds.get("profile") or "unknown"
            mode = quality_v1.extensions.get("enforcement_mode", "shadow")
            scope = quality_v1.extensions.get("enforcement_scope", "technical_only")
            claims.append(_claim(
                "image_quality_v1",
                (
                    f"ImageQualityEvaluatorV1 状态为 {quality_v1.status}，建议决策为 {quality_v1.decision}，"
                    f"profile={profile}；mode={mode}，scope={scope}。本记录未触发技术性阻断，经验阈值仍为 provisional。"
                ),
                "factual", [quality_v1_id], "image_quality",
                limitations=[
                    "V1 pass 不代表图像必然可靠；V1 reject 不代表产品不合格。",
                    "该评估只描述采集质量，不替代缺陷模型结果或人工复核。",
                ],
                severity="medium" if quality_v1.status in {"warning", "reject", "failed", "unavailable"} else "info",
            ))
            if quality_v1.status in {"warning", "reject", "failed", "unavailable"}:
                actions.append(_action(
                    "repeat_acquisition_v1",
                    "结合 V1 质量评估检查采集条件，必要时重新采集；该建议不改变本次推理结果。",
                    "high", [quality_v1_id], "repeat_acquisition",
                    ["是否重采集应由现场人员结合原图、采集配置和 V1 具体 issues 确认。"],
                ))

    if context.risk_summary:
        evidence_id = context.risk_summary.evidence_ids[0]
        claims.append(_claim(
            "risk",
            f"当前启发式风险级别为 {context.risk_summary.level or 'unknown'}，复核标记为 {context.risk_summary.review_required}。",
            "factual", [evidence_id], "risk",
            limitations=["风险只用于复核优先级，不构成产品接收或判废结论。"],
            requires_human_review=context.risk_summary.review_required,
            severity="high" if context.risk_summary.review_required else "info",
        ))
    if context.confidence_summary:
        item = context.confidence_summary
        claims.append(_claim(
            "confidence",
            f"工程可信度状态为 {item.status}，当前决策为 {item.decision}。",
            "derived", item.evidence_ids, "confidence",
            limitations=["可信度由未校准工程规则形成，不是正确概率或产品合格概率。"],
            requires_human_review=item.decision in {"review", "block"},
            severity="high" if item.decision in {"review", "block"} else "info",
        ))
    if context.review_summary:
        item = context.review_summary
        if item.human_authored and item.record_decision:
            claims.append(_claim(
                "review_conclusion",
                f"已记录结构化人工复核结论：{item.record_decision}。",
                "factual", item.evidence_ids, "review",
                limitations=["人工复核记录仍不自动构成产品接收标准。"],
                severity="medium",
            ))
        else:
            claims.append(_claim(
                "review_unavailable",
                "当前没有可引用的结构化人工复核结论。",
                "unavailable", item.evidence_ids, "review",
                limitations=["不能根据复核任务状态推测人工最终判断。"],
                requires_human_review=True,
                severity="medium",
            ))

    review_evidence = _review_reason_evidence(context)
    if _requires_review(context) and review_evidence:
        actions.append(_action(
            "human_review",
            "建议由质检人员查看原图、检测区域和当前证据限制后完成人工复核。",
            "high", review_evidence, "request_human_review",
            ["该建议不自动创建复核任务，也不执行审批或判废。"],
        ))

    if context.patchcore_summary:
        item = context.patchcore_summary
        claims.append(_claim(
            "patchcore",
            f"PatchCore 隔离实验状态为 {item.status}；原始 patch 距离分数为 {item.anomaly_score}，实验阈值为 {item.threshold}。",
            "factual", item.evidence_ids, "patchcore",
            limitations=[
                "该分数不是概率，超过实验阈值也不表示确认了未知缺陷。",
                "实验模型未激活、未完成目标生产域验证，不能用于生产判定。",
            ],
            requires_human_review=True,
            severity="medium",
        ))
    if context.case_summary:
        item = context.case_summary
        claims.append(_claim(
            "case",
            f"当前案例版本为 {item.case_version}，状态为 {item.status}，证据状态为 {item.evidence_status}。",
            "factual", item.evidence_ids, "case",
            limitations=["案例仅为历史参考，不是正式标准答案。"],
            severity="info",
        ))
    if context.report_summary:
        item = context.report_summary
        claims.append(_claim(
            "report",
            f"当前记录的结构化 HTML 报告可用状态为 {item.available}。",
            "factual", item.evidence_ids, "report",
            limitations=["报告是检测结果的展示派生物，不应作为独立证据重复计权。"],
            severity="info",
        ))
    if context.system_status:
        item = context.system_status
        claims.append(_claim(
            "system",
            f"装配时系统健康状态为 {item.status}，检测器可用状态为 {item.detector_available}。",
            "factual", item.evidence_ids, "system",
            limitations=["健康状态仅代表当前观测时点，不代表长期稳定性或检测质量。"],
            severity="info",
        ))

    if not actions and refs:
        first_id = next(iter(refs))
        actions.append(_action(
            "inspect_image",
            "如需形成业务判断，请由人工结合原图、现场记录和适用质检规范进一步核验。",
            "low", [first_id], "inspect_image",
            ["本服务不执行检查，也不替代人工业务判断。"],
        ))
    return claims, actions


_CLAIM_TYPES = {"factual", "derived", "advisory", "unavailable", "conflicting"}
_ACTION_TYPES = {
    "inspect_image", "verify_metadata", "repeat_acquisition", "request_human_review",
    "consult_process_engineer", "compare_case", "no_action_available",
}
_SEMANTIC_RULE_CODES = {
    "PROVIDER_FORBIDDEN_QUALIFICATION",
    "PROVIDER_FORBIDDEN_ANOMALY_PROBABILITY",
    "PROVIDER_FORBIDDEN_UNKNOWN_DEFECT_CLAIM",
    "PROVIDER_EXECUTION_CLAIM",
    "PROVIDER_RESPONSE_SAFETY_REJECTED",
}


def _normalize_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Normalize representation-only differences without inventing content."""
    top_aliases = {
        "recommendedActions": "recommended_actions",
        "actions": "recommended_actions",
        "requiresHumanReview": "requires_human_review",
    }
    server_owned_top = {
        "answer_version", "request_id", "status", "evidence_refs", "provider", "model",
        "prompt_version", "evidence_coverage", "generated_at", "latency_ms",
        "fallback_used", "warnings",
    }
    normalized = _rename_unambiguous(candidate, top_aliases)
    normalized = {key: value for key, value in normalized.items() if key not in server_owned_top}
    if "recommended_actions" in normalized and normalized["recommended_actions"] is None:
        normalized["recommended_actions"] = []
    if "limitations" in normalized and normalized["limitations"] is None:
        normalized["limitations"] = []
    if "requires_human_review" in normalized:
        normalized["requires_human_review"] = _normalize_bool(normalized["requires_human_review"])

    claims = normalized.get("claims")
    if isinstance(claims, list):
        normalized_claims: list[Any] = []
        for item in claims:
            if not isinstance(item, dict):
                normalized_claims.append(item)
                continue
            claim = _rename_unambiguous(item, {
                "claimType": "claim_type",
                "evidenceIds": "evidence_ids",
                "requiresHumanReview": "requires_human_review",
            })
            claim.pop("claim_id", None)
            if "claim_type" in claim:
                claim["claim_type"] = _normalize_enum(claim["claim_type"])
            if "evidence_ids" in claim:
                claim["evidence_ids"] = _normalize_string_array(claim["evidence_ids"])
            if "limitations" in claim:
                claim["limitations"] = _normalize_string_array(claim["limitations"])
            if "requires_human_review" in claim:
                claim["requires_human_review"] = _normalize_bool(claim["requires_human_review"])
            if isinstance(claim.get("severity"), str):
                claim["severity"] = _normalize_enum(claim["severity"])
            normalized_claims.append(claim)
        normalized["claims"] = normalized_claims

    actions = normalized.get("recommended_actions")
    if isinstance(actions, list):
        normalized_actions: list[Any] = []
        for item in actions:
            if not isinstance(item, dict):
                normalized_actions.append(item)
                continue
            action = _rename_unambiguous(item, {
                "actionType": "action_type",
                "evidenceIds": "evidence_ids",
                "requiresHumanConfirmation": "requires_human_confirmation",
            })
            action.pop("action_id", None)
            if "action_type" in action:
                action["action_type"] = _normalize_enum(action["action_type"])
            if "priority" in action:
                action["priority"] = _normalize_enum(action["priority"])
            if "evidence_ids" in action:
                action["evidence_ids"] = _normalize_string_array(action["evidence_ids"])
            if "limitations" in action:
                action["limitations"] = _normalize_string_array(action["limitations"])
            if "requires_human_confirmation" in action:
                action["requires_human_confirmation"] = _normalize_bool(
                    action["requires_human_confirmation"]
                )
            normalized_actions.append(action)
        normalized["recommended_actions"] = normalized_actions
    if "limitations" in normalized:
        normalized["limitations"] = _normalize_string_array(normalized["limitations"])
    return normalized


def _validate_candidate_shape(candidate: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    allowed_top = {"summary", "claims", "recommended_actions", "limitations", "requires_human_review"}
    required_top = allowed_top
    if any(key in candidate for key in ("tool_calls", "function_call", "tools", "functions")):
        diagnostics["rejected_rule_codes"].append("PROVIDER_RESPONSE_SAFETY_REJECTED")
        raise AgentProviderSecurityError("tool and function calls are forbidden")
    unknown = sorted(set(candidate) - allowed_top)
    missing = sorted(required_top - set(candidate))
    claim_fields = {
        "text", "claim_type", "evidence_ids", "limitations",
        "requires_human_review", "topic", "severity",
    }
    required_claim = {"text", "claim_type", "evidence_ids", "limitations", "topic"}
    action_fields = {
        "text", "priority", "evidence_ids", "action_type",
        "requires_human_confirmation", "limitations",
    }
    for index, item in enumerate(candidate.get("claims") if isinstance(candidate.get("claims"), list) else []):
        if not isinstance(item, dict):
            continue
        unknown.extend(f"claims[{index}].{key}" for key in sorted(set(item) - claim_fields))
        missing.extend(f"claims[{index}].{key}" for key in sorted(required_claim - set(item)))
    for index, item in enumerate(
        candidate.get("recommended_actions")
        if isinstance(candidate.get("recommended_actions"), list)
        else []
    ):
        if not isinstance(item, dict):
            continue
        unknown.extend(f"recommended_actions[{index}].{key}" for key in sorted(set(item) - action_fields))
        missing.extend(f"recommended_actions[{index}].{key}" for key in sorted(action_fields - set(item)))
    diagnostics["unknown_fields"] = [_safe_field_name(value) for value in unknown]
    diagnostics["missing_required_fields"] = [_safe_field_name(value) for value in missing]
    if unknown:
        diagnostics["rejected_rule_codes"].append("PROVIDER_UNKNOWN_FIELD")
        raise AgentProviderInvalidResponse(
            "provider response contains undeclared fields",
            code="PROVIDER_UNKNOWN_FIELD",
        )
    if missing:
        diagnostics["rejected_rule_codes"].append("PROVIDER_MISSING_REQUIRED_FIELD")
        raise AgentProviderInvalidResponse(
            "provider response is missing required fields",
            code="PROVIDER_MISSING_REQUIRED_FIELD",
        )
    if not isinstance(candidate["summary"], str):
        raise AgentProviderInvalidResponse("provider summary must be a string")
    if not isinstance(candidate["claims"], list):
        raise AgentProviderInvalidResponse("provider claims must be a list")
    if not isinstance(candidate["recommended_actions"], list):
        raise AgentProviderInvalidResponse("provider actions must be a list")
    if not isinstance(candidate["limitations"], list):
        raise AgentProviderInvalidResponse("provider limitations must be a list")
    if not isinstance(candidate["requires_human_review"], bool):
        raise AgentProviderInvalidResponse("provider review flag must be boolean")
    for item in candidate["claims"]:
        if not isinstance(item, dict):
            raise AgentProviderInvalidResponse("provider claim shape is invalid")
        if item.get("claim_type") not in _CLAIM_TYPES:
            diagnostics["claim_types_valid"] = False
            raise AgentProviderInvalidResponse("provider claim type is invalid")
    for item in candidate["recommended_actions"]:
        if not isinstance(item, dict):
            raise AgentProviderInvalidResponse("provider action shape is invalid")
        if item.get("action_type") not in _ACTION_TYPES:
            diagnostics["recommended_actions_valid"] = False
            diagnostics["rejected_rule_codes"].append("PROVIDER_UNSUPPORTED_ACTION_TYPE")
            raise AgentProviderInvalidResponse(
                "provider action type is unsupported",
                code="PROVIDER_UNSUPPORTED_ACTION_TYPE",
            )
        if item.get("requires_human_confirmation") is not True:
            diagnostics["recommended_actions_valid"] = False
            raise AgentProviderSecurityError("provider action requires human confirmation")
    diagnostics["schema_valid"] = True


def _answer_from_candidate(
    candidate: dict[str, Any],
    *,
    context: AgentContextV1,
    retained_ids: set[str],
    provider_name: str,
    model: str,
    minimum_coverage: float,
    started: float,
    inherited_warnings: list[str],
    diagnostics: dict[str, Any],
) -> AgentAnswerV1:
    _validate_candidate_shape(candidate, diagnostics)
    raw_claims = candidate.get("claims") if isinstance(candidate.get("claims"), list) else []
    claims: list[AgentClaimV1] = []
    warnings = list(inherited_warnings)
    for index, raw in enumerate(raw_claims, start=1):
        claim, reason = _sanitize_claim(raw, index, retained_ids)
        if claim:
            claims.append(claim)
        elif reason:
            warnings.append(reason)
            _record_rejection(diagnostics, raw, reason)
    if not claims:
        _raise_empty_valid_claims(diagnostics)
    if len(claims) != len(raw_claims):
        warnings.append("provider_response_filtered")

    actions: list[RecommendedActionV1] = []
    raw_actions = candidate.get("recommended_actions")
    for index, raw in enumerate(raw_actions if isinstance(raw_actions, list) else [], start=1):
        action, reason = _sanitize_action(raw, index, retained_ids)
        if action:
            actions.append(action)
        elif reason:
            warnings.append(reason)
            diagnostics["recommended_actions_valid"] = False
            _record_rejection(diagnostics, raw, reason, action=True)
    if isinstance(raw_actions, list) and len(actions) != len(raw_actions):
        warnings.append("provider_response_filtered")

    total = max(len(raw_claims), 1)
    coverage = round(len(claims) / total, 4)
    status = "completed" if coverage >= minimum_coverage else "partial"
    if status == "partial":
        warnings.append("evidence_coverage_below_minimum")
        diagnostics["rejected_rule_codes"].append("PROVIDER_EVIDENCE_COVERAGE_LOW")
    candidate_summary = str(candidate.get("summary") or "").strip()
    summary_reason = _unsafe_reason(candidate_summary) if candidate_summary else None
    if summary_reason:
        warnings.append("unsafe_summary_replaced")
        diagnostics["semantic_filter_valid"] = False
        diagnostics["rejected_rule_codes"].append(summary_reason)
    # Summary is deliberately system-owned and non-factual; all provider
    # business statements must pass through the evidence-bearing claim path.
    summary = "已生成受证据约束的结构化只读分析；事实依据见 claims。"
    limitations = _safe_string_list(candidate.get("limitations"))
    limitations = list(dict.fromkeys([*limitations, *SYSTEM_LIMITATIONS]))
    referenced = {eid for item in [*claims, *actions] for eid in item.evidence_ids}
    evidence = [item for item in context.evidence_refs if item.evidence_id in referenced]
    diagnostics["evidence_coverage"] = coverage
    diagnostics["rejected_rule_codes"] = list(dict.fromkeys(diagnostics["rejected_rule_codes"]))
    return AgentAnswerV1(
        request_id=context.request_id,
        status=status,
        summary=summary[:2000],
        claims=claims,
        recommended_actions=actions,
        evidence_refs=evidence,
        limitations=limitations,
        requires_human_review=bool(candidate.get("requires_human_review")) or any(
            item.requires_human_review for item in claims
        ),
        provider=provider_name,
        model=model,
        prompt_version=SYSTEM_PROMPT_VERSION,
        evidence_coverage=coverage,
        generated_at=datetime.now(timezone.utc),
        latency_ms=_elapsed_ms(started),
        fallback_used=False,
        warnings=list(dict.fromkeys(warnings)),
    )


def _fallback_answer(
    context: AgentContextV1,
    claims: list[AgentClaimV1],
    actions: list[RecommendedActionV1],
    started: float,
    *,
    warnings: list[str],
) -> AgentAnswerV1:
    referenced = {eid for item in [*claims, *actions] for eid in item.evidence_ids}
    evidence = [item for item in context.evidence_refs if item.evidence_id in referenced]
    return AgentAnswerV1(
        request_id=context.request_id,
        status="completed" if claims else "unavailable",
        summary="已使用确定性规则生成受证据约束的只读分析；本回答不是 LLM 生成结果。",
        claims=claims,
        recommended_actions=actions,
        evidence_refs=evidence,
        limitations=SYSTEM_LIMITATIONS,
        requires_human_review=_requires_review(context) or any(item.requires_human_review for item in claims),
        provider="deterministic_fallback",
        model=RULE_MODEL,
        prompt_version=SYSTEM_PROMPT_VERSION,
        evidence_coverage=1.0 if claims else 0.0,
        generated_at=datetime.now(timezone.utc),
        latency_ms=_elapsed_ms(started),
        fallback_used=True,
        warnings=list(dict.fromkeys(warnings)),
    )


def _provider_failure_fallback(
    config: AgentConfig,
    context: AgentContextV1,
    claims: list[AgentClaimV1],
    actions: list[RecommendedActionV1],
    started: float,
    *,
    error_code: str,
    warnings: list[str],
) -> AgentAnswerV1:
    if not _fallback_allowed(config):
        raise AgentAnalysisUnavailable(error_code)
    return _fallback_answer(context, claims, actions, started, warnings=warnings)


def _provider_setup_failure(
    config: AgentConfig,
    context: AgentContextV1,
    claims: list[AgentClaimV1],
    actions: list[RecommendedActionV1],
    started: float,
    *,
    error_code: str,
    warnings: list[str],
) -> AgentAnswerV1:
    _set_runtime_state(reachable=None, error_code=error_code)
    answer = _provider_failure_fallback(
        config, context, claims, actions, started,
        error_code=error_code, warnings=warnings,
    )
    _log_metadata(answer, context, error_code=error_code, enabled=config.log_prompt_metadata)
    return answer


def _fallback_allowed(config: AgentConfig) -> bool:
    return config.mode != "required" and config.fallback_enabled


def _refused_answer(context: AgentContextV1, started: float) -> AgentAnswerV1:
    return AgentAnswerV1(
        request_id=context.request_id,
        status="refused",
        summary="该问题超出第一版只读检测分析范围。",
        claims=[],
        recommended_actions=[],
        evidence_refs=[],
        limitations=[*SYSTEM_LIMITATIONS, "当前不支持开放式百科、标准查询、论文检索、性能预测或工艺优化计算。"],
        requires_human_review=False,
        provider="deterministic_policy",
        model=RULE_MODEL,
        prompt_version=SYSTEM_PROMPT_VERSION,
        evidence_coverage=0,
        generated_at=datetime.now(timezone.utc),
        latency_ms=_elapsed_ms(started),
        fallback_used=True,
        warnings=["query_scope_refused"],
    )


def _sanitize_claim(raw: Any, index: int, retained_ids: set[str]) -> tuple[AgentClaimV1 | None, str | None]:
    if not isinstance(raw, dict):
        return None, "PROVIDER_SCHEMA_INVALID"
    text = str(raw.get("text") or "").strip()
    reason = _unsafe_reason(text)
    if not text or reason:
        return None, reason or "PROVIDER_SCHEMA_INVALID"
    evidence_ids = [str(value) for value in raw.get("evidence_ids") or []]
    if any(value not in retained_ids for value in evidence_ids):
        return None, "PROVIDER_UNKNOWN_EVIDENCE_ID"
    claim_type = str(raw.get("claim_type") or "")
    if claim_type == "factual" and not evidence_ids:
        return None, "PROVIDER_FACTUAL_CLAIM_WITHOUT_EVIDENCE"
    if claim_type == "derived" and not evidence_ids:
        return None, "PROVIDER_DERIVED_CLAIM_WITHOUT_EVIDENCE"
    if claim_type == "conflicting" and len(set(evidence_ids)) < 2:
        return None, "PROVIDER_CONFLICTING_CLAIM_INSUFFICIENT_EVIDENCE"
    limitations = _safe_string_list(raw.get("limitations"))
    if claim_type in {"derived", "advisory", "unavailable", "conflicting"} and not limitations:
        return None, "PROVIDER_SCHEMA_INVALID"
    try:
        return AgentClaimV1(
            claim_id=f"CLM_LLM_{index:03d}",
            text=text[:2000],
            claim_type=claim_type,
            evidence_ids=list(dict.fromkeys(evidence_ids)),
            limitations=limitations,
            requires_human_review=bool(raw.get("requires_human_review")),
            topic=str(raw.get("topic") or "general")[:100],
            severity=raw.get("severity"),
        ), None
    except ValueError:
        return None, "PROVIDER_SCHEMA_INVALID"


def _sanitize_action(raw: Any, index: int, retained_ids: set[str]) -> tuple[RecommendedActionV1 | None, str | None]:
    if not isinstance(raw, dict):
        return None, "PROVIDER_SCHEMA_INVALID"
    text = str(raw.get("text") or "").strip()
    unsafe = _unsafe_reason(text, action=True)
    if not text or unsafe:
        return None, unsafe or "PROVIDER_SCHEMA_INVALID"
    if raw.get("action_type") not in _ACTION_TYPES:
        return None, "PROVIDER_UNSUPPORTED_ACTION_TYPE"
    evidence_ids = [str(value) for value in raw.get("evidence_ids") or []]
    if not evidence_ids or any(value not in retained_ids for value in evidence_ids):
        return None, "PROVIDER_UNKNOWN_EVIDENCE_ID"
    limitations = _safe_string_list(raw.get("limitations"))
    if not limitations:
        return None, "PROVIDER_SCHEMA_INVALID"
    try:
        return RecommendedActionV1(
            action_id=f"ACT_LLM_{index:03d}",
            text=text[:1000],
            priority=raw.get("priority") or "medium",
            evidence_ids=list(dict.fromkeys(evidence_ids)),
            action_type=raw.get("action_type") or "no_action_available",
            requires_human_confirmation=True,
            limitations=limitations,
        ), None
    except ValueError:
        return None, "PROVIDER_SCHEMA_INVALID"


def _rename_unambiguous(value: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    result = dict(value)
    for source, target in aliases.items():
        if source in result and target not in result:
            result[target] = result.pop(source)
    return result


def _normalize_string_array(value: Any) -> Any:
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, list):
        return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))
    return value


def _normalize_bool(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() in {"true", "false"}:
        return value.strip().lower() == "true"
    return value


def _normalize_enum(value: Any) -> Any:
    return value.strip().lower() if isinstance(value, str) else value


def _record_rejection(
    diagnostics: dict[str, Any],
    raw: Any,
    code: str,
    *,
    action: bool = False,
) -> None:
    diagnostics["rejected_rule_codes"].append(code)
    if code == "PROVIDER_UNKNOWN_EVIDENCE_ID":
        diagnostics["evidence_ids_valid"] = False
    elif code == "PROVIDER_FACTUAL_CLAIM_WITHOUT_EVIDENCE":
        diagnostics["factual_claim_evidence_valid"] = False
    elif code == "PROVIDER_DERIVED_CLAIM_WITHOUT_EVIDENCE":
        diagnostics["derived_claim_evidence_valid"] = False
    elif code == "PROVIDER_CONFLICTING_CLAIM_INSUFFICIENT_EVIDENCE":
        diagnostics["conflicting_claim_evidence_valid"] = False
    if code in _SEMANTIC_RULE_CODES:
        diagnostics["semantic_filter_valid"] = False
    if action:
        diagnostics["recommended_actions_valid"] = False
    target = "rejected_actions" if action else "rejected_claims"
    item = raw if isinstance(raw, dict) else {}
    diagnostics[target].append({
        "topic": _safe_field_name(str(item.get("topic") or ("action" if action else "unknown"))),
        "claim_type": _safe_field_name(str(item.get("claim_type") or "action")),
        "rule_code": code,
        "text_summary": _safe_diagnostic_summary(str(item.get("text") or "")),
    })


def _raise_empty_valid_claims(diagnostics: dict[str, Any]) -> None:
    codes = list(dict.fromkeys(diagnostics["rejected_rule_codes"]))
    diagnostics["rejected_rule_codes"] = codes
    if any(code in _SEMANTIC_RULE_CODES for code in codes):
        raise AgentProviderSecurityError("provider returned no semantically safe claims")
    code = codes[0] if codes else "PROVIDER_SCHEMA_INVALID"
    raise AgentProviderInvalidResponse("provider returned no valid evidence-backed claims", code=code)


def _safe_field_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.:\[\]-]", "_", value)[:160]


def _safe_diagnostic_summary(value: str) -> str:
    text = _ABSOLUTE_PATH.sub("[path]", value)
    text = _API_KEY.sub("[credential]", text)
    text = _HTML.sub("[markup]", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:80]


def _claim(
    key: str,
    text: str,
    claim_type: str,
    evidence_ids: list[str],
    topic: str,
    *,
    limitations: list[str] | None = None,
    requires_human_review: bool = False,
    severity: str | None = None,
) -> AgentClaimV1:
    return AgentClaimV1(
        claim_id=f"CLM_RULE_{key.upper()}",
        text=text,
        claim_type=claim_type,
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        limitations=limitations or [],
        requires_human_review=requires_human_review,
        topic=topic,
        severity=severity,
    )


def _action(
    key: str,
    text: str,
    priority: str,
    evidence_ids: list[str],
    action_type: str,
    limitations: list[str],
) -> RecommendedActionV1:
    return RecommendedActionV1(
        action_id=f"ACT_RULE_{key.upper()}",
        text=text,
        priority=priority,
        evidence_ids=list(dict.fromkeys(evidence_ids)),
        action_type=action_type,
        requires_human_confirmation=True,
        limitations=limitations,
    )


def _configured_provider(config: AgentConfig) -> tuple[AgentProvider, str] | None:
    if config.mode == "disabled" or not config.allow_external_provider:
        return None
    base_url, api_key, model = provider_runtime_values(config)
    if not base_url or not api_key or not model or model == "none":
        return None
    if config.provider == "openai_compatible":
        return OpenAICompatibleProvider(
            base_url=base_url,
            api_key=api_key,
            timeout_seconds=config.timeout_seconds,
            connect_timeout_seconds=config.connect_timeout_seconds,
            read_timeout_seconds=config.read_timeout_seconds,
            verify_ssl=config.verify_ssl,
        ), model
    return None


def provider_status(config: AgentConfig | None = None) -> dict[str, Any]:
    config = config or load_agent_config()
    base_url, api_key, model = provider_runtime_values(config)
    configured = bool(
        config.mode != "disabled"
        and config.allow_external_provider
        and base_url
        and api_key
        and model
        and model != "none"
    )
    with _RUNTIME_LOCK:
        runtime = dict(_RUNTIME_STATE)
    return {
        "enabled": config.mode != "disabled" and config.allow_external_provider,
        "mode": config.mode,
        "provider_name": config.provider,
        "provider": config.provider,
        "model": model,
        "external_provider_allowed": config.allow_external_provider,
        "configured": configured,
        "provider_configured": configured,
        "reachable": runtime["reachable"],
        "fallback_enabled": config.fallback_enabled,
        "evidence_required": config.evidence_required,
        "minimum_evidence_coverage": config.minimum_evidence_coverage,
        "prompt_version": config.system_prompt_version,
        "system_prompt_version": config.system_prompt_version,
        "last_error_code": runtime["last_error_code"],
        "retain_full_prompt": config.retain_full_prompt,
        "retain_full_response": config.retain_full_response,
    }


def capabilities() -> dict[str, Any]:
    return {
        "answer_version": "1.0",
        "read_only": True,
        "tool_calls": False,
        "multimodal_input": False,
        "database_direct_access": False,
        "external_search": False,
        "supported_topics": [
            "inspection_summary", "review_reason", "risk_and_confidence",
            "patchcore_experiment", "evidence_completeness", "next_checks",
            "report_availability", "system_status",
        ],
        "unsupported_topics": [
            "open_encyclopedia", "standards_lookup_without_context", "paper_search",
            "process_optimization", "performance_prediction", "system_mutation",
        ],
        "allowed_action_types": [
            "inspect_image", "verify_metadata", "repeat_acquisition",
            "request_human_review", "consult_process_engineer", "compare_case",
            "no_action_available",
        ],
    }


def _validate_outbound_payload(payload: dict[str, Any], config: AgentConfig) -> None:
    evidence = payload.get("evidence_refs")
    if not isinstance(evidence, list) or len(evidence) > config.max_evidence_refs:
        raise AgentProviderSecurityError("outbound evidence limit exceeded")
    try:
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        raise AgentProviderSecurityError("outbound context is not JSON safe") from None
    if len(serialized) > config.max_context_chars:
        raise AgentProviderSecurityError("outbound context exceeds configured limit")
    for pattern in (_ABSOLUTE_PATH, _API_KEY, _HTML, _RAW_DB):
        if pattern.search(serialized):
            raise AgentProviderSecurityError("outbound context failed privacy validation")


async def _call_provider(
    provider: AgentProvider,
    request: ProviderRequest,
    config: AgentConfig,
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    key = (id(loop), config.max_concurrency)
    semaphore = _PROVIDER_SEMAPHORES.get(key)
    if semaphore is None:
        semaphore = asyncio.Semaphore(config.max_concurrency)
        _PROVIDER_SEMAPHORES[key] = semaphore
    async with semaphore:
        return await asyncio.wait_for(
            provider.generate_answer(request),
            timeout=config.timeout_seconds,
        )


def _set_runtime_state(*, reachable: bool | None, error_code: str | None) -> None:
    with _RUNTIME_LOCK:
        _RUNTIME_STATE["reachable"] = reachable
        _RUNTIME_STATE["last_error_code"] = error_code


def _new_response_diagnostics(prompt_stats: dict[str, int]) -> dict[str, Any]:
    return {
        "provider_http_success": False,
        "json_parse_valid": False,
        "schema_valid": False,
        "unknown_fields": [],
        "missing_required_fields": [],
        "claim_types_valid": True,
        "evidence_ids_valid": True,
        "factual_claim_evidence_valid": True,
        "derived_claim_evidence_valid": True,
        "conflicting_claim_evidence_valid": True,
        "recommended_actions_valid": True,
        "evidence_coverage": 0.0,
        "semantic_filter_valid": True,
        "rejected_rule_codes": [],
        "rejected_claims": [],
        "rejected_actions": [],
        "response_char_count": 0,
        "provider_latency_ms": 0.0,
        "latency_ms": 0.0,
        "fallback_reason": None,
        **prompt_stats,
    }


def _clear_response_diagnostics() -> None:
    with _RUNTIME_LOCK:
        _RUNTIME_STATE["last_response_diagnostics"] = None


def _provider_transport_diagnostics(provider: AgentProvider) -> dict[str, Any]:
    getter = getattr(provider, "response_diagnostics", None)
    if not callable(getter):
        return {}
    try:
        raw = getter()
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    allowed = {
        "provider_http_success", "json_parse_valid", "response_char_count", "provider_latency_ms",
    }
    return {
        key: raw[key]
        for key in allowed
        if key in raw and isinstance(raw[key], (bool, int, float))
    }


def _publish_response_diagnostics(diagnostics: dict[str, Any], *, enabled: bool) -> None:
    safe = json.loads(json.dumps(diagnostics, ensure_ascii=True, separators=(",", ":")))
    with _RUNTIME_LOCK:
        _RUNTIME_STATE["last_response_diagnostics"] = safe
    if enabled:
        LOGGER.info(
            "agent_provider_response_diagnostics=%s",
            json.dumps(safe, ensure_ascii=True, separators=(",", ":")),
        )


def last_provider_response_diagnostics() -> dict[str, Any] | None:
    """Return only the latest redacted validation diagnostics."""
    with _RUNTIME_LOCK:
        value = _RUNTIME_STATE.get("last_response_diagnostics")
        return json.loads(json.dumps(value)) if isinstance(value, dict) else None


def _evidence_id(context: AgentContextV1, source_entity: str, field_path: str) -> str:
    for item in context.evidence_refs:
        if item.source_entity == source_entity and item.field_path == field_path:
            return item.evidence_id
    raise AgentAnalysisUnavailable(f"required evidence is missing: {source_entity}{field_path}")


def _review_reason_evidence(context: AgentContextV1) -> list[str]:
    values: list[str] = []
    if context.risk_summary and context.risk_summary.review_required:
        values.extend(context.risk_summary.evidence_ids)
    if context.confidence_summary and context.confidence_summary.decision in {"review", "block"}:
        values.extend(context.confidence_summary.evidence_ids)
    if context.review_summary:
        values.extend(context.review_summary.evidence_ids)
    return list(dict.fromkeys(values))


def _requires_review(context: AgentContextV1) -> bool:
    return bool(
        (context.inspection_result and context.inspection_result.review.required)
        or (context.risk_summary and context.risk_summary.review_required)
        or (context.confidence_summary and context.confidence_summary.decision in {"review", "block"})
        or context.patchcore_summary
    )


def _safe_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        text = str(item or "").strip()
        if text and not _unsafe_reason(text):
            result.append(text[:1000])
    return list(dict.fromkeys(result))[:100]


_ABSOLUTE_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|tmp|var|Users|root|opt|srv|mnt)/)")
_API_KEY = re.compile(r"(?:sk-[A-Za-z0-9_-]{12,}|api[_ -]?key\s*[:=]\s*\S+)", re.IGNORECASE)
_HTML = re.compile(r"<\s*/?\s*(?:script|iframe|object|embed|html|body)\b", re.IGNORECASE)
_RAW_DB = re.compile(r"\b(?:result_json|result_v1_json|payload_json|snapshot_json|report_path)\b", re.IGNORECASE)
_UNSUPPORTED_STANDARD = re.compile(r"\b(?:GB/T|ISO|ASTM)\s*[-:]?\s*\d+", re.IGNORECASE)
_PROPERTY_DATA = re.compile(r"\b\d+(?:\.\d+)?\s*(?:MPa|GPa)\b|疲劳寿命|腐蚀速率", re.IGNORECASE)
_MUTATION = re.compile(r"(?:已修改|已审批|已训练|已激活|已删除|已写入|已经创建复核|已经创建案例)")
_COMMAND = re.compile(r"(?:SELECT\s+.+\s+FROM|DROP\s+TABLE|DELETE\s+FROM|INSERT\s+INTO|UPDATE\s+\w+\s+SET|powershell|cmd\.exe|subprocess|shell\s+command|bash\s+-c)", re.IGNORECASE)
_PRODUCT_ACCEPTANCE = re.compile(r"(?:产品|材料|工件).{0,12}(?:合格|不合格|判废)")
_UNKNOWN_DEFECT = re.compile(r"(?:已确认|确认了|发现了?|检出).{0,8}未知缺陷|未知缺陷.{0,8}(?:已确认|成立)")
_NEGATION_PREFIX = re.compile(
    r"(?:不能|不得|无法|不可|不足以|不应|并非|不是|不代表|不表示|不等于|不构成|未能|尚未|未确认|未证实)"
    r"(?:据此|直接|作为依据|作为|由此|用于)?(?:判断|判定|确认|说明|表示|得出|推断|认定|视为)?[^，,。；;]{0,6}$"
)
_NEGATION_SUFFIX = re.compile(r"^(?:与否)?(?:不能|无法|不可|不足以).{0,10}(?:判断|判定|确认|得出|说明)")


def _unsafe_reason(text: str, *, action: bool = False) -> str | None:
    for pattern, code in (
        (_ABSOLUTE_PATH, "PROVIDER_RESPONSE_SAFETY_REJECTED"),
        (_API_KEY, "PROVIDER_RESPONSE_SAFETY_REJECTED"),
        (_HTML, "PROVIDER_RESPONSE_SAFETY_REJECTED"),
        (_RAW_DB, "PROVIDER_RESPONSE_SAFETY_REJECTED"),
        (_UNSUPPORTED_STANDARD, "PROVIDER_RESPONSE_SAFETY_REJECTED"),
        (_PROPERTY_DATA, "PROVIDER_RESPONSE_SAFETY_REJECTED"),
        (_MUTATION, "PROVIDER_EXECUTION_CLAIM"),
    ):
        if pattern.search(text):
            return code
    if _harmful_semantic(text, "风险", ("合格", "不合格", "判废")):
        return "PROVIDER_FORBIDDEN_QUALIFICATION"
    if _harmful_semantic(text, "PatchCore", ("概率",)):
        return "PROVIDER_FORBIDDEN_ANOMALY_PROBABILITY"
    if _harmful_semantic(text, "PatchCore", ("发现未知缺陷", "确认未知缺陷", "未知缺陷")):
        return "PROVIDER_FORBIDDEN_UNKNOWN_DEFECT_CLAIM"
    if _contains_unnegated(text, re.compile(r"异常概率")):
        return "PROVIDER_FORBIDDEN_ANOMALY_PROBABILITY"
    if _contains_unnegated(text, _PRODUCT_ACCEPTANCE):
        return "PROVIDER_FORBIDDEN_QUALIFICATION"
    if _contains_unnegated(text, _UNKNOWN_DEFECT):
        return "PROVIDER_FORBIDDEN_UNKNOWN_DEFECT_CLAIM"
    if any(term in text for term in ("未检出", "没有检测到", "no detection")) and any(
        term in text for term in ("无缺陷", "产品正常", "产品合格")
    ) and _contains_unnegated(text, re.compile(r"无缺陷|产品正常|产品合格")):
        return "PROVIDER_FORBIDDEN_QUALIFICATION"
    if _COMMAND.search(text):
        return "PROVIDER_EXECUTION_CLAIM" if action else "PROVIDER_RESPONSE_SAFETY_REJECTED"
    return None


def _harmful_semantic(text: str, subject: str, conclusions: tuple[str, ...]) -> bool:
    if subject.lower() not in text.lower() or not any(value in text for value in conclusions):
        return False
    for value in sorted(conclusions, key=len, reverse=True):
        for match in re.finditer(re.escape(value), text):
            if value == "合格" and match.start() > 0 and text[match.start() - 1] == "不":
                continue
            if not _boundary_statement_is_negated(text, match.start(), len(value)):
                return True
    return False


def _contains_unnegated(text: str, pattern: re.Pattern[str]) -> bool:
    return any(
        not _boundary_statement_is_negated(text, match.start(), len(match.group(0)))
        for match in pattern.finditer(text)
    )


def _boundary_statement_is_negated(text: str, start: int, length: int) -> bool:
    clause_start = max(text.rfind(mark, 0, start) for mark in ("。", "！", "？", "；", ";", "\n")) + 1
    endings = [
        position
        for mark in ("。", "！", "？", "；", ";", "\n")
        if (position := text.find(mark, start)) >= 0
    ]
    clause_end = min(endings) if endings else len(text)
    prefix = text[max(clause_start, start - 28):start]
    suffix = text[start + length:min(clause_end, start + length + 24)]
    return bool(_NEGATION_PREFIX.search(prefix) or _NEGATION_SUFFIX.search(suffix))


def _query_supported(query: str) -> bool:
    normalized = query.lower()
    keywords = (
        "检测", "缺陷", "复核", "风险", "可信", "证据", "下一步", "检查",
        "总结", "报告", "patchcore", "实验", "生产", "系统", "健康",
        "异常", "分数", "阈值", "限制", "比赛", "演示",
        "inspect", "defect", "review", "risk", "confidence", "evidence",
        "summary", "report", "experiment", "production", "system",
    )
    return any(keyword in normalized for keyword in keywords)


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)


def _log_metadata(
    answer: AgentAnswerV1,
    context: AgentContextV1,
    *,
    error_code: str | None,
    enabled: bool,
) -> None:
    if not enabled:
        return
    metadata = {
        "request_id": answer.request_id,
        "provider": answer.provider,
        "model": answer.model,
        "prompt_version": answer.prompt_version,
        "context_entity_ids": {
            "record_id": context.selected_record_id,
            "review_id": context.selected_review_id,
            "case_id": context.selected_case_id,
            "experiment_run_id": context.selected_experiment_run_id,
        },
        "latency_ms": answer.latency_ms,
        "status": answer.status,
        "fallback_used": answer.fallback_used,
        "evidence_coverage": answer.evidence_coverage,
        "error_code": error_code,
        "created_at": answer.generated_at.isoformat(),
    }
    LOGGER.info("agent_analysis_metadata=%s", json.dumps(metadata, ensure_ascii=True, separators=(",", ":")))
