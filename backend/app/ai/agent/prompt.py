"""Versioned prompt and compact semantic projection for the read-only agent."""

from __future__ import annotations

import json
import re
from typing import Any

from backend.app.schemas.agent_answer import AgentClaimV1
from backend.app.schemas.agent_context import AgentContextV1, EvidenceRef


SYSTEM_PROMPT_VERSION = "materialinspect-readonly-v2.1"
SYSTEM_PROMPT = """你是材料表面缺陷只读分析助手。只能依据输入中的只读上下文回答，不能补充外部事实，不能调用工具，也不能声称执行过操作。

输出约束：
1. 只输出一个合法 JSON 对象，不输出 Markdown 代码块、HTML、前后说明或额外字段。
2. claims、recommended_actions、limitations 必须是数组；requires_human_review 必须是布尔值。
3. 每条 factual 或 derived claim 必须引用 evidence_refs 中实际列出的 evidence_id；禁止生成、猜测或改写 evidence_id。
4. derived、advisory、unavailable、conflicting 必须给出 limitations；conflicting 至少引用两条真实且互相冲突的证据。数据不足时使用 unavailable。
5. evidence_ids 只能从输入复制。示例占位符 <USE_EXISTING_EVIDENCE_ID_FROM_INPUT> 必须替换为输入中已有 ID，绝不能照抄占位符。
6. recommended_actions 只能使用 required_output 列出的 action_type，必须引用有效证据、给出 limitations，并设置 requires_human_confirmation=true。
7. 风险分数只表示复核优先级，不能据此判定产品合格、不合格或报废。
8. PatchCore anomaly_score 是距离或异常度分数，不是概率；provisional threshold 不是生产阈值；不能确认未知缺陷，不能据此得出产品质量或生产适用性结论。
9. YOLO 未检出不能解释为无缺陷。案例只能作为历史参考，不能作为标准答案。
10. 禁止虚构标准编号、材料牌号、论文、材料性能、工艺参数；禁止自动判废、审批、训练、激活、写库或其他执行性结论。

最小合法 JSON 示例（evidence_id 占位符必须替换为输入中真实存在的 ID）：
{"summary":"只读分析摘要","claims":[{"text":"基于所引证据的事实","claim_type":"factual","evidence_ids":["<USE_EXISTING_EVIDENCE_ID_FROM_INPUT>"],"limitations":[],"requires_human_review":false,"topic":"evidence","severity":"info"}],"recommended_actions":[],"limitations":["仅依据当前上下文。"],"requires_human_review":false}
"""


def build_prompt_payload(
    query: str,
    context: AgentContextV1,
    base_claims: list[AgentClaimV1],
    max_chars: int,
) -> tuple[dict[str, Any], set[str], bool, dict[str, int]]:
    """Build evidence-atomic JSON and report pre/post compression sizes."""
    evidence_by_id = {item.evidence_id: item for item in context.evidence_refs}
    blocks = _priority_blocks(context)
    uncompressed = _base_payload(query, context)
    uncompressed["rule_based_claims"] = [item.model_dump(mode="json") for item in base_claims]
    uncompressed["context"] = dict(blocks)
    uncompressed["evidence_refs"] = [_full_evidence(item) for item in context.evidence_refs]
    chars_before = _size(uncompressed)

    payload = _base_payload(query, context)
    retained: set[str] = set()
    truncated = False

    # Baseline claims and their cited evidence are added atomically. Evidence
    # values already expressed by a baseline claim are not duplicated.
    for claim in base_claims:
        claim_json = claim.model_dump(mode="json")
        claim_json["limitations"] = _dedupe_strings(claim_json.get("limitations"))
        claim_evidence = [
            evidence_by_id[evidence_id]
            for evidence_id in claim.evidence_ids
            if evidence_id in evidence_by_id and evidence_id not in retained
        ]
        previous_claims = payload["rule_based_claims"]
        previous_evidence = payload["evidence_refs"]
        payload["rule_based_claims"] = [*previous_claims, claim_json]
        payload["evidence_refs"] = [
            *previous_evidence,
            *[_compact_evidence(item, include_value_summary=False) for item in claim_evidence],
        ]
        if _size(payload) <= max_chars:
            ids = {item.evidence_id for item in claim_evidence}
            retained.update(ids)
        else:
            payload["rule_based_claims"] = previous_claims
            payload["evidence_refs"] = previous_evidence
            truncated = True

    # Directly query-relevant evidence is retained before secondary context.
    ordered_evidence = sorted(
        context.evidence_refs,
        key=lambda item: _evidence_relevance(query, item),
        reverse=True,
    )
    for item in ordered_evidence:
        if item.evidence_id in retained:
            continue
        payload["evidence_refs"].append(_compact_evidence(item, include_value_summary=True))
        if _size(payload) > max_chars:
            payload["evidence_refs"].pop()
            truncated = True
            continue
        retained.add(item.evidence_id)

    # Structured summaries are useful but lower priority than citable evidence.
    for name, block in blocks:
        candidate = dict(payload["context"])
        candidate[name] = block
        payload["context"] = candidate
        if _size(payload) > max_chars:
            payload["context"].pop(name, None)
            truncated = True

    if _size(payload) > max_chars:
        payload["query"] = query[: max(64, min(len(query), 512))]
        truncated = True
    chars_after = _size(payload)
    return payload, retained, truncated, {
        "prompt_chars_before_compression": chars_before,
        "prompt_chars_after_compression": chars_after,
        "prompt_chars_saved": max(0, chars_before - chars_after),
        "evidence_count_before": len(context.evidence_refs),
        "evidence_count_after": len(retained),
    }


def _base_payload(query: str, context: AgentContextV1) -> dict[str, Any]:
    return {
        "prompt_version": SYSTEM_PROMPT_VERSION,
        "query": query,
        "selected_entities": {
            "record_id": context.selected_record_id,
            "review_id": context.selected_review_id,
            "case_id": context.selected_case_id,
            "experiment_run_id": context.selected_experiment_run_id,
        },
        "required_output": {
            "additional_properties": False,
            "required_fields": [
                "summary", "claims", "recommended_actions", "limitations", "requires_human_review",
            ],
            "summary": "string; non-factual overview only",
            "claims": {
                "type": "array",
                "required_item_fields": [
                    "text", "claim_type", "evidence_ids", "limitations",
                    "requires_human_review", "topic", "severity",
                ],
                "claim_type": ["factual", "derived", "advisory", "unavailable", "conflicting"],
                "severity": ["info", "low", "medium", "high", "critical", None],
            },
            "recommended_actions": {
                "type": "array",
                "required_item_fields": [
                    "text", "priority", "evidence_ids", "action_type",
                    "requires_human_confirmation", "limitations",
                ],
                "action_type": [
                    "inspect_image", "verify_metadata", "repeat_acquisition", "request_human_review",
                    "consult_process_engineer", "compare_case", "no_action_available",
                ],
            },
            "limitations": "array of strings",
            "requires_human_review": "boolean",
        },
        "rule_based_claims": [],
        "context": {},
        "evidence_refs": [],
    }


def _priority_blocks(context: AgentContextV1) -> list[tuple[str, Any]]:
    result = context.inspection_result
    inspection = None
    if result:
        inspection = {
            "status": result.status,
            "quality": result.quality.model_dump(mode="json"),
            "defects": [
                {
                    "defect_id": item.defect_id,
                    "class_name": item.class_name,
                    "model_score": item.confidence,
                }
                for item in result.defects
            ],
            "quantification": result.quantification.model_dump(mode="json"),
            "review_required": result.review.required,
            "review_reasons": result.review.reasons,
        }
    summaries = (
        ("risk_summary", context.risk_summary),
        ("confidence_summary", context.confidence_summary),
        ("review_summary", context.review_summary),
        ("inspection", inspection),
        ("patchcore_summary", context.patchcore_summary),
        ("case_summary", context.case_summary),
        ("report_summary", context.report_summary),
        ("system_status", context.system_status),
    )
    return [
        (name, _dedupe_nested(value.model_dump(mode="json") if hasattr(value, "model_dump") else value))
        for name, value in summaries
        if value is not None
    ]


def _compact_evidence(item: EvidenceRef, *, include_value_summary: bool) -> dict[str, Any]:
    compact: dict[str, Any] = {
        "evidence_id": item.evidence_id,
        "display_label": item.display_label,
        "confidence": {
            "level": item.confidence.level,
            "basis": item.confidence.basis,
            "is_probability": False,
        },
        "limitations": _dedupe_strings(item.limitations),
        "available": item.available,
    }
    if include_value_summary:
        compact["value_summary"] = item.value_summary
    return compact


def _full_evidence(item: EvidenceRef) -> dict[str, Any]:
    return item.model_dump(mode="json")


def _evidence_relevance(query: str, item: EvidenceRef) -> tuple[int, int]:
    query_terms = {term.lower() for term in re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]{2,}", query)}
    searchable = f"{item.display_label} {item.value_summary} {item.field_path}".lower()
    matches = sum(1 for term in query_terms if term in searchable)
    direct = 1 if item.evidence_type in {"direct_field", "human_review", "experimental_result"} else 0
    return matches, direct


def _dedupe_strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))


def _dedupe_nested(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _dedupe_nested(item) for key, item in value.items()}
    if isinstance(value, list):
        normalized = [_dedupe_nested(item) for item in value]
        if all(isinstance(item, str) for item in normalized):
            return list(dict.fromkeys(normalized))
        return normalized
    return value


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
