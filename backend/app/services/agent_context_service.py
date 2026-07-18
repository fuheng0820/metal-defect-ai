"""Read-only, evidence-grounded AgentContextV1 assembly.

This module deliberately uses narrow service projections. It never persists a
normalized legacy result and never exposes raw JSON columns, event payloads,
operation-log details, or private filesystem paths.
"""

from __future__ import annotations

import re
import uuid
import hashlib
from datetime import datetime, timezone
from typing import Any

from ai_engine.detection.yolo_detector import get_yolo_status
from src.services.segmentation_service import get_segmentation_model_status

from backend.app.schemas.agent_context import (
    AccessScopeV1,
    AgentContextV1,
    CaseSummaryV1,
    ConfidenceSummaryV1,
    DataFreshnessV1,
    EvidenceConfidence,
    EvidenceRef,
    PatchCoreSummaryV1,
    ReportSummaryV1,
    ReviewSummaryV1,
    RiskSummaryV1,
    SystemStatusV1,
)
from backend.app.schemas.inspection_result import InspectionResultV1
from backend.app.services import (
    anomaly_service,
    formal_case_service,
    patchcore_experiment_service,
    record_service,
    review_service,
)
from backend.app.services.result_normalizer import inspection_result_to_public_dict


class AgentContextError(RuntimeError):
    """Base error for safe context assembly."""


class AgentContextNotFoundError(AgentContextError):
    """A selected source entity does not exist."""


class AgentContextSelectionError(AgentContextError):
    """Selected entities do not belong to the same evidence chain."""


def build_record_context(
    record_id: str,
    *,
    query: str | None = None,
    request_id: str | None = None,
    include_system: bool = False,
) -> AgentContextV1:
    return build_combined_context(
        record_id=record_id,
        query=query or "解释当前检测记录及其证据边界。",
        request_id=request_id,
        include_system=include_system,
    )


def build_review_context(
    review_id: str,
    *,
    query: str | None = None,
    request_id: str | None = None,
    include_system: bool = False,
) -> AgentContextV1:
    return build_combined_context(
        review_id=review_id,
        query=query or "解释当前人工复核任务及关联检测证据。",
        request_id=request_id,
        include_system=include_system,
    )


def build_case_context(
    case_id: str,
    *,
    query: str | None = None,
    request_id: str | None = None,
    include_system: bool = False,
) -> AgentContextV1:
    return build_combined_context(
        case_id=case_id,
        query=query or "解释当前正式案例及其证据限制。",
        request_id=request_id,
        include_system=include_system,
    )


def build_experiment_context(
    run_id: str,
    *,
    query: str | None = None,
    request_id: str | None = None,
    include_system: bool = False,
) -> AgentContextV1:
    return build_combined_context(
        experiment_run_id=run_id,
        query=query or "解释当前 PatchCore 隔离实验结果及其限制。",
        request_id=request_id,
        include_system=include_system,
    )


def build_system_context(
    *,
    query: str | None = None,
    request_id: str | None = None,
    operation_log_limit: int = 10,
) -> AgentContextV1:
    return build_combined_context(
        query=query or "解释当前系统健康状态。",
        request_id=request_id,
        include_system=True,
        operation_log_limit=operation_log_limit,
    )


def build_combined_context(
    *,
    record_id: str | None = None,
    review_id: str | None = None,
    case_id: str | None = None,
    experiment_run_id: str | None = None,
    query: str = "汇总所选实体的只读证据。",
    request_id: str | None = None,
    include_system: bool = False,
    operation_log_limit: int = 0,
) -> AgentContextV1:
    """Assemble compatible sources in memory and validate the frozen contract."""
    assembled_at = datetime.now(timezone.utc)
    request_id = _clean_identifier(request_id) or f"AGREQ_{uuid.uuid4().hex[:16].upper()}"
    record_id = _optional_identifier(record_id, "record_id")
    review_id = _optional_identifier(review_id, "review_id")
    case_id = _optional_identifier(case_id, "case_id")
    experiment_run_id = _optional_identifier(experiment_run_id, "experiment_run_id")

    evidence: list[EvidenceRef] = []
    warnings: list[str] = []
    freshness: dict[str, datetime | None] = {}
    allowed_sources: set[str] = set()
    extensions: dict[str, Any] = {}

    case_data = _read_case(case_id) if case_id else None
    if case_data:
        record_id = _merge_selection("record_id", record_id, case_data.get("record_id"))
        review_id = _merge_selection("review_id", review_id, case_data.get("review_id"))

    review_data = _read_review(review_id) if review_id else None
    if review_data:
        record_id = _merge_selection("record_id", record_id, review_data.get("record_id"))

    inspection_result = _read_public_inspection(record_id) if record_id else None
    confidence_summary = None
    risk_summary = None
    report_summary = None
    review_summary = None
    case_summary = None
    patchcore_summary = None
    system_status = None

    if inspection_result is not None:
        allowed_sources.add("inspection_result")
        freshness["inspection_result"] = inspection_result.created_at
        record_evidence = _inspection_evidence(inspection_result)
        evidence.extend(record_evidence)
        confidence_summary = _confidence_summary(inspection_result, record_evidence)
        risk_summary = _risk_summary(inspection_result, record_evidence)
        warnings.extend(_clean_text_list(inspection_result.warnings))
        if inspection_result.confidence and inspection_result.confidence.assessment_source == "runtime_derived":
            warnings.append("可信度由当前规则在读取时派生，未写回历史记录。")
        report_data = record_service.get_report_metadata_public(record_id or "")
        if report_data:
            report_summary, report_evidence = _report_summary(report_data)
            evidence.extend(report_evidence)
            allowed_sources.add("report")
            freshness["report"] = _parse_datetime(report_data.get("created_at"))

    if review_data is not None:
        review_summary, review_evidence = _review_summary(review_data)
        evidence.extend(review_evidence)
        allowed_sources.update({"review_task"})
        if review_data.get("conclusion"):
            allowed_sources.add("review_conclusion")
        freshness["review_task"] = _parse_datetime(
            review_data.get("completed_at") or review_data.get("updated_at")
        )
        if not review_data.get("conclusion"):
            warnings.append("该复核任务尚无结构化人工结论，不能推断人工最终判断。")

    if case_data is not None:
        case_summary, case_evidence = _case_summary(case_data)
        evidence.extend(case_evidence)
        allowed_sources.add("formal_case")
        freshness["formal_case"] = _parse_datetime(case_data.get("updated_at"))
        warnings.append("案例库内容仅用于历史参考，不是产品标准或正式答案。")

    if experiment_run_id:
        run_data, model_data = _read_experiment(experiment_run_id)
        patchcore_summary, run_evidence = _patchcore_summary(run_data, model_data)
        evidence.extend(run_evidence)
        allowed_sources.update({"patchcore_experiment_run", "patchcore_experiment_model"})
        freshness["patchcore_experiment_run"] = _parse_datetime(
            run_data.get("completed_at") or run_data.get("created_at")
        )
        warnings.append("PatchCore 结果来自隔离实验；高分不表示发现未知缺陷。")

    if include_system:
        system_status, system_evidence = _system_summary(assembled_at)
        evidence.extend(system_evidence)
        allowed_sources.add("system_health")
        freshness["system_health"] = assembled_at
        if operation_log_limit:
            public_logs = record_service.list_operation_logs_public(operation_log_limit)
            extensions["operation_logs"] = public_logs
            allowed_sources.add("operation_log")
            for item in public_logs:
                evidence.append(_operation_log_evidence(item))

    if not any((record_id, review_id, case_id, experiment_run_id, include_system)):
        raise AgentContextSelectionError("至少选择一个实体，或启用 system context。")

    return AgentContextV1(
        request_id=request_id,
        query=_clean_text(query, "汇总所选实体的只读证据。")[:4000],
        selected_record_id=record_id,
        selected_review_id=review_id,
        selected_case_id=case_id,
        selected_experiment_run_id=experiment_run_id,
        inspection_result=inspection_result,
        confidence_summary=confidence_summary,
        risk_summary=risk_summary,
        review_summary=review_summary,
        case_summary=case_summary,
        patchcore_summary=patchcore_summary,
        report_summary=report_summary,
        system_status=system_status,
        evidence_refs=_deduplicate_evidence(evidence),
        warnings=list(dict.fromkeys(_clean_text_list(warnings))),
        data_freshness=DataFreshnessV1(
            assembled_at=assembled_at,
            source_observed_at=freshness,
            stale=False,
            notes=["system health 是装配时点快照；历史实体按其持久化时间标记。"],
        ),
        access_scope=AccessScopeV1(allowed_sources=sorted(allowed_sources)),
        extensions=extensions,
    )


def _read_public_inspection(record_id: str) -> InspectionResultV1:
    try:
        result = record_service.get_inspection_result_v1(record_id)
    except record_service.InspectionResultReadError as exc:
        raise AgentContextError(str(exc)) from exc
    if result is None:
        raise AgentContextNotFoundError("检测记录不存在。")
    return InspectionResultV1.model_validate(inspection_result_to_public_dict(result))


def _read_review(review_id: str) -> dict[str, Any]:
    try:
        return review_service.get_review_task(review_id)
    except review_service.ReviewNotFoundError as exc:
        raise AgentContextNotFoundError("人工复核任务不存在。") from exc


def _read_case(case_id: str) -> dict[str, Any]:
    try:
        return formal_case_service.get_case(case_id)
    except formal_case_service.FormalCaseNotFoundError as exc:
        raise AgentContextNotFoundError("正式案例不存在。") from exc


def _read_experiment(run_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        run = patchcore_experiment_service.get_run(run_id)
        model = patchcore_experiment_service.get_experimental_model(str(run.get("model_id") or ""))
        return run, model
    except patchcore_experiment_service.ExperimentModelNotFound as exc:
        raise AgentContextNotFoundError("PatchCore 实验运行或模型不存在。") from exc
    except patchcore_experiment_service.ExperimentModelUnavailable as exc:
        raise AgentContextError("PatchCore 实验模型当前不可读取。") from exc


def _inspection_evidence(result: InspectionResultV1) -> list[EvidenceRef]:
    record_id = str(result.record_id)
    refs = [
        _evidence(
            "inspection_result", record_id, "$", "检测记录概况",
            f"状态={result.status}；缺陷实例数={len(result.defects)}。",
            created_at=result.created_at,
        ),
        _evidence(
            "inspection_result", record_id, "$.quality", "图像质量",
            f"状态={result.quality.status}；门控={result.quality.gate_decision}；分数={result.quality.score}。",
            created_at=result.created_at,
            limitations=["图像质量分是工程检查结果，不代表检测正确率。"],
        ),
        _evidence(
            "inspection_result", record_id, "$.risk", "风险摘要",
            f"级别={result.risk.level or 'unknown'}；分数={result.risk.score}；需复核={result.risk.review_required}。",
            created_at=result.created_at,
            limitations=["风险分仅用于启发式复核优先级，不是产品合格结论。"],
        ),
    ]
    quality_v1 = result.quality.quality_assessment_v1
    if quality_v1 is not None:
        profile = quality_v1.extensions.get("threshold_profile") or quality_v1.thresholds.get("profile") or "unknown"
        enforcement = quality_v1.extensions.get("enforcement_mode", "shadow")
        scope = quality_v1.extensions.get("enforcement_scope", "technical_only")
        refs.append(_evidence(
            "inspection_result",
            record_id,
            "$.quality.quality_assessment_v1",
            "ImageQualityEvaluatorV1 门控评估",
            (
                f"状态={quality_v1.status}，建议决策={quality_v1.decision}，profile={profile}，"
                f"执行模式={enforcement}，scope={scope}；本记录未触发技术性阻断。"
            ),
            created_at=result.created_at,
            limitations=[
                "当前只执行 technical_only 门控；经验阈值仍为 provisional，不代表产品合格性或缺陷判断。",
                "V1 pass 不代表图像必然可靠；V1 reject 也不代表产品不合格。",
            ],
        ))
    if result.confidence:
        refs.append(_evidence(
            "inspection_result", record_id, "$.confidence", "可信度摘要",
            f"状态={result.confidence.status}；工程分={result.confidence.score}；决策={result.confidence.decision}。",
            created_at=result.confidence.assessed_at,
            evidence_type="derived_summary",
            confidence_basis="derived_summary",
            limitations=["该分数未经概率校准，不是正确概率或合格概率。"],
        ))
    for index, defect in enumerate(result.defects):
        artifact_url = defect.segmentation.mask_artifact.url if defect.segmentation and defect.segmentation.mask_artifact else None
        refs.append(_evidence(
            "inspection_result", record_id, f"$.defects[{index}]", f"缺陷 {defect.defect_id}",
            f"类别={defect.class_name}；模型分数={defect.confidence}；面积占比={defect.geometry.area_ratio}。",
            created_at=result.created_at,
            artifact_url=_public_url(artifact_url),
            limitations=["检测模型分数不是缺陷真实存在的概率。"],
        ))
    return refs


def _confidence_summary(result: InspectionResultV1, refs: list[EvidenceRef]) -> ConfidenceSummaryV1 | None:
    item = result.confidence
    if item is None:
        return None
    evidence_id = _find_evidence_id(refs, "$.confidence")
    return ConfidenceSummaryV1(
        evidence_ids=[evidence_id],
        status=item.status,
        decision=item.decision,
        score=item.score,
        assessment_source=item.assessment_source,
        review_priority=item.review_priority,
        reason_codes=[reason.code for reason in item.reasons],
        provisional=item.provisional,
        limitations=_clean_text_list(item.warnings),
    )


def _risk_summary(result: InspectionResultV1, refs: list[EvidenceRef]) -> RiskSummaryV1:
    return RiskSummaryV1(
        evidence_ids=[_find_evidence_id(refs, "$.risk")],
        score=result.risk.score,
        level=result.risk.level,
        review_required=result.risk.review_required,
        provisional=result.risk.provisional,
        factor_labels=sorted(str(key) for key in result.risk.factors)[:100],
        limitations=["风险评分不是国家、行业或企业产品接收标准。"],
    )


def _review_summary(task: dict[str, Any]) -> tuple[ReviewSummaryV1, list[EvidenceRef]]:
    review_id = str(task["review_id"])
    conclusion = task.get("conclusion")
    if hasattr(conclusion, "model_dump"):
        conclusion_data = conclusion.model_dump(mode="json")
    else:
        conclusion_data = conclusion if isinstance(conclusion, dict) else {}
    decisions = conclusion_data.get("defect_reviews") or []
    counts: dict[str, int] = {}
    for item in decisions:
        decision = str(item.get("decision") or "unknown") if isinstance(item, dict) else "unknown"
        counts[decision] = counts.get(decision, 0) + 1
    refs = [_evidence(
        "review_task", review_id, "$", "人工复核任务",
        f"状态={task.get('status')}；优先级={task.get('priority')}；来源={task.get('source')}。",
        created_at=_parse_datetime(task.get("updated_at") or task.get("created_at")),
        evidence_type="human_review" if conclusion_data else "direct_field",
        confidence_basis="human_review" if conclusion_data else "direct_field",
        limitations=[] if conclusion_data else ["任务尚无结构化人工结论。"],
    )]
    if conclusion_data:
        refs.append(_evidence(
            "review_conclusion", review_id, "$.conclusion.record_decision", "人工复核结论",
            f"记录结论={conclusion_data.get('record_decision')}；逐缺陷结论数={len(decisions)}。",
            created_at=_parse_datetime(conclusion_data.get("reviewed_at") or task.get("completed_at")),
            evidence_type="human_review",
            confidence_basis="human_review",
            limitations=["这是人工记录的复核结论，不自动构成产品接收标准。"],
        ))
    return ReviewSummaryV1(
        evidence_ids=[item.evidence_id for item in refs],
        review_id=review_id,
        record_id=str(task["record_id"]),
        status=str(task["status"]),
        priority=str(task["priority"]),
        source=str(task["source"]),
        record_decision=conclusion_data.get("record_decision") or task.get("outcome"),
        defect_decision_counts=counts,
        reviewed_at=_parse_datetime(conclusion_data.get("reviewed_at") or task.get("completed_at")),
        human_authored=bool(conclusion_data),
        limitations=_clean_text_list(task.get("warnings") or []),
    ), refs


def _case_summary(case: dict[str, Any]) -> tuple[CaseSummaryV1, list[EvidenceRef]]:
    case_id = str(case["case_id"])
    ref = _evidence(
        "formal_case", case_id, "$", "正式案例摘要",
        f"版本={case.get('case_version')}；状态={case.get('status')}；类型={case.get('case_type')}。",
        created_at=_parse_datetime(case.get("updated_at") or case.get("created_at")),
        evidence_type="derived_summary",
        confidence_basis="human_review",
        limitations=["正式案例是经治理的历史参考，不是产品标准答案。"],
    )
    return CaseSummaryV1(
        evidence_ids=[ref.evidence_id],
        case_id=case_id,
        record_id=str(case["record_id"]),
        review_id=str(case["review_id"]),
        candidate_id=str(case["candidate_id"]),
        case_version=int(case["case_version"]),
        status=str(case["status"]),
        case_type=str(case["case_type"]),
        evidence_status=str(case.get("evidence_status") or "unknown"),
        training_relevance=str(case.get("training_relevance") or "unknown"),
        final_class_summary=case.get("final_class_summary") or {},
        limitations=["不得把案例内容解释为正式标准答案。"],
    ), [ref]


def _report_summary(report: dict[str, Any]) -> tuple[ReportSummaryV1, list[EvidenceRef]]:
    record_id = str(report["record_id"])
    url = _public_url(report.get("report_url"))
    ref = _evidence(
        "report", str(report.get("report_id") or record_id), "$.report_url", "检测报告",
        f"HTML 报告可用={bool(url)}。",
        created_at=_parse_datetime(report.get("created_at")),
        evidence_type="artifact",
        confidence_basis="derived_summary",
        artifact_url=url,
        limitations=["报告是结构化检测结果的展示派生物，不是独立新证据。"],
    )
    return ReportSummaryV1(
        evidence_ids=[ref.evidence_id],
        report_id=str(report.get("report_id")) if report.get("report_id") else None,
        record_id=record_id,
        available=bool(url),
        artifact_url=url,
        created_at=_parse_datetime(report.get("created_at")),
        report_kind="html",
        limitations=["报告不得被重复计权以增强结论。"],
    ), [ref]


def _patchcore_summary(run: dict[str, Any], model: dict[str, Any]) -> tuple[PatchCoreSummaryV1, list[EvidenceRef]]:
    run_id = str(run["run_id"])
    source_dataset = str(model.get("source_dataset") or "") or None
    limitations = [
        "分数是原始 patch 距离，不是概率。",
        "超过实验阈值不等于发现未知缺陷。",
        "实验模型未经目标冷轧钢生产域验证，也未激活。",
        *_clean_text_list(model.get("limitations") or []),
    ]
    ref = _evidence(
        "patchcore_experiment_run", run_id, "$.anomaly_score", "PatchCore 实验分数",
        f"状态={run.get('status')}；原始距离={run.get('anomaly_score')}；阈值={run.get('threshold')}；超过阈值={run.get('is_anomalous')}。",
        created_at=_parse_datetime(run.get("completed_at") or run.get("created_at")),
        evidence_type="experimental_result",
        confidence_basis="direct_field",
        artifact_url=_public_url(run.get("overlay_ref") or run.get("heatmap_ref")),
        limitations=limitations,
    )
    return PatchCoreSummaryV1(
        evidence_ids=[ref.evidence_id],
        run_id=run_id,
        model_id=str(run["model_id"]),
        status=str(run["status"]),
        anomaly_score=run.get("anomaly_score"),
        threshold=run.get("threshold"),
        is_above_threshold=run.get("is_anomalous"),
        provisional=bool(run.get("provisional", True)),
        model_validated=bool(model.get("validated")),
        model_active=bool(model.get("active")),
        source_dataset=source_dataset,
        target_domain_match="mismatched" if source_dataset in {"KolektorSDD2", "KSDD2"} else "unknown",
        limitations=limitations,
    ), [ref]


def _system_summary(observed_at: datetime) -> tuple[SystemStatusV1, list[EvidenceRef]]:
    active_model = record_service.get_active_model()
    detector = get_yolo_status(str(active_model.get("id")) if active_model else None)
    segmenter = get_segmentation_model_status()
    patchcore = anomaly_service.runtime_health()
    detector_available = bool(detector.get("yolo_available"))
    segmenter_available = bool(segmenter.get("implementation_ready"))
    status = "ok" if detector_available else "degraded"
    ref = _evidence(
        "system_health", "current", "$", "系统健康快照",
        f"状态={status}；检测器可用={detector_available}；分割器可用={segmenter_available}。",
        created_at=observed_at,
        evidence_type="system_status",
        confidence_basis="system_observation",
        limitations=["健康状态只代表当前观测时点，不代表长期稳定性或模型质量。"],
    )
    return SystemStatusV1(
        evidence_ids=[ref.evidence_id],
        status=status,
        database_available=True,
        active_detector_id=str(active_model.get("id")) if active_model else None,
        detector_available=detector_available,
        segmenter_available=segmenter_available,
        active_patchcore_id=str(patchcore.get("active_model_id")) if patchcore.get("active_model_id") else None,
        observed_at=observed_at,
        limitations=["组件可用不等同于检测结果正确。"],
    ), [ref]


def _operation_log_evidence(item: dict[str, Any]) -> EvidenceRef:
    return _evidence(
        "operation_log", str(item.get("log_id") or "unknown"), "$", "操作日志公开摘要",
        f"动作={_clean_text(item.get('action'), 'unknown')}；操作者={_clean_text(item.get('operator'), 'unknown')}。",
        created_at=_parse_datetime(item.get("created_at")),
        evidence_type="audit_event",
        confidence_basis="direct_field",
        limitations=["仅提供公开审计元数据，原始 detail 未读取。"],
    )


def _evidence(
    source_entity: str,
    source_id: str,
    field_path: str,
    display_label: str,
    value_summary: str,
    *,
    created_at: datetime | None,
    evidence_type: str = "direct_field",
    confidence_basis: str = "direct_field",
    artifact_url: str | None = None,
    limitations: list[str] | None = None,
) -> EvidenceRef:
    suffix = re.sub(r"[^A-Za-z0-9_.:-]+", "_", field_path.strip("$.") or "root")[:48]
    safe_source_id = re.sub(r"[^A-Za-z0-9_.:-]+", "_", source_id)[:60]
    evidence_id = f"EV_{source_entity}.{safe_source_id}.{suffix}"
    if len(evidence_id) > 120:
        digest = hashlib.sha256(evidence_id.encode("utf-8")).hexdigest()[:12]
        evidence_id = f"{evidence_id[:107]}.{digest}"
    return EvidenceRef(
        evidence_id=evidence_id,
        evidence_type=evidence_type,
        source_entity=source_entity,
        source_id=source_id,
        field_path=field_path,
        display_label=display_label,
        value_summary=value_summary,
        artifact_url=artifact_url,
        created_at=created_at,
        confidence=EvidenceConfidence(level="high", basis=confidence_basis),
        limitations=_clean_text_list(limitations or []),
    )


def _merge_selection(name: str, selected: str | None, linked: Any) -> str:
    linked_id = _optional_identifier(linked, name)
    if not linked_id:
        raise AgentContextSelectionError(f"{name} 关联缺失。")
    if selected and selected != linked_id:
        raise AgentContextSelectionError(f"所选 {name} 与关联证据链不一致。")
    return linked_id


def _optional_identifier(value: Any, name: str) -> str | None:
    if value is None or not str(value).strip():
        return None
    cleaned = _clean_identifier(value)
    if not cleaned or len(cleaned) > 160:
        raise AgentContextSelectionError(f"{name} 不合法。")
    return cleaned


def _clean_identifier(value: Any) -> str:
    text = str(value or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.:-]+", text):
        return ""
    return text


def _parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _public_url(value: Any) -> str | None:
    text = str(value or "").strip()
    return text if text.startswith(("/storage/", "/api/", "http://", "https://")) else None


_PRIVATE_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\|/(?:home|tmp|var|Users|root|opt|srv|mnt)/)")


def _clean_text(value: Any, fallback: str = "") -> str:
    text = str(value or fallback).strip()
    if _PRIVATE_PATH.search(text):
        return "PRIVATE_PATH_REDACTED"
    return text


def _clean_text_list(values: list[Any]) -> list[str]:
    return [_clean_text(value)[:1000] for value in values if _clean_text(value)]


def _find_evidence_id(refs: list[EvidenceRef], field_path: str) -> str:
    for item in refs:
        if item.field_path == field_path:
            return item.evidence_id
    raise AgentContextError(f"缺少证据引用：{field_path}")


def _deduplicate_evidence(refs: list[EvidenceRef]) -> list[EvidenceRef]:
    result: list[EvidenceRef] = []
    seen: set[str] = set()
    for item in refs:
        if item.evidence_id not in seen:
            result.append(item)
            seen.add(item.evidence_id)
    return result
