"""Durable formal-case assets built from approved, reviewed candidates."""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from collections import Counter
from datetime import datetime
from typing import Any

from backend.app.database.sqlite import get_connection
from backend.app.schemas.review import ReviewConclusionV1
from backend.app.services import record_service, review_service


VALID_STATUSES = {"draft", "published", "archived"}
VALID_CASE_TYPES = {"confirmed_case", "corrected_case", "false_positive_case", "unresolved_case", "rejected_sample", "mixed_case"}
VALID_EVIDENCE = {"sufficient", "partial", "insufficient", "unknown"}
VALID_RELEVANCE = {"recommended", "conditional", "not_recommended", "unknown"}
ELIGIBILITY_TO_RELEVANCE = {
    "eligible": "recommended", "conditionally_eligible": "conditional",
    "not_eligible": "not_recommended", "unknown": "unknown",
}
EDITABLE_FIELDS = ("title", "material_type", "material_grade", "process_type", "batch_id", "equipment_info")
_UNSET = object()


class FormalCaseError(RuntimeError):
    pass


class FormalCaseNotFoundError(FormalCaseError):
    pass


class FormalCaseCandidateNotFoundError(FormalCaseError):
    pass


class FormalCaseConflictError(FormalCaseError):
    pass


class FormalCaseValidationError(FormalCaseError):
    pass


def create_case_from_candidate(candidate_id: str, *, actor_id: str | None = None) -> tuple[dict[str, Any], bool]:
    """Create one draft formal case without mutating its source chain."""
    with get_connection() as connection:
        existing = connection.execute("SELECT * FROM cases WHERE candidate_id = ?", (candidate_id,)).fetchone()
    if existing:
        return _case_from_row(existing), False

    source = _load_case_source(candidate_id)
    content = _build_case_content(source["candidate"], source["result"], source["review"])
    now = _now()
    case_id = f"CASE_{uuid.uuid4().hex[:12].upper()}"
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute("SELECT * FROM cases WHERE candidate_id = ?", (candidate_id,)).fetchone()
        if existing:
            return _case_from_row(existing), False
        candidate_row = connection.execute("SELECT status FROM case_candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
        if not candidate_row:
            raise FormalCaseCandidateNotFoundError("案例候选不存在。")
        if candidate_row["status"] != "approved":
            raise FormalCaseConflictError("只有 approved 案例候选可以创建正式案例。")
        candidate = source["candidate"]
        values = (
            case_id, candidate_id, candidate["record_id"], candidate["review_id"], 1, "draft", candidate["candidate_type"],
            None, candidate.get("material_type"), None, candidate.get("process_type"), source["result"].batch_id, None,
            _dump(content["final_class_summary"]), _dump(content["defect_summary"]), _dump(content["geometry_summary"]),
            _dump(content["quality_summary"]), _dump(content["risk_summary"]), _dump(content["confidence_summary"]),
            _dump(content["model_summary"]), content["source_image_ref"], _dump(content["artifact_refs"]),
            _dump(content["review_conclusion"]), _dump(content["candidate_summary"]), _dump(content["task_eligibility"]),
            content["evidence_status"], content["training_relevance"], now, now,
        )
        try:
            connection.execute(
                """INSERT INTO cases (
                    case_id, candidate_id, record_id, review_id, case_version, status, case_type,
                    title, material_type, material_grade, process_type, batch_id, equipment_info,
                    final_class_summary_json, defect_summary_json, geometry_summary_json, quality_summary_json,
                    risk_summary_json, confidence_summary_json, model_summary_json, source_image_ref,
                    artifact_refs_json, review_conclusion_json, candidate_summary_json, task_eligibility_json,
                    evidence_status, training_relevance, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                values,
            )
        except sqlite3.IntegrityError:
            existing = connection.execute("SELECT * FROM cases WHERE candidate_id = ?", (candidate_id,)).fetchone()
            if existing:
                return _case_from_row(existing), False
            raise
        row = connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        case = _case_from_row(row)
        _insert_version(connection, case, "由 approved 案例候选创建正式案例初始版本。", actor_id, now)
        _insert_event(connection, case_id, "CASE_CREATED", None, "draft", 1, actor_id, {
            "candidate_id": candidate_id, "record_id": candidate["record_id"], "review_id": candidate["review_id"],
            "case_type": candidate["candidate_type"], "evidence_status": content["evidence_status"],
            "training_relevance": content["training_relevance"],
        }, now)
        return case, True


def list_cases(
    *, status: str | None = None, case_type: str | None = None, material_type: str | None = None,
    process_type: str | None = None, training_relevance: str | None = None,
    evidence_status: str | None = None, final_class: str | None = None,
    record_id: str | None = None, candidate_id: str | None = None,
    limit: int = 50, offset: int = 0,
) -> dict[str, Any]:
    if status and status not in VALID_STATUSES:
        raise FormalCaseValidationError("案例状态筛选值不合法。")
    if case_type and case_type not in VALID_CASE_TYPES:
        raise FormalCaseValidationError("案例类型筛选值不合法。")
    if training_relevance and training_relevance not in VALID_RELEVANCE:
        raise FormalCaseValidationError("训练相关性筛选值不合法。")
    if evidence_status and evidence_status not in VALID_EVIDENCE:
        raise FormalCaseValidationError("证据状态筛选值不合法。")
    limit, offset = min(max(int(limit), 1), 200), max(int(offset), 0)
    clauses: list[str] = []
    params: list[Any] = []
    for column, value in (
        ("status", status), ("case_type", case_type), ("material_type", material_type),
        ("process_type", process_type), ("training_relevance", training_relevance),
        ("evidence_status", evidence_status), ("record_id", record_id), ("candidate_id", candidate_id),
    ):
        if value:
            clauses.append(f"cases.{column} = ?")
            params.append(value)
    if final_class:
        clauses.append("EXISTS (SELECT 1 FROM json_tree(cases.final_class_summary_json) WHERE json_tree.type = 'text' AND json_tree.value = ?)")
        params.append(final_class)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection() as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM cases{where}", tuple(params)).fetchone()[0]
        rows = connection.execute(
            f"SELECT cases.* FROM cases{where} ORDER BY created_at DESC, case_id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
    return {"items": [_case_from_row(row) for row in rows], "total": total, "limit": limit, "offset": offset}


def get_case(case_id: str) -> dict[str, Any]:
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if not row:
        raise FormalCaseNotFoundError("正式案例不存在。")
    return _case_from_row(row)


def list_case_events(case_id: str) -> list[dict[str, Any]]:
    get_case(case_id)
    with get_connection() as connection:
        rows = connection.execute("SELECT * FROM case_events WHERE case_id = ? ORDER BY rowid", (case_id,)).fetchall()
    return [_event_from_row(row) for row in rows]


def list_case_versions(case_id: str) -> list[dict[str, Any]]:
    get_case(case_id)
    with get_connection() as connection:
        rows = connection.execute("SELECT * FROM case_versions WHERE case_id = ? ORDER BY case_version", (case_id,)).fetchall()
    return [_version_from_row(row) for row in rows]


def update_case(
    case_id: str, *, change_note: str, expected_row_version: int, actor_id: str | None = None,
    title: Any = _UNSET, material_type: Any = _UNSET, material_grade: Any = _UNSET,
    process_type: Any = _UNSET, batch_id: Any = _UNSET, equipment_info: Any = _UNSET,
) -> dict[str, Any]:
    note = _required_text(change_note, "change_note")
    supplied = {
        key: value for key, value in {
            "title": title, "material_type": material_type, "material_grade": material_grade,
            "process_type": process_type, "batch_id": batch_id, "equipment_info": equipment_info,
        }.items() if value is not _UNSET
    }
    if not supplied:
        raise FormalCaseValidationError("至少提供一个可更新的案例元数据字段。")
    cleaned = {key: _optional_text(value, key, 2000 if key == "equipment_info" else 500 if key == "title" else 256) for key, value in supplied.items()}
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if not row:
            raise FormalCaseNotFoundError("正式案例不存在。")
        if row["status"] != "draft":
            raise FormalCaseConflictError("只有 draft 案例可以直接更新元数据。")
        if row["row_version"] != expected_row_version:
            raise FormalCaseConflictError("正式案例版本已变化，请刷新后重试。")
        now = _now()
        assignments = [f"{key} = ?" for key in cleaned]
        values = list(cleaned.values())
        cursor = connection.execute(
            f"UPDATE cases SET {', '.join(assignments)}, case_version = case_version + 1, row_version = row_version + 1, updated_at = ? WHERE case_id = ? AND status = 'draft' AND row_version = ?",
            (*values, now, case_id, expected_row_version),
        )
        if cursor.rowcount != 1:
            raise FormalCaseConflictError("正式案例并发更新冲突，请刷新后重试。")
        updated_row = connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        updated = _case_from_row(updated_row)
        _insert_version(connection, updated, note, actor_id, now)
        _insert_event(connection, case_id, "CASE_UPDATED", "draft", "draft", updated["case_version"], actor_id, {
            "changed_fields": sorted(cleaned), "change_note": note, "expected_row_version": expected_row_version,
        }, now)
        return updated


def publish_case(
    case_id: str, *, publish_note: str, expected_row_version: int, actor_id: str | None = None,
) -> dict[str, Any]:
    note = _required_text(publish_note, "publish_note")
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if not row:
            raise FormalCaseNotFoundError("正式案例不存在。")
        if row["status"] != "draft":
            raise FormalCaseConflictError(f"状态 {row['status']} 的案例不能发布。")
        if row["row_version"] != expected_row_version:
            raise FormalCaseConflictError("正式案例版本已变化，请刷新后重试。")
        if not (row["title"] or "").strip():
            raise FormalCaseValidationError("发布前必须填写 title。")
        if not (row["material_type"] or "").strip():
            raise FormalCaseValidationError("发布前必须填写 material_type；未知时请明确填写 unknown。")
        if row["case_type"] not in VALID_CASE_TYPES:
            raise FormalCaseValidationError("case_type 不合法，不能发布。")
        if row["evidence_status"] == "unknown":
            raise FormalCaseValidationError("evidence_status=unknown 的案例不能发布。")
        now = _now()
        cursor = connection.execute(
            "UPDATE cases SET status = 'published', published_at = ?, updated_at = ?, row_version = row_version + 1 WHERE case_id = ? AND status = 'draft' AND row_version = ?",
            (now, now, case_id, expected_row_version),
        )
        if cursor.rowcount != 1:
            raise FormalCaseConflictError("正式案例并发发布冲突，请刷新后重试。")
        _insert_event(connection, case_id, "CASE_PUBLISHED", "draft", "published", row["case_version"], actor_id, {
            "publish_note": note, "expected_row_version": expected_row_version,
        }, now)
        return _case_from_row(connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone())


def archive_case(
    case_id: str, *, archive_reason: str, expected_row_version: int, actor_id: str | None = None,
) -> dict[str, Any]:
    reason = _required_text(archive_reason, "archive_reason")
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if not row:
            raise FormalCaseNotFoundError("正式案例不存在。")
        if row["status"] not in {"draft", "published"}:
            raise FormalCaseConflictError(f"状态 {row['status']} 的案例不能归档。")
        if row["row_version"] != expected_row_version:
            raise FormalCaseConflictError("正式案例版本已变化，请刷新后重试。")
        now = _now()
        cursor = connection.execute(
            "UPDATE cases SET status = 'archived', archived_at = ?, updated_at = ?, row_version = row_version + 1 WHERE case_id = ? AND status = ? AND row_version = ?",
            (now, now, case_id, row["status"], expected_row_version),
        )
        if cursor.rowcount != 1:
            raise FormalCaseConflictError("正式案例并发归档冲突，请刷新后重试。")
        _insert_event(connection, case_id, "CASE_ARCHIVED", row["status"], "archived", row["case_version"], actor_id, {
            "archive_reason": reason, "expected_row_version": expected_row_version,
        }, now)
        return _case_from_row(connection.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone())


def _load_case_source(candidate_id: str) -> dict[str, Any]:
    with get_connection() as connection:
        candidate_row = connection.execute("SELECT * FROM case_candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
    if not candidate_row:
        raise FormalCaseCandidateNotFoundError("案例候选不存在。")
    candidate = _candidate_from_row(candidate_row)
    if candidate["status"] != "approved":
        raise FormalCaseConflictError("只有 approved 案例候选可以创建正式案例。")
    if candidate["candidate_type"] not in VALID_CASE_TYPES:
        raise FormalCaseValidationError("案例候选类型不合法。")
    result = record_service.get_inspection_result_v1(candidate["record_id"])
    if result is None:
        raise FormalCaseValidationError("案例候选关联的检测记录不存在。")
    try:
        review = review_service.get_review_task(candidate["review_id"])
    except review_service.ReviewNotFoundError as exc:
        raise FormalCaseValidationError("案例候选关联的复核任务不存在。") from exc
    if review.get("status") != "completed" or not review.get("conclusion"):
        raise FormalCaseValidationError("正式案例必须来源于具有结构化结论的 completed 复核任务。")
    if review["record_id"] != candidate["record_id"] or result.record_id != candidate["record_id"]:
        raise FormalCaseValidationError("案例候选的 record、review 来源关联不一致。")
    try:
        ReviewConclusionV1.model_validate(candidate["review_conclusion"])
    except Exception as exc:  # noqa: BLE001 - historical corruption becomes a domain validation error
        raise FormalCaseValidationError("案例候选中的结构化复核结论损坏。") from exc
    if _canonical(review["conclusion"]) != _canonical(candidate["review_conclusion"]):
        raise FormalCaseValidationError("案例候选与复核任务中的结构化结论不一致。")
    return {"candidate": candidate, "result": result, "review": review}


def _build_case_content(candidate: dict[str, Any], result: Any, review: dict[str, Any]) -> dict[str, Any]:
    conclusion = ReviewConclusionV1.model_validate(candidate["review_conclusion"]).model_dump(mode="json")
    references = _defect_references(result.defects)
    normalized = candidate.get("normalized_classes") or {}
    instances: list[dict[str, Any]] = []
    confirmed = Counter()
    corrected = Counter()
    normalized_corrected = Counter()
    false_positive_count = 0
    unresolved_count = 0
    for item in conclusion.get("defect_reviews", []):
        decision = item["decision"]
        raw_final = item.get("final_class")
        effective = None
        if decision == "confirmed":
            confirmed[item["original_class"]] += 1
            effective = item["original_class"]
        elif decision == "corrected":
            corrected[raw_final] += 1
            effective = normalized.get(raw_final) or raw_final
            if normalized.get(raw_final):
                normalized_corrected[normalized[raw_final]] += 1
        elif decision == "false_positive":
            false_positive_count += 1
        elif decision == "unresolved":
            unresolved_count += 1
        instances.append({
            "defect_id": item["defect_id"], "original_class": item["original_class"], "decision": decision,
            "raw_final_class": raw_final, "normalized_class": normalized.get(raw_final) if raw_final else None,
            "effective_final_class": effective, "note": item.get("note"),
        })
    defect_items = []
    geometry_items = []
    for defect_id, defect in references.items():
        review_item = next((item for item in instances if item["defect_id"] == defect_id), None)
        defect_items.append({
            "defect_id": defect_id, "original_class": defect.class_name, "confidence": defect.confidence,
            "bbox_xyxy": defect.bbox_xyxy.model_dump(mode="json") if defect.bbox_xyxy else None,
            "mask_reference": _safe_url(defect.segmentation.mask_artifact.url) if defect.segmentation and defect.segmentation.mask_artifact else None,
            "review": review_item,
        })
        geometry_items.append({
            "defect_id": defect_id,
            **{key: value for key, value in defect.geometry.model_dump(mode="json", exclude_none=True).items() if key != "extensions"},
        })
    final_summary = {
        "confirmed_classes": dict(confirmed), "corrected_classes": {key: value for key, value in corrected.items() if key},
        "normalized_corrected_classes": dict(normalized_corrected), "false_positive_count": false_positive_count,
        "unresolved_count": unresolved_count, "normalized_class_mapping": normalized,
        "class_validation_status": candidate["class_validation_status"], "instances": instances,
    }
    artifacts = _artifact_refs(result)
    source_image = _safe_url(candidate.get("image_url")) or artifacts.get("original_image") or _safe_url(result.image.source_url)
    evidence = _evidence_status(candidate, conclusion, references, source_image, defect_items)
    relevance = ELIGIBILITY_TO_RELEVANCE.get(candidate.get("training_eligibility"), "unknown")
    if candidate["candidate_type"] in {"unresolved_case", "rejected_sample"}:
        relevance = "not_recommended"
    return {
        "final_class_summary": final_summary,
        "defect_summary": {"defect_count": len(defect_items), "instances": defect_items},
        "geometry_summary": {
            "measurement_basis": result.quantification.measurement_basis,
            "quantification": result.quantification.model_dump(mode="json", exclude_none=True), "instances": geometry_items,
        },
        "quality_summary": _safe_value(result.quality.model_dump(mode="json", exclude_none=True)),
        "risk_summary": _safe_value(result.risk.model_dump(mode="json", exclude_none=True)),
        "confidence_summary": _safe_value(result.confidence.model_dump(mode="json", exclude_none=True)) if result.confidence else {"status": "unknown"},
        "model_summary": _model_summary(result), "source_image_ref": source_image, "artifact_refs": artifacts,
        "review_conclusion": conclusion,
        "candidate_summary": {
            "candidate_status_at_creation": candidate["status"], "candidate_type": candidate["candidate_type"],
            "training_eligibility": candidate["training_eligibility"], "eligibility_reasons": candidate["eligibility_reasons"],
            "class_validation_status": candidate["class_validation_status"],
            "class_validation_message": candidate.get("class_validation_message"),
            "normalized_class": candidate.get("normalized_class"), "normalized_classes": normalized,
            "approval_note": candidate.get("approval_note"), "approved_at": candidate.get("approved_at"),
            "candidate_row_version_at_creation": candidate["row_version"],
        },
        "task_eligibility": candidate["task_eligibility"], "evidence_status": evidence,
        "training_relevance": relevance,
    }


def _evidence_status(
    candidate: dict[str, Any], conclusion: dict[str, Any], references: dict[str, Any],
    source_image: str | None, defect_items: list[dict[str, Any]],
) -> str:
    reasons = set(candidate.get("eligibility_reasons") or [])
    submitted = {item.get("defect_id") for item in conclusion.get("defect_reviews", [])}
    traceable = submitted <= set(references)
    note = str(conclusion.get("overall_note") or "").strip()
    if (
        not source_image or not traceable or "ORIGINAL_IMAGE_MISSING" in reasons
        or "DEFECT_REFERENCE_UNTRACEABLE" in reasons
        or (candidate["candidate_type"] in {"unresolved_case", "rejected_sample"} and not note)
    ):
        return "insufficient"
    partial_reasons = {
        "CLASS_UNVALIDATED", "SOURCE_MODEL_VERSION_MISSING", "LEGACY_DEFECT_REFERENCE",
        "DETECTION_ANNOTATION_NOT_REVIEWED", "FALSE_POSITIVE_REQUIRES_NEGATIVE_SAMPLE_REVIEW",
        "UNRESOLVED_REVIEW_CONCLUSION", "REVIEW_REJECTED_SAMPLE",
    }
    mask_incomplete = any(item.get("mask_reference") is None for item in defect_items)
    if candidate["class_validation_status"] != "validated" or reasons & partial_reasons or mask_incomplete:
        return "partial"
    return "sufficient"


def _model_summary(result: Any) -> dict[str, Any]:
    return {
        role: {
            "enabled": run.enabled, "executed": run.executed, "model_id": run.model_id,
            "model_name": run.model_name, "model_version": run.model_version, "status": run.status,
            "duration_ms": run.duration_ms, "warnings": run.warnings,
        }
        for role, run in (
            ("detection", result.model_runs.detection), ("segmentation", result.model_runs.segmentation),
            ("anomaly", result.model_runs.anomaly),
        )
    }


def _artifact_refs(result: Any) -> dict[str, Any]:
    values = {}
    for key in ("original_image", "result_overlay", "segmentation_mask", "visualization_heatmap", "html_report", "pdf_report"):
        artifact = getattr(result.artifacts, key)
        url = _safe_url(artifact.url) if artifact else None
        if url:
            values[key] = url
    if result.anomaly.executed and result.artifacts.anomaly_heatmap:
        url = _safe_url(result.artifacts.anomaly_heatmap.url)
        if url:
            values["anomaly_heatmap"] = url
    return values


def _defect_references(defects: list[Any]) -> dict[str, Any]:
    raw_ids = [str(item.defect_id or "").strip() for item in defects]
    counts = Counter(raw_ids)
    return {
        raw_id if raw_id and raw_id != "unknown" and counts[raw_id] == 1 else f"legacy_index:{index}": item
        for index, (raw_id, item) in enumerate(zip(raw_ids, defects))
    }


def _candidate_from_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    for source, target, fallback in (
        ("original_prediction_json", "original_prediction", {}), ("review_conclusion_json", "review_conclusion", {}),
        ("task_eligibility_json", "task_eligibility", {}), ("eligibility_reasons_json", "eligibility_reasons", []),
        ("class_summary_json", "class_summary", {}), ("normalized_class_json", "normalized_classes", None),
    ):
        item[target] = _load(item.pop(source), fallback)
    return item


def _case_from_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    for source, target, fallback in (
        ("final_class_summary_json", "final_class_summary", {}), ("defect_summary_json", "defect_summary", {}),
        ("geometry_summary_json", "geometry_summary", {}), ("quality_summary_json", "quality_summary", {}),
        ("risk_summary_json", "risk_summary", {}), ("confidence_summary_json", "confidence_summary", {}),
        ("model_summary_json", "model_summary", {}), ("artifact_refs_json", "artifact_refs", {}),
        ("review_conclusion_json", "review_conclusion", {}), ("candidate_summary_json", "candidate_summary", {}),
        ("task_eligibility_json", "task_eligibility", {}),
    ):
        item[target] = _safe_value(_load(item.pop(source), fallback))
    item["source_image_ref"] = _safe_url(item.get("source_image_ref"))
    return item


def _event_from_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["payload"] = _safe_value(_load(item.pop("payload_json"), {}))
    return item


def _version_from_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["snapshot"] = _safe_value(_load(item.pop("snapshot_json"), {}))
    return item


def _insert_version(connection: sqlite3.Connection, case: dict[str, Any], change_note: str, actor_id: str | None, now: str) -> None:
    connection.execute(
        "INSERT INTO case_versions (version_id, case_id, case_version, snapshot_json, change_note, actor_id, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (f"CVER_{uuid.uuid4().hex[:14].upper()}", case["case_id"], case["case_version"], _dump(case), change_note, actor_id, now),
    )


def _insert_event(
    connection: sqlite3.Connection, case_id: str, event_type: str, from_status: str | None,
    to_status: str, case_version: int, actor_id: str | None, payload: dict[str, Any], now: str,
) -> None:
    connection.execute(
        "INSERT INTO case_events (event_id, case_id, event_type, from_status, to_status, case_version, actor_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (f"CASEE_{uuid.uuid4().hex[:14].upper()}", case_id, event_type, from_status, to_status, case_version, actor_id, _dump(payload), now),
    )


def _safe_url(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text or re.match(r"^[A-Za-z]:[\\/]", text) or text.startswith(("\\\\", "/home/", "/tmp/", "/var/", "/Users/")):
        return None
    return text if text.startswith(("/storage/", "http://", "https://")) else None


def _safe_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _safe_value(item) for key, item in value.items() if key not in {"weights_path", "source_path", "path", "artifact_path", "dataset_path"}}
    if isinstance(value, list):
        return [_safe_value(item) for item in value]
    if isinstance(value, str) and (
        re.search(r"(?:^|\s)[A-Za-z]:[\\/]", value)
        or any(prefix in value for prefix in ("\\\\", "/home/", "/tmp/", "/var/", "/Users/"))
    ):
        return None
    return value


def _required_text(value: str, field: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned:
        raise FormalCaseValidationError(f"{field} 去除首尾空格后不得为空。")
    if len(cleaned) > 4000:
        raise FormalCaseValidationError(f"{field} 不能超过4000个字符。")
    return cleaned


def _optional_text(value: Any, field: str, max_length: int) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    if len(cleaned) > max_length:
        raise FormalCaseValidationError(f"{field} 不能超过{max_length}个字符。")
    return cleaned or None


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _load(value: str | None, fallback: Any) -> Any:
    try:
        return json.loads(value) if value is not None else fallback
    except (TypeError, ValueError):
        return fallback


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
