"""Transactional human-review task state machine and audit trail."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import uuid
from datetime import datetime
from typing import Any

from backend.app.database.sqlite import get_connection
from backend.app.schemas.review import DefectReviewV1, ReviewConclusionV1
from backend.app.services import record_service
from backend.app.services.result_normalizer import inspection_result_to_public_dict


VALID_PRIORITIES = {"low", "medium", "high", "urgent"}
VALID_SOURCES = {"confidence", "risk", "manual", "combined"}
LOGGER = logging.getLogger(__name__)


class ReviewError(RuntimeError):
    pass


class ReviewNotFoundError(ReviewError):
    pass


class ReviewRecordNotFoundError(ReviewError):
    pass


class ReviewValidationError(ReviewError):
    pass


class ReviewConflictError(ReviewError):
    pass


def create_review_task_for_record(
    record_id: str,
    *,
    manual: bool = False,
    priority: str | None = None,
    reasons: list[str] | None = None,
    actor_id: str | None = None,
    source_override: str | None = None,
    created_event_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute("SELECT * FROM review_tasks WHERE record_id = ?", (record_id,)).fetchone()
        if existing:
            return _task_from_row(existing), False

        record = connection.execute("SELECT record_id FROM inference_records WHERE record_id = ?", (record_id,)).fetchone()
        if not record:
            raise ReviewRecordNotFoundError("识别记录不存在。")
        try:
            result = record_service.get_inspection_result_v1(record_id)
        except record_service.InspectionResultReadError as exc:
            raise ReviewValidationError(str(exc)) from exc
        if result is None:
            raise ReviewRecordNotFoundError("识别记录不存在。")

        summary = result.review
        if not summary.required and not manual:
            raise ReviewConflictError("该记录未触发复核建议；如需创建，请显式设置 manual=true。")
        selected_priority = priority or summary.priority or "medium"
        if selected_priority not in VALID_PRIORITIES:
            raise ReviewValidationError("复核优先级不合法。")
        selected_reasons = _clean_reasons(reasons if reasons is not None else summary.reasons)
        source = source_override or _source_for(result, manual)
        if source not in VALID_SOURCES or (source == "manual" and not manual):
            raise ReviewValidationError("复核任务来源不合法。")
        now = _now()
        review_id = f"REV_{uuid.uuid4().hex[:12].upper()}"
        try:
            connection.execute(
                """INSERT INTO review_tasks (
                    review_id, record_id, status, priority, reasons_json, source, assigned_to,
                    created_at, updated_at, row_version
                ) VALUES (?, ?, 'pending', ?, ?, ?, NULL, ?, ?, 1)""",
                (review_id, record_id, selected_priority, _dump(selected_reasons), source, now, now),
            )
            event_payload = {"source": source, "priority": selected_priority, "reasons": selected_reasons, "manual": manual}
            if created_event_payload:
                event_payload.update(created_event_payload)
            _insert_event(connection, review_id, "CREATED", None, "pending", actor_id, event_payload, now)
        except sqlite3.IntegrityError:
            existing = connection.execute("SELECT * FROM review_tasks WHERE record_id = ?", (record_id,)).fetchone()
            if existing:
                return _task_from_row(existing), False
            raise
        row = connection.execute("SELECT * FROM review_tasks WHERE review_id = ?", (review_id,)).fetchone()
        return _task_from_row(row), True


def list_review_tasks(*, status: str | None = None, priority: str | None = None, record_id: str | None = None, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    if status and status not in {"pending", "in_review", "completed", "cancelled"}:
        raise ReviewValidationError("复核状态筛选值不合法。")
    if priority and priority not in VALID_PRIORITIES:
        raise ReviewValidationError("复核优先级筛选值不合法。")
    limit = min(max(int(limit), 1), 200)
    offset = max(int(offset), 0)
    clauses, params = [], []
    for column, value in (("status", status), ("priority", priority), ("record_id", record_id)):
        if value:
            clauses.append(f"{column} = ?")
            params.append(value)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection() as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM review_tasks{where}", tuple(params)).fetchone()[0]
        rows = connection.execute(f"SELECT * FROM review_tasks{where} ORDER BY created_at DESC, review_id DESC LIMIT ? OFFSET ?", (*params, limit, offset)).fetchall()
    return {"items": [_task_from_row(row) for row in rows], "total": total, "limit": limit, "offset": offset}


def get_review_task(review_id: str) -> dict[str, Any]:
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM review_tasks WHERE review_id = ?", (review_id,)).fetchone()
    if not row:
        raise ReviewNotFoundError("复核任务不存在。")
    return _task_from_row(row)


def get_review_detail(review_id: str) -> dict[str, Any]:
    task = get_review_task(review_id)
    result = record_service.get_inspection_result_v1(task["record_id"])
    return {
        "task": task,
        "inspection_result": _strict_public_result(inspection_result_to_public_dict(result)) if result else None,
        "events_url": f"/api/reviews/{review_id}/events",
    }


def start_review_task(review_id: str, *, actor_id: str | None = None, expected_row_version: int | None = None) -> dict[str, Any]:
    return _transition(review_id, "pending", "in_review", "STARTED", actor_id, expected_row_version, {})


def complete_review_task(
    review_id: str, *, conclusion: ReviewConclusionV1 | dict[str, Any] | None = None,
    outcome: str | None = None, review_note: str | None = None, final_label: str | None = None,
    actor_id: str | None = None, expected_row_version: int | None = None,
) -> dict[str, Any]:
    task = get_review_task(review_id)
    result = record_service.get_inspection_result_v1(task["record_id"])
    if result is None:
        raise ReviewValidationError("复核任务关联的检测记录不存在。")
    prepared = _prepare_conclusion(result, conclusion, outcome, review_note, final_label)
    legacy_final_label = _legacy_final_label(prepared)
    counts = {decision: sum(item.decision == decision for item in prepared.defect_reviews) for decision in ("confirmed", "corrected", "false_positive", "unresolved")}
    payload = {
        "conclusion_schema_version": prepared.schema_version,
        "record_decision": prepared.record_decision,
        "defect_review_count": len(prepared.defect_reviews),
        "confirmed_count": counts["confirmed"],
        "corrected_count": counts["corrected"],
        "false_positive_count": counts["false_positive"],
        "unresolved_count": counts["unresolved"],
        "final_label": legacy_final_label,
        "overall_note": prepared.overall_note,
        "actor_id": actor_id,
        "expected_row_version": expected_row_version,
        "warnings": prepared.warnings,
    }
    completed = _transition(
        review_id, "in_review", "completed", "COMPLETED", actor_id, expected_row_version, payload,
        outcome=prepared.record_decision, final_label=legacy_final_label, review_note=prepared.overall_note,
        conclusion_json=_dump(prepared.model_dump(mode="json")),
    )
    _create_candidate_after_completion(completed)
    return completed


def cancel_review_task(review_id: str, *, cancel_reason: str, actor_id: str | None = None, expected_row_version: int | None = None) -> dict[str, Any]:
    cancel_reason = (cancel_reason or "").strip()
    if not cancel_reason:
        raise ReviewValidationError("cancel_reason 去除首尾空格后不得为空。")
    if len(cancel_reason) > 1000:
        raise ReviewValidationError("cancel_reason 不能超过1000个字符。")
    with get_connection() as connection:
        row = connection.execute("SELECT status FROM review_tasks WHERE review_id = ?", (review_id,)).fetchone()
    if not row:
        raise ReviewNotFoundError("复核任务不存在。")
    if row["status"] not in {"pending", "in_review"}:
        raise ReviewConflictError(f"状态 {row['status']} 的任务不能取消。")
    return _transition(
        review_id, row["status"], "cancelled", "CANCELLED", actor_id, expected_row_version,
        {"cancel_reason": cancel_reason, "actor_id": actor_id, "expected_row_version": expected_row_version},
        cancel_reason=cancel_reason,
    )


def list_review_events(review_id: str) -> list[dict[str, Any]]:
    get_review_task(review_id)
    with get_connection() as connection:
        rows = connection.execute("SELECT * FROM review_events WHERE review_id = ? ORDER BY rowid", (review_id,)).fetchall()
    return [_event_from_row(row) for row in rows]


def _transition(review_id: str, from_status: str, to_status: str, event_type: str, actor_id: str | None, expected_row_version: int | None, payload: dict[str, Any], *, outcome: str | None = None, final_label: str | None = None, review_note: str | None = None, conclusion_json: str | None = None, cancel_reason: str | None = None) -> dict[str, Any]:
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM review_tasks WHERE review_id = ?", (review_id,)).fetchone()
        if not row:
            raise ReviewNotFoundError("复核任务不存在。")
        if row["status"] != from_status:
            raise ReviewConflictError(f"非法状态转换：{row['status']} → {to_status}。")
        if expected_row_version is not None and row["row_version"] != expected_row_version:
            raise ReviewConflictError("复核任务版本已变化，请刷新后重试。")
        now = _now()
        cursor = connection.execute(
            """UPDATE review_tasks SET status = ?, updated_at = ?,
                started_at = CASE WHEN ? = 'in_review' THEN ? ELSE started_at END,
                completed_at = CASE WHEN ? = 'completed' THEN ? ELSE completed_at END,
                outcome = CASE WHEN ? = 'completed' THEN ? ELSE outcome END,
                final_label = CASE WHEN ? = 'completed' THEN ? ELSE final_label END,
                review_note = CASE WHEN ? = 'completed' THEN ? ELSE review_note END,
                conclusion_json = CASE WHEN ? = 'completed' THEN ? ELSE conclusion_json END,
                cancel_reason = CASE WHEN ? = 'cancelled' THEN ? ELSE cancel_reason END,
                row_version = row_version + 1
                WHERE review_id = ? AND status = ? AND row_version = ?""",
            (to_status, now, to_status, now, to_status, now, to_status, outcome, to_status, final_label, to_status, review_note, to_status, conclusion_json, to_status, cancel_reason, review_id, from_status, row["row_version"]),
        )
        if cursor.rowcount != 1:
            raise ReviewConflictError("复核任务并发更新冲突，请刷新后重试。")
        _insert_event(connection, review_id, event_type, from_status, to_status, actor_id, payload, now)
        updated = connection.execute("SELECT * FROM review_tasks WHERE review_id = ?", (review_id,)).fetchone()
        return _task_from_row(updated)


def _insert_event(connection: sqlite3.Connection, review_id: str, event_type: str, from_status: str | None, to_status: str | None, actor_id: str | None, payload: dict[str, Any], created_at: str) -> None:
    connection.execute("INSERT INTO review_events (event_id, review_id, event_type, from_status, to_status, actor_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (f"REVE_{uuid.uuid4().hex[:14].upper()}", review_id, event_type, from_status, to_status, actor_id, _dump(payload), created_at))


def _task_from_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["reasons"] = _load(item.pop("reasons_json"), [])
    raw_conclusion = item.pop("conclusion_json", None)
    warnings: list[str] = []
    conclusion = None
    if raw_conclusion:
        parsed = _load(raw_conclusion, None)
        try:
            if parsed is None:
                raise ValueError("invalid conclusion JSON")
            conclusion = ReviewConclusionV1.model_validate(parsed).model_dump(mode="json")
        except Exception:  # noqa: BLE001 - corrupt historical JSON must not break task reads
            warnings.append("REVIEW_CONCLUSION_JSON_INVALID")
    item["conclusion"] = conclusion
    item["legacy_final_label"] = item.get("final_label")
    item["warnings"] = warnings
    return item


def _event_from_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["payload"] = _load(item.pop("payload_json"), {})
    return item


def _source_for(result: Any, manual: bool) -> str:
    confidence_review = result.confidence is not None and result.confidence.decision in {"review", "block"}
    risk_review = result.risk.review_required
    if manual and (confidence_review or risk_review):
        return "combined"
    if manual:
        return "manual"
    if confidence_review and risk_review:
        return "combined"
    return "confidence" if confidence_review else "risk"


def _prepare_conclusion(
    result: Any,
    conclusion: ReviewConclusionV1 | dict[str, Any] | None,
    outcome: str | None,
    review_note: str | None,
    final_label: str | None,
) -> ReviewConclusionV1:
    references, compatibility_warnings = _defect_references(result.defects)
    if conclusion is None:
        prepared = _legacy_conclusion(references, result, outcome, review_note, final_label)
    else:
        try:
            prepared = conclusion if isinstance(conclusion, ReviewConclusionV1) else ReviewConclusionV1.model_validate(conclusion)
        except Exception as exc:  # noqa: BLE001 - convert schema validation into service contract error
            raise ReviewValidationError(f"结构化复核结论不合法：{exc}") from exc
    submitted_ids = [item.defect_id for item in prepared.defect_reviews]
    if len(submitted_ids) != len(set(submitted_ids)):
        raise ReviewValidationError("同一 defect_id 不得重复提交。")
    expected_ids = set(references)
    submitted_set = set(submitted_ids)
    if prepared.record_decision == "rejected" and not submitted_ids:
        pass
    elif submitted_set != expected_ids:
        unknown = submitted_set - expected_ids
        missing = expected_ids - submitted_set
        if unknown:
            raise ReviewValidationError(f"结论包含不属于该记录的 defect_id：{', '.join(sorted(unknown))}。")
        raise ReviewValidationError(f"以下缺陷缺少复核结果：{', '.join(sorted(missing))}。")
    normalized_reviews = []
    for item in prepared.defect_reviews:
        original = references[item.defect_id]
        if item.original_class != original.class_name:
            raise ReviewValidationError(f"defect_id={item.defect_id} 的 original_class 与原始V1不一致。")
        final_class = (item.final_class or "").strip() or None
        note = (item.note or "").strip() or None
        if item.decision == "confirmed" and final_class not in {None, item.original_class}:
            raise ReviewValidationError("confirmed 缺陷的 final_class 必须为空或与 original_class 一致。")
        if item.decision == "corrected" and not final_class:
            raise ReviewValidationError("corrected 缺陷必须提供 final_class。")
        if item.decision in {"false_positive", "unresolved"} and final_class is not None:
            raise ReviewValidationError(f"{item.decision} 缺陷不得提供 final_class。")
        normalized_reviews.append(item.model_copy(update={"final_class": final_class, "note": note}))
    note = (prepared.overall_note or "").strip()
    decisions = [item.decision for item in normalized_reviews]
    if prepared.record_decision == "confirmed":
        if decisions and any(value != "confirmed" for value in decisions):
            raise ReviewValidationError("record_decision=confirmed 时所有缺陷都必须为 confirmed。")
        if not decisions and result.model_runs.detection.status != "succeeded":
            raise ReviewValidationError("仅在检测模型成功执行且无缺陷时，才可确认无缺陷记录。")
    elif prepared.record_decision == "corrected":
        if not any(value in {"corrected", "false_positive"} for value in decisions):
            raise ReviewValidationError("record_decision=corrected 至少需要一个 corrected 或 false_positive 缺陷。")
    elif prepared.record_decision == "unresolved":
        if "unresolved" not in decisions:
            raise ReviewValidationError("record_decision=unresolved 至少需要一个 unresolved 缺陷。")
    elif prepared.record_decision == "rejected" and not note:
        raise ReviewValidationError("record_decision=rejected 必须提供 overall_note。")
    reviewed_at = datetime.now()
    warnings = list(dict.fromkeys([*prepared.warnings, *compatibility_warnings]))
    return prepared.model_copy(update={
        "defect_reviews": normalized_reviews,
        "overall_note": note,
        "reviewed_at": reviewed_at,
        "provisional": False,
        "warnings": warnings,
    })


def _defect_references(defects: list[Any]) -> tuple[dict[str, Any], list[str]]:
    raw_ids = [str(item.defect_id or "").strip() for item in defects]
    counts = {value: raw_ids.count(value) for value in set(raw_ids)}
    references: dict[str, Any] = {}
    used_legacy_index = False
    for index, defect in enumerate(defects):
        raw_id = raw_ids[index]
        if raw_id and raw_id != "unknown" and counts[raw_id] == 1:
            reference = raw_id
        else:
            reference = f"legacy_index:{index}"
            used_legacy_index = True
        references[reference] = defect
    return references, ["LEGACY_DEFECT_INDEX_REFERENCE_USED"] if used_legacy_index else []


def _legacy_conclusion(references: dict[str, Any], result: Any, outcome: str | None, review_note: str | None, final_label: str | None) -> ReviewConclusionV1:
    if outcome not in {"confirmed", "corrected", "unresolved", "rejected"}:
        raise ReviewValidationError("旧完成请求的 outcome 不合法。")
    note = (review_note or "").strip()
    if not note:
        raise ReviewValidationError("旧完成请求必须提供 review_note。")
    final_label = (final_label or "").strip() or None
    if outcome == "corrected" and len(references) != 1:
        raise ReviewValidationError("多缺陷记录不能使用单一 final_label 完成复核，请提交结构化 conclusion。")
    if outcome == "corrected" and not final_label:
        raise ReviewValidationError("旧 corrected 请求必须提供 final_label。")
    reviews: list[DefectReviewV1] = []
    for defect_id, defect in references.items():
        decision = "confirmed" if outcome == "confirmed" else "corrected" if outcome == "corrected" else "unresolved"
        reviews.append(DefectReviewV1(
            defect_id=defect_id,
            decision=decision,
            original_class=defect.class_name,
            final_class=final_label if decision == "corrected" else None,
            note=None,
        ))
    if outcome == "rejected":
        reviews = []
    return ReviewConclusionV1(record_decision=outcome, defect_reviews=reviews, overall_note=note)


def _legacy_final_label(conclusion: ReviewConclusionV1) -> str | None:
    if len(conclusion.defect_reviews) != 1:
        return None
    review = conclusion.defect_reviews[0]
    return review.final_class if review.decision == "corrected" else None


def _create_candidate_after_completion(task: dict[str, Any]) -> None:
    """Run after the review transaction commits; candidate failure is non-fatal."""
    from backend.app.services import case_candidate_service

    try:
        case_candidate_service.create_case_candidate_from_review(task["review_id"], automatic=True)
    except Exception as exc:  # noqa: BLE001 - completed review is the primary durable result
        LOGGER.exception("Automatic case candidate creation failed review_id=%s", task["review_id"])
        case_candidate_service.log_automatic_creation_failure(
            task["review_id"], task.get("record_id"), "CASE_CANDIDATE_CREATE_FAILED", str(exc),
        )


def _clean_reasons(values: list[str]) -> list[str]:
    cleaned = []
    for value in values:
        text = str(value).strip()
        if text and text not in cleaned:
            cleaned.append(text[:500])
    return cleaned[:100]


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _load(value: str, fallback: Any) -> Any:
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return fallback


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _strict_public_result(value: Any) -> Any:
    """Remove private path fields entirely for the review-detail boundary."""
    if isinstance(value, dict):
        return {
            key: _strict_public_result(item)
            for key, item in value.items()
            if key not in {"weights_path", "source_path", "path"}
        }
    if isinstance(value, list):
        return [_strict_public_result(item) for item in value]
    if isinstance(value, str) and (re.match(r"^[A-Za-z]:[\\/]", value) or value.startswith(("\\\\", "/home/", "/tmp/", "/var/", "/Users/"))):
        return None
    return value
