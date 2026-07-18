"""Conservative case-candidate creation, eligibility assessment, and audit state."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.app.database.sqlite import get_connection
from backend.app.services import record_service, review_service
from backend.app.utils.paths import PROJECT_ROOT, resolve_project_path


LOGGER = logging.getLogger(__name__)
VALID_STATUSES = {"pending_review", "approved", "rejected", "archived"}
VALID_TYPES = {"confirmed_case", "corrected_case", "false_positive_case", "unresolved_case", "rejected_sample", "mixed_case"}
VALID_ELIGIBILITY = {"eligible", "conditionally_eligible", "not_eligible", "unknown"}


class CaseCandidateError(RuntimeError):
    pass


class CaseCandidateNotFoundError(CaseCandidateError):
    pass


class CaseCandidateReviewNotFoundError(CaseCandidateError):
    pass


class CaseCandidateConflictError(CaseCandidateError):
    pass


class CaseCandidateValidationError(CaseCandidateError):
    pass


def create_case_candidate_from_review(review_id: str, *, actor_id: str | None = None, automatic: bool = False) -> tuple[dict[str, Any], bool]:
    """Create one immutable-source candidate summary for a completed review."""
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute("SELECT * FROM case_candidates WHERE review_id = ?", (review_id,)).fetchone()
        if existing:
            return _candidate_from_row(existing), False
        review_row = connection.execute("SELECT * FROM review_tasks WHERE review_id = ?", (review_id,)).fetchone()
        if not review_row:
            raise CaseCandidateReviewNotFoundError("复核任务不存在。")
        if review_row["status"] != "completed":
            raise CaseCandidateConflictError("只有 completed 复核任务可以生成案例候选。")
        task = review_service.get_review_task(review_id)
        conclusion = task.get("conclusion")
        if not conclusion:
            raise CaseCandidateValidationError("复核任务缺少有效的结构化 conclusion，不能生成案例候选。")
        result = record_service.get_inspection_result_v1(task["record_id"])
        if result is None:
            raise CaseCandidateValidationError("复核任务关联的检测记录不存在。")
        record_row = connection.execute("SELECT * FROM inference_records WHERE record_id = ?", (task["record_id"],)).fetchone()
        image_row = _find_image_row(connection, record_row, result)
        assessment = _assess_candidate(result, conclusion, image_row)
        now = _now()
        candidate_id = f"CAND_{uuid.uuid4().hex[:12].upper()}"
        values = (
            candidate_id, task["record_id"], review_id, "pending_review", assessment["candidate_type"],
            _extension_text(result.extensions, "material_type"), _extension_text(result.extensions, "process_type"),
            result.model_runs.detection.model_id, result.model_runs.detection.model_version,
            result.image.image_id or (image_row["id"] if image_row else None), assessment["image_url"],
            _dump(assessment["original_prediction"]), _dump(conclusion), assessment["training_eligibility"],
            _dump(assessment["task_eligibility"]), _dump(assessment["eligibility_reasons"]),
            _dump(assessment["class_summary"]), assessment["class_validation_status"],
            assessment["class_validation_message"], now, now,
        )
        try:
            connection.execute(
                """INSERT INTO case_candidates (
                    candidate_id, record_id, review_id, status, candidate_type, material_type, process_type,
                    source_model_id, source_model_version, image_id, image_url, original_prediction_json,
                    review_conclusion_json, training_eligibility, task_eligibility_json, eligibility_reasons_json,
                    class_summary_json, class_validation_status, class_validation_message, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                values,
            )
        except sqlite3.IntegrityError:
            existing = connection.execute("SELECT * FROM case_candidates WHERE review_id = ?", (review_id,)).fetchone()
            if existing:
                return _candidate_from_row(existing), False
            raise
        _insert_event(connection, candidate_id, "CREATED", None, "pending_review", actor_id, {
            "candidate_type": assessment["candidate_type"],
            "training_eligibility": assessment["training_eligibility"],
            "eligibility_reasons": assessment["eligibility_reasons"],
            "automatic": automatic,
            "schema_version": "1.0",
        }, now)
        row = connection.execute("SELECT * FROM case_candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
        return _candidate_from_row(row), True


def list_case_candidates(
    *, status: str | None = None, candidate_type: str | None = None,
    training_eligibility: str | None = None, record_id: str | None = None,
    review_id: str | None = None, limit: int = 50, offset: int = 0,
) -> dict[str, Any]:
    if status and status not in VALID_STATUSES:
        raise CaseCandidateValidationError("候选状态筛选值不合法。")
    if candidate_type and candidate_type not in VALID_TYPES:
        raise CaseCandidateValidationError("候选类型筛选值不合法。")
    if training_eligibility and training_eligibility not in VALID_ELIGIBILITY:
        raise CaseCandidateValidationError("训练可用性筛选值不合法。")
    limit, offset = min(max(int(limit), 1), 200), max(int(offset), 0)
    clauses, params = [], []
    for column, value in (("status", status), ("candidate_type", candidate_type), ("training_eligibility", training_eligibility), ("record_id", record_id), ("review_id", review_id)):
        if value:
            clauses.append(f"{column} = ?")
            params.append(value)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_connection() as connection:
        total = connection.execute(f"SELECT COUNT(*) FROM case_candidates{where}", tuple(params)).fetchone()[0]
        rows = connection.execute(f"SELECT * FROM case_candidates{where} ORDER BY created_at DESC, candidate_id DESC LIMIT ? OFFSET ?", (*params, limit, offset)).fetchall()
    return {"items": [_candidate_from_row(row) for row in rows], "total": total, "limit": limit, "offset": offset}


def get_case_candidate(candidate_id: str) -> dict[str, Any]:
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM case_candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
    if not row:
        raise CaseCandidateNotFoundError("案例候选不存在。")
    return _candidate_from_row(row)


def list_case_candidate_events(candidate_id: str) -> list[dict[str, Any]]:
    get_case_candidate(candidate_id)
    with get_connection() as connection:
        rows = connection.execute("SELECT * FROM case_candidate_events WHERE candidate_id = ? ORDER BY rowid", (candidate_id,)).fetchall()
    return [_event_from_row(row) for row in rows]


def approve_case_candidate(
    candidate_id: str, *, approval_note: str, expected_row_version: int,
    normalized_classes: dict[str, str] | None = None, actor_id: str | None = None,
) -> dict[str, Any]:
    note = _required_text(approval_note, "approval_note")
    if normalized_classes is not None and (len(normalized_classes) > 1000 or any(
        not str(key).strip() or not str(value).strip() or len(str(key).strip()) > 256 or len(str(value).strip()) > 256
        for key, value in normalized_classes.items()
    )):
        raise CaseCandidateValidationError("normalized_classes 的类别名不得为空。")
    return _transition(candidate_id, "pending_review", "approved", "APPROVED", expected_row_version, actor_id,
                       note=note, normalized_classes=normalized_classes)


def reject_case_candidate(
    candidate_id: str, *, rejection_reason: str, expected_row_version: int, actor_id: str | None = None,
) -> dict[str, Any]:
    reason = _required_text(rejection_reason, "rejection_reason")
    return _transition(candidate_id, "pending_review", "rejected", "REJECTED", expected_row_version, actor_id, reason=reason)


def archive_case_candidate(
    candidate_id: str, *, expected_row_version: int, archive_note: str | None = None, actor_id: str | None = None,
) -> dict[str, Any]:
    with get_connection() as connection:
        row = connection.execute("SELECT status FROM case_candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
    if not row:
        raise CaseCandidateNotFoundError("案例候选不存在。")
    if row["status"] not in {"approved", "rejected"}:
        raise CaseCandidateConflictError(f"状态 {row['status']} 的候选不能归档。")
    return _transition(candidate_id, row["status"], "archived", "ARCHIVED", expected_row_version, actor_id,
                       archive_note=(archive_note or "").strip() or None)


def log_automatic_creation_failure(review_id: str, record_id: str | None, error_code: str, message: str) -> None:
    detail = {
        "review_id": review_id, "record_id": record_id, "workflow_version": "1.0",
        "error_code": error_code, "message": str(message)[:500],
    }
    LOGGER.error("Automatic case candidate creation failed detail=%s", _dump(detail))
    try:
        with get_connection() as connection:
            connection.execute(
                "INSERT INTO operation_logs (log_id, action, operator, detail, created_at) VALUES (?, ?, ?, ?, ?)",
                (f"LOG_{uuid.uuid4().hex[:12].upper()}", "AUTO_CASE_CANDIDATE_CREATION_FAILED", None, _dump(detail), _now()),
            )
    except Exception:  # noqa: BLE001 - logging failure must not break completed review
        LOGGER.exception("Could not persist automatic case-candidate failure log review_id=%s", review_id)


def _transition(
    candidate_id: str, from_status: str, to_status: str, event_type: str, expected_row_version: int,
    actor_id: str | None, *, note: str | None = None, reason: str | None = None,
    archive_note: str | None = None, normalized_classes: dict[str, str] | None = None,
) -> dict[str, Any]:
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT * FROM case_candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
        if not row:
            raise CaseCandidateNotFoundError("案例候选不存在。")
        if row["status"] != from_status:
            raise CaseCandidateConflictError(f"非法状态转换：{row['status']} → {to_status}。")
        if row["row_version"] != expected_row_version:
            raise CaseCandidateConflictError("案例候选版本已变化，请刷新后重试。")
        now = _now()
        normalized_json = row["normalized_class_json"]
        normalized_class = row["normalized_class"]
        class_status = row["class_validation_status"]
        class_message = row["class_validation_message"]
        class_summary_json = row["class_summary_json"]
        training = row["training_eligibility"]
        task_json = row["task_eligibility_json"]
        reasons_json = row["eligibility_reasons_json"]
        if to_status == "approved" and normalized_classes is not None:
            normalized_json, normalized_class, class_status, class_message, class_summary_json, training, task_json, reasons_json = _apply_class_mapping(row, normalized_classes)
        cursor = connection.execute(
            """UPDATE case_candidates SET status = ?, updated_at = ?,
                approved_at = CASE WHEN ? = 'approved' THEN ? ELSE approved_at END,
                rejected_at = CASE WHEN ? = 'rejected' THEN ? ELSE rejected_at END,
                archived_at = CASE WHEN ? = 'archived' THEN ? ELSE archived_at END,
                approval_note = CASE WHEN ? = 'approved' THEN ? ELSE approval_note END,
                rejection_reason = CASE WHEN ? = 'rejected' THEN ? ELSE rejection_reason END,
                archive_note = CASE WHEN ? = 'archived' THEN ? ELSE archive_note END,
                normalized_class_json = ?, normalized_class = ?, class_validation_status = ?, class_validation_message = ?,
                class_summary_json = ?, training_eligibility = ?, task_eligibility_json = ?, eligibility_reasons_json = ?,
                row_version = row_version + 1
                WHERE candidate_id = ? AND status = ? AND row_version = ?""",
            (to_status, now, to_status, now, to_status, now, to_status, now, to_status, note,
             to_status, reason, to_status, archive_note, normalized_json, normalized_class, class_status, class_message,
             class_summary_json, training, task_json, reasons_json, candidate_id, from_status, row["row_version"]),
        )
        if cursor.rowcount != 1:
            raise CaseCandidateConflictError("案例候选并发更新冲突，请刷新后重试。")
        payload = {"expected_row_version": expected_row_version}
        if note is not None:
            payload["approval_note"] = note
            payload["normalized_class_count"] = len(normalized_classes or {})
        if reason is not None:
            payload["rejection_reason"] = reason
        if archive_note is not None:
            payload["archive_note"] = archive_note
        _insert_event(connection, candidate_id, event_type, from_status, to_status, actor_id, payload, now)
        updated = connection.execute("SELECT * FROM case_candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
        return _candidate_from_row(updated)


def _assess_candidate(result: Any, conclusion: dict[str, Any], image_row: sqlite3.Row | None) -> dict[str, Any]:
    reviews = conclusion.get("defect_reviews") or []
    decisions = [item.get("decision") for item in reviews]
    candidate_type = _candidate_type(conclusion.get("record_decision"), decisions)
    references = _defect_references(result.defects)
    has_image = _image_exists(image_row)
    has_legacy_reference = any(str(item.get("defect_id", "")).startswith("legacy_index:") for item in reviews)
    corrected = [item for item in reviews if item.get("decision") == "corrected"]
    unresolved = "unresolved" in decisions or conclusion.get("record_decision") == "unresolved"
    rejected = conclusion.get("record_decision") == "rejected"
    severe_data_issue = result.quality.status == "reject" or result.status == "failed" or bool(result.errors)
    retained = [item for item in reviews if item.get("decision") != "false_positive"]
    traceable = all(item.get("defect_id") in references for item in reviews)
    classes_clear = all((item.get("final_class") if item.get("decision") == "corrected" else item.get("original_class")) for item in retained)
    bbox_complete = all(references.get(item.get("defect_id")) is not None and references[item["defect_id"]].bbox_xyxy is not None for item in retained)
    mask_complete = bool(retained) and all(
        references.get(item.get("defect_id")) is not None
        and references[item["defect_id"]].segmentation is not None
        and references[item["defect_id"]].segmentation.mask_artifact is not None
        for item in retained
    )
    reasons: list[str] = []
    if rejected:
        reasons.append("REVIEW_REJECTED_SAMPLE")
    if unresolved:
        reasons.append("UNRESOLVED_REVIEW_CONCLUSION")
    if not has_image:
        reasons.append("ORIGINAL_IMAGE_MISSING")
    if not traceable:
        reasons.append("DEFECT_REFERENCE_UNTRACEABLE")
    if not classes_clear:
        reasons.append("FINAL_CLASS_INCOMPLETE")
    if severe_data_issue:
        reasons.append("SOURCE_DATA_SEVERE_QUALITY_OR_PROCESSING_ERROR")
    if corrected:
        reasons.extend(["CLASS_UNVALIDATED", "DETECTION_ANNOTATION_NOT_REVIEWED"])
    if has_legacy_reference:
        reasons.append("LEGACY_DEFECT_REFERENCE")
    if not result.model_runs.detection.model_version:
        reasons.append("SOURCE_MODEL_VERSION_MISSING")
    if candidate_type == "false_positive_case":
        reasons.append("FALSE_POSITIVE_REQUIRES_NEGATIVE_SAMPLE_REVIEW")
    if retained and not bbox_complete:
        reasons.append("DETECTION_BBOX_MISSING")
    reasons = list(dict.fromkeys(reasons))

    hard_failure = rejected or unresolved or not has_image or not traceable or not classes_clear or severe_data_issue
    conditional = bool(corrected or has_legacy_reference or not result.model_runs.detection.model_version or candidate_type == "false_positive_case" or (retained and not bbox_complete))
    training = "not_eligible" if hard_failure else "conditionally_eligible" if conditional else "eligible"
    if hard_failure:
        tasks = {key: "not_eligible" for key in ("classification", "detection", "segmentation", "anomaly_detection")}
    else:
        classification = "not_eligible" if candidate_type == "false_positive_case" else "conditional" if corrected else "eligible"
        if candidate_type == "false_positive_case":
            detection = "conditional"
        elif not bbox_complete:
            detection = "not_eligible"
        else:
            detection = "conditional" if corrected or has_legacy_reference else "eligible"
        segmentation = "conditional" if mask_complete else "not_eligible"
        if not mask_complete:
            reasons.append("SEGMENTATION_MASK_UNAVAILABLE")
        tasks = {
            "classification": classification, "detection": detection,
            "segmentation": segmentation, "anomaly_detection": "not_eligible" if candidate_type == "false_positive_case" else "unknown",
        }
    class_summary = _class_summary(reviews)
    image_url = _safe_url((image_row["url"] if image_row else None) or result.image.source_url or (result.artifacts.original_image.url if result.artifacts.original_image else None))
    return {
        "candidate_type": candidate_type, "training_eligibility": training,
        "task_eligibility": tasks, "eligibility_reasons": list(dict.fromkeys(reasons)),
        "class_summary": class_summary,
        "class_validation_status": "unvalidated" if corrected else "validated",
        "class_validation_message": "修正类别来自自由文本，尚未经过统一类别目录校验。" if corrected else "未包含自由文本修正类别。",
        "image_url": image_url,
        "original_prediction": _prediction_summary(result, references),
    }


def _candidate_type(record_decision: str | None, decisions: list[str | None]) -> str:
    if record_decision == "rejected":
        return "rejected_sample"
    values = set(decisions)
    if "unresolved" in values:
        return "unresolved_case" if values == {"unresolved"} else "mixed_case"
    if "corrected" in values:
        return "corrected_case"
    if "false_positive" in values:
        return "false_positive_case"
    if values <= {"confirmed"}:
        return "confirmed_case"
    return "mixed_case"


def _prediction_summary(result: Any, references: dict[str, Any]) -> dict[str, Any]:
    defects = []
    for defect_id, item in references.items():
        defects.append({
            "defect_id": defect_id, "class_name": item.class_name, "confidence": item.confidence,
            "bbox_xyxy": item.bbox_xyxy.model_dump(mode="json") if item.bbox_xyxy else None,
            "mask_reference_status": "available" if item.segmentation and item.segmentation.mask_artifact else "unavailable",
            "geometry": {
                key: value for key, value in item.geometry.model_dump(mode="json", exclude_none=True).items()
                if key != "extensions"
            },
        })
    confidence = result.confidence
    return {
        "schema_version": "1.0", "result_status": result.status, "defects": defects,
        "risk_level": result.risk.level,
        "confidence_status": confidence.status if confidence else None,
        "confidence_decision": confidence.decision if confidence else None,
        "quality_status": result.quality.status,
        "model": {
            "id": result.model_runs.detection.model_id,
            "name": result.model_runs.detection.model_name,
            "version": result.model_runs.detection.model_version,
        },
    }


def _class_summary(reviews: list[dict[str, Any]]) -> dict[str, Any]:
    original = Counter(item.get("original_class") for item in reviews if item.get("original_class"))
    final = Counter(
        item.get("final_class") if item.get("decision") == "corrected" else item.get("original_class")
        for item in reviews if item.get("decision") not in {"false_positive", "unresolved"}
    )
    entries = [{
        "defect_id": item.get("defect_id"), "original_class": item.get("original_class"),
        "raw_final_class": item.get("final_class"), "normalized_class": None,
        "class_validation_status": "unvalidated" if item.get("decision") == "corrected" else "validated",
    } for item in reviews]
    return {
        "original_classes": dict(original), "final_classes": {key: value for key, value in final.items() if key},
        "false_positive_count": sum(item.get("decision") == "false_positive" for item in reviews),
        "unresolved_count": sum(item.get("decision") == "unresolved" for item in reviews),
        "entries": entries,
    }


def _apply_class_mapping(row: sqlite3.Row, mapping: dict[str, str]) -> tuple[Any, ...]:
    cleaned = {str(key).strip(): str(value).strip() for key, value in mapping.items() if str(key).strip() and str(value).strip()}
    summary = _load(row["class_summary_json"], {})
    corrected_entries = [item for item in summary.get("entries", []) if item.get("raw_final_class")]
    expected = {item["raw_final_class"] for item in corrected_entries}
    unknown = set(cleaned) - expected
    if unknown:
        raise CaseCandidateValidationError(f"normalized_classes 包含候选中不存在的修正类别：{', '.join(sorted(unknown))}。")
    for item in corrected_entries:
        normalized = cleaned.get(item["raw_final_class"])
        if normalized:
            item["normalized_class"] = normalized
            item["class_validation_status"] = "validated"
    complete = bool(corrected_entries) and all(item.get("normalized_class") for item in corrected_entries)
    status = "validated" if complete else row["class_validation_status"]
    message = "所有自由文本修正类别已提供规范化映射。" if complete else row["class_validation_message"]
    reasons = _load(row["eligibility_reasons_json"], [])
    tasks = _load(row["task_eligibility_json"], {})
    training = row["training_eligibility"]
    if complete:
        reasons = [reason for reason in reasons if reason != "CLASS_UNVALIDATED"]
        if tasks.get("classification") == "conditional":
            tasks["classification"] = "eligible"
    normalized_values = set(cleaned.values())
    normalized_class = next(iter(normalized_values)) if complete and len(normalized_values) == 1 else None
    return _dump(cleaned) if cleaned else None, normalized_class, status, message, _dump(summary), training, _dump(tasks), _dump(reasons)


def _defect_references(defects: list[Any]) -> dict[str, Any]:
    raw_ids = [str(item.defect_id or "").strip() for item in defects]
    counts = Counter(raw_ids)
    return {
        (raw_id if raw_id and raw_id != "unknown" and counts[raw_id] == 1 else f"legacy_index:{index}"): item
        for index, (raw_id, item) in enumerate(zip(raw_ids, defects))
    }


def _find_image_row(connection: sqlite3.Connection, record_row: sqlite3.Row | None, result: Any) -> sqlite3.Row | None:
    image_id = (record_row["image_id"] if record_row else None) or result.image.image_id
    if image_id:
        row = connection.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
        if row:
            return row
    return connection.execute("SELECT * FROM images WHERE record_id = ? ORDER BY created_at DESC LIMIT 1", (result.record_id,)).fetchone()


def _image_exists(image_row: sqlite3.Row | None) -> bool:
    if not image_row or not image_row["path"]:
        return False
    path = Path(image_row["path"])
    if not path.is_absolute():
        path = resolve_project_path(path)
    return path.is_file()


def _safe_url(value: Any) -> str | None:
    text = str(value or "").strip()
    if not text or re.match(r"^[A-Za-z]:[\\/]", text) or text.startswith(("\\\\", "/home/", "/tmp/", "/var/", "/Users/")):
        return None
    return text if text.startswith(("/storage/", "http://", "https://")) else None


def _candidate_from_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    for source, target, fallback in (
        ("original_prediction_json", "original_prediction", {}),
        ("review_conclusion_json", "review_conclusion", {}),
        ("task_eligibility_json", "task_eligibility", {}),
        ("eligibility_reasons_json", "eligibility_reasons", []),
        ("class_summary_json", "class_summary", {}),
        ("normalized_class_json", "normalized_classes", None),
    ):
        item[target] = _load(item.pop(source), fallback)
    return item


def _event_from_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    item["payload"] = _load(item.pop("payload_json"), {})
    return item


def _insert_event(connection: sqlite3.Connection, candidate_id: str, event_type: str, from_status: str | None, to_status: str, actor_id: str | None, payload: dict[str, Any], now: str) -> None:
    connection.execute(
        "INSERT INTO case_candidate_events (event_id, candidate_id, event_type, from_status, to_status, actor_id, payload_json, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (f"CANE_{uuid.uuid4().hex[:14].upper()}", candidate_id, event_type, from_status, to_status, actor_id, _dump(payload), now),
    )


def _required_text(value: str, field: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise CaseCandidateValidationError(f"{field} 去除首尾空格后不得为空。")
    if len(cleaned) > 4000:
        raise CaseCandidateValidationError(f"{field} 不能超过4000个字符。")
    return cleaned


def _extension_text(extensions: dict[str, Any], key: str) -> str | None:
    value = extensions.get(key)
    return str(value).strip()[:256] if value is not None and str(value).strip() else None


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _load(value: str | None, fallback: Any) -> Any:
    try:
        return json.loads(value) if value is not None else fallback
    except (TypeError, ValueError):
        return fallback


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
