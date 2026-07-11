"""Persistence service for datasets, models, records, reports, and system views."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import yaml

from backend.app.database.sqlite import execute, fetch_all, fetch_one, get_connection
from backend.app.utils.paths import HARD_CASES_DIR, OUTPUTS_DIR, PROJECT_ROOT, REPORTS_DIR, UPLOADS_DIR, path_to_url


RECORD_ID_PATTERN = re.compile(r"^REC_[A-Za-z0-9_-]{6,80}$")
BATCH_ID_PATTERN = re.compile(r"^BATCH_[A-Za-z0-9_-]{4,72}$")
DELETE_CHUNK_SIZE = 400
VALID_RISK_LEVELS = {"low", "medium", "high", "review_required"}
VALID_HARD_CASE_TYPES = {"false_positive", "false_negative", "class_confusion", "bad_mask"}
ACTIVE_RECORD_STATUS = "active"
LEGACY_RECORD_STATUS = "legacy"


def list_datasets() -> list[dict[str, Any]]:
    return fetch_all("SELECT * FROM datasets ORDER BY created_at DESC")


def get_dataset(dataset_id: str) -> dict[str, Any] | None:
    return fetch_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))


def create_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    dataset_id = payload.get("id") or f"DATASET_{uuid.uuid4().hex[:8].upper()}"
    row = {
        "id": dataset_id,
        "name": payload.get("name") or "新建数据集",
        "task_type": payload.get("task_type") or "object_detection",
        "dataset_path": payload.get("dataset_path") or "",
        "image_count": int(payload.get("image_count") or 0),
        "class_count": int(payload.get("class_count") or 0),
        "annotation_status": payload.get("annotation_status") or "unlabeled",
        "created_at": _now(),
    }
    execute(
        """
        INSERT INTO datasets (id, name, task_type, dataset_path, image_count, class_count, annotation_status, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["id"],
            row["name"],
            row["task_type"],
            row["dataset_path"],
            row["image_count"],
            row["class_count"],
            row["annotation_status"],
            row["created_at"],
        ),
    )
    log_operation("create_dataset", "admin", row["id"])
    return row


def list_models() -> list[dict[str, Any]]:
    rows = fetch_all("SELECT * FROM models ORDER BY is_active DESC, created_at DESC")
    for row in rows:
        row["metrics"] = _loads_json(row.pop("metrics_json", "{}"))
        row["is_active"] = bool(row.get("is_active"))
        _enrich_model_runtime_status(row)
    return rows


def get_active_model() -> dict[str, Any] | None:
    row = fetch_one("SELECT * FROM models WHERE is_active = 1 LIMIT 1")
    if not row:
        row = fetch_one("SELECT * FROM models ORDER BY created_at ASC LIMIT 1")
    if row:
        row["metrics"] = _loads_json(row.pop("metrics_json", "{}"))
        row["is_active"] = bool(row.get("is_active"))
        _enrich_model_runtime_status(row)
    return row


def get_model(model_id: str) -> dict[str, Any] | None:
    row = fetch_one("SELECT * FROM models WHERE id = ?", (model_id,))
    if row:
        row["metrics"] = _loads_json(row.pop("metrics_json", "{}"))
        row["is_active"] = bool(row.get("is_active"))
        _enrich_model_runtime_status(row)
    return row


def activate_model(model_id: str) -> dict[str, Any] | None:
    model = get_model(model_id)
    if not model:
        return None
    if str(model.get("task_type")) not in {"detection", "object_detection"}:
        raise ValueError("只有已注册的目标检测模型可以设为当前检测模型。")
    artifact_path = _resolve_project_path(str(model.get("artifact_path") or ""))
    if not artifact_path or not artifact_path.exists():
        raise ValueError("模型权重不可用，不能设为当前检测模型。")
    execute("UPDATE models SET is_active = 0, status = CASE WHEN status = 'active' THEN 'standby' ELSE status END")
    execute("UPDATE models SET is_active = 1, status = 'active' WHERE id = ?", (model_id,))
    _write_active_model_to_config(model_id)
    log_operation("activate_model", "admin", model_id)
    return get_model(model_id)


def save_image_record(row: dict[str, Any]) -> None:
    execute(
        """
        INSERT INTO images (id, record_id, filename, path, url, width, height, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["id"],
            row["record_id"],
            row["filename"],
            row["path"],
            row["url"],
            row["width"],
            row["height"],
            row["created_at"],
        ),
    )


def save_inference_record(row: dict[str, Any]) -> None:
    execute(
        """
        INSERT INTO inference_records (
            record_id, batch_id, image_id, image_name, defect_type, risk_level, model_id, model_name,
            mode, is_mock, result_json, image_url, result_image_url, mask_image_url,
            heatmap_image_url, report_url, record_status, legacy_reason, archived_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            row["record_id"],
            row.get("batch_id"),
            row["image_id"],
            row["image_name"],
            row["defect_type"],
            row["risk_level"],
            row["model_id"],
            row["model_name"],
            row["mode"],
            1 if row.get("is_mock") else 0,
            json.dumps(row["result"], ensure_ascii=False),
            row["image_url"],
            row["result_image_url"],
            row["mask_image_url"],
            row["heatmap_image_url"],
            row["report_url"],
            row.get("record_status") or ACTIVE_RECORD_STATUS,
            row.get("legacy_reason"),
            row.get("archived_at"),
            row["created_at"],
        ),
    )
    log_operation("inference_image", "admin", row["record_id"])


def list_records(limit: int = 100, include_legacy: bool = False) -> list[dict[str, Any]]:
    where_clause, params = _record_where_clause(
        {"keyword": "", "risk_level": "", "model_id": "", "date_from": "", "date_to": ""},
        include_legacy=include_legacy,
    )
    rows = fetch_all(
        f"SELECT * FROM inference_records {where_clause} ORDER BY created_at DESC LIMIT ?",
        (*params, int(limit)),
    )
    return [_hydrate_record(row) for row in rows]


def search_records(
    keyword: str | None = None,
    risk_level: str | None = None,
    model_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    page: int = 1,
    page_size: int = 20,
    include_legacy: bool = False,
) -> dict[str, Any]:
    """Search persisted inference records without loading every result payload."""
    filters = _normalize_record_filters(keyword, risk_level, model_id, date_from, date_to)
    page = max(int(page), 1)
    page_size = min(max(int(page_size), 1), 100)
    where_clause, params = _record_where_clause(filters, include_legacy=include_legacy)
    total = int(fetch_one(f"SELECT COUNT(*) AS count FROM inference_records {where_clause}", params)["count"])
    offset = (page - 1) * page_size
    rows = fetch_all(
        f"""
        SELECT record_id, batch_id, image_name, defect_type, risk_level, model_id, model_name,
               mode, is_mock, image_url, result_image_url, mask_image_url, heatmap_image_url,
               report_url, record_status, legacy_reason, archived_at, created_at
        FROM inference_records {where_clause}
        ORDER BY created_at DESC
        LIMIT ? OFFSET ?
        """,
        (*params, page_size, offset),
    )
    return {
        "items": [_hydrate_record(row, include_result=False) for row in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "filters": {**filters, "include_legacy": include_legacy},
    }


def get_record(record_id: str) -> dict[str, Any] | None:
    row = fetch_one("SELECT * FROM inference_records WHERE record_id = ?", (record_id,))
    if row:
        return _hydrate_record(row)
    return None


def get_batch(batch_id: str, include_legacy: bool = False) -> dict[str, Any] | None:
    """Return a traceable view of one frontend-generated batch."""
    normalized_batch_id = _normalize_batch_id(batch_id)
    status_clause = "" if include_legacy else "AND COALESCE(record_status, 'active') != 'legacy'"
    rows = fetch_all(
        f"""
        SELECT record_id, batch_id, image_name, defect_type, risk_level, model_id, model_name,
               mode, is_mock, image_url, result_image_url, mask_image_url, heatmap_image_url,
               report_url, record_status, legacy_reason, archived_at, created_at
        FROM inference_records
        WHERE batch_id = ? {status_clause}
        ORDER BY created_at ASC
        """,
        (normalized_batch_id,),
    )
    if not rows:
        return None
    items = [_hydrate_record(row, include_result=False) for row in rows]
    risk_stats = _count_by(items, "risk_level")
    defect_stats = _count_by(items, "defect_type")
    model_stats = _count_by(items, "model_name")
    high_risk_count = sum(1 for item in items if item.get("risk_level") in {"high", "review_required"})
    return {
        "batch_id": normalized_batch_id,
        "total": len(items),
        "success_count": len(items),
        "high_risk_count": high_risk_count,
        "created_from": items[0].get("created_at"),
        "created_to": items[-1].get("created_at"),
        "risk_level_stats": risk_stats,
        "defect_type_stats": defect_stats,
        "model_stats": model_stats,
        "items": items,
        "include_legacy": include_legacy,
    }


def export_batch_summary(batch_id: str, include_legacy: bool = False) -> dict[str, Any]:
    """Generate auditable CSV and HTML summaries for a completed batch."""
    batch = get_batch(batch_id, include_legacy=include_legacy)
    if not batch:
        raise ValueError("批次记录不存在。")
    export_dir = REPORTS_DIR / "batches" / batch["batch_id"]
    export_dir.mkdir(parents=True, exist_ok=True)
    csv_path = export_dir / "batch_records.csv"
    html_path = export_dir / "batch_report.html"
    _write_batch_csv(csv_path, batch["items"])
    _write_batch_html(html_path, batch)
    log_operation("export_batch_summary", "admin", batch["batch_id"])
    return {
        "batch_id": batch["batch_id"],
        "html_report_url": path_to_url(html_path),
        "csv_url": path_to_url(csv_path),
        "record_count": batch["total"],
        "created_at": _now(),
    }


def mark_hard_case(
    record_id: str,
    case_type: str,
    note: str = "",
    corrected_class: str = "",
) -> dict[str, Any]:
    """Copy a reviewed record into the hard-case dataset feedback area."""
    normalized_record_id = _normalize_record_ids([record_id])[0]
    normalized_case_type = _normalize_hard_case_type(case_type)
    record = get_record(normalized_record_id)
    if not record:
        raise ValueError("识别记录不存在。")

    case_id = f"HC_{uuid.uuid4().hex[:10].upper()}"
    target_dir = HARD_CASES_DIR / normalized_case_type / normalized_record_id
    target_dir.mkdir(parents=True, exist_ok=True)
    copied_files = _copy_hard_case_artifacts(record, target_dir)
    metadata = {
        "case_id": case_id,
        "record_id": normalized_record_id,
        "case_type": normalized_case_type,
        "note": str(note or "").strip()[:1000],
        "corrected_class": str(corrected_class or "").strip()[:120],
        "image_name": record.get("image_name"),
        "defect_type": record.get("defect_type"),
        "risk_level": record.get("risk_level"),
        "model_id": record.get("model_id"),
        "model_name": record.get("model_name"),
        "batch_id": record.get("batch_id"),
        "created_at": _now(),
        "copied_files": copied_files,
    }
    artifact_dir = target_dir.relative_to(PROJECT_ROOT).as_posix()
    metadata["artifact_dir"] = artifact_dir
    metadata_path = target_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO hard_cases (case_id, record_id, case_type, note, corrected_class, artifact_dir, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(record_id, case_type) DO UPDATE SET
                note = excluded.note,
                corrected_class = excluded.corrected_class,
                artifact_dir = excluded.artifact_dir,
                created_at = excluded.created_at
            """,
            (
                case_id,
                normalized_record_id,
                normalized_case_type,
                metadata["note"],
                metadata["corrected_class"],
                artifact_dir,
                metadata["created_at"],
            ),
        )
    log_operation(
        "mark_hard_case",
        "admin",
        json.dumps({"record_id": normalized_record_id, "case_type": normalized_case_type}, ensure_ascii=False),
    )
    return metadata


def list_hard_cases(case_type: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    normalized_case_type = _normalize_hard_case_type(case_type) if case_type else ""
    limit = min(max(int(limit), 1), 500)
    if normalized_case_type:
        rows = fetch_all(
            """
            SELECT hard_cases.*, inference_records.image_name, inference_records.defect_type,
                   inference_records.risk_level, inference_records.model_name, inference_records.report_url
            FROM hard_cases
            LEFT JOIN inference_records ON inference_records.record_id = hard_cases.record_id
            WHERE hard_cases.case_type = ?
            ORDER BY hard_cases.created_at DESC
            LIMIT ?
            """,
            (normalized_case_type, limit),
        )
    else:
        rows = fetch_all(
            """
            SELECT hard_cases.*, inference_records.image_name, inference_records.defect_type,
                   inference_records.risk_level, inference_records.model_name, inference_records.report_url
            FROM hard_cases
            LEFT JOIN inference_records ON inference_records.record_id = hard_cases.record_id
            ORDER BY hard_cases.created_at DESC
            LIMIT ?
            """,
            (limit,),
        )
    return rows


def delete_records(record_ids: list[str]) -> dict[str, Any]:
    """Permanently remove managed artifacts and their related persistence rows."""
    normalized_ids = _normalize_record_ids(record_ids)
    records = _records_for_ids(normalized_ids)
    found_ids = {str(record["record_id"]) for record in records}
    missing_ids = [record_id for record_id in normalized_ids if record_id not in found_ids]
    deleted_ids: list[str] = []
    failed_records: list[dict[str, str]] = []

    for record in records:
        record_id = str(record["record_id"])
        try:
            _remove_record_artifacts(record_id)
            _remove_hard_case_artifacts(record_id)
        except OSError as exc:
            failed_records.append({"record_id": record_id, "reason": str(exc)})
            continue
        deleted_ids.append(record_id)

    if deleted_ids:
        with get_connection() as connection:
            for record_id_chunk in _chunks(deleted_ids, DELETE_CHUNK_SIZE):
                placeholders = ", ".join("?" for _ in record_id_chunk)
                connection.execute(f"DELETE FROM reports WHERE record_id IN ({placeholders})", tuple(record_id_chunk))
                connection.execute(f"DELETE FROM images WHERE record_id IN ({placeholders})", tuple(record_id_chunk))
                connection.execute(f"DELETE FROM hard_cases WHERE record_id IN ({placeholders})", tuple(record_id_chunk))
                connection.execute(f"DELETE FROM inference_records WHERE record_id IN ({placeholders})", tuple(record_id_chunk))
        log_operation("delete_inference_records", "admin", json.dumps({"count": len(deleted_ids), "record_ids": deleted_ids}))

    return {
        "deleted_count": len(deleted_ids),
        "deleted_record_ids": deleted_ids,
        "missing_record_ids": missing_ids,
        "failed_records": failed_records,
    }


def purge_records(filters: dict[str, Any], expected_count: int) -> dict[str, Any]:
    """Delete a reviewed snapshot of records matching the visible filters."""
    include_legacy = _as_bool(filters.get("include_legacy"))
    normalized_filters = _normalize_record_filters(
        filters.get("keyword"),
        filters.get("risk_level"),
        filters.get("model_id"),
        filters.get("date_from"),
        filters.get("date_to"),
    )
    where_clause, params = _record_where_clause(normalized_filters, include_legacy=include_legacy)
    rows = fetch_all(
        f"SELECT record_id FROM inference_records {where_clause} ORDER BY created_at DESC",
        params,
    )
    record_ids = [str(row["record_id"]) for row in rows]
    if int(expected_count) != len(record_ids):
        raise ValueError("筛选结果已变化，请刷新后重新确认删除。")
    if not record_ids:
        raise ValueError("当前筛选条件下没有可删除的识别记录。")
    result = delete_records(record_ids)
    result["matched_count"] = len(record_ids)
    return result


def archive_legacy_records(dry_run: bool = False) -> dict[str, Any]:
    """Mark pre-platform, mock, and retired-model records as legacy without deleting artifacts."""
    active_model = get_active_model() or {}
    active_model_id = str(active_model.get("id") or "")
    active_model_name = str(active_model.get("name") or "")
    rows = fetch_all("SELECT * FROM inference_records ORDER BY created_at DESC")
    candidates: list[dict[str, str]] = []
    already_legacy = 0

    for row in rows:
        if str(row.get("record_status") or ACTIVE_RECORD_STATUS) == LEGACY_RECORD_STATUS:
            already_legacy += 1
            continue
        reason = _legacy_reason(row, active_model_id, active_model_name)
        if reason:
            candidates.append({"record_id": str(row["record_id"]), "reason": reason})

    if candidates and not dry_run:
        archived_at = _now()
        with get_connection() as connection:
            connection.executemany(
                """
                UPDATE inference_records
                SET record_status = ?, legacy_reason = ?, archived_at = ?
                WHERE record_id = ?
                """,
                [
                    (LEGACY_RECORD_STATUS, item["reason"], archived_at, item["record_id"])
                    for item in candidates
                ],
            )
        log_operation(
            "archive_legacy_records",
            "admin",
            json.dumps({"count": len(candidates), "record_ids": [item["record_id"] for item in candidates]}, ensure_ascii=False),
        )

    active_count = int(
        fetch_one(
            "SELECT COUNT(*) AS count FROM inference_records WHERE COALESCE(record_status, 'active') = 'active'"
        )["count"]
    )
    legacy_count = int(
        fetch_one(
            "SELECT COUNT(*) AS count FROM inference_records WHERE COALESCE(record_status, 'active') = 'legacy'"
        )["count"]
    )
    return {
        "dry_run": dry_run,
        "active_model_id": active_model_id,
        "candidate_count": len(candidates),
        "archived_count": 0 if dry_run else len(candidates),
        "already_legacy_count": already_legacy,
        "active_count_after": active_count if not dry_run else active_count,
        "legacy_count_after": legacy_count if not dry_run else legacy_count,
        "candidates": candidates,
    }


def save_report_record(record_id: str, report_path: str, report_url: str) -> dict[str, Any]:
    row = {
        "report_id": f"REPORT_{uuid.uuid4().hex[:8].upper()}",
        "record_id": record_id,
        "report_path": report_path,
        "report_url": report_url,
        "created_at": _now(),
    }
    execute(
        "INSERT INTO reports (report_id, record_id, report_path, report_url, created_at) VALUES (?, ?, ?, ?, ?)",
        (row["report_id"], row["record_id"], row["report_path"], row["report_url"], row["created_at"]),
    )
    return row


def list_reports(include_legacy: bool = False) -> list[dict[str, Any]]:
    status_clause = "" if include_legacy else "WHERE COALESCE(inference_records.record_status, 'active') != 'legacy'"
    return fetch_all(
        f"""
        SELECT reports.*, inference_records.image_name, inference_records.risk_level
        FROM reports
        LEFT JOIN inference_records ON reports.record_id = inference_records.record_id
        {status_clause}
        ORDER BY reports.created_at DESC
        """
    )


def list_evaluations() -> list[dict[str, Any]]:
    rows = fetch_all("SELECT * FROM evaluation_records ORDER BY created_at DESC")
    for row in rows:
        row["metrics"] = _loads_json(row.pop("metrics_json", "{}"))
    return rows


def dashboard_summary() -> dict[str, Any]:
    today_prefix = datetime.now().date().isoformat()
    active_model = get_active_model()
    active_model_id = str(active_model.get("id")) if active_model else ""
    scope_where = "WHERE is_mock = 0 AND COALESCE(record_status, 'active') = 'active'"
    scope_params: list[Any] = []
    if active_model_id:
        scope_where += " AND model_id = ?"
        scope_params.append(active_model_id)

    today_count = fetch_one(
        f"SELECT COUNT(*) AS count FROM inference_records {scope_where} AND created_at LIKE ?",
        (*scope_params, f"{today_prefix}%"),
    )["count"]
    high_risk_count = fetch_one(
        f"""
        SELECT COUNT(*) AS count
        FROM inference_records
        {scope_where} AND risk_level IN ('high', 'review_required')
        """,
        tuple(scope_params),
    )["count"]
    recent_rows = fetch_all(
        f"SELECT * FROM inference_records {scope_where} ORDER BY created_at DESC LIMIT ?",
        (*scope_params, 8),
    )
    recent_records = [_hydrate_record(row) for row in recent_rows]
    defect_stats = fetch_all(
        f"""
        SELECT defect_type AS name, COUNT(*) AS value
        FROM inference_records
        {scope_where}
        GROUP BY defect_type
        ORDER BY value DESC
        """,
        tuple(scope_params),
    )
    risk_stats = fetch_all(
        f"""
        SELECT risk_level AS name, COUNT(*) AS value
        FROM inference_records
        {scope_where}
        GROUP BY risk_level
        ORDER BY value DESC
        """,
        tuple(scope_params),
    )
    return {
        "today_detection_count": today_count,
        "high_risk_count": high_risk_count,
        "active_model": active_model,
        "recent_records": recent_records,
        "defect_type_stats": defect_stats,
        "risk_level_stats": risk_stats,
    }


def load_knowledge_base() -> dict[str, Any]:
    path = PROJECT_ROOT / "configs" / "knowledge_base.yaml"
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return data if isinstance(data, dict) else {}


def list_users() -> list[dict[str, Any]]:
    return fetch_all("SELECT * FROM users ORDER BY created_at DESC")


def list_operation_logs(limit: int = 50) -> list[dict[str, Any]]:
    return fetch_all("SELECT * FROM operation_logs ORDER BY created_at DESC LIMIT ?", (int(limit),))


def log_operation(action: str, operator: str, detail: str) -> None:
    execute(
        "INSERT INTO operation_logs (log_id, action, operator, detail, created_at) VALUES (?, ?, ?, ?, ?)",
        (f"LOG_{uuid.uuid4().hex[:10].upper()}", action, operator, detail, _now()),
    )


def _hydrate_record(row: dict[str, Any], include_result: bool = True) -> dict[str, Any]:
    item = dict(row)
    if include_result:
        item["result"] = _loads_json(item.pop("result_json", "{}"))
    else:
        item.pop("result_json", None)
    item["is_mock"] = bool(item.get("is_mock"))
    return item


def _normalize_record_filters(
    keyword: Any,
    risk_level: Any,
    model_id: Any,
    date_from: Any,
    date_to: Any,
) -> dict[str, str]:
    normalized_risk = str(risk_level or "").strip().lower()
    if normalized_risk and normalized_risk not in VALID_RISK_LEVELS:
        raise ValueError("风险等级筛选值不合法。")
    normalized_date_from = _normalize_date_filter(date_from, "开始日期")
    normalized_date_to = _normalize_date_filter(date_to, "结束日期")
    if normalized_date_from and normalized_date_to and normalized_date_from > normalized_date_to:
        raise ValueError("开始日期不能晚于结束日期。")
    return {
        "keyword": str(keyword or "").strip()[:120],
        "risk_level": normalized_risk,
        "model_id": str(model_id or "").strip()[:120],
        "date_from": normalized_date_from,
        "date_to": normalized_date_to,
    }


def _normalize_date_filter(value: Any, label: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        return ""
    try:
        datetime.strptime(normalized, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{label}格式应为 YYYY-MM-DD。") from exc
    return normalized


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _record_where_clause(filters: dict[str, str], include_legacy: bool = False) -> tuple[str, tuple[Any, ...]]:
    conditions: list[str] = []
    params: list[Any] = []
    if not include_legacy:
        conditions.append("COALESCE(record_status, 'active') != 'legacy'")
    keyword = filters.get("keyword") or ""
    if keyword:
        escaped_keyword = keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        wildcard = f"%{escaped_keyword}%"
        conditions.append(
            "(record_id LIKE ? ESCAPE '\\' OR batch_id LIKE ? ESCAPE '\\' OR image_name LIKE ? ESCAPE '\\' OR defect_type LIKE ? ESCAPE '\\')"
        )
        params.extend([wildcard, wildcard, wildcard, wildcard])
    if filters.get("risk_level"):
        conditions.append("risk_level = ?")
        params.append(filters["risk_level"])
    if filters.get("model_id"):
        conditions.append("model_id = ?")
        params.append(filters["model_id"])
    if filters.get("date_from"):
        conditions.append("created_at >= ?")
        params.append(f"{filters['date_from']}T00:00:00")
    if filters.get("date_to"):
        conditions.append("created_at <= ?")
        params.append(f"{filters['date_to']}T23:59:59")
    return (f"WHERE {' AND '.join(conditions)}" if conditions else "", tuple(params))


def _normalize_batch_id(batch_id: Any) -> str:
    normalized = str(batch_id or "").strip()
    if not BATCH_ID_PATTERN.fullmatch(normalized):
        raise ValueError("批次编号格式不合法。")
    return normalized


def _count_by(items: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for item in items:
        name = str(item.get(field) or "unknown")
        counts[name] = counts.get(name, 0) + 1
    return [{"name": name, "value": value} for name, value in sorted(counts.items(), key=lambda pair: pair[1], reverse=True)]


def _write_batch_csv(path: Path, items: list[dict[str, Any]]) -> None:
    headers = [
        "record_id",
        "batch_id",
        "image_name",
        "defect_type",
        "risk_level",
        "model_name",
        "created_at",
        "report_url",
        "record_status",
    ]
    lines = [",".join(headers)]
    for item in items:
        values = [_csv_cell(item.get(header)) for header in headers]
        lines.append(",".join(values))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")


def _write_batch_html(path: Path, batch: dict[str, Any]) -> None:
    rows = "\n".join(
        f"""
        <tr>
          <td>{escape(str(item.get("record_id") or ""))}</td>
          <td>{escape(str(item.get("image_name") or ""))}</td>
          <td>{escape(str(item.get("defect_type") or "none"))}</td>
          <td>{escape(str(item.get("risk_level") or ""))}</td>
          <td>{escape(str(item.get("model_name") or ""))}</td>
          <td>{escape(str(item.get("created_at") or ""))}</td>
        </tr>
        """
        for item in batch.get("items", [])
    )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>Batch Report - {escape(str(batch["batch_id"]))}</title>
  <style>
    body {{ font-family: Arial, "Microsoft YaHei", sans-serif; color: #172033; margin: 32px; }}
    h1 {{ font-size: 24px; margin: 0 0 8px; }}
    .muted {{ color: #64748b; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 18px 0; }}
    .metric {{ border: 1px solid #d8dee9; border-radius: 8px; padding: 12px; }}
    .value {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
    table {{ border-collapse: collapse; width: 100%; margin-top: 18px; }}
    th, td {{ border-bottom: 1px solid #d8dee9; padding: 8px; text-align: left; }}
    th {{ background: #f8fafc; }}
    .notice {{ background: #fff7ed; border-left: 4px solid #f97316; padding: 10px 12px; margin-top: 18px; }}
  </style>
</head>
<body>
  <h1>批次检测汇总报告</h1>
  <p class="muted">批次编号：{escape(str(batch["batch_id"]))}</p>
  <div class="grid">
    <div class="metric"><div>图片数量</div><div class="value">{int(batch.get("total") or 0)}</div></div>
    <div class="metric"><div>成功保存</div><div class="value">{int(batch.get("success_count") or 0)}</div></div>
    <div class="metric"><div>高风险/需复检</div><div class="value">{int(batch.get("high_risk_count") or 0)}</div></div>
    <div class="metric"><div>生成时间</div><div class="value" style="font-size:14px">{escape(_now())}</div></div>
  </div>
  <table>
    <thead><tr><th>记录编号</th><th>图片</th><th>缺陷</th><th>风险</th><th>模型</th><th>检测时间</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
  <div class="notice">该批次报告用于辅助复检和追溯，不等同于国家标准、行业判废标准或企业最终质检结论。</div>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def _csv_cell(value: Any) -> str:
    text = str(value or "")
    return '"' + text.replace('"', '""') + '"'


def _normalize_hard_case_type(case_type: Any) -> str:
    normalized = str(case_type or "").strip().lower()
    if normalized not in VALID_HARD_CASE_TYPES:
        raise ValueError("hard case 类型不合法。")
    return normalized


def _copy_hard_case_artifacts(record: dict[str, Any], target_dir: Path) -> list[str]:
    copied: list[str] = []
    for name, url_key in [
        ("original.png", "image_url"),
        ("result_overlay.png", "result_image_url"),
        ("mask.png", "mask_image_url"),
        ("heatmap.png", "heatmap_image_url"),
        ("inspection_report.html", "report_url"),
    ]:
        source = _artifact_path_from_url(str(record.get(url_key) or ""))
        if source and source.exists():
            shutil.copy2(source, target_dir / name)
            copied.append(name)
    return copied


def _artifact_path_from_url(url: str) -> Path | None:
    if not url.startswith("/storage/"):
        return None
    candidate = (PROJECT_ROOT / url.lstrip("/")).resolve()
    allowed_bases = [UPLOADS_DIR.resolve(), OUTPUTS_DIR.resolve(), REPORTS_DIR.resolve()]
    if not any(_is_relative_to(candidate, base) for base in allowed_bases):
        return None
    return candidate


def _remove_hard_case_artifacts(record_id: str) -> None:
    base_path = HARD_CASES_DIR.resolve()
    if not base_path.exists():
        return
    for case_type in VALID_HARD_CASE_TYPES:
        target_path = (base_path / case_type / record_id).resolve()
        if _is_relative_to(target_path, base_path) and target_path.exists():
            shutil.rmtree(target_path)


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


def _legacy_reason(row: dict[str, Any], active_model_id: str, active_model_name: str) -> str:
    if int(row.get("is_mock") or 0):
        return "mock_result"
    if str(row.get("mode") or "fast") != "fast":
        return "unsupported_mode"
    model_id = str(row.get("model_id") or "")
    if active_model_id and model_id != active_model_id:
        return "retired_or_non_active_model"
    result = _loads_json(str(row.get("result_json") or "{}"))
    detector_used = str(result.get("detector_used") or "")
    if active_model_name and detector_used and detector_used != active_model_name:
        return "pre_current_detector_result"
    if result and result.get("yolo_available") is not True:
        return "non_yolo_detection_result"
    return ""


def _normalize_record_ids(record_ids: list[str]) -> list[str]:
    if not isinstance(record_ids, list) or not record_ids:
        raise ValueError("请至少选择一条识别记录。")
    normalized_ids = list(dict.fromkeys(str(record_id).strip() for record_id in record_ids if str(record_id).strip()))
    if not normalized_ids:
        raise ValueError("请至少选择一条识别记录。")
    if any(not RECORD_ID_PATTERN.fullmatch(record_id) for record_id in normalized_ids):
        raise ValueError("识别记录编号格式不合法。")
    return normalized_ids


def _records_for_ids(record_ids: list[str]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for record_id_chunk in _chunks(record_ids, DELETE_CHUNK_SIZE):
        placeholders = ", ".join("?" for _ in record_id_chunk)
        records.extend(
            fetch_all(
                f"SELECT record_id FROM inference_records WHERE record_id IN ({placeholders})",
                tuple(record_id_chunk),
            )
        )
    return records


def _remove_record_artifacts(record_id: str) -> None:
    for base_dir in (UPLOADS_DIR, OUTPUTS_DIR, REPORTS_DIR):
        base_path = base_dir.resolve()
        target_path = (base_path / record_id).resolve()
        try:
            target_path.relative_to(base_path)
        except ValueError as exc:
            raise OSError("识别产物路径不在允许的存储目录内。") from exc
        if target_path.exists():
            shutil.rmtree(target_path)


def _chunks(values: list[str], chunk_size: int) -> list[list[str]]:
    return [values[index : index + chunk_size] for index in range(0, len(values), chunk_size)]


def _loads_json(raw: str) -> Any:
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


def _enrich_model_runtime_status(row: dict[str, Any]) -> None:
    model_id = str(row.get("id") or "")
    artifact_path = str(row.get("artifact_path") or "")
    resolved = _resolve_project_path(artifact_path)
    if model_id == "gc10_yolov8n_baseline":
        row["status"] = "权重已加载" if resolved and resolved.exists() else "未加载权重"
        row["runtime_status"] = row["status"]
        row["weights_path"] = artifact_path
    elif model_id == "deeplabv3plus":
        row["status"] = "权重已加载" if resolved and resolved.exists() else "未加载权重"
        row["runtime_status"] = row["status"]
        row["weights_path"] = artifact_path
    elif model_id == "patchcore":
        row["status"] = "模型目录已加载" if resolved and resolved.exists() else "未加载模型目录"
        row["runtime_status"] = row["status"]
        row["model_dir"] = artifact_path
    elif model_id in {"unet", "severstal_unet_current"}:
        row["status"] = "已启用 fallback" if resolved and resolved.exists() else "权重缺失"
        row["runtime_status"] = row["status"]
        row["weights_path"] = artifact_path


def _resolve_project_path(path_value: str) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _write_active_model_to_config(model_id: str) -> None:
    config_path = PROJECT_ROOT / "configs" / "model_config.yaml"
    if not config_path.exists():
        return
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        return
    config["active_model"] = model_id
    config["active_detector"] = model_id
    temporary_path = config_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, allow_unicode=True, sort_keys=False)
    temporary_path.replace(config_path)


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
