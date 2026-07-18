"""Non-executing Training Center V1 service.

This module only validates and persists queue intent. It never imports a trainer,
starts a process, allocates a device, creates an output directory, or registers a model.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

from pydantic import ValidationError as PydanticValidationError

from backend.app.database.sqlite import get_connection
from backend.app.schemas.training_center import TrainingJobCreate, normalize_training_config, reject_unsafe_tree
from backend.app.services import dataset_center_service


JOB_TRANSITIONS = {
    "draft": {"validating", "cancelled"},
    "validating": {"queued", "blocked", "cancelled"},
    "blocked": {"validating", "cancelled"},
    "queued": {"active", "cancelling", "cancelled"},
    "active": {"succeeded", "failed", "cancelling"},
    "cancelling": {"cancelled", "failed"},
    "succeeded": {"archived"},
    "failed": {"queued", "archived"},
    "cancelled": {"queued", "archived"},
    "archived": set(),
}
RUN_TRANSITIONS = {
    "queued": {"preparing", "cancelling", "cancelled"},
    "preparing": {"running", "failed", "cancelling"},
    "running": {"evaluating", "failed", "cancelling", "interrupted"},
    "evaluating": {"succeeded", "failed", "cancelling"},
    "cancelling": {"cancelled", "failed"},
    "interrupted": set(),
    "orphaned": {"failed"},
    "succeeded": set(),
    "failed": set(),
    "cancelled": set(),
}

ADAPTER_REGISTRY = {
    ("detection", "yolo"): {"adapter_id": "yolo-v1", "executable_in_12c": False},
    ("segmentation", "deeplabv3plus"): {"adapter_id": "deeplabv3plus-v1", "executable_in_12c": False},
    ("anomaly_detection", "patchcore"): {"adapter_id": "patchcore-v1", "executable_in_12c": False},
}
EVENT_TYPES = {
    "JOB_CREATED", "JOB_UPDATED", "JOB_VALIDATION_STARTED", "JOB_VALIDATION_FAILED", "JOB_BLOCKED", "JOB_QUEUED",
    "RUN_CREATED", "CANCEL_REQUESTED", "JOB_CANCELLED", "JOB_ARCHIVED", "RUN_CANCELLED", "CANCEL_REQUESTED_ACKNOWLEDGED",
    "RUN_CLAIMED", "RUN_PREPARING", "DATASET_VERIFIED", "ENVIRONMENT_VERIFIED", "TRAINING_STARTED", "EPOCH_STARTED", "EPOCH_COMPLETED", "CHECKPOINT_SAVED",
    "EVALUATION_STARTED", "EVALUATION_COMPLETED", "RUN_SUCCEEDED", "RUN_FAILED", "RUN_INTERRUPTED", "RUN_ORPHANED",
    "RUN_RESUME_REQUESTED", "RUN_RESUMED", "RUN_RETRY_REQUESTED", "CANCEL_SIGNAL_SENT", "CANCEL_FORCE_TERMINATED",
}
ERROR_CODES = {
    "TRAINING_JOB_NOT_FOUND", "TRAINING_RUN_NOT_FOUND", "TRAINING_JOB_STATE_CONFLICT", "TRAINING_JOB_VERSION_CONFLICT",
    "TRAINING_CONFIG_INVALID", "TRAINING_ADAPTER_UNSUPPORTED", "DATASET_VERSION_NOT_FROZEN", "DATASET_MANIFEST_MISSING",
    "DATASET_MANIFEST_HASH_MISMATCH", "DATASET_TASK_TYPE_MISMATCH", "DATASET_SPLIT_INVALID", "DATASET_LICENSE_INCOMPATIBLE",
    "DATASET_PURPOSE_INCOMPATIBLE", "DATASET_LEAKAGE_BLOCKED", "TRAINING_JOB_ALREADY_SUBMITTED", "TRAINING_JOB_CANCEL_CONFLICT",
    "TRAINING_MAX_ATTEMPTS_EXCEEDED",
    "TRAINING_ATTEMPT_CONFLICT", "TRAINING_RESUME_UNSUPPORTED", "TRAINING_CHECKPOINT_NOT_FOUND", "TRAINING_CHECKPOINT_INVALID",
    "TRAINING_CHECKPOINT_INCOMPATIBLE", "TRAINING_RETRY_NOT_ALLOWED",
}
PRODUCTION_LICENSES = {"license_verified", "internal_authorized", "internal_authorised"}
PRIORITY_ORDER = {"urgent": 0, "high": 1, "normal": 2, "low": 3}
ABSOLUTE_PATH = re.compile(r"(^/)|(^[A-Za-z]:[\\/])")


class TrainingCenterError(RuntimeError):
    def __init__(self, code: str, message: str, status_code: int = 422, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code, self.status_code, self.details = code, status_code, details or {}


def validate_job_transition(current: str, target: str) -> None:
    if target not in JOB_TRANSITIONS.get(current, set()):
        raise TrainingCenterError("TRAINING_JOB_STATE_CONFLICT", f"illegal job transition: {current} -> {target}", 409)


def validate_run_transition(current: str, target: str) -> None:
    if target not in RUN_TRANSITIONS.get(current, set()):
        raise TrainingCenterError("TRAINING_JOB_STATE_CONFLICT", f"illegal run transition: {current} -> {target}", 409)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16].upper()}"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _loads(value: str | None, fallback: Any) -> Any:
    try:
        return json.loads(value) if value else fallback
    except (TypeError, json.JSONDecodeError):
        return fallback


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    connection = get_connection()
    try:
        connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def _query_one(query: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
    connection = get_connection()
    try:
        return connection.execute(query, params).fetchone()
    finally:
        connection.close()


def _query_all(query: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
    connection = get_connection()
    try:
        return connection.execute(query, params).fetchall()
    finally:
        connection.close()


def _public(row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    for key in list(result):
        if key.endswith("_json"):
            fallback: Any = [] if key in {"blocked_reasons_json"} else {}
            result[key[:-5]] = _loads(result.pop(key), fallback)
    for key in ("cancel_requested", "provisional"):
        if key in result:
            result[key] = bool(result[key])
    return result


def _safe_event_payload(payload: dict[str, Any]) -> dict[str, Any]:
    reject_unsafe_tree(payload, "payload")
    serialized = _json(payload)
    if ABSOLUTE_PATH.search(serialized):
        raise TrainingCenterError("TRAINING_CONFIG_INVALID", "event payload contains an absolute path", 422)
    return payload


def _append_event(connection: sqlite3.Connection, *, job_id: str, event_type: str, run_id: str | None = None,
                  level: str = "info", message: str = "", payload: dict[str, Any] | None = None,
                  actor_type: str = "api", actor_id: str | None = None, request_id: str | None = None,
                  progress: float | None = None, epoch: int | None = None, step: int | None = None,
                  metrics: dict[str, Any] | None = None) -> None:
    if event_type not in EVENT_TYPES:
        raise TrainingCenterError("TRAINING_CONFIG_INVALID", "unknown training event type", 422)
    if run_id is None:
        sequence = connection.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM training_events WHERE job_id=? AND run_id IS NULL", (job_id,)).fetchone()[0]
    else:
        sequence = connection.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM training_events WHERE run_id=?", (run_id,)).fetchone()[0]
    if progress is not None:
        progress=max(0.0,min(1.0,float(progress)))
        if run_id is not None and event_type not in {"RUN_FAILED","RUN_CANCELLED","RUN_INTERRUPTED","RUN_ORPHANED"}:
            previous=connection.execute("SELECT COALESCE(MAX(progress),0) FROM training_events WHERE run_id=?",(run_id,)).fetchone()[0]
            progress=max(progress,float(previous or 0))
    timestamp = _now()
    connection.execute("""INSERT INTO training_events(event_id,job_id,run_id,sequence,event_type,level,occurred_at,progress,epoch,step,metrics_json,message,payload_json,
        actor_type,actor_id,request_id,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_id("TEV"), job_id, run_id, sequence, event_type, level, timestamp, progress, epoch, step, _json(metrics or {}), message[:1000],
         _json(_safe_event_payload(payload or {})), actor_type, actor_id, request_id, timestamp))
    if run_id is not None:
        output=connection.execute("SELECT output_relative_path FROM training_runs WHERE run_id=?",(run_id,)).fetchone()
        if output and output[0]:
            relative=__import__("pathlib").Path(output[0]); root=(__import__("backend.app.utils.paths",fromlist=["resolve_project_path"]).resolve_project_path(relative)/"logs")
            if not relative.is_absolute() and ".." not in relative.parts and root.is_dir():
                try:
                    from backend.app.training.run_logs import RunLogWriter
                    RunLogWriter(root,"events").append(_json({"sequence":sequence,"event_type":event_type,"progress":progress,"epoch":epoch,"step":step,"metrics":metrics or {},"payload":payload or {}}),level,occurred_at=timestamp)
                except Exception as exc:
                    raise TrainingCenterError("TRAINING_LOG_WRITE_FAILED","structured event log write failed",500) from exc


def create_job(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        request = TrainingJobCreate.model_validate(payload)
        normalized = normalize_training_config(request.task_type, request.model_family, request.config)
    except (PydanticValidationError, ValueError) as exc:
        code = "TRAINING_ADAPTER_UNSUPPORTED" if "unsupported task_type/model_family" in str(exc) else "TRAINING_CONFIG_INVALID"
        raise TrainingCenterError(code, "training job configuration is invalid", 422) from exc
    if normalized["base_model"] != request.base_model:
        raise TrainingCenterError("TRAINING_CONFIG_INVALID", "base_model must match normalized configuration", 422)
    resources = request.requested_resources.model_dump(mode="json")
    job_id, timestamp = _id("TJOB"), _now()
    provisional = request.purpose == "experiment"
    with _transaction() as connection:
        connection.execute("""INSERT INTO training_jobs(job_id,name,description,task_type,dataset_version_id,model_family,base_model,purpose,config_json,config_schema_version,
            requested_resources_json,requested_by,priority,status,blocked_reasons_json,cancel_requested,max_attempts,current_attempt,provisional,created_at,updated_at,row_version,extensions_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?, ?,?,'draft','[]',0,?,0,?,?,?,1,?)""",
            (job_id, request.name, request.description, request.task_type, request.dataset_version_id, request.model_family, request.base_model, request.purpose,
             _json(normalized), normalized["schema_version"], _json(resources), request.requested_by, request.priority, request.max_attempts, 1 if provisional else 0,
             timestamp, timestamp, _json(request.extensions)))
        _append_event(connection, job_id=job_id, event_type="JOB_CREATED", actor_type="user", actor_id=request.requested_by,
                      payload={"task_type": request.task_type, "model_family": request.model_family, "purpose": request.purpose})
    return get_job(job_id)


def get_job(job_id: str) -> dict[str, Any]:
    row = _query_one("SELECT * FROM training_jobs WHERE job_id=?", (job_id,))
    if not row:
        raise TrainingCenterError("TRAINING_JOB_NOT_FOUND", "training job not found", 404)
    return _public(row)


def get_run(run_id: str) -> dict[str, Any]:
    row = _query_one("SELECT * FROM training_runs WHERE run_id=?", (run_id,))
    if not row:
        raise TrainingCenterError("TRAINING_RUN_NOT_FOUND", "training run not found", 404)
    return _public(row)


def list_jobs(filters: dict[str, Any], limit: int = 100, offset: int = 0, paged: bool = False) -> list[dict[str, Any]] | dict[str, Any]:
    allowed = {"status", "task_type", "model_family", "dataset_version_id", "purpose", "priority", "requested_by"}
    clauses, params = [], []
    for key, value in filters.items():
        if key in allowed and value is not None:
            clauses.append(f"{key}=?"); params.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    total = _query_one(f"SELECT COUNT(*) count FROM training_jobs{where}", tuple(params))["count"]
    safe_limit, safe_offset = min(max(limit, 1), 500), max(offset, 0)
    params.extend([safe_limit, safe_offset])
    items = [_public(row) for row in _query_all(f"SELECT * FROM training_jobs{where} ORDER BY created_at DESC,job_id LIMIT ? OFFSET ?", tuple(params))]
    return {"items": items, "total": total, "limit": safe_limit, "offset": safe_offset} if paged else items


def list_runs(filters: dict[str, Any], limit: int = 100, offset: int = 0, paged: bool = False) -> list[dict[str, Any]] | dict[str, Any]:
    allowed = {"status", "job_id", "dataset_version_id"}; clauses, params = [], []
    for key, value in filters.items():
        if key in allowed and value is not None: clauses.append(f"{key}=?"); params.append(value)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    total = _query_one(f"SELECT COUNT(*) count FROM training_runs{where}", tuple(params))["count"]
    safe_limit, safe_offset = min(max(limit, 1), 500), max(offset, 0)
    params.extend([safe_limit, safe_offset])
    items = [_public(row) for row in _query_all(f"SELECT * FROM training_runs{where} ORDER BY queued_at DESC,run_id LIMIT ? OFFSET ?", tuple(params))]
    return {"items": items, "total": total, "limit": safe_limit, "offset": safe_offset} if paged else items


def list_trainable_dataset_versions(limit: int = 200, offset: int = 0) -> dict[str, Any]:
    safe_limit, safe_offset = min(max(limit, 1), 500), max(offset, 0)
    total = _query_one("""SELECT COUNT(*) count FROM dataset_versions v
        JOIN datasets d ON d.id=v.dataset_id
        WHERE v.status='frozen' AND d.status!='archived'""")["count"]
    rows = _query_all("""SELECT v.*,d.name dataset_name,d.status dataset_status
        FROM dataset_versions v JOIN datasets d ON d.id=v.dataset_id
        WHERE v.status='frozen' AND d.status!='archived'
        ORDER BY v.frozen_at DESC,v.dataset_version_id LIMIT ? OFFSET ?""", (safe_limit, safe_offset))
    items = []
    for row in rows:
        item = _public(row)
        descriptor = ADAPTER_REGISTRY.get((item.get("task_type"), {"detection":"yolo","segmentation":"deeplabv3plus","anomaly_detection":"patchcore"}.get(item.get("task_type"))))
        item["adapter_id"] = descriptor and descriptor["adapter_id"]
        item["training_supported"] = descriptor is not None
        items.append(item)
    return {"items": items, "total": total, "limit": safe_limit, "offset": safe_offset}


def list_job_runs(job_id: str) -> list[dict[str, Any]]:
    get_job(job_id)
    return [_public(row) for row in _query_all("SELECT * FROM training_runs WHERE job_id=? ORDER BY attempt", (job_id,))]


def update_job(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    current = get_job(job_id)
    if current["status"] not in {"draft", "blocked"}:
        raise TrainingCenterError("TRAINING_JOB_STATE_CONFLICT", "only draft or blocked jobs are editable", 409)
    expected = payload["expected_row_version"]
    normalized_config = None
    if payload.get("config") is not None:
        try:
            normalized_config = normalize_training_config(current["task_type"], current["model_family"], payload["config"])
        except (PydanticValidationError, ValueError) as exc:
            raise TrainingCenterError("TRAINING_CONFIG_INVALID", "training configuration is invalid", 422) from exc
        if normalized_config["base_model"] != current["base_model"]:
            raise TrainingCenterError("TRAINING_CONFIG_INVALID", "base_model cannot be changed through config", 422)
    updates, params, changed = [], [], []
    for key in ("name", "description", "priority", "max_attempts"):
        if payload.get(key) is not None: updates.append(f"{key}=?"); params.append(payload[key]); changed.append(key)
    if normalized_config is not None: updates.append("config_json=?"); params.append(_json(normalized_config)); changed.append("config")
    if payload.get("requested_resources") is not None:
        resources = payload["requested_resources"]
        if hasattr(resources, "model_dump"): resources = resources.model_dump(mode="json")
        updates.append("requested_resources_json=?"); params.append(_json(resources)); changed.append("requested_resources")
    if payload.get("extensions") is not None:
        reject_unsafe_tree(payload["extensions"], "extensions"); updates.append("extensions_json=?"); params.append(_json(payload["extensions"])); changed.append("extensions")
    if not updates: return current
    updates.extend(["blocked_reasons_json='[]'", "updated_at=?", "row_version=row_version+1"]); params.append(_now()); params.extend([job_id, expected])
    with _transaction() as connection:
        row = connection.execute("SELECT status,row_version FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row: raise TrainingCenterError("TRAINING_JOB_NOT_FOUND", "training job not found", 404)
        if row["status"] not in {"draft", "blocked"}: raise TrainingCenterError("TRAINING_JOB_STATE_CONFLICT", "job became non-editable", 409)
        if row["row_version"] != expected: raise TrainingCenterError("TRAINING_JOB_VERSION_CONFLICT", "training job row_version conflict", 409)
        connection.execute(f"UPDATE training_jobs SET {','.join(updates)} WHERE job_id=? AND row_version=?", tuple(params))
        _append_event(connection, job_id=job_id, event_type="JOB_UPDATED", actor_type="user", actor_id=payload.get("actor_id"), payload={"fields": sorted(changed)})
    return get_job(job_id)


def _reason(code: str, message: str) -> dict[str, str]:
    return {"code": code, "message": message}


def _manifest_has_absolute_path(value: Any) -> bool:
    if isinstance(value, dict): return any(_manifest_has_absolute_path(child) for child in value.values())
    if isinstance(value, list): return any(_manifest_has_absolute_path(child) for child in value)
    return isinstance(value, str) and bool(ABSOLUTE_PATH.match(value.replace("\\", "/")))


def validate_submission(job: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
    reasons: list[dict[str, str]] = []
    if (job["task_type"], job["model_family"]) not in ADAPTER_REGISTRY:
        reasons.append(_reason("TRAINING_ADAPTER_UNSUPPORTED", "task and model family adapter is unsupported"))
    try:
        normalize_training_config(job["task_type"], job["model_family"], job["config"])
    except (PydanticValidationError, ValueError):
        reasons.append(_reason("TRAINING_CONFIG_INVALID", "stored training configuration is invalid"))
    try:
        version = dataset_center_service.get_version(job["dataset_version_id"])
    except dataset_center_service.NotFoundError:
        return reasons + [_reason("DATASET_VERSION_NOT_FROZEN", "dataset version does not exist")], None
    if version["status"] != "frozen": reasons.append(_reason("DATASET_VERSION_NOT_FROZEN", "dataset version is not frozen"))
    if version["task_type"] != job["task_type"]: reasons.append(_reason("DATASET_TASK_TYPE_MISMATCH", "dataset and job task types differ"))
    if not version.get("taxonomy_version") or version["taxonomy_version"] == "unversioned": reasons.append(_reason("DATASET_TASK_TYPE_MISMATCH", "dataset taxonomy is unavailable"))
    if version.get("validation_result", {}).get("hard_conflicts") or not version.get("validation_result", {}).get("valid", False):
        reasons.append(_reason("DATASET_LEAKAGE_BLOCKED", "dataset validation contains hard conflicts or is not valid"))
    splits = version.get("split_summary", {})
    if job["task_type"] in {"detection", "segmentation"} and any(splits.get(name, 0) <= 0 for name in ("train", "validation", "test")):
        reasons.append(_reason("DATASET_SPLIT_INVALID", "train, validation, and test splits are required"))
    if job["task_type"] == "anomaly_detection" and any(splits.get(name, 0) <= 0 for name in ("train", "validation", "test")):
        reasons.append(_reason("DATASET_SPLIT_INVALID", "PatchCore requires train, validation, and test splits"))
    if job["purpose"] == "benchmark" and not (splits.get("test", 0) > 0 or splits.get("holdout", 0) > 0):
        reasons.append(_reason("DATASET_SPLIT_INVALID", "benchmark requires stable test or holdout data"))
    if job["purpose"] == "benchmark" and version["purpose"] not in {"benchmark", "production_candidate"}:
        reasons.append(_reason("DATASET_PURPOSE_INCOMPATIBLE", "benchmark job requires benchmark or production dataset version"))
    if job["purpose"] == "production_candidate":
        if version["purpose"] != "production_candidate" or version["provisional"]:
            reasons.append(_reason("DATASET_PURPOSE_INCOMPATIBLE", "production job requires a non-provisional production candidate dataset"))
        if any(status not in PRODUCTION_LICENSES for status in version.get("license_summary", {})):
            reasons.append(_reason("DATASET_LICENSE_INCOMPATIBLE", "production job contains non-production license status"))
    try:
        payload, _ = dataset_center_service.read_manifest(job["dataset_version_id"])
        if hashlib.sha256(payload).hexdigest() != version.get("manifest_sha256"):
            reasons.append(_reason("DATASET_MANIFEST_HASH_MISMATCH", "dataset manifest hash differs from the frozen record"))
        manifest = json.loads(payload)
        if _manifest_has_absolute_path(manifest): reasons.append(_reason("TRAINING_CONFIG_INVALID", "dataset manifest contains an absolute path"))
        manifest_items = manifest.get("items") or []
        frozen_rows = dataset_center_service.frozen_items(job["dataset_version_id"])
        db_snapshot = {(row["item_id"], row["frozen_image_sha256"], row.get("frozen_annotation_sha256")) for row in frozen_rows}
        manifest_snapshot = {(item.get("item_id"), item.get("image_sha256"), item.get("annotation_sha256")) for item in manifest_items}
        if db_snapshot != manifest_snapshot: reasons.append(_reason("DATASET_MANIFEST_HASH_MISMATCH", "manifest and frozen item snapshot differ"))
    except dataset_center_service.NotFoundError:
        reasons.append(_reason("DATASET_MANIFEST_MISSING", "dataset manifest is missing"))
    except dataset_center_service.ConflictError:
        reasons.append(_reason("DATASET_MANIFEST_HASH_MISMATCH", "dataset manifest failed integrity validation"))
    except (json.JSONDecodeError, dataset_center_service.ValidationError):
        reasons.append(_reason("DATASET_MANIFEST_HASH_MISMATCH", "dataset manifest is invalid"))
    return reasons, version


def submit_job(job_id: str, expected_row_version: int, actor_id: str, request_id: str | None = None) -> dict[str, Any]:
    # Phase 1: reserve validation state in a short transaction. This serializes double submit.
    with _transaction() as connection:
        row = connection.execute("SELECT * FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row: raise TrainingCenterError("TRAINING_JOB_NOT_FOUND", "training job not found", 404)
        if row["row_version"] != expected_row_version: raise TrainingCenterError("TRAINING_JOB_VERSION_CONFLICT", "training job row_version conflict", 409)
        if row["status"] not in {"draft", "blocked"}:
            raise TrainingCenterError("TRAINING_JOB_ALREADY_SUBMITTED", "training job is already submitted or terminal", 409)
        validate_job_transition(row["status"], "validating")
        connection.execute("UPDATE training_jobs SET status='validating',blocked_reasons_json='[]',updated_at=?,row_version=row_version+1 WHERE job_id=?", (_now(), job_id))
        _append_event(connection, job_id=job_id, event_type="JOB_VALIDATION_STARTED", actor_type="user", actor_id=actor_id, request_id=request_id)
    validating = get_job(job_id)
    reasons, version = validate_submission(validating)
    if reasons:
        with _transaction() as connection:
            row = connection.execute("SELECT status,row_version FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
            if not row or row["status"] != "validating" or row["row_version"] != validating["row_version"]:
                raise TrainingCenterError("TRAINING_JOB_VERSION_CONFLICT", "training job changed during validation", 409)
            connection.execute("UPDATE training_jobs SET status='blocked',blocked_reasons_json=?,updated_at=?,row_version=row_version+1 WHERE job_id=?", (_json(reasons), _now(), job_id))
            _append_event(connection, job_id=job_id, event_type="JOB_VALIDATION_FAILED", level="warning", actor_type="api", actor_id=actor_id, request_id=request_id,
                          payload={"reason_codes": [item["code"] for item in reasons]})
            _append_event(connection, job_id=job_id, event_type="JOB_BLOCKED", level="warning", actor_type="api", actor_id=actor_id, request_id=request_id,
                          payload={"reason_count": len(reasons)})
        return get_job(job_id)
    assert version is not None
    with _transaction() as connection:
        row = connection.execute("SELECT * FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
        current_version = connection.execute("SELECT status,manifest_sha256,manifest_relative_path FROM dataset_versions WHERE dataset_version_id=?", (version["dataset_version_id"],)).fetchone()
        if not row or row["status"] != "validating" or row["row_version"] != validating["row_version"]:
            raise TrainingCenterError("TRAINING_JOB_VERSION_CONFLICT", "training job changed during validation", 409)
        if not current_version or current_version["status"] != "frozen" or current_version["manifest_sha256"] != version["manifest_sha256"]:
            raise TrainingCenterError("DATASET_MANIFEST_HASH_MISMATCH", "dataset version changed before queue commit", 409)
        if row["current_attempt"] != 0 or row["latest_run_id"] is not None:
            raise TrainingCenterError("TRAINING_JOB_ALREADY_SUBMITTED", "training job already owns an attempt", 409)
        run_id, timestamp, attempt = _id("TRUN"), _now(), 1
        try:
            connection.execute("""INSERT INTO training_runs(run_id,job_id,attempt,status,queued_at,device_json,environment_snapshot_json,random_seed,config_snapshot_json,dataset_version_id,
                dataset_manifest_sha256,dataset_manifest_relative_path,progress,metrics_summary_json,provisional,created_at,updated_at,row_version,extensions_json)
                VALUES(?,?,?,'queued',?,'{}','{}',?,?,?,?,?,0,'{}',?,?,?,1,'{}')""",
                (run_id, job_id, attempt, timestamp, row["config_json"] and _loads(row["config_json"], {}).get("seed", 0), row["config_json"], row["dataset_version_id"],
                 current_version["manifest_sha256"], current_version["manifest_relative_path"], row["provisional"], timestamp, timestamp))
        except sqlite3.IntegrityError as exc:
            raise TrainingCenterError("TRAINING_JOB_ALREADY_SUBMITTED", "attempt 1 already exists", 409) from exc
        connection.execute("""UPDATE training_jobs SET status='queued',current_attempt=1,latest_run_id=?,submitted_at=?,updated_at=?,row_version=row_version+1 WHERE job_id=?""",
                           (run_id, timestamp, timestamp, job_id))
        _append_event(connection, job_id=job_id, event_type="JOB_QUEUED", actor_type="api", actor_id=actor_id, request_id=request_id,
                      payload={"attempt": 1, "priority": row["priority"]})
        _append_event(connection, job_id=job_id, run_id=run_id, event_type="RUN_CREATED", actor_type="api", actor_id=actor_id, request_id=request_id,
                      payload={"attempt": 1, "status": "queued"})
    return get_job(job_id)


def cancel_job(job_id: str, expected_row_version: int, actor_id: str, request_id: str | None = None) -> dict[str, Any]:
    with _transaction() as connection:
        row = connection.execute("SELECT * FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row: raise TrainingCenterError("TRAINING_JOB_NOT_FOUND", "training job not found", 404)
        if row["row_version"] != expected_row_version: raise TrainingCenterError("TRAINING_JOB_VERSION_CONFLICT", "training job row_version conflict", 409)
        status = row["status"]
        if status in {"cancelled", "cancelling"}:
            return _public(row)
        if status in {"succeeded", "failed", "archived"}:
            raise TrainingCenterError("TRAINING_JOB_CANCEL_CONFLICT", "training job cannot be cancelled from its current state", 409)
        _append_event(connection, job_id=job_id, event_type="CANCEL_REQUESTED", actor_type="user", actor_id=actor_id, request_id=request_id,
                      payload={"from_status": status})
        timestamp = _now()
        if status in {"draft", "blocked", "validating"}:
            validate_job_transition(status, "cancelled")
            connection.execute("UPDATE training_jobs SET status='cancelled',cancel_requested=1,completed_at=?,updated_at=?,row_version=row_version+1 WHERE job_id=?", (timestamp, timestamp, job_id))
        elif status == "queued":
            validate_job_transition(status, "cancelled")
            run = connection.execute("SELECT * FROM training_runs WHERE run_id=? AND job_id=?", (row["latest_run_id"], job_id)).fetchone()
            if not run or run["status"] != "queued": raise TrainingCenterError("TRAINING_JOB_STATE_CONFLICT", "queued run is missing or changed", 409)
            validate_run_transition("queued", "cancelled")
            connection.execute("UPDATE training_runs SET status='cancelled',finished_at=?,updated_at=?,row_version=row_version+1 WHERE run_id=?", (timestamp, timestamp, run["run_id"]))
            connection.execute("UPDATE training_jobs SET status='cancelled',cancel_requested=1,completed_at=?,updated_at=?,row_version=row_version+1 WHERE job_id=?", (timestamp, timestamp, job_id))
            _append_event(connection, job_id=job_id, run_id=run["run_id"], event_type="RUN_CANCELLED", actor_type="api", actor_id=actor_id, request_id=request_id)
        elif status == "active":
            validate_job_transition(status, "cancelling")
            run = connection.execute("SELECT * FROM training_runs WHERE run_id=?", (row["latest_run_id"],)).fetchone()
            if not run: raise TrainingCenterError("TRAINING_RUN_NOT_FOUND", "active run is missing", 409)
            _append_event(connection,job_id=job_id,run_id=run["run_id"],event_type="CANCEL_REQUESTED",actor_type="user",actor_id=actor_id,request_id=request_id,payload={"from_status":run["status"]})
            validate_run_transition(run["status"], "cancelling")
            connection.execute("UPDATE training_runs SET status='cancelling',updated_at=?,row_version=row_version+1 WHERE run_id=?", (timestamp, run["run_id"]))
            connection.execute("UPDATE training_jobs SET status='cancelling',cancel_requested=1,updated_at=?,row_version=row_version+1 WHERE job_id=?", (timestamp, job_id))
        else:
            raise TrainingCenterError("TRAINING_JOB_CANCEL_CONFLICT", "training job cannot be cancelled from its current state", 409)
        _append_event(connection, job_id=job_id, event_type="JOB_CANCELLED" if status != "active" else "CANCEL_REQUESTED_ACKNOWLEDGED",
                      actor_type="api", actor_id=actor_id, request_id=request_id,
                      payload={"process_termination_required": status == "active", "cancellation_complete": status != "active"})
    return get_job(job_id)


def _create_next_attempt(run_id: str, expected_job_row_version: int, actor_id: str, note: str | None,
                         request_id: str | None, *, checkpoint_id: str | None = None,
                         target_total_epochs: int | None = None, requested_resources: dict[str, Any] | None = None) -> dict[str, Any]:
    from backend.app.training import checkpoints

    source = get_run(run_id)
    if source["status"] not in {"failed", "interrupted", "orphaned", "cancelled"}:
        code = "TRAINING_RETRY_NOT_ALLOWED" if checkpoint_id is None else "TRAINING_CHECKPOINT_INCOMPATIBLE"
        raise TrainingCenterError(code, "source run is not in a recoverable terminal state", 409)
    checkpoint = None
    if checkpoint_id:
        checkpoint = checkpoints.verify_training_checkpoint(checkpoint_id)
        if checkpoint["run_id"] != run_id:
            raise TrainingCenterError("TRAINING_CHECKPOINT_INCOMPATIBLE", "checkpoint does not belong to source run", 409)
        if not checkpoints.CAPABILITIES.get(checkpoint["adapter_id"], {}).get("supports_resume"):
            raise TrainingCenterError("TRAINING_RESUME_UNSUPPORTED", "adapter does not support resume", 409)
    with _transaction() as connection:
        job = connection.execute("SELECT * FROM training_jobs WHERE job_id=?", (source["job_id"],)).fetchone()
        current = connection.execute("SELECT * FROM training_runs WHERE run_id=?", (run_id,)).fetchone()
        if not job or not current: raise TrainingCenterError("TRAINING_RUN_NOT_FOUND", "training run not found", 404)
        if job["row_version"] != expected_job_row_version:
            raise TrainingCenterError("TRAINING_JOB_VERSION_CONFLICT", "training job row_version conflict", 409)
        if job["status"] == "archived" or current["status"] != source["status"] or job["latest_run_id"] != run_id:
            raise TrainingCenterError("TRAINING_ATTEMPT_CONFLICT", "another attempt already won or job is archived", 409)
        next_attempt = int(job["current_attempt"]) + 1
        if next_attempt > int(job["max_attempts"]):
            raise TrainingCenterError("TRAINING_MAX_ATTEMPTS_EXCEEDED", "training max_attempts exceeded", 409)
        dataset = connection.execute("SELECT status,manifest_sha256,manifest_relative_path FROM dataset_versions WHERE dataset_version_id=?", (current["dataset_version_id"],)).fetchone()
        if not dataset or dataset["status"] != "frozen" or dataset["manifest_sha256"] != current["dataset_manifest_sha256"]:
            raise TrainingCenterError("DATASET_MANIFEST_HASH_MISMATCH", "frozen dataset no longer matches source attempt", 409)
        config = _loads(current["config_snapshot_json"], {})
        compatibility = {"compatible": True, "changed_fields": [], "policy": "core-config-exact-v1"}
        if checkpoint_id and target_total_epochs is not None:
            previous_epochs = int(config.get("epochs", 0))
            checkpoint_epoch = int(checkpoint.get("epoch") or 0)
            if target_total_epochs < max(previous_epochs, checkpoint_epoch + 1):
                raise TrainingCenterError("TRAINING_CHECKPOINT_INCOMPATIBLE", "target_total_epochs must extend the source training horizon", 409)
            if target_total_epochs != previous_epochs:
                config["epochs"] = target_total_epochs
                compatibility["changed_fields"].append({"field": "epochs", "from": previous_epochs, "to": target_total_epochs, "allowed": True})
        timestamp, new_run_id = _now(), _id("TRUN")
        extensions = {"attempt_kind": "resume" if checkpoint_id else "retry", "source_run_id":run_id,"requested_by": actor_id,
                      "note": note, "resume_checkpoint_id": checkpoint_id, "resume_compatibility": compatibility}
        try:
            connection.execute("""INSERT INTO training_runs(run_id,job_id,attempt,status,queued_at,device_json,environment_snapshot_json,random_seed,config_snapshot_json,dataset_version_id,
                dataset_manifest_sha256,dataset_manifest_relative_path,resume_from_run_id,progress,metrics_summary_json,provisional,created_at,updated_at,row_version,extensions_json)
                VALUES(?,?,?,'queued',?,'{}','{}',?,?,?,?,?,?,0,'{}',?,?,?,1,?)""",
                (new_run_id,job["job_id"],next_attempt,timestamp,int(config.get("seed",0)),_json(config),current["dataset_version_id"],current["dataset_manifest_sha256"],
                 current["dataset_manifest_relative_path"],run_id if checkpoint_id else None,current["provisional"],timestamp,timestamp,_json(extensions)))
        except sqlite3.IntegrityError as exc:
            raise TrainingCenterError("TRAINING_ATTEMPT_CONFLICT", "attempt already exists", 409) from exc
        resources_json=_json(requested_resources) if requested_resources is not None else job["requested_resources_json"]
        updated=connection.execute("""UPDATE training_jobs SET status='queued',cancel_requested=0,current_attempt=?,latest_run_id=?,requested_resources_json=?,completed_at=NULL,
            updated_at=?,row_version=row_version+1 WHERE job_id=? AND row_version=? AND latest_run_id=?""",
            (next_attempt,new_run_id,resources_json,timestamp,job["job_id"],expected_job_row_version,run_id))
        if updated.rowcount != 1: raise TrainingCenterError("TRAINING_ATTEMPT_CONFLICT", "another attempt already won", 409)
        kind="RESUME" if checkpoint_id else "RETRY"
        _append_event(connection,job_id=job["job_id"],run_id=run_id,event_type=f"RUN_{kind}_REQUESTED",actor_type="user",actor_id=actor_id,request_id=request_id,
                      payload={"new_run_id":new_run_id,"attempt":next_attempt,"checkpoint_id":checkpoint_id} if checkpoint_id else {"new_run_id":new_run_id,"attempt":next_attempt})
        _append_event(connection,job_id=job["job_id"],run_id=new_run_id,event_type="RUN_CREATED",actor_type="api",actor_id=actor_id,request_id=request_id,
                      payload={"attempt":next_attempt,"status":"queued","attempt_kind":kind.lower(),"source_run_id":run_id})
    return get_run(new_run_id)


def resume_run(run_id: str, checkpoint_id: str, expected_job_row_version: int, requested_by: str,
               note: str | None = None, request_id: str | None = None, target_total_epochs: int | None = None,
               requested_resources: dict[str, Any] | None = None) -> dict[str, Any]:
    return _create_next_attempt(run_id, expected_job_row_version, requested_by, note, request_id,
                                checkpoint_id=checkpoint_id, target_total_epochs=target_total_epochs,requested_resources=requested_resources)


def retry_run(run_id: str, expected_job_row_version: int, requested_by: str,
              note: str | None = None, request_id: str | None = None, requested_resources: dict[str, Any] | None = None) -> dict[str, Any]:
    return _create_next_attempt(run_id, expected_job_row_version, requested_by, note, request_id,requested_resources=requested_resources)


def cancel_run(run_id: str, expected_job_row_version: int, actor_id: str, request_id: str | None = None) -> dict[str, Any]:
    run=get_run(run_id); job=get_job(run["job_id"])
    if job.get("latest_run_id") != run_id: raise TrainingCenterError("TRAINING_JOB_CANCEL_CONFLICT", "only the latest attempt can be cancelled", 409)
    cancel_job(run["job_id"], expected_job_row_version, actor_id, request_id)
    return get_run(run_id)


def archive_job(job_id: str, expected_row_version: int, actor_id: str, request_id: str | None = None) -> dict[str, Any]:
    with _transaction() as connection:
        row = connection.execute("SELECT status,row_version FROM training_jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row: raise TrainingCenterError("TRAINING_JOB_NOT_FOUND", "training job not found", 404)
        if row["row_version"] != expected_row_version: raise TrainingCenterError("TRAINING_JOB_VERSION_CONFLICT", "training job row_version conflict", 409)
        validate_job_transition(row["status"], "archived")
        connection.execute("UPDATE training_jobs SET status='archived',updated_at=?,row_version=row_version+1 WHERE job_id=?", (_now(), job_id))
        _append_event(connection, job_id=job_id, event_type="JOB_ARCHIVED", actor_type="user", actor_id=actor_id, request_id=request_id)
    return get_job(job_id)


def list_events(*, job_id: str | None = None, run_id: str | None = None, limit: int = 500, offset: int = 0,
                after_sequence: int | None = None, level: str | None = None) -> list[dict[str, Any]]:
    if run_id:
        get_run(run_id); clauses=["run_id=?"]; values:list[Any]=[run_id]
        if after_sequence is not None: clauses.append("sequence>?"); values.append(max(0,after_sequence))
        if level is not None: clauses.append("level=?"); values.append(level)
        values.extend([min(limit,1000),max(offset,0)]); query="SELECT * FROM training_events WHERE "+" AND ".join(clauses)+" ORDER BY sequence LIMIT ? OFFSET ?"; params=tuple(values)
    elif job_id:
        get_job(job_id); query, params = "SELECT * FROM training_events WHERE job_id=? ORDER BY rowid LIMIT ? OFFSET ?", (job_id, min(limit, 1000), max(offset, 0))
    else:
        raise TrainingCenterError("TRAINING_CONFIG_INVALID", "job_id or run_id is required", 422)
    return [_public(row) for row in _query_all(query, params)]


def queue_summary() -> dict[str, Any]:
    rows = _query_all("SELECT status,COUNT(*) AS count FROM training_jobs GROUP BY status")
    counts = {row["status"]: row["count"] for row in rows}
    queued = [_public(row) for row in _query_all("""SELECT * FROM training_jobs WHERE status='queued'
        ORDER BY CASE priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'normal' THEN 2 ELSE 3 END,submitted_at,job_id""")]
    from backend.app.training import control_plane
    worker = control_plane.health_summary()
    resources = control_plane.resource_summary()
    capabilities = control_plane.probe_capabilities()
    return {"counts": counts, "queued_count": len(queued), "queued": queued,
            "execution_enabled": bool(worker.get("training_worker_enabled")), "backend": "sqlite_lightweight_queue",
            "worker_claim_available": worker.get("online_worker_count", 0) > 0,
            "online_worker_count": worker.get("online_worker_count", 0), "active_lease_count": resources.get("active_lease_count", 0),
            "cuda_available": bool(capabilities.get("cuda_available")), "gpu_name": capabilities.get("gpu_name"),
            "active_run_count": worker.get("active_run_count", 0)}
