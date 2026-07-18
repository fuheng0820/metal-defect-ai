"""Trusted checkpoint registry and integrity verification for TrainingRun attempts."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from backend.app.database.sqlite import get_connection
from backend.app.services.training_center_service import TrainingCenterError
from backend.app.training.artifacts import sha256_file
from backend.app.training.control_plane import now
from backend.app.utils.paths import PROJECT_ROOT


CAPABILITIES = {
    "yolo-v1": {"supports_checkpoint": True, "supports_resume": True, "supports_graceful_cancel": True, "resume_checkpoint_type": "last_weights"},
    "deeplabv3plus-v1": {"supports_checkpoint": True, "supports_resume": True, "supports_graceful_cancel": True, "resume_checkpoint_type": "full_checkpoint"},
    "patchcore-v1": {"supports_checkpoint": True, "supports_resume": False, "supports_graceful_cancel": False, "supports_retry_from_scratch": True},
}


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _run_root(relative: str | None) -> Path:
    if not relative:
        raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "run output directory is unavailable", 409)
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "run output directory is unsafe", 409)
    root = (PROJECT_ROOT / candidate).resolve()
    try: root.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc: raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "run output escaped controlled root", 409) from exc
    return root


def list_checkpoints(run_id: str, limit: int = 500, offset: int = 0) -> list[dict[str, Any]]:
    with get_connection() as connection:
        exists = connection.execute("SELECT 1 FROM training_runs WHERE run_id=?", (run_id,)).fetchone()
        if not exists: raise TrainingCenterError("TRAINING_RUN_NOT_FOUND", "training run not found", 404)
        rows = connection.execute("""SELECT c.*,a.artifact_type,a.relative_path,a.sha256,a.size_bytes
            FROM training_checkpoints c JOIN training_artifacts a ON a.artifact_id=c.artifact_id
            WHERE c.run_id=? ORDER BY c.created_at,c.checkpoint_id LIMIT ? OFFSET ?""", (run_id,min(max(limit,1),1000),max(offset,0))).fetchall()
    result=[]
    for row in rows:
        item=dict(row); item["metadata"]=json.loads(item.pop("metadata_json") or "{}"); item["resumable"]=bool(item["resumable"]); item["complete"]=bool(item["complete"]); result.append(item)
    return result


def register_checkpoint(run_id: str, artifact_id: str, checkpoint_type: str, metadata: dict[str, Any]) -> dict[str, Any]:
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("""SELECT a.*,r.output_relative_path,r.config_snapshot_json,r.dataset_version_id,r.dataset_manifest_sha256,
            j.task_type,j.model_family FROM training_artifacts a JOIN training_runs r ON r.run_id=a.run_id JOIN training_jobs j ON j.job_id=r.job_id
            WHERE a.artifact_id=? AND a.run_id=?""", (artifact_id, run_id)).fetchone()
        if not row: raise TrainingCenterError("TRAINING_CHECKPOINT_NOT_FOUND", "checkpoint artifact not found", 404)
        adapter_id = {("detection","yolo"):"yolo-v1",("segmentation","deeplabv3plus"):"deeplabv3plus-v1",("anomaly_detection","patchcore"):"patchcore-v1"}.get((row["task_type"],row["model_family"]))
        if not adapter_id: raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "checkpoint adapter is unknown", 409)
        root=_run_root(row["output_relative_path"]); relative=Path(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts: raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "checkpoint path is unsafe", 409)
        path=(root/relative).resolve()
        try: path.relative_to(root)
        except ValueError as exc: raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "checkpoint escaped run root", 409) from exc
        if path.is_symlink() or not path.is_file() or sha256_file(path) != row["sha256"]:
            raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "checkpoint file integrity failed", 409)
        taxonomy_path=root/"input"/"taxonomy.json"
        if taxonomy_path.is_symlink() or not taxonomy_path.is_file(): raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "taxonomy snapshot missing", 409)
        resumable = bool(metadata.get("resumable")) and adapter_id != "patchcore-v1"
        if adapter_id == "yolo-v1" and checkpoint_type not in {"last","failure_recovery","cancellation"}: resumable=False
        complete = bool(metadata.get("complete"))
        if not complete: resumable=False
        checkpoint_id=f"TCHK_{uuid.uuid4().hex[:16].upper()}"; timestamp=now()
        try:
            connection.execute("""INSERT INTO training_checkpoints(checkpoint_id,artifact_id,run_id,adapter_id,checkpoint_type,epoch,global_step,metric_name,metric_value,
                dataset_version_id,dataset_manifest_sha256,config_snapshot_sha256,taxonomy_sha256,adapter_version,framework_version,resumable,complete,created_at,metadata_json,row_version)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,1)""",
                (checkpoint_id,artifact_id,run_id,adapter_id,checkpoint_type,metadata.get("epoch"),metadata.get("global_step"),metadata.get("metric_name"),metadata.get("metric_value"),
                 row["dataset_version_id"],row["dataset_manifest_sha256"],_sha_text(row["config_snapshot_json"]),sha256_file(taxonomy_path),str(metadata.get("adapter_version",adapter_id)),
                 str(metadata.get("framework_version","unknown")),1 if resumable else 0,1 if complete else 0,timestamp,json.dumps(metadata,sort_keys=True)))
        except Exception as exc:
            existing=connection.execute("SELECT checkpoint_id FROM training_checkpoints WHERE artifact_id=?",(artifact_id,)).fetchone()
            if existing: checkpoint_id=existing[0]
            else: raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "checkpoint registration failed", 409) from exc
    return verify_training_checkpoint(checkpoint_id, require_resumable=False)


def verify_training_checkpoint(checkpoint_id: str, *, require_resumable: bool = True) -> dict[str, Any]:
    with get_connection() as connection:
        row=connection.execute("""SELECT c.*,a.relative_path,a.sha256,a.size_bytes,r.output_relative_path,r.config_snapshot_json,
            r.dataset_version_id AS current_dataset_version_id,r.dataset_manifest_sha256 AS current_manifest_sha256
            FROM training_checkpoints c JOIN training_artifacts a ON a.artifact_id=c.artifact_id JOIN training_runs r ON r.run_id=c.run_id
            WHERE c.checkpoint_id=?""",(checkpoint_id,)).fetchone()
    if not row: raise TrainingCenterError("TRAINING_CHECKPOINT_NOT_FOUND", "checkpoint not found", 404)
    root=_run_root(row["output_relative_path"]); relative=Path(row["relative_path"]); path=(root/relative).resolve()
    try: path.relative_to(root)
    except ValueError as exc: raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "checkpoint escaped run root", 409) from exc
    taxonomy=root/"input"/"taxonomy.json"
    valid=(not relative.is_absolute() and ".." not in relative.parts and path.is_file() and not path.is_symlink() and
           sha256_file(path)==row["sha256"] and taxonomy.is_file() and not taxonomy.is_symlink() and
           row["dataset_version_id"]==row["current_dataset_version_id"] and row["dataset_manifest_sha256"]==row["current_manifest_sha256"] and
           row["config_snapshot_sha256"]==_sha_text(row["config_snapshot_json"]) and row["taxonomy_sha256"]==sha256_file(taxonomy) and bool(row["complete"]))
    if not valid: raise TrainingCenterError("TRAINING_CHECKPOINT_INVALID", "checkpoint integrity or snapshot verification failed", 409)
    metadata=json.loads(row["metadata_json"] or "{}")
    expected_adapter={"yolo-v1":"yolo-v1","patchcore-v1":"patchcore-v1"}.get(row["adapter_id"])
    if row["adapter_id"]=="deeplabv3plus-v1":
        from backend.app.training.deeplabv3plus import ADAPTER_VERSION
        expected_adapter=ADAPTER_VERSION
    if expected_adapter and row["adapter_version"] != expected_adapter:
        raise TrainingCenterError("TRAINING_CHECKPOINT_INCOMPATIBLE", "checkpoint adapter version is incompatible", 409)
    if row["framework_version"] not in {"unknown","test"}:
        current=None
        try:
            if row["adapter_id"]=="yolo-v1": current=str(__import__("ultralytics").__version__)
            elif row["adapter_id"]=="deeplabv3plus-v1": current=str(__import__("torch").__version__)
        except ImportError: pass
        if current and current.split("+")[0] != str(row["framework_version"]).split("+")[0]:
            raise TrainingCenterError("TRAINING_CHECKPOINT_INCOMPATIBLE", "checkpoint framework version is incompatible", 409)
    if require_resumable and not bool(row["resumable"]):
        code="TRAINING_RESUME_UNSUPPORTED" if row["adapter_id"]=="patchcore-v1" else "TRAINING_CHECKPOINT_INVALID"
        raise TrainingCenterError(code, "checkpoint is not resumable", 409)
    item=dict(row); item.pop("output_relative_path",None); item.pop("config_snapshot_json",None); item["metadata"]=metadata; item.pop("metadata_json",None)
    item["complete"],item["resumable"],item["verified"] = bool(item["complete"]),bool(item["resumable"]),True
    item["controlled_path"] = f"runs/{item['run_id']}/{item['relative_path']}"
    return item


def resolve_resume_path(checkpoint_id: str, expected_adapter_id: str) -> Path:
    item=verify_training_checkpoint(checkpoint_id)
    if item["adapter_id"] != expected_adapter_id: raise TrainingCenterError("TRAINING_CHECKPOINT_INCOMPATIBLE", "checkpoint adapter differs", 409)
    with get_connection() as connection:
        relative=connection.execute("SELECT output_relative_path FROM training_runs WHERE run_id=?",(item["run_id"],)).fetchone()[0]
    return (_run_root(relative)/item["relative_path"]).resolve()


def recover_controlled_checkpoint(run_id: str, checkpoint_type: str = "failure_recovery") -> dict[str, Any] | None:
    """Register only a runner-authored, atomically published recovery checkpoint."""
    from backend.app.training.artifacts import register_artifacts
    with get_connection() as connection:
        row=connection.execute("SELECT output_relative_path,status FROM training_runs WHERE run_id=?",(run_id,)).fetchone()
    allowed={"orphaned","preparing","running","evaluating","cancelling"} if checkpoint_type=="failure_recovery" else {"preparing","running","evaluating","cancelling"}
    if not row or row["status"] not in allowed: return None
    root=_run_root(row["output_relative_path"]); metadata_path=root/"state"/"recovery_checkpoint.json"
    if not metadata_path.is_file() or metadata_path.is_symlink(): return None
    try: metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError): return None
    relative=Path(str(metadata.get("relative_path","")))
    if relative.is_absolute() or ".." in relative.parts or relative.as_posix()!="artifacts/recovery_last.pt": return None
    path=(root/relative).resolve()
    if not path.is_file() or path.is_symlink() or not metadata.get("complete"): return None
    records,_=register_artifacts(run_id,root,[{"artifact_type":"last_weights","relative_path":relative.as_posix(),"metadata":{"recovered":True}}],{"last_weights"})
    artifact=next(item for item in records if item["relative_path"]==relative.as_posix())
    metadata["resumable"]=True
    return register_checkpoint(run_id,artifact["artifact_id"],checkpoint_type,metadata)


def recover_orphan_checkpoint(run_id: str) -> dict[str, Any] | None:
    return recover_controlled_checkpoint(run_id,"failure_recovery")
