"""SQLite-local WorkerNode, lease, claim, heartbeat, and orphan reconciliation services."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sqlite3
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from backend.app.database.sqlite import get_connection
from backend.app.services import training_center_service as training
from backend.app.training.runner_contract import PRODUCTION_RUNNERS
from backend.app.utils.paths import PROJECT_ROOT


ERROR_CODES = {
    "WORKER_NOT_FOUND", "WORKER_INSTANCE_MISMATCH", "WORKER_NOT_ONLINE", "WORKER_CAPABILITY_MISMATCH",
    "WORKER_ENVIRONMENT_NOT_READY", "RUN_CLAIM_CONFLICT", "RESOURCE_LEASE_CONFLICT",
    "RESOURCE_LEASE_EXPIRED", "DATASET_REVERIFY_FAILED", "CONFIG_SNAPSHOT_MISMATCH",
    "OUTPUT_DIRECTORY_CONFLICT", "TRAINING_RUNNER_NOT_IMPLEMENTED", "TRAINING_RUNNER_START_FAILED",
    "TRAINING_RUNNER_EXIT_FAILED", "TRAINING_RUNNER_CANCEL_TIMEOUT", "WORKER_HEARTBEAT_FAILED", "RUN_ORPHANED",
    "YOLO_ENVIRONMENT_INVALID","YOLO_DATASET_INVALID","YOLO_TRAINING_FAILED","DEEPLAB_ENVIRONMENT_INVALID",
    "DEEPLAB_DATASET_INVALID","DEEPLAB_IMPLEMENTATION_INCOMPLETE","DEEPLAB_TRAINING_FAILED","PATCHCORE_ENVIRONMENT_INVALID",
    "PATCHCORE_DATASET_INVALID","PATCHCORE_TRAINING_FAILED","DATASET_MATERIALIZATION_FAILED","TRAINING_PROCESS_START_FAILED",
    "TRAINING_PROCESS_EXIT_NONZERO","TRAINING_RESULT_INVALID","TRAINING_ARTIFACT_MISSING","TRAINING_ARTIFACT_HASH_FAILED",
    "TRAINING_CANCELLED","GPU_OUT_OF_MEMORY","GPU_UNAVAILABLE","DISK_SPACE_INSUFFICIENT",
    "YOLO_CUDA_INITIALIZATION_FAILED","YOLO_DATALOADER_PROCESS_CRASH","YOLO_AMP_FAILED","YOLO_NATIVE_PROCESS_CRASH",
    "YOLO_WINDOWS_MULTIPROCESSING_FAILED","YOLO_CUDA_RUNTIME_INCOMPATIBLE","YOLO_GPU_CAPABILITY_DEGRADED",
    "DEEPLAB_ARCHITECTURE_INVALID","DEEPLAB_RLE_INVALID","DEEPLAB_MASK_MATERIALIZATION_FAILED","DEEPLAB_MASK_CLASS_OUT_OF_RANGE",
    "DEEPLAB_IMAGE_MASK_SIZE_MISMATCH","DEEPLAB_CHECKPOINT_INVALID","DEEPLAB_CHECKPOINT_RELOAD_FAILED","DEEPLAB_METRICS_INVALID",
}
WORKER_IDENTITY = PROJECT_ROOT / "runtime" / "training" / "worker_identity.json"
CONFIG_PATH = PROJECT_ROOT / "configs" / "training_worker.yaml"
RUN_ID_PATTERN = __import__("re").compile(r"^TRUN_[A-Z0-9]{8,32}$")


class ControlPlaneError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _future(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="seconds")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or raw.get("transport") != "local_sqlite":
        raise ControlPlaneError("WORKER_ENVIRONMENT_NOT_READY", "only local_sqlite transport is supported")
    if int(raw.get("max_concurrent_jobs", 1)) != 1 or int(raw.get("gpu_slots", 1)) not in (0, 1):
        raise ControlPlaneError("WORKER_ENVIRONMENT_NOT_READY", "V1 supports one job and zero or one GPU slot")
    for key in ("output_root", "temporary_root"):
        value = Path(str(raw.get(key, "")))
        if value.is_absolute() or ".." in value.parts:
            raise ControlPlaneError("WORKER_ENVIRONMENT_NOT_READY", "worker roots must be controlled relative paths")
    return raw


def load_or_create_worker_id(identity_path: Path = WORKER_IDENTITY) -> str:
    if identity_path.exists():
        try:
            worker_id = json.loads(identity_path.read_text(encoding="utf-8"))["worker_id"]
            if isinstance(worker_id, str) and worker_id.startswith("WKR_"):
                return worker_id
        except (OSError, KeyError, json.JSONDecodeError, TypeError):
            pass
    identity_path.parent.mkdir(parents=True, exist_ok=True)
    worker_id = f"WKR_{uuid.uuid4().hex[:16].upper()}"
    identity_path.write_text(json.dumps({"worker_id": worker_id}), encoding="utf-8")
    return worker_id


def probe_capabilities(*, test_mode: bool = False, test_adapter_enabled: bool = False) -> dict[str, Any]:
    logical_cores = os.cpu_count() or 1
    memory_mb = None
    try:
        if sys.platform == "win32":
            import ctypes
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("available", ctypes.c_ulonglong), ("total_page", ctypes.c_ulonglong),
                            ("available_page", ctypes.c_ulonglong), ("total_virtual", ctypes.c_ulonglong),
                            ("available_virtual", ctypes.c_ulonglong), ("available_extended", ctypes.c_ulonglong)]
            state = MemoryStatus(); state.length = ctypes.sizeof(state)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
                memory_mb = state.available // (1024 * 1024)
        elif hasattr(os, "sysconf"):
            memory_mb = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // (1024 * 1024)
    except (OSError, ValueError, AttributeError):
        memory_mb = None
    torch_version = None; torchvision_version=None; ultralytics_version=None; cudnn_version=None; cuda_available = False; cuda_version = None; gpu_name = None; gpu_memory_mb = None
    try:
        import torch
        torch_version = str(torch.__version__)
        cudnn_version = torch.backends.cudnn.version()
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = str(torch.version.cuda) if torch.version.cuda else None
        if cuda_available:
            properties = torch.cuda.get_device_properties(0)
            gpu_name = str(properties.name)[:160]
            gpu_memory_mb = int(properties.total_memory // (1024 * 1024))
    except (ImportError, RuntimeError, AttributeError):
        pass
    try:
        import torchvision
        torchvision_version=str(torchvision.__version__)
    except ImportError: pass
    try:
        import ultralytics
        ultralytics_version=str(ultralytics.__version__)
    except ImportError: pass
    adapters=[]
    for item in PRODUCTION_RUNNERS.values():
        values=dict(vars(item))
        if item.adapter_id=="yolo-v1":
            try:
                import ultralytics  # noqa: F401
                values["environment_ready"]=(PROJECT_ROOT/"storage/models/gc10_yolov8n_best.pt").is_file()
            except ImportError: values["environment_ready"]=False
            values["runner_available"]=bool(values["runner_available"] and values["environment_ready"])
            values["cpu_available"]=values["runner_available"]
            values["cuda_available"]=bool(values["runner_available"] and cuda_available)
            values["cuda_training_status"]="available" if values["cuda_available"] else "unavailable"
        elif item.adapter_id=="patchcore-v1":
            try:
                import torchvision  # noqa: F401
                values["environment_ready"]=True
            except ImportError: values["environment_ready"]=False
            values["runner_available"]=bool(values["runner_available"] and values["environment_ready"])
        adapters.append(values)
    if test_mode and test_adapter_enabled:
        adapters.append({"adapter_id": "controlled-test-v1", "task_type": "test", "model_family": "controlled",
                         "contract_available": True, "runner_available": True, "environment_ready": True})
    return {"cpu_logical_cores": logical_cores, "available_memory_mb": memory_mb,
            "disk_available_mb": shutil.disk_usage(PROJECT_ROOT).free // (1024 * 1024), "torch_version": torch_version,
            "torchvision_version":torchvision_version,"ultralytics_version":ultralytics_version,"cudnn_version":cudnn_version,
            "cuda_available": cuda_available, "cuda_version": cuda_version, "gpu_name": gpu_name,
            "gpu_memory_mb": gpu_memory_mb, "adapters": adapters}


def _public(row: sqlite3.Row) -> dict[str, Any]:
    value = dict(row)
    for key in list(value):
        if key.endswith("_json"):
            try: value[key[:-5]] = json.loads(value.pop(key) or "{}")
            except json.JSONDecodeError: value[key[:-5]] = {}
    return value


def register_worker(worker_id: str, process_instance_id: str, worker_name: str, capabilities: dict[str, Any],
                    config: dict[str, Any]) -> dict[str, Any]:
    timestamp = now(); alias = f"local-{hashlib.sha256(worker_id.encode()).hexdigest()[:8]}"
    device = "cuda" if capabilities.get("cuda_available") else "cpu"
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute("SELECT * FROM worker_nodes WHERE worker_id=?", (worker_id,)).fetchone()
        if existing and existing["status"] in ("online", "draining") and existing["process_instance_id"] != process_instance_id:
            stale_after = int(config.get("worker_stale_after_seconds", 60))
            cutoff = (datetime.now(timezone.utc) - timedelta(seconds=stale_after)).isoformat(timespec="seconds")
            if existing["last_heartbeat_at"] >= cutoff:
                raise ControlPlaneError("WORKER_INSTANCE_MISMATCH", "another live process owns this worker identity")
        values = (worker_name[:120], "local", "local_sqlite", alias, platform.system().lower(), platform.machine()[:80],
                  platform.python_version(), device, capabilities.get("gpu_name"), capabilities.get("gpu_memory_mb"),
                  capabilities.get("cuda_version"), json.dumps(capabilities, sort_keys=True), "online",
                  int(config.get("max_concurrent_jobs", 1)), timestamp, timestamp, process_instance_id,
                  str(config.get("worker_version", "training-worker-v1")))
        connection.execute("""INSERT INTO worker_nodes(worker_id,worker_name,worker_type,transport,hostname_alias,operating_system,architecture,
            python_version,device_type,gpu_name,gpu_memory_mb,cuda_version,capabilities_json,status,max_concurrent_jobs,current_job_count,
            started_at,last_heartbeat_at,process_instance_id,version,row_version,extensions_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?,?,?,?,1,'{}')
            ON CONFLICT(worker_id) DO UPDATE SET worker_name=excluded.worker_name,worker_type=excluded.worker_type,transport=excluded.transport,
            hostname_alias=excluded.hostname_alias,operating_system=excluded.operating_system,architecture=excluded.architecture,
            python_version=excluded.python_version,device_type=excluded.device_type,gpu_name=excluded.gpu_name,gpu_memory_mb=excluded.gpu_memory_mb,
            cuda_version=excluded.cuda_version,capabilities_json=excluded.capabilities_json,status='online',max_concurrent_jobs=excluded.max_concurrent_jobs,
            current_job_count=0,started_at=excluded.started_at,last_heartbeat_at=excluded.last_heartbeat_at,stopped_at=NULL,
            process_instance_id=excluded.process_instance_id,version=excluded.version,row_version=worker_nodes.row_version+1""",
            (worker_id, *values))
    return get_worker(worker_id)


def get_worker(worker_id: str) -> dict[str, Any]:
    with get_connection() as connection: row = connection.execute("SELECT * FROM worker_nodes WHERE worker_id=?", (worker_id,)).fetchone()
    if not row: raise ControlPlaneError("WORKER_NOT_FOUND", "worker not found")
    return _public(row)


def list_workers() -> list[dict[str, Any]]:
    with get_connection() as connection: rows = connection.execute("SELECT * FROM worker_nodes ORDER BY started_at DESC").fetchall()
    return [_public(row) for row in rows]


def _assert_instance(connection: sqlite3.Connection, worker_id: str, instance: str, *, claim: bool = False) -> sqlite3.Row:
    worker = connection.execute("SELECT * FROM worker_nodes WHERE worker_id=?", (worker_id,)).fetchone()
    if not worker: raise ControlPlaneError("WORKER_NOT_FOUND", "worker not found")
    if worker["process_instance_id"] != instance: raise ControlPlaneError("WORKER_INSTANCE_MISMATCH", "worker process instance changed")
    if claim and worker["status"] != "online": raise ControlPlaneError("WORKER_NOT_ONLINE", "worker is not accepting jobs")
    return worker


def claim_next_training_run(worker_id: str, process_instance_id: str, config: dict[str, Any], *, test_mode: bool = False) -> dict[str, Any] | None:
    timestamp = now(); expiry = _future(int(config.get("lease_ttl_seconds", 45)))
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        worker = _assert_instance(connection, worker_id, process_instance_id, claim=True)
        if worker["current_job_count"] >= worker["max_concurrent_jobs"]: return None
        capabilities = json.loads(worker["capabilities_json"])
        available_adapters={item.get("adapter_id") for item in capabilities.get("adapters",[]) if item.get("runner_available") and item.get("environment_ready")}
        rows = connection.execute("""SELECT r.*,j.task_type,j.model_family,j.priority,j.status AS job_status,j.cancel_requested,
            j.requested_resources_json,j.config_json,j.extensions_json AS job_extensions_json FROM training_runs r JOIN training_jobs j ON j.job_id=r.job_id
            WHERE r.status='queued' AND j.status='queued' AND j.cancel_requested=0
            ORDER BY CASE j.priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'normal' THEN 2 ELSE 3 END,r.queued_at,r.run_id""").fetchall()
        chosen = None; adapter_id = None; resource_type = None; identifier = None
        for row in rows:
            extensions = json.loads(row["job_extensions_json"] or "{}")
            controlled = extensions.get("test_adapter_id") == "controlled_test_runner"
            descriptor = None if controlled else PRODUCTION_RUNNERS.get((row["task_type"], row["model_family"]))
            if controlled:
                if not (test_mode and config.get("test_adapter_enabled")): continue
                adapter_id = "controlled-test-v1"
            elif not descriptor or not descriptor.runner_available:
                continue
            else: adapter_id = descriptor.adapter_id
            if not controlled and adapter_id not in set(config.get("allowed_adapters", [])): continue
            if not controlled and adapter_id not in available_adapters: continue
            requested = json.loads(row["requested_resources_json"])
            wants_gpu = requested.get("device_type") == "cuda" or int(requested.get("gpu_count", 0)) == 1
            if controlled: wants_gpu = False
            if wants_gpu:
                if not capabilities.get("cuda_available") or int(capabilities.get("gpu_memory_mb") or 0) < int(requested.get("minimum_gpu_memory_mb", 0)): continue
                resource_type, identifier = "gpu", f"{worker_id}:gpu:0"
            else:
                if int(capabilities.get("cpu_logical_cores") or 0) < int(requested.get("cpu_cores", 1)): continue
                resource_type, identifier = "cpu_slot", f"{worker_id}:cpu:0"
            if int(capabilities.get("available_memory_mb") or 0) < int(requested.get("system_memory_mb", 0)): continue
            if int(capabilities.get("disk_available_mb") or 0) < int(requested.get("disk_space_mb", 0)): continue
            chosen = row; break
        if chosen is None: return None
        leases = [(f"LEASE_{uuid.uuid4().hex[:16].upper()}", "worker_slot", f"{worker_id}:worker:0"),
                  (f"LEASE_{uuid.uuid4().hex[:16].upper()}", resource_type, identifier)]
        try:
            for lease_id, kind, resource_id in leases:
                connection.execute("""INSERT INTO resource_leases(lease_id,worker_id,run_id,resource_type,resource_identifier,status,
                    acquired_at,heartbeat_at,expires_at,row_version,extensions_json) VALUES(?,?,?,?,?,'active',?,?,?,1,?)""",
                    (lease_id, worker_id, chosen["run_id"], kind, resource_id, timestamp, timestamp, expiry,
                     json.dumps({"process_instance_id": process_instance_id}, sort_keys=True)))
        except sqlite3.IntegrityError as exc:
            raise ControlPlaneError("RESOURCE_LEASE_CONFLICT", "resource already has an active lease") from exc
        cursor = connection.execute("""UPDATE training_runs SET status='preparing',worker_id=?,lease_id=?,claimed_at=?,heartbeat_at=?,
            updated_at=?,row_version=row_version+1 WHERE run_id=? AND status='queued'""",
            (worker_id, leases[0][0], timestamp, timestamp, timestamp, chosen["run_id"]))
        if cursor.rowcount != 1: raise ControlPlaneError("RUN_CLAIM_CONFLICT", "run was claimed concurrently")
        connection.execute("UPDATE training_jobs SET status='active',updated_at=?,row_version=row_version+1 WHERE job_id=? AND status='queued'", (timestamp, chosen["job_id"]))
        connection.execute("UPDATE worker_nodes SET current_job_count=current_job_count+1,last_heartbeat_at=?,row_version=row_version+1 WHERE worker_id=?", (timestamp, worker_id))
        training._append_event(connection, job_id=chosen["job_id"], run_id=chosen["run_id"], event_type="RUN_CLAIMED",
                               actor_type="worker", actor_id=worker_id, payload={"adapter_id": adapter_id, "resource_type": resource_type})
        training._append_event(connection, job_id=chosen["job_id"], run_id=chosen["run_id"], event_type="RUN_PREPARING",
                               actor_type="worker", actor_id=worker_id, progress=0, payload={"adapter_id": adapter_id})
        return {"run_id": chosen["run_id"], "job_id": chosen["job_id"], "adapter_id": adapter_id,
                "lease_ids": [item[0] for item in leases], "resource_type": resource_type}


def heartbeat(worker_id: str, process_instance_id: str, ttl_seconds: int = 45) -> None:
    timestamp, expiry = now(), _future(ttl_seconds)
    try:
        with get_connection() as connection:
            connection.execute("BEGIN IMMEDIATE"); _assert_instance(connection, worker_id, process_instance_id)
            connection.execute("UPDATE worker_nodes SET last_heartbeat_at=?,row_version=row_version+1 WHERE worker_id=?", (timestamp, worker_id))
            connection.execute("UPDATE training_runs SET heartbeat_at=?,updated_at=?,row_version=row_version+1 WHERE worker_id=? AND status IN ('preparing','running','evaluating','cancelling')", (timestamp, timestamp, worker_id))
            connection.execute("UPDATE resource_leases SET heartbeat_at=?,expires_at=?,row_version=row_version+1 WHERE worker_id=? AND status='active'", (timestamp, expiry, worker_id))
    except sqlite3.DatabaseError as exc: raise ControlPlaneError("WORKER_HEARTBEAT_FAILED", "worker heartbeat could not be persisted") from exc


def release_run(run_id: str, reason: str, *, lease_status: str = "released") -> None:
    timestamp = now()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute("SELECT worker_id FROM training_runs WHERE run_id=?", (run_id,)).fetchone()
        connection.execute("UPDATE resource_leases SET status=?,released_at=?,release_reason=?,row_version=row_version+1 WHERE run_id=? AND status='active'", (lease_status, timestamp, reason[:120], run_id))
        if row and row["worker_id"]:
            connection.execute("UPDATE worker_nodes SET current_job_count=MAX(0,current_job_count-1),row_version=row_version+1 WHERE worker_id=?", (row["worker_id"],))


def set_draining(worker_id: str, process_instance_id: str) -> None:
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE"); _assert_instance(connection, worker_id, process_instance_id)
        connection.execute("UPDATE worker_nodes SET status='draining',row_version=row_version+1 WHERE worker_id=?", (worker_id,))


def stop_worker(worker_id: str, process_instance_id: str) -> None:
    timestamp = now()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE"); _assert_instance(connection, worker_id, process_instance_id)
        active = connection.execute("SELECT DISTINCT run_id FROM resource_leases WHERE worker_id=? AND status='active'", (worker_id,)).fetchall()
        for row in active:
            connection.execute("UPDATE resource_leases SET status='released',released_at=?,release_reason='worker_stopped',row_version=row_version+1 WHERE run_id=? AND status='active'", (timestamp, row["run_id"]))
        connection.execute("UPDATE worker_nodes SET status='offline',current_job_count=0,stopped_at=?,last_heartbeat_at=?,row_version=row_version+1 WHERE worker_id=?", (timestamp, timestamp, worker_id))


def reconcile(*, stale_after_seconds: int = 60, orphan_after_seconds: int = 90) -> dict[str, int]:
    timestamp = now(); worker_cutoff = (datetime.now(timezone.utc)-timedelta(seconds=stale_after_seconds)).isoformat(timespec="seconds")
    run_cutoff = (datetime.now(timezone.utc)-timedelta(seconds=orphan_after_seconds)).isoformat(timespec="seconds")
    result = {"offline_workers": 0, "expired_leases": 0, "orphaned_runs": 0}
    orphaned_ids: list[str] = []
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        result["offline_workers"] = connection.execute("UPDATE worker_nodes SET status='offline',stopped_at=?,row_version=row_version+1 WHERE status IN ('online','draining','unhealthy') AND last_heartbeat_at<?", (timestamp, worker_cutoff)).rowcount
        result["expired_leases"] = connection.execute("UPDATE resource_leases SET status='expired',released_at=?,release_reason='lease_expired',row_version=row_version+1 WHERE status='active' AND expires_at<?", (timestamp, timestamp)).rowcount
        runs = connection.execute("""SELECT r.run_id,r.job_id,r.worker_id FROM training_runs r LEFT JOIN worker_nodes w ON w.worker_id=r.worker_id
            WHERE r.status IN ('preparing','running','evaluating','cancelling') AND (r.heartbeat_at<? OR w.status='offline' OR w.process_instance_id IS NULL
            OR EXISTS (SELECT 1 FROM resource_leases l WHERE l.run_id=r.run_id AND l.status='active'
                AND json_extract(l.extensions_json,'$.process_instance_id')<>w.process_instance_id))""", (run_cutoff,)).fetchall()
        for row in runs:
            connection.execute("UPDATE training_runs SET status='orphaned',error_code='RUN_ORPHANED',error_summary='worker heartbeat expired',finished_at=?,updated_at=?,row_version=row_version+1 WHERE run_id=?", (timestamp,timestamp,row["run_id"]))
            connection.execute("UPDATE training_jobs SET status='failed',completed_at=?,updated_at=?,row_version=row_version+1 WHERE job_id=? AND status IN ('active','cancelling')", (timestamp,timestamp,row["job_id"]))
            connection.execute("UPDATE resource_leases SET status='expired',released_at=?,release_reason='run_orphaned',row_version=row_version+1 WHERE run_id=? AND status='active'", (timestamp,row["run_id"]))
            if row["worker_id"]: connection.execute("UPDATE worker_nodes SET current_job_count=MAX(0,current_job_count-1),row_version=row_version+1 WHERE worker_id=?", (row["worker_id"],))
            training._append_event(connection, job_id=row["job_id"], run_id=row["run_id"], event_type="RUN_ORPHANED", level="error", actor_type="system", payload={"error_code":"RUN_ORPHANED"})
            result["orphaned_runs"] += 1
            orphaned_ids.append(row["run_id"])
    result["recovery_checkpoints"] = 0
    from backend.app.training.checkpoints import recover_orphan_checkpoint
    for run_id in orphaned_ids:
        try:
            checkpoint=recover_orphan_checkpoint(run_id)
            if checkpoint:
                with get_connection() as connection:
                    row=connection.execute("SELECT job_id FROM training_runs WHERE run_id=?",(run_id,)).fetchone()
                    training._append_event(connection,job_id=row["job_id"],run_id=run_id,event_type="CHECKPOINT_SAVED",level="warning",actor_type="system",
                                           epoch=checkpoint.get("epoch"),payload={"checkpoint_id":checkpoint["checkpoint_id"],"checkpoint_type":"failure_recovery","recovered":True})
                result["recovery_checkpoints"] += 1
        except Exception:
            pass
    return result


def resource_summary() -> dict[str, Any]:
    with get_connection() as connection:
        active = connection.execute("SELECT resource_type,COUNT(*) count FROM resource_leases WHERE status='active' GROUP BY resource_type").fetchall()
        total = connection.execute("SELECT COUNT(*) FROM resource_leases WHERE status='active'").fetchone()[0]
        leases = connection.execute("""SELECT lease_id,worker_id,run_id,resource_type,status,acquired_at,heartbeat_at,expires_at
            FROM resource_leases WHERE status='active' ORDER BY expires_at,lease_id LIMIT 200""").fetchall()
    capabilities = probe_capabilities()
    return {"active_lease_count": total, "active_by_type": {row["resource_type"]: row["count"] for row in active},
            "active_leases": [dict(row) for row in leases], "transport": "local_sqlite",
            "cpu_logical_cores": capabilities.get("cpu_logical_cores"), "available_memory_mb": capabilities.get("available_memory_mb"),
            "disk_available_mb": capabilities.get("disk_available_mb"), "cuda_available": capabilities.get("cuda_available"),
            "gpu_name": capabilities.get("gpu_name"), "gpu_memory_mb": capabilities.get("gpu_memory_mb")}


def health_summary(config: dict[str, Any] | None = None) -> dict[str, Any]:
    config = config or load_config(); cutoff = (datetime.now(timezone.utc)-timedelta(seconds=int(config.get("worker_stale_after_seconds",60)))).isoformat(timespec="seconds")
    with get_connection() as connection:
        online = connection.execute("SELECT COUNT(*) FROM worker_nodes WHERE status='online' AND last_heartbeat_at>=?", (cutoff,)).fetchone()[0]
        stale = connection.execute("SELECT COUNT(*) FROM worker_nodes WHERE status IN ('online','draining','unhealthy') AND last_heartbeat_at<?", (cutoff,)).fetchone()[0]
        leases = connection.execute("SELECT COUNT(*) FROM resource_leases WHERE status='active'").fetchone()[0]
        queued = connection.execute("SELECT COUNT(*) FROM training_runs WHERE status='queued'").fetchone()[0]
        active = connection.execute("SELECT COUNT(*) FROM training_runs WHERE status IN ('preparing','running','evaluating','cancelling')").fetchone()[0]
    detected=probe_capabilities().get("adapters",[])
    return {"training_worker_enabled": bool(config.get("enabled",False)), "online_worker_count":online, "stale_worker_count":stale,
            "active_lease_count":leases, "queued_run_count":queued, "active_run_count":active,
            "runner_capabilities":detected}
