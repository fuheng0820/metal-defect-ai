"""Create an isolated, disposable Training Center browser fixture."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.database import sqlite as database
from backend.app.services import training_center_service as training
from backend.app.training import control_plane
from scripts.test_training_job_backend_v1 import config, freeze_gc10


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    args = parser.parse_args()
    target = args.database.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise SystemExit("fixture database already exists; use a new disposable path")

    database.DATABASE_PATH = target
    os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"] = str(ROOT)
    os.environ["MATERIALINSPECT_DATASET_MANIFEST_ROOT"] = str(target.parent / "manifests")
    os.environ["MATERIALINSPECT_DATASET_IMPORT_ROOT"] = str(target.parent / "imports")
    database.initialize_database()
    version = freeze_gc10()
    cfg = config("detection", "yolo", "yolo11n") | {
        "epochs": 1, "image_size": 64, "batch_size": 1, "num_workers": 0, "precision": "fp32"
    }
    payload = {
        "task_type": "detection", "dataset_version_id": version["dataset_version_id"],
        "model_family": "yolo", "base_model": "yolo11n", "purpose": "experiment", "config": cfg,
        "requested_resources": {"device_type":"auto", "gpu_count":1, "minimum_gpu_memory_mb":0,
            "cpu_cores":1, "system_memory_mb":1024, "disk_space_mb":512, "max_runtime_seconds":600,
            "allow_cpu_fallback":True},
        "requested_by": "", "priority": "normal", "max_attempts": 3,
    }
    draft = training.create_job(payload | {"name": "浏览器验收草稿"})
    queued = training.create_job(payload | {"name": "浏览器验收排队任务", "priority": "high"})
    queued = training.submit_job(queued["job_id"], queued["row_version"], "")
    blocked = training.create_job(payload | {"name": "浏览器验收阻塞任务"})
    with database.get_connection() as connection:
        connection.execute("UPDATE training_jobs SET status='blocked',blocked_reasons_json=?,row_version=row_version+1 WHERE job_id=?",
            (json.dumps([{"code":"WORKER_OFFLINE","message":"当前没有在线 Worker。","remediation":"启动独立 Worker 后重新提交。"}], ensure_ascii=False), blocked["job_id"]))
    capability = control_plane.probe_capabilities()
    worker_id = "WKR_BROWSER_OFFLINE"
    control_plane.register_worker(worker_id, "PROC_BROWSER_FIXTURE", "browser-fixture", capability, control_plane.load_config())
    with database.get_connection() as connection:
        connection.execute("UPDATE worker_nodes SET status='offline',last_heartbeat_at=? WHERE worker_id=?", ("2026-01-01T00:00:00+00:00", worker_id))
    run = training.list_job_runs(queued["job_id"])[0]
    print(json.dumps({"database":str(target), "dataset_version_id":version["dataset_version_id"],
        "draft_job_id":draft["job_id"], "queued_job_id":queued["job_id"], "blocked_job_id":blocked["job_id"],
        "queued_run_id":run["run_id"], "worker_id":worker_id}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
