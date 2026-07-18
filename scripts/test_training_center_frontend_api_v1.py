"""Isolated API-contract checks required by the Training Center V1 frontend."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import sqlite as database
from backend.app.main import create_app
from backend.app.services import dataset_center_service as datasets


def main() -> None:
    old_db = database.DATABASE_PATH
    root = Path(tempfile.mkdtemp(prefix="training_frontend_api_v1_"))
    passed = 0

    def check(value: bool, message: str) -> None:
        nonlocal passed
        if not value:
            raise AssertionError(message)
        passed += 1
        print(f"[OK] {message}")

    try:
        database.DATABASE_PATH = root / "acceptance.sqlite3"
        database.initialize_database()
        detection = datasets.create_dataset({"name":"frozen detection","task_type":"detection","source_type":"manual","license_status":"approved","defect_taxonomy_version":"v1","created_by":"acceptance"})
        classification = datasets.create_dataset({"name":"unsupported classification","task_type":"classification","source_type":"manual","license_status":"approved","defect_taxonomy_version":"v1","created_by":"acceptance"})
        archived = datasets.create_dataset({"name":"archived","task_type":"segmentation","source_type":"manual","license_status":"approved","defect_taxonomy_version":"v1","created_by":"acceptance"})
        versions = [datasets.create_version(item[0]["dataset_id"], {"version":"v1","purpose":"experiment","provisional":False,"actor":"acceptance"}) for item in [(detection,), (classification,), (archived,)]]
        with database.get_connection() as connection:
            for version in versions:
                connection.execute("UPDATE dataset_versions SET status='frozen',manifest_sha256=?,frozen_at=? WHERE dataset_version_id=?", ("a" * 64, "2026-07-17T00:00:00+00:00", version["dataset_version_id"]))
            connection.execute("UPDATE datasets SET status='archived' WHERE id=?", (archived["dataset_id"],))

        with TestClient(create_app()) as client:
            eligible_response = client.get("/api/training/datasets/eligible?limit=20&offset=0")
            check(eligible_response.status_code == 200, "eligible DatasetVersion endpoint is reachable")
            eligible = eligible_response.json()["data"]
            check(eligible["total"] == 2 and len(eligible["items"]) == 2, "eligible total excludes archived datasets")
            mapped = {item["task_type"]: item for item in eligible["items"]}
            check(mapped["detection"]["adapter_id"] == "yolo-v1" and mapped["detection"]["training_supported"], "detection maps to the fixed YOLO adapter")
            check(mapped["classification"]["adapter_id"] is None and not mapped["classification"]["training_supported"], "unsupported classification remains explicit")

            adapter_response = client.get("/api/training/adapters")
            check(adapter_response.status_code == 200, "adapter capability endpoint is reachable")
            adapter_items = adapter_response.json()["data"]["items"]
            check({item["adapter_id"] for item in adapter_items} == {"yolo-v1", "deeplabv3plus-v1", "patchcore-v1"}, "only fixed real adapters are exposed")
            check(all("runner_available" in item and "environment_ready" in item for item in adapter_items), "adapter availability is backend-derived")

            jobs = client.get("/api/training/jobs?paged=true&limit=20&offset=0").json()["data"]
            runs = client.get("/api/training/runs?paged=true&limit=20&offset=0").json()["data"]
            check(jobs == {"items": [], "total": 0, "limit": 20, "offset": 0}, "job pagination envelope is stable")
            check(runs == {"items": [], "total": 0, "limit": 20, "offset": 0}, "run pagination envelope is stable")

            queue = client.get("/api/training/queue/summary").json()["data"]
            check({"online_worker_count", "active_lease_count", "cuda_available", "execution_enabled"} <= queue.keys(), "queue summary contains Worker and resource readiness")
            resources = client.get("/api/training/resources/summary").json()["data"]
            check("active_leases" in resources and "cpu_logical_cores" in resources, "resource summary exposes safe read-only facts")
            check("hostname" not in str(resources).lower() and "command" not in str(resources).lower(), "resource response exposes no host identity or command")
    finally:
        database.DATABASE_PATH = old_db
        shutil.rmtree(root, ignore_errors=True)

    print(f"TRAINING CENTER FRONTEND API V1 CHECK PASSED ({passed} checks)")


if __name__ == "__main__":
    main()
