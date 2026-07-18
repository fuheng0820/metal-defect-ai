"""End-to-end checks for the V1 human-review workflow using isolated SQLite."""

from __future__ import annotations

import json
import gc
import sqlite3
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from backend.app.database import sqlite as database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services import record_service, review_service  # noqa: E402
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result  # noqa: E402


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)
    print(f"[OK] {message}")


def raw_result(record_id: str) -> dict:
    return {
        "record_id": record_id, "mode": "fast", "image_url": f"/storage/uploads/{record_id}/original.png",
        "result_image_url": f"/storage/outputs/{record_id}/result.png", "yolo_available": True,
        "detector_used": "Detector", "patchcore_available": False, "anomaly_used": False,
        "model": {"name": "Detector", "weights_path": str(PROJECT_ROOT / "private" / "weights.pt")},
        "quality": {"width": 512, "height": 256, "quality_level": "good"},
        "defects": [{"defect_id": "D1", "defect_class": "crease", "confidence": 0.2, "bbox": [1, 2, 30, 40], "risk_level": "review_required", "risk_score": 0.8}],
    }


def save_record(record_id: str, required: bool) -> None:
    raw = raw_result(record_id)
    if not required:
        raw["defects"][0].update({"confidence": 0.95, "risk_level": "low", "risk_score": 0.1})
    result = normalize_inspection_result(raw, {"image_name": "sample.png", "created_at": "2026-07-12T12:00:00"})
    data = inspection_result_to_dict(result)
    data["review"] = {"required": required, "priority": "high" if required else None, "reasons": ["SEVERE_LOW_CONFIDENCE"] if required else [], "status": "pending" if required else "not_required", "final_label": None, "reviewer": None, "reviewed_at": None}
    record_service.save_inference_record({
        "record_id": record_id, "batch_id": None, "image_id": None, "image_name": "sample.png", "defect_type": "crease",
        "risk_level": "review_required" if required else "low", "model_id": "detector", "model_name": "Detector", "mode": "fast",
        "is_mock": False, "result": raw, "schema_version": "1.0", "result_v1": data, "image_url": raw["image_url"],
        "result_image_url": raw["result_image_url"], "mask_image_url": None, "heatmap_image_url": None, "report_url": None,
        "created_at": "2026-07-12T12:00:00",
    })


def old_database(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.execute("""CREATE TABLE inference_records (
        record_id TEXT PRIMARY KEY, batch_id TEXT, image_id TEXT, image_name TEXT, defect_type TEXT,
        risk_level TEXT, model_id TEXT, model_name TEXT, mode TEXT, is_mock INTEGER DEFAULT 0,
        result_json TEXT, image_url TEXT, result_image_url TEXT, mask_image_url TEXT,
        heatmap_image_url TEXT, report_url TEXT, record_status TEXT DEFAULT 'active',
        legacy_reason TEXT, archived_at TEXT, created_at TEXT
    )""")
    connection.commit()
    connection.close()


def main() -> int:
    original_path = database.DATABASE_PATH
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "review.sqlite3"
            database.DATABASE_PATH = db_path
            database.initialize_database()
            database.initialize_database()
            with database.get_connection() as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            connection.close()
            check({"review_tasks", "review_events"}.issubset(tables), "new database initializes review tables idempotently")

            save_record("REC_REVIEW_REQUIRED", True)
            save_record("REC_REVIEW_MANUAL", False)
            before = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", ("REC_REVIEW_REQUIRED",))
            task, created = review_service.create_review_task_for_record("REC_REVIEW_REQUIRED")
            check(created and task["status"] == "pending", "review.required record creates a pending task")
            same, created_again = review_service.create_review_task_for_record("REC_REVIEW_REQUIRED")
            check(not created_again and same["review_id"] == task["review_id"], "record creation is idempotent")
            try:
                review_service.create_review_task_for_record("REC_REVIEW_MANUAL")
                raise AssertionError("expected review conflict")
            except review_service.ReviewConflictError:
                check(True, "record without recommendation is rejected by default")
            manual, _ = review_service.create_review_task_for_record("REC_REVIEW_MANUAL", manual=True)
            check(manual["source"] == "manual", "manual=true creates a manual task")
            try:
                review_service.create_review_task_for_record("REC_MISSING")
                raise AssertionError("expected missing record")
            except review_service.ReviewRecordNotFoundError:
                check(True, "missing record is rejected")

            try:
                review_service.complete_review_task(task["review_id"], outcome="confirmed", review_note="checked")
                raise AssertionError("expected illegal transition")
            except review_service.ReviewConflictError:
                check(True, "pending task cannot complete directly")
            started = review_service.start_review_task(task["review_id"], expected_row_version=1)
            check(started["status"] == "in_review" and started["row_version"] == 2, "pending task starts with version increment")
            try:
                review_service.complete_review_task(task["review_id"], outcome="corrected", review_note="label changed")
                raise AssertionError("expected missing final label")
            except review_service.ReviewValidationError:
                check(True, "corrected outcome requires final_label")
            try:
                review_service.complete_review_task(task["review_id"], outcome="confirmed", review_note="checked", expected_row_version=1)
                raise AssertionError("expected version conflict")
            except review_service.ReviewConflictError:
                check(True, "stale row version conflicts")
            completed = review_service.complete_review_task(task["review_id"], outcome="corrected", final_label="scratch", review_note="human correction", expected_row_version=2)
            check(completed["status"] == "completed" and completed["completed_at"] and completed["final_label"] == "scratch", "in_review task completes with human conclusion")
            try:
                review_service.complete_review_task(task["review_id"], outcome="confirmed", review_note="again")
                raise AssertionError("expected immutable completed task")
            except review_service.ReviewConflictError:
                check(True, "completed task cannot be completed again")
            cancelled = review_service.cancel_review_task(manual["review_id"], cancel_reason="测试取消")
            check(cancelled["status"] == "cancelled", "pending task can be cancelled")
            try:
                review_service.start_review_task(manual["review_id"])
                raise AssertionError("expected cancelled conflict")
            except review_service.ReviewConflictError:
                check(True, "cancelled task cannot restart")

            events = review_service.list_review_events(task["review_id"])
            check([item["event_type"] for item in events] == ["CREATED", "STARTED", "COMPLETED"], "every successful state change creates one audit event")
            after = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", ("REC_REVIEW_REQUIRED",))
            check(before == after, "review workflow never changes original result JSON")
            page = review_service.list_review_tasks(status="completed", priority="high", limit=1, offset=0)
            check(page["total"] == 1 and len(page["items"]) == 1, "list filtering and pagination work")

            with TestClient(create_app()) as client:
                detail = client.get(f"/api/reviews/{task['review_id']}")
                check(detail.status_code == 200 and detail.json()["data"]["inspection_result"], "detail API returns public V1 result")
                detail_text = json.dumps(detail.json(), ensure_ascii=False)
                check("weights_path" not in detail_text and str(PROJECT_ROOT) not in detail_text, "detail API exposes no weights or absolute paths")
                conflict = client.post(f"/api/reviews/{task['review_id']}/start", json={"expected_row_version": 3})
                check(conflict.status_code == 409, "API returns 409 for illegal transition")
                missing = client.post("/api/reviews/from-record/REC_NOT_FOUND", json={})
                check(missing.status_code == 404, "API returns 404 for missing record")
                hard_cases = client.get("/api/records/hard-cases", params={"limit": 1})
                check(hard_cases.status_code == 200, "existing hard-cases API remains available")
            gc.collect()

        with tempfile.TemporaryDirectory() as temp_dir:
            old_path = Path(temp_dir) / "old.sqlite3"
            old_database(old_path)
            database.DATABASE_PATH = old_path
            database.initialize_database()
            with database.get_connection() as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            connection.close()
            check({"review_tasks", "review_events"}.issubset(tables), "old database upgrades with review tables")
            gc.collect()
    finally:
        database.DATABASE_PATH = original_path
    print("HUMAN REVIEW WORKFLOW V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
