"""Checks post-persistence automatic review routing with static V1 fixtures."""

from __future__ import annotations

import gc
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import sqlite as database  # noqa: E402
from backend.app.services import record_service, review_routing_service, review_service  # noqa: E402
from backend.app.services import inference_service  # noqa: E402
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result  # noqa: E402


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)
    print(f"[OK] {message}")


def fixture(record_id: str, *, required: bool, priority: str | None, reasons: list[str], risk_review: bool = False):
    raw = {
        "record_id": record_id, "mode": "fast", "image_url": f"/storage/uploads/{record_id}/image.png",
        "result_image_url": f"/storage/outputs/{record_id}/result.png", "yolo_available": True,
        "detector_used": "Detector", "patchcore_available": False, "anomaly_used": False,
        "quality": {"width": 512, "height": 256, "quality_level": "good"},
        "defects": [{"defect_id": "D1", "defect_class": "crease", "confidence": 0.9, "bbox": [1, 2, 30, 40], "risk_level": "high" if risk_review else "low", "risk_score": 0.8 if risk_review else 0.1}],
    }
    result = normalize_inspection_result(raw, {"image_name": "image.png", "created_at": "2026-07-12T12:00:00"})
    result = result.model_copy(update={
        "review": result.review.model_copy(update={"required": required, "priority": priority, "reasons": reasons, "status": "pending" if required else "not_required"}),
        "risk": result.risk.model_copy(update={"review_required": risk_review, "level": "high" if risk_review else "low"}),
    }, deep=True)
    return raw, result


def save(record_id: str, raw: dict, result) -> None:
    record_service.save_inference_record({
        "record_id": record_id, "batch_id": None, "image_id": None, "image_name": "image.png", "defect_type": "crease",
        "risk_level": result.risk.level, "model_id": "detector", "model_name": "Detector", "mode": "fast", "is_mock": False,
        "result": raw, "schema_version": "1.0", "result_v1": inspection_result_to_dict(result), "image_url": raw["image_url"],
        "result_image_url": raw["result_image_url"], "mask_image_url": None, "heatmap_image_url": None, "report_url": None,
        "created_at": "2026-07-12T12:00:00",
    })


def main() -> int:
    original_db = database.DATABASE_PATH
    original_create = review_service.create_review_task_for_record
    original_config = review_routing_service.CONFIG_PATH
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            database.DATABASE_PATH = Path(temp_dir) / "routing.sqlite3"
            database.initialize_database()

            raw, no_review = fixture("REC_ROUTE_NONE", required=False, priority=None, reasons=[])
            save("REC_ROUTE_NONE", raw, no_review)
            routed = review_routing_service.route_review_for_record("REC_ROUTE_NONE", no_review)
            check(routed.status == "not_required" and database.fetch_one("SELECT * FROM review_tasks WHERE record_id = ?", ("REC_ROUTE_NONE",)) is None, "required=false creates no task")

            cases = [
                ("REC_ROUTE_CONF", ["SEVERE_LOW_CONFIDENCE"], False, "confidence", "high"),
                ("REC_ROUTE_RISK", ["RISK_REVIEW_REQUIRED"], True, "risk", "high"),
                ("REC_ROUTE_BOTH", ["SEVERE_LOW_CONFIDENCE", "RISK_REVIEW_REQUIRED"], True, "combined", "urgent"),
            ]
            created_tasks = {}
            for record_id, reasons, risk_review, expected_source, priority in cases:
                raw, result = fixture(record_id, required=True, priority=priority, reasons=reasons, risk_review=risk_review)
                save(record_id, raw, result)
                before = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", (record_id,))
                routing = review_routing_service.route_review_for_record(record_id, result)
                task = review_service.get_review_task(routing.review_id)
                created_tasks[record_id] = task
                check(routing.created and task["record_id"] == record_id, f"{record_id} automatically creates linked task")
                check(task["source"] == expected_source and task["priority"] == priority, f"{record_id} preserves source and priority")
                after = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", (record_id,))
                check(before == after, f"{record_id} routing leaves V1 and legacy snapshots unchanged")

            raw, defaulted = fixture("REC_ROUTE_DEFAULT", required=True, priority=None, reasons=["SEVERE_LOW_CONFIDENCE"])
            save("REC_ROUTE_DEFAULT", raw, defaulted)
            default_route = review_routing_service.route_review_for_record("REC_ROUTE_DEFAULT", defaulted)
            check(default_route.priority == "medium" and "REVIEW_PRIORITY_DEFAULTED" in default_route.warnings, "missing priority uses configured default with warning")

            duplicate = review_routing_service.route_review_for_record("REC_ROUTE_CONF", fixture("REC_UNUSED", required=True, priority="urgent", reasons=["RISK_REVIEW_REQUIRED"], risk_review=True)[1])
            events = review_service.list_review_events(created_tasks["REC_ROUTE_CONF"]["review_id"])
            check(duplicate.existing and len(events) == 1 and events[0]["event_type"] == "CREATED", "duplicate routing creates no task or second CREATED event")
            check(review_service.get_review_task(duplicate.review_id)["source"] == "confidence", "duplicate routing does not overwrite existing task")

            event = review_service.list_review_events(created_tasks["REC_ROUTE_BOTH"]["review_id"])[0]
            check(event["actor_id"] is None and event["payload"]["automatic"] is True, "automatic CREATED event keeps null actor and automatic marker")
            check(all(key in event["payload"] for key in ("routing_version", "trigger_source", "trigger_reasons", "confidence_status", "confidence_decision", "risk_level", "schema_version")), "automatic CREATED event contains trigger evidence")

            raw, manual_result = fixture("REC_ROUTE_MANUAL", required=False, priority=None, reasons=[])
            save("REC_ROUTE_MANUAL", raw, manual_result)
            manual_task, _ = review_service.create_review_task_for_record("REC_ROUTE_MANUAL", manual=True, priority="low")
            required_view = manual_result.model_copy(update={"review": manual_result.review.model_copy(update={"required": True, "priority": "urgent", "reasons": ["SEVERE_LOW_CONFIDENCE"]})}, deep=True)
            manual_route = review_routing_service.route_review_for_record("REC_ROUTE_MANUAL", required_view)
            check(manual_route.existing and review_service.get_review_task(manual_task["review_id"])["source"] == "manual", "existing manual task is not overwritten")
            review_service.cancel_review_task(manual_task["review_id"], cancel_reason="测试取消")
            cancelled_route = review_routing_service.route_review_for_record("REC_ROUTE_MANUAL", required_view)
            check(cancelled_route.existing and review_service.get_review_task(manual_task["review_id"])["status"] == "cancelled", "cancelled task is not reopened")

            before_hard_cases = database.fetch_one("SELECT COUNT(*) AS count FROM hard_cases")["count"]
            raw, failure_result = fixture("REC_ROUTE_FAILURE", required=True, priority="high", reasons=["SEVERE_LOW_CONFIDENCE"])
            save("REC_ROUTE_FAILURE", raw, failure_result)
            review_service.create_review_task_for_record = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("test routing failure"))
            failed = review_routing_service.route_review_for_record("REC_ROUTE_FAILURE", failure_result)
            review_service.create_review_task_for_record = original_create
            check(failed.status == "failed" and database.fetch_one("SELECT * FROM inference_records WHERE record_id = ?", ("REC_ROUTE_FAILURE",)) is not None, "routing failure leaves persisted inference intact")
            failure_log = database.fetch_one("SELECT * FROM operation_logs WHERE action = 'AUTO_REVIEW_ROUTING_FAILED' ORDER BY created_at DESC LIMIT 1")
            check(failure_log is not None and "result_json" not in failure_log["detail"], "routing failure writes bounded structured operation log")
            check(database.fetch_one("SELECT COUNT(*) AS count FROM hard_cases")["count"] == before_hard_cases, "routing never writes hard_cases")
            original_route = review_routing_service.route_review_for_record
            review_routing_service.route_review_for_record = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("unexpected router defect"))
            inference_service._route_review_after_persistence("REC_ROUTE_FAILURE", failure_result)
            review_routing_service.route_review_for_record = original_route
            check(database.fetch_one("SELECT * FROM inference_records WHERE record_id = ?", ("REC_ROUTE_FAILURE",)) is not None, "unexpected routing exception is contained after persistence")

            unknown = review_routing_service.route_review_for_record("REC_ROUTE_NONE", None)
            check(unknown.status == "unknown" and unknown.required is None, "missing review summary is unknown, not not-required")
            invalid_path = Path(temp_dir) / "invalid.yaml"
            invalid_path.write_text("enabled: maybe\n", encoding="utf-8")
            review_routing_service.CONFIG_PATH = invalid_path
            invalid = review_routing_service.route_review_for_record("REC_ROUTE_NONE", no_review)
            check(invalid.status == "disabled" and invalid.error_code == "REVIEW_ROUTING_CONFIG_INVALID", "invalid config disables routing without raising")
            review_routing_service.CONFIG_PATH = original_config
            gc.collect()
    finally:
        review_service.create_review_task_for_record = original_create
        review_routing_service.CONFIG_PATH = original_config
        database.DATABASE_PATH = original_db
    print("REVIEW ROUTING V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
