"""Structured review conclusion and cancellation audit checks."""

from __future__ import annotations

import gc
import json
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


def create_record(record_id: str, classes: list[str]) -> tuple[dict, object]:
    raw = {
        "record_id": record_id, "mode": "fast", "image_url": f"/storage/uploads/{record_id}/image.png",
        "result_image_url": f"/storage/outputs/{record_id}/result.png", "yolo_available": True,
        "detector_used": "Detector", "patchcore_available": False, "anomaly_used": False,
        "quality": {"width": 512, "height": 256, "quality_level": "good"},
        "defects": [{"defect_id": f"D{index + 1}", "defect_class": name, "confidence": 0.8, "bbox": [index, 2, 30 + index, 40], "risk_level": "review_required", "risk_score": 0.8} for index, name in enumerate(classes)],
    }
    result = normalize_inspection_result(raw, {"image_name": "image.png", "created_at": "2026-07-13T10:00:00"})
    result = result.model_copy(update={"review": result.review.model_copy(update={"required": True, "priority": "high", "reasons": ["RISK_REVIEW_REQUIRED"], "status": "pending"})}, deep=True)
    record_service.save_inference_record({
        "record_id": record_id, "batch_id": None, "image_id": None, "image_name": "image.png", "defect_type": classes[0] if classes else "none",
        "risk_level": "review_required", "model_id": "detector", "model_name": "Detector", "mode": "fast", "is_mock": False,
        "result": raw, "schema_version": "1.0", "result_v1": inspection_result_to_dict(result), "image_url": raw["image_url"],
        "result_image_url": raw["result_image_url"], "mask_image_url": None, "heatmap_image_url": None, "report_url": None,
        "created_at": "2026-07-13T10:00:00",
    })
    return raw, result


def started_task(record_id: str, classes: list[str]):
    raw, result = create_record(record_id, classes)
    task, _ = review_service.create_review_task_for_record(record_id)
    return raw, result, review_service.start_review_task(task["review_id"], expected_row_version=1)


def conclusion(decision: str, reviews: list[dict], note: str = "人工复核说明") -> dict:
    return {"schema_version": "1.0", "record_decision": decision, "defect_reviews": reviews, "overall_note": note, "provisional": False}


def defect(defect_id: str, original: str, decision: str, final: str | None = None) -> dict:
    return {"defect_id": defect_id, "decision": decision, "original_class": original, "final_class": final, "note": None}


def expect_validation(operation, message: str) -> None:
    try:
        operation()
        raise AssertionError(message)
    except review_service.ReviewValidationError:
        check(True, message)


def main() -> int:
    original_path = database.DATABASE_PATH
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            database.DATABASE_PATH = Path(temp_dir) / "conclusion.sqlite3"
            database.initialize_database()
            database.initialize_database()
            with database.get_connection() as connection:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(review_tasks)")}
            connection.close()
            check({"conclusion_json", "cancel_reason"}.issubset(columns), "review task migration is idempotent")

            _, _, task = started_task("REC_CONCLUSION_CONF", ["crease"])
            completed = review_service.complete_review_task(task["review_id"], conclusion=conclusion("confirmed", [defect("D1", "crease", "confirmed")]), expected_row_version=2)
            check(completed["status"] == "completed" and completed["conclusion"]["record_decision"] == "confirmed", "single confirmed defect completes")

            _, _, task = started_task("REC_CONCLUSION_CORR", ["crease"])
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], conclusion=conclusion("corrected", [defect("D1", "crease", "corrected")]), expected_row_version=2), "corrected defect requires final_class")
            corrected = review_service.complete_review_task(task["review_id"], conclusion=conclusion("corrected", [defect("D1", "crease", "corrected", "scratch")]), expected_row_version=2)
            check(corrected["legacy_final_label"] == "scratch", "single corrected defect writes compatibility final_label")

            _, _, task = started_task("REC_CONCLUSION_FP", ["crease"])
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], conclusion=conclusion("corrected", [defect("D1", "crease", "false_positive", "scratch")]), expected_row_version=2), "false_positive cannot provide final_class")

            _, _, task = started_task("REC_CONCLUSION_UNRES", ["crease"])
            unresolved = review_service.complete_review_task(task["review_id"], conclusion=conclusion("unresolved", [defect("D1", "crease", "unresolved")]), expected_row_version=2)
            check(unresolved["legacy_final_label"] is None, "unresolved conclusion creates no final_label")

            raw, _, task = started_task("REC_CONCLUSION_MULTI", ["crease", "oil_spot"])
            before = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", ("REC_CONCLUSION_MULTI",))
            multi = review_service.complete_review_task(task["review_id"], conclusion=conclusion("corrected", [defect("D1", "crease", "confirmed"), defect("D2", "oil_spot", "corrected", "water_spot")]), expected_row_version=2)
            check(len(multi["conclusion"]["defect_reviews"]) == 2 and multi["legacy_final_label"] is None, "multi-defect conclusion is structured and final_label remains null")
            after = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", ("REC_CONCLUSION_MULTI",))
            check(before == after and json.loads(after["result_json"]) == raw, "structured completion never changes original results")
            event = review_service.list_review_events(task["review_id"])[-1]
            check(event["payload"]["defect_review_count"] == 2 and event["payload"]["corrected_count"] == 1, "COMPLETED event stores bounded conclusion statistics")
            check("defect_reviews" not in event["payload"], "COMPLETED event does not duplicate full conclusion")

            _, _, task = started_task("REC_CONCLUSION_BADID", ["crease"])
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], conclusion=conclusion("confirmed", [defect("OTHER", "crease", "confirmed")]), expected_row_version=2), "foreign defect_id is rejected")
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], conclusion=conclusion("confirmed", [defect("D1", "crease", "confirmed"), defect("D1", "crease", "confirmed")]), expected_row_version=2), "duplicate defect_id is rejected")

            _, _, task = started_task("REC_CONCLUSION_MISSING", ["crease", "oil_spot"])
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], conclusion=conclusion("confirmed", [defect("D1", "crease", "confirmed")]), expected_row_version=2), "missing defect review is rejected")
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], conclusion=conclusion("confirmed", [defect("D1", "crease", "corrected", "scratch"), defect("D2", "oil_spot", "confirmed")]), expected_row_version=2), "record confirmed cannot contain corrected defect")
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], conclusion=conclusion("corrected", [defect("D1", "crease", "confirmed"), defect("D2", "oil_spot", "confirmed")]), expected_row_version=2), "record corrected requires correction or false positive")

            _, _, task = started_task("REC_CONCLUSION_REJECT", ["crease"])
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], conclusion=conclusion("rejected", [], ""), expected_row_version=2), "rejected requires overall_note")
            rejected = review_service.complete_review_task(task["review_id"], conclusion=conclusion("rejected", [], "图像证据不足，无法形成结论"), expected_row_version=2)
            check(rejected["legacy_final_label"] is None and "产品不合格" not in json.dumps(rejected, ensure_ascii=False), "rejected has no nonconformance assertion")

            _, _, task = started_task("REC_CONCLUSION_LEGACY", ["crease"])
            legacy = review_service.complete_review_task(task["review_id"], outcome="corrected", final_label="scratch", review_note="旧接口兼容", expected_row_version=2)
            check(legacy["conclusion"]["schema_version"] == "1.0" and legacy["legacy_final_label"] == "scratch", "legacy single-defect complete request converts to conclusion")
            _, _, task = started_task("REC_CONCLUSION_LEGACY_MULTI", ["crease", "oil_spot"])
            expect_validation(lambda: review_service.complete_review_task(task["review_id"], outcome="corrected", final_label="scratch", review_note="旧接口", expected_row_version=2), "legacy multi-defect final_label request is rejected")

            _, _, task = started_task("REC_CONCLUSION_CANCEL", ["crease"])
            expect_validation(lambda: review_service.cancel_review_task(task["review_id"], cancel_reason="  ", expected_row_version=2), "empty cancel_reason is rejected")
            cancelled = review_service.cancel_review_task(task["review_id"], cancel_reason="  重复任务  ", expected_row_version=2)
            cancel_event = review_service.list_review_events(task["review_id"])[-1]
            check(cancelled["cancel_reason"] == "重复任务" and cancel_event["payload"]["cancel_reason"] == "重复任务", "cancel reason persists in task and event")

            database.execute("UPDATE review_tasks SET conclusion_json = ? WHERE review_id = ?", ("{broken", completed["review_id"]))
            corrupt = review_service.get_review_task(completed["review_id"])
            check(corrupt["conclusion"] is None and "REVIEW_CONCLUSION_JSON_INVALID" in corrupt["warnings"], "corrupt historical conclusion JSON reads safely")

            with TestClient(create_app()) as client:
                response = client.post(f"/api/reviews/{task['review_id']}/cancel", json={"cancel_reason": "again", "expected_row_version": 2})
                check(response.status_code == 409, "cancelled task cannot be cancelled again")
                empty = client.post("/api/reviews/REV_UNKNOWN/cancel", json={"cancel_reason": " "})
                check(empty.status_code == 422, "OpenAPI cancel contract rejects blank reason")
            gc.collect()
    finally:
        database.DATABASE_PATH = original_path
    print("REVIEW CONCLUSION V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
