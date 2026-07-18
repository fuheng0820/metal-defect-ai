"""Case candidate pool, eligibility, state-machine, and API checks."""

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
from backend.app.services import case_candidate_service, record_service, review_service  # noqa: E402
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result  # noqa: E402


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)
    print(f"[OK] {message}")


def make_record(record_id: str, classes: list[str], root: Path, *, with_image: bool = True, duplicate_ids: bool = False):
    image_id = f"IMG_{record_id}"
    image_path = root / f"{record_id}.png"
    if with_image:
        image_path.write_bytes(b"image-placeholder")
        record_service.save_image_record({
            "id": image_id, "record_id": record_id, "filename": image_path.name,
            "path": str(image_path), "url": f"/storage/uploads/{record_id}/image.png",
            "width": 512, "height": 256, "created_at": "2026-07-13T10:00:00",
        })
    defects = []
    for index, name in enumerate(classes):
        defects.append({
            "defect_id": "unknown" if duplicate_ids else f"D{index + 1}", "defect_class": name,
            "confidence": 0.8, "bbox": [index, 2, 30 + index, 40], "risk_level": "review_required",
            "risk_score": 0.8, "mask_evidence": True,
        })
    raw = {
        "record_id": record_id, "mode": "fast", "image_id": image_id if with_image else None,
        "image_url": f"/storage/uploads/{record_id}/image.png", "mask_image_url": f"/storage/outputs/{record_id}/mask.png",
        "result_image_url": f"/storage/outputs/{record_id}/result.png", "yolo_available": True,
        "detector_used": "Detector", "model": {"id": "detector", "version": "1.2.3"},
        "patchcore_available": False, "anomaly_used": False,
        "quality": {"width": 512, "height": 256, "quality_level": "good"}, "defects": defects,
    }
    result = normalize_inspection_result(raw, {"image_name": image_path.name, "created_at": "2026-07-13T10:00:00"})
    result = result.model_copy(update={"review": result.review.model_copy(update={
        "required": True, "priority": "high", "reasons": ["RISK_REVIEW_REQUIRED"], "status": "pending",
    })}, deep=True)
    record_service.save_inference_record({
        "record_id": record_id, "batch_id": None, "image_id": image_id if with_image else None,
        "image_name": image_path.name, "defect_type": classes[0] if classes else "none",
        "risk_level": "review_required", "model_id": "detector", "model_name": "Detector", "mode": "fast",
        "is_mock": False, "result": raw, "schema_version": "1.0", "result_v1": inspection_result_to_dict(result),
        "image_url": raw["image_url"], "result_image_url": raw["result_image_url"],
        "mask_image_url": raw["mask_image_url"], "heatmap_image_url": None, "report_url": None,
        "created_at": "2026-07-13T10:00:00",
    })
    task, _ = review_service.create_review_task_for_record(record_id)
    return review_service.start_review_task(task["review_id"], expected_row_version=1)


def finish(task: dict, decision: str, reviews: list[dict], note: str = "人工复核完成") -> tuple[dict, dict]:
    completed = review_service.complete_review_task(task["review_id"], conclusion={
        "schema_version": "1.0", "record_decision": decision, "defect_reviews": reviews,
        "overall_note": note, "provisional": False,
    }, expected_row_version=2)
    listed = case_candidate_service.list_case_candidates(review_id=task["review_id"])
    return completed, listed["items"][0]


def item(defect_id: str, original: str, decision: str, final: str | None = None) -> dict:
    return {"defect_id": defect_id, "decision": decision, "original_class": original, "final_class": final, "note": None}


def expect_conflict(operation, message: str) -> None:
    try:
        operation()
        raise AssertionError(message)
    except case_candidate_service.CaseCandidateConflictError:
        check(True, message)


def expect_validation(operation, message: str) -> None:
    try:
        operation()
        raise AssertionError(message)
    except case_candidate_service.CaseCandidateValidationError:
        check(True, message)


def main() -> int:
    original_path = database.DATABASE_PATH
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            root = Path(temp_dir)
            database.DATABASE_PATH = root / "candidate.sqlite3"
            database.initialize_database()
            database.initialize_database()
            with database.get_connection() as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                candidate_columns = {row[1] for row in connection.execute("PRAGMA table_info(case_candidates)")}
                hard_before = connection.execute("SELECT COUNT(*) FROM hard_cases").fetchone()[0]
                datasets_before = connection.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
            check({"case_candidates", "case_candidate_events"}.issubset(tables) and "task_eligibility_json" in candidate_columns, "SQLite candidate migration is idempotent")

            pending = make_record("REC_CAND_PENDING", ["crease"], root)
            expect_conflict(lambda: case_candidate_service.create_case_candidate_from_review(pending["review_id"]), "non-completed review cannot create candidate")

            task = make_record("REC_CAND_CONF", ["crease"], root)
            before = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", ("REC_CAND_CONF",))
            completed, confirmed = finish(task, "confirmed", [item("D1", "crease", "confirmed")])
            check(confirmed["candidate_type"] == "confirmed_case", "confirmed conclusion maps to confirmed_case")
            check(confirmed["training_eligibility"] == "eligible", "complete traceable confirmed case is eligible")
            check(confirmed["task_eligibility"]["classification"] == "eligible" and confirmed["task_eligibility"]["detection"] == "eligible", "classification and detection applicability are independent")
            check(confirmed["task_eligibility"]["segmentation"] == "conditional" and confirmed["task_eligibility"]["anomaly_detection"] == "unknown", "segmentation and anomaly applicability are conservative")
            check("weights_path" not in json.dumps(confirmed) and not Path(str(confirmed.get("image_url"))).is_absolute(), "candidate stores no model weight or absolute image path")
            duplicate, created = case_candidate_service.create_case_candidate_from_review(task["review_id"])
            check(not created and duplicate["candidate_id"] == confirmed["candidate_id"], "candidate creation is idempotent per review")
            check(len(case_candidate_service.list_case_candidate_events(confirmed["candidate_id"])) == 1, "duplicate creation adds no second CREATED event")
            check(case_candidate_service.list_case_candidate_events(confirmed["candidate_id"])[0]["payload"]["automatic"] is True, "post-completion CREATED event is marked automatic")

            task = make_record("REC_CAND_CORR", ["crease", "pit"], root)
            _, corrected = finish(task, "corrected", [item("D1", "crease", "corrected", "scratch-free-text"), item("D2", "pit", "confirmed")])
            check(corrected["candidate_type"] == "corrected_case", "corrected conclusion maps to corrected_case")
            check(corrected["class_validation_status"] == "unvalidated" and corrected["training_eligibility"] == "conditionally_eligible", "free-text corrected class is unvalidated and at most conditional")
            check(corrected["class_summary"]["entries"][0]["raw_final_class"] == "scratch-free-text", "raw final_class is preserved")

            task = make_record("REC_CAND_FP", ["crease"], root)
            _, false_positive = finish(task, "corrected", [item("D1", "crease", "false_positive")])
            check(false_positive["candidate_type"] == "false_positive_case", "false-positive-only correction maps to false_positive_case")
            check(false_positive["task_eligibility"]["detection"] == "conditional" and false_positive["task_eligibility"]["anomaly_detection"] == "not_eligible", "false positive is a detection negative candidate, never an automatic PatchCore normal")

            task = make_record("REC_CAND_UNRES", ["crease"], root)
            _, unresolved = finish(task, "unresolved", [item("D1", "crease", "unresolved")])
            check(unresolved["candidate_type"] == "unresolved_case" and unresolved["training_eligibility"] == "not_eligible", "unresolved maps to unresolved_case and is not eligible")

            task = make_record("REC_CAND_REJECT", ["crease"], root)
            _, rejected_sample = finish(task, "rejected", [], "图像证据不足")
            check(rejected_sample["candidate_type"] == "rejected_sample" and rejected_sample["training_eligibility"] == "not_eligible", "rejected review maps to non-eligible rejected_sample")
            check("产品不合格" not in json.dumps(rejected_sample, ensure_ascii=False), "rejected candidate does not assert product nonconformance")

            task = make_record("REC_CAND_MIX", ["crease", "pit"], root)
            _, mixed = finish(task, "unresolved", [item("D1", "crease", "confirmed"), item("D2", "pit", "unresolved")])
            check(mixed["candidate_type"] == "mixed_case", "determinate plus unresolved conclusions map to mixed_case")

            task = make_record("REC_CAND_LEGACY", ["crease"], root, duplicate_ids=True)
            _, legacy = finish(task, "confirmed", [item("legacy_index:0", "crease", "confirmed")])
            check(legacy["training_eligibility"] == "conditionally_eligible" and "LEGACY_DEFECT_REFERENCE" in legacy["eligibility_reasons"], "legacy defect references remain conditional")

            task = make_record("REC_CAND_NOIMAGE", ["crease"], root, with_image=False)
            _, no_image = finish(task, "confirmed", [item("D1", "crease", "confirmed")])
            check(no_image["training_eligibility"] == "not_eligible" and "ORIGINAL_IMAGE_MISSING" in no_image["eligibility_reasons"], "missing original image is not eligible")

            expect_validation(lambda: case_candidate_service.approve_case_candidate(confirmed["candidate_id"], approval_note=" ", expected_row_version=1), "approval requires a note")
            approved = case_candidate_service.approve_case_candidate(confirmed["candidate_id"], approval_note="可进入后续数据准备审核", expected_row_version=1)
            check(approved["status"] == "approved" and approved["row_version"] == 2, "pending candidate can be approved with optimistic version")
            expect_conflict(lambda: case_candidate_service.approve_case_candidate(confirmed["candidate_id"], approval_note="again", expected_row_version=2), "approved candidate cannot be approved twice")
            archived = case_candidate_service.archive_case_candidate(confirmed["candidate_id"], expected_row_version=2, archive_note="版本已归档")
            check(archived["status"] == "archived", "approved candidate can be archived")

            normalized = case_candidate_service.approve_case_candidate(corrected["candidate_id"], approval_note="类别映射已人工核对", normalized_classes={"scratch-free-text": "scratch"}, expected_row_version=1)
            check(normalized["class_validation_status"] == "validated" and normalized["normalized_class"] == "scratch" and normalized["normalized_classes"]["scratch-free-text"] == "scratch", "approval can preserve an explicit normalized class mapping")
            check(normalized["task_eligibility"]["classification"] == "eligible" and normalized["training_eligibility"] == "conditionally_eligible", "class mapping can validate classification while detection stays conditional")

            expect_validation(lambda: case_candidate_service.reject_case_candidate(false_positive["candidate_id"], rejection_reason=" ", expected_row_version=1), "rejection requires a reason")
            expect_conflict(lambda: case_candidate_service.reject_case_candidate(false_positive["candidate_id"], rejection_reason="reject", expected_row_version=99), "candidate row_version conflict is rejected")
            rejected = case_candidate_service.reject_case_candidate(false_positive["candidate_id"], rejection_reason="不适合作为负样本", expected_row_version=1)
            check(rejected["status"] == "rejected" and rejected["rejection_reason"] == "不适合作为负样本", "pending candidate can be rejected without deletion")
            expect_conflict(lambda: case_candidate_service.approve_case_candidate(false_positive["candidate_id"], approval_note="change", expected_row_version=2), "rejected candidate cannot transition directly to approved")
            case_candidate_service.archive_case_candidate(false_positive["candidate_id"], expected_row_version=2)
            check([event["event_type"] for event in case_candidate_service.list_case_candidate_events(false_positive["candidate_id"])] == ["CREATED", "REJECTED", "ARCHIVED"], "every candidate state change creates one ordered event")
            check(all(event["actor_id"] is None for event in case_candidate_service.list_case_candidate_events(false_positive["candidate_id"])), "unauthenticated actor remains null")

            original_create = case_candidate_service.create_case_candidate_from_review
            failure_task = make_record("REC_CAND_FAILURE", ["crease"], root)
            case_candidate_service.create_case_candidate_from_review = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("test candidate failure"))
            try:
                failure_completed = review_service.complete_review_task(failure_task["review_id"], conclusion={
                    "schema_version": "1.0", "record_decision": "confirmed",
                    "defect_reviews": [item("D1", "crease", "confirmed")], "overall_note": "完成不应回滚", "provisional": False,
                }, expected_row_version=2)
            finally:
                case_candidate_service.create_case_candidate_from_review = original_create
            check(failure_completed["status"] == "completed", "candidate failure does not roll back completed review")
            failure_log = database.fetch_one("SELECT * FROM operation_logs WHERE action = 'AUTO_CASE_CANDIDATE_CREATION_FAILED' ORDER BY created_at DESC LIMIT 1")
            check(failure_log is not None and "CASE_CANDIDATE_CREATE_FAILED" in failure_log["detail"], "automatic creation failure writes a bounded operation log")

            after = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", ("REC_CAND_CONF",))
            with database.get_connection() as connection:
                hard_after = connection.execute("SELECT COUNT(*) FROM hard_cases").fetchone()[0]
                datasets_after = connection.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
                dataset_item_exists = connection.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='dataset_items'").fetchone()[0]
            check(before == after and completed["conclusion"]["record_decision"] == "confirmed", "candidate workflow never changes inference or review conclusions")
            check(hard_before == hard_after, "candidate workflow never writes hard_cases")
            check(datasets_before == datasets_after and dataset_item_exists == 0, "approval creates no dataset item or dataset version")

            filtered = case_candidate_service.list_case_candidates(candidate_type="mixed_case", training_eligibility="not_eligible")
            check(filtered["total"] == 1 and filtered["items"][0]["candidate_id"] == mixed["candidate_id"], "candidate list filters and pagination contract work")

            with TestClient(create_app()) as client:
                detail = client.get(f"/api/case-candidates/{mixed['candidate_id']}")
                check(detail.status_code == 200 and detail.json()["data"]["candidate_id"] == mixed["candidate_id"], "candidate detail API uses the shared envelope")
                duplicate_api = client.post(f"/api/case-candidates/from-review/{task['review_id']}", json={})
                check(duplicate_api.status_code == 200 and duplicate_api.json()["data"]["created"] is False, "explicit create API is idempotent")
                invalid_approve = client.post(f"/api/case-candidates/{mixed['candidate_id']}/approve", json={"approval_note": " ", "expected_row_version": 1})
                check(invalid_approve.status_code == 422, "approval API validates blank note")
                conflict = client.post(f"/api/case-candidates/{unresolved['candidate_id']}/archive", json={"expected_row_version": 1})
                check(conflict.status_code == 409, "illegal API state transition returns 409")
            with database.get_connection() as connection:
                connection.execute("DROP TABLE case_candidate_events")
                connection.execute("DROP TABLE case_candidates")
            database.initialize_database()
            with database.get_connection() as connection:
                upgraded = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            check({"case_candidates", "case_candidate_events"}.issubset(upgraded), "historical SQLite database upgrades with candidate tables")
            gc.collect()
    finally:
        database.DATABASE_PATH = original_path
    print("CASE CANDIDATE WORKFLOW V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
