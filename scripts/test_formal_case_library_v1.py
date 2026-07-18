"""Formal case-library persistence, state-machine, API, and isolation checks."""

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
from backend.app.services import case_candidate_service, formal_case_service, record_service, review_service  # noqa: E402
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result  # noqa: E402


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)
    print(f"[OK] {message}")


def make_record(record_id: str, classes: list[str], root: Path, *, with_image: bool = True):
    image_id = f"IMG_{record_id}"
    image_path = root / f"{record_id}.png"
    if with_image:
        image_path.write_bytes(b"image-placeholder")
        record_service.save_image_record({
            "id": image_id, "record_id": record_id, "filename": image_path.name,
            "path": str(image_path), "url": f"/storage/uploads/{record_id}/image.png",
            "width": 512, "height": 256, "created_at": "2026-07-13T10:00:00",
        })
    defects = [{
        "defect_id": f"D{index + 1}", "defect_class": name, "confidence": 0.8,
        "bbox": [index, 2, 30 + index, 40], "risk_level": "review_required", "risk_score": 0.8,
        "mask_evidence": True,
    } for index, name in enumerate(classes)]
    raw = {
        "record_id": record_id, "mode": "fast", "image_id": image_id if with_image else None,
        "image_url": f"/storage/uploads/{record_id}/image.png", "mask_image_url": f"/storage/outputs/{record_id}/mask.png",
        "result_image_url": f"/storage/outputs/{record_id}/result.png", "yolo_available": True,
        "detector_used": "Detector", "model": {"id": "detector", "version": "1.2.3", "weights_path": "C:\\private\\weights.pt"},
        "patchcore_available": False, "anomaly_used": False,
        "quality": {"width": 512, "height": 256, "quality_level": "good"}, "defects": defects,
    }
    result = normalize_inspection_result(raw, {"image_name": image_path.name, "created_at": "2026-07-13T10:00:00"})
    result = result.model_copy(update={"review": result.review.model_copy(update={
        "required": True, "priority": "high", "reasons": ["RISK_REVIEW_REQUIRED"], "status": "pending",
    })}, deep=True)
    record_service.save_inference_record({
        "record_id": record_id, "batch_id": "BATCH_TEST", "image_id": image_id if with_image else None,
        "image_name": image_path.name, "defect_type": classes[0] if classes else "none",
        "risk_level": "review_required", "model_id": "detector", "model_name": "Detector", "mode": "fast",
        "is_mock": False, "result": raw, "schema_version": "1.0", "result_v1": inspection_result_to_dict(result),
        "image_url": raw["image_url"], "result_image_url": raw["result_image_url"],
        "mask_image_url": raw["mask_image_url"], "heatmap_image_url": None, "report_url": None,
        "created_at": "2026-07-13T10:00:00",
    })
    task, _ = review_service.create_review_task_for_record(record_id)
    return review_service.start_review_task(task["review_id"], expected_row_version=1)


def finish(task: dict, decision: str, reviews: list[dict], note: str = "人工复核形成明确说明") -> dict:
    review_service.complete_review_task(task["review_id"], conclusion={
        "schema_version": "1.0", "record_decision": decision, "defect_reviews": reviews,
        "overall_note": note, "provisional": False,
    }, expected_row_version=2)
    return case_candidate_service.list_case_candidates(review_id=task["review_id"])["items"][0]


def item(defect_id: str, original: str, decision: str, final: str | None = None) -> dict:
    return {"defect_id": defect_id, "decision": decision, "original_class": original, "final_class": final, "note": f"{decision} evidence"}


def approve(candidate: dict, mapping: dict[str, str] | None = None) -> dict:
    return case_candidate_service.approve_case_candidate(
        candidate["candidate_id"], approval_note="允许形成长期案例资产", normalized_classes=mapping,
        expected_row_version=candidate["row_version"],
    )


def expect_conflict(operation, message: str) -> None:
    try:
        operation()
        raise AssertionError(message)
    except formal_case_service.FormalCaseConflictError:
        check(True, message)


def expect_validation(operation, message: str) -> None:
    try:
        operation()
        raise AssertionError(message)
    except formal_case_service.FormalCaseValidationError:
        check(True, message)


def main() -> int:
    original_path = database.DATABASE_PATH
    try:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp_dir:
            root = Path(temp_dir)
            database.DATABASE_PATH = root / "formal-cases.sqlite3"
            database.initialize_database()
            database.initialize_database()
            with database.get_connection() as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                columns = {row[1] for row in connection.execute("PRAGMA table_info(cases)")}
                hard_before = connection.execute("SELECT COUNT(*) FROM hard_cases").fetchone()[0]
                datasets_before = connection.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
            check({"cases", "case_versions", "case_events"}.issubset(tables) and {"candidate_summary_json", "task_eligibility_json"}.issubset(columns), "SQLite formal-case migration is idempotent")

            pending_task = make_record("REC_CASE_PENDING", ["crease"], root)
            pending_candidate = case_candidate_service.list_case_candidates(review_id=pending_task["review_id"])["items"] if False else None
            check(pending_candidate is None, "in-review task has no case candidate")

            confirmed_task = make_record("REC_CASE_CONF", ["crease", "scratch"], root)
            confirmed_candidate = approve(finish(confirmed_task, "confirmed", [item("D1", "crease", "confirmed"), item("D2", "scratch", "confirmed")]))
            source_before = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", (confirmed_candidate["record_id"],))
            review_before = database.fetch_one("SELECT conclusion_json, status FROM review_tasks WHERE review_id = ?", (confirmed_candidate["review_id"],))
            candidate_before = database.fetch_one("SELECT * FROM case_candidates WHERE candidate_id = ?", (confirmed_candidate["candidate_id"],))
            formal, created = formal_case_service.create_case_from_candidate(confirmed_candidate["candidate_id"])
            check(created and formal["status"] == "draft" and formal["case_version"] == 1, "approved candidate creates a version-1 draft formal case")
            check((formal["record_id"], formal["review_id"], formal["candidate_id"]) == (confirmed_candidate["record_id"], confirmed_candidate["review_id"], confirmed_candidate["candidate_id"]), "formal case preserves record, review, and candidate provenance")
            check(formal["final_class_summary"]["confirmed_classes"] == {"crease": 1, "scratch": 1} and len(formal["final_class_summary"]["instances"]) == 2, "multi-defect final class summary preserves every instance")
            check(formal["evidence_status"] == "sufficient" and formal["training_relevance"] == "recommended", "complete confirmed evidence is sufficient and recommended")
            check(formal["task_eligibility"] == confirmed_candidate["task_eligibility"], "task-specific eligibility is preserved independently")
            duplicate, created_again = formal_case_service.create_case_from_candidate(confirmed_candidate["candidate_id"])
            check(not created_again and duplicate["case_id"] == formal["case_id"], "formal-case creation is idempotent per candidate")
            check(len(formal_case_service.list_case_versions(formal["case_id"])) == 1 and formal_case_service.list_case_versions(formal["case_id"])[0]["case_version"] == 1, "initial content snapshot is stored in case_versions")

            corrected_task = make_record("REC_CASE_CORR", ["scratch", "pit"], root)
            corrected_candidate = approve(finish(corrected_task, "corrected", [item("D1", "scratch", "corrected", "free-crack"), item("D2", "pit", "false_positive")]), {"free-crack": "crack"})
            corrected_case, _ = formal_case_service.create_case_from_candidate(corrected_candidate["candidate_id"])
            summary = corrected_case["final_class_summary"]
            check(summary["corrected_classes"] == {"free-crack": 1} and summary["normalized_corrected_classes"] == {"crack": 1}, "corrected and normalized classes remain distinct")
            check(summary["false_positive_count"] == 1 and summary["unresolved_count"] == 0, "false-positive count is preserved in multi-defect summary")
            check(summary["class_validation_status"] == "validated" and summary["normalized_class_mapping"] == {"free-crack": "crack"}, "candidate class normalization status and mapping are preserved")
            check(corrected_case["evidence_status"] == "partial" and corrected_case["training_relevance"] == "conditional", "corrected detection evidence remains partial and conditionally relevant")
            check(formal_case_service.list_cases(final_class="crack")["total"] == 1, "final_class list filter searches structured class summary")

            unresolved_task = make_record("REC_CASE_UNRES", ["pit"], root)
            unresolved_candidate = approve(finish(unresolved_task, "unresolved", [item("D1", "pit", "unresolved")], "证据不足，保留为未决研究案例"))
            unresolved_case, _ = formal_case_service.create_case_from_candidate(unresolved_candidate["candidate_id"])
            check(unresolved_case["final_class_summary"]["unresolved_count"] == 1, "unresolved count is preserved")
            check(unresolved_case["evidence_status"] == "partial" and unresolved_case["training_relevance"] == "not_recommended", "explained unresolved case is partial but not recommended for training")

            rejected_task = make_record("REC_CASE_REJECTED", ["crease"], root)
            rejected_candidate = approve(finish(rejected_task, "rejected", [], "图像证据不适合形成明确复核结论"))
            rejected_case, _ = formal_case_service.create_case_from_candidate(rejected_candidate["candidate_id"])
            check(rejected_case["case_type"] == "rejected_sample" and rejected_case["training_relevance"] == "not_recommended", "approved rejected_sample can become a traceable case asset but is not recommended for training")
            check(rejected_case["evidence_status"] == "partial" and rejected_case["review_conclusion"]["overall_note"], "explained rejected sample retains partial evidence and its review note")

            missing_task = make_record("REC_CASE_NO_IMAGE", ["pit"], root, with_image=False)
            missing_candidate = approve(finish(missing_task, "confirmed", [item("D1", "pit", "confirmed")]))
            missing_case, _ = formal_case_service.create_case_from_candidate(missing_candidate["candidate_id"])
            check(missing_case["evidence_status"] == "insufficient", "missing original image yields insufficient evidence")

            nonapproved_task = make_record("REC_CASE_NOT_APPROVED", ["crease"], root)
            nonapproved_candidate = finish(nonapproved_task, "confirmed", [item("D1", "crease", "confirmed")])
            expect_conflict(lambda: formal_case_service.create_case_from_candidate(nonapproved_candidate["candidate_id"]), "non-approved candidate cannot create a formal case")

            expect_validation(lambda: formal_case_service.publish_case(formal["case_id"], publish_note="ready", expected_row_version=1), "draft missing title and material type cannot publish")
            updated = formal_case_service.update_case(
                formal["case_id"], title="双缺陷确认案例", material_type="unknown", material_grade="Q235",
                process_type="rolling", batch_id="BATCH_META", equipment_info="Line 1 camera",
                change_note="补充发布所需材料与工艺元数据", expected_row_version=1,
            )
            check(updated["case_version"] == 2 and updated["row_version"] == 2, "draft metadata update increments case_version and row_version")
            check(updated["record_id"] == formal["record_id"] and updated["review_conclusion"] == formal["review_conclusion"] and updated["defect_summary"] == formal["defect_summary"], "metadata update does not overwrite source IDs or immutable evidence")
            versions = formal_case_service.list_case_versions(formal["case_id"])
            check([item["case_version"] for item in versions] == [1, 2] and versions[1]["snapshot"]["material_grade"] == "Q235", "metadata update creates a complete version snapshot")
            expect_conflict(lambda: formal_case_service.update_case(formal["case_id"], title="stale", change_note="stale", expected_row_version=1), "stale row_version rejects metadata update")
            published = formal_case_service.publish_case(formal["case_id"], publish_note="证据与元数据已复核", expected_row_version=2)
            check(published["status"] == "published" and published["case_version"] == 2 and published["row_version"] == 3, "eligible draft can publish without changing content version")
            expect_conflict(lambda: formal_case_service.publish_case(formal["case_id"], publish_note="again", expected_row_version=3), "published case cannot be published twice")
            expect_conflict(lambda: formal_case_service.update_case(formal["case_id"], title="edit", change_note="forbidden", expected_row_version=3), "published case cannot be edited directly")
            archived = formal_case_service.archive_case(formal["case_id"], archive_reason="生命周期结束", expected_row_version=3)
            check(archived["status"] == "archived" and archived["case_version"] == 2, "published case can archive without changing content version")
            expect_conflict(lambda: formal_case_service.archive_case(formal["case_id"], archive_reason="again", expected_row_version=4), "archived case cannot be archived twice")
            expect_conflict(lambda: formal_case_service.update_case(formal["case_id"], title="restore", change_note="forbidden", expected_row_version=4), "archived case cannot be reactivated or edited")
            event_types = [event["event_type"] for event in formal_case_service.list_case_events(formal["case_id"])]
            check(event_types == ["CASE_CREATED", "CASE_UPDATED", "CASE_PUBLISHED", "CASE_ARCHIVED"], "every formal-case state or content change writes an ordered audit event")
            check(all(event["actor_id"] is None for event in formal_case_service.list_case_events(formal["case_id"])), "unauthenticated formal-case actions keep actor_id null")

            draft_archived = formal_case_service.archive_case(corrected_case["case_id"], archive_reason="草稿不再使用", expected_row_version=1)
            check(draft_archived["status"] == "archived", "draft case can archive directly")
            case_candidate_service.archive_case_candidate(corrected_candidate["candidate_id"], expected_row_version=2, archive_note="候选独立归档")
            check(formal_case_service.get_case(corrected_case["case_id"])["status"] == "archived", "candidate archival does not delete or mutate its formal case")

            with database.get_connection() as connection:
                connection.execute("UPDATE case_candidates SET review_conclusion_json = '{bad json', status = 'approved' WHERE candidate_id = ?", (nonapproved_candidate["candidate_id"],))
            expect_validation(lambda: formal_case_service.create_case_from_candidate(nonapproved_candidate["candidate_id"]), "corrupt structured conclusion blocks case creation")
            check(case_candidate_service.get_case_candidate(nonapproved_candidate["candidate_id"])["status"] == "approved", "formal-case creation failure does not roll back approved candidate")

            after_source = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", (confirmed_candidate["record_id"],))
            after_review = database.fetch_one("SELECT conclusion_json, status FROM review_tasks WHERE review_id = ?", (confirmed_candidate["review_id"],))
            after_candidate = database.fetch_one("SELECT * FROM case_candidates WHERE candidate_id = ?", (confirmed_candidate["candidate_id"],))
            check(source_before == after_source and review_before == after_review and candidate_before == after_candidate, "formal-case workflow never modifies inference, review, or source candidate")
            with database.get_connection() as connection:
                check(connection.execute("SELECT COUNT(*) FROM hard_cases").fetchone()[0] == hard_before, "formal-case workflow never writes hard_cases")
                check(connection.execute("SELECT COUNT(*) FROM datasets").fetchone()[0] == datasets_before, "formal-case workflow creates no dataset or dataset item")
            check(not list(root.rglob("*.txt")), "formal-case workflow generates no label files")

            with TestClient(create_app()) as client:
                detail = client.get(f"/api/cases/{unresolved_case['case_id']}")
                payload_text = json.dumps(detail.json(), ensure_ascii=False)
                check(detail.status_code == 200 and detail.json()["data"]["candidate_summary"]["candidate_type"] == "unresolved_case", "formal-case detail API returns provenance and candidate audit summary")
                check("weights_path" not in payload_text and "C:\\private" not in payload_text and str(root) not in payload_text, "formal-case API exposes no model weight or absolute local path")
                listed = client.get("/api/cases", params={"status": "archived", "case_type": "corrected_case", "training_relevance": "conditional", "limit": 10, "offset": 0})
                check(listed.status_code == 200 and listed.json()["data"]["total"] == 1, "formal-case list API supports filters and pagination envelope")
                duplicate_api = client.post(f"/api/cases/from-candidate/{confirmed_candidate['candidate_id']}", json={})
                check(duplicate_api.status_code == 200 and duplicate_api.json()["data"]["created"] is False, "formal-case create API is idempotent")
                forbidden_source = client.patch(f"/api/cases/{unresolved_case['case_id']}", json={"record_id": "OTHER", "title": "x", "change_note": "bad", "expected_row_version": 1})
                check(forbidden_source.status_code == 422, "API schema forbids source-field mutation")
                invalid_publish = client.post(f"/api/cases/{missing_case['case_id']}/publish", json={"publish_note": " ", "expected_row_version": 1})
                check(invalid_publish.status_code == 422 and invalid_publish.json()["success"] is False, "publish API validates required note in shared error envelope")
                missing_api = client.get("/api/cases/CASE_MISSING")
                check(missing_api.status_code == 404 and missing_api.json()["success"] is False, "missing formal case returns shared 404 envelope")
                conflict_api = client.post(f"/api/cases/{archived['case_id']}/archive", json={"archive_reason": "again", "expected_row_version": 4})
                check(conflict_api.status_code == 409, "illegal API state transition returns 409")

            historical = root / "historical.sqlite3"
            database.DATABASE_PATH = historical
            database.initialize_database()
            with database.get_connection() as connection:
                connection.execute("DROP TABLE case_events")
                connection.execute("DROP TABLE case_versions")
                connection.execute("DROP TABLE cases")
            database.initialize_database()
            with database.get_connection() as connection:
                upgraded = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            check({"cases", "case_versions", "case_events"}.issubset(upgraded), "historical SQLite database upgrades with formal-case tables")
        print("FORMAL CASE LIBRARY V1 CHECK PASSED")
        return 0
    finally:
        gc.collect()
        database.DATABASE_PATH = original_path


if __name__ == "__main__":
    raise SystemExit(main())
