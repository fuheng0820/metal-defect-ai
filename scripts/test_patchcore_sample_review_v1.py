"""PatchCore sample intake, whole-image review, and candidate-pool checks."""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import sqlite as database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services import patchcore_sample_service as service  # noqa: E402


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)
    print(f"[OK] {message}")


def image_bytes(seed: int, *, size: tuple[int, int] = (64, 64), solid: int | None = None, maximum: int = 256) -> bytes:
    if solid is None:
        array = np.random.default_rng(seed).integers(0, maximum, (size[1], size[0], 3), dtype=np.uint8)
    else:
        array = np.full((size[1], size[0], 3), solid, dtype=np.uint8)
    output = io.BytesIO()
    Image.fromarray(array, mode="RGB").save(output, format="PNG")
    return output.getvalue()


def upload(payload: bytes, name: str, **updates):
    values = {
        "file_bytes": payload, "filename": name, "content_type": "image/png",
        "source_type": "production_capture", "material_type": "steel", "process_type": "cold_rolling",
        "material_grade": "Q235", "batch_id": f"B-{name}", "production_line": "LINE-A",
        "acquisition_device": "CAM-A", "camera_position": "TOP", "illumination": "LED-5000K",
        "magnification": "1x", "source_group": f"GROUP-{name}", "asset_role": "original_image",
    }
    values.update(updates)
    return service.upload_sample(**values)


def review(sample: dict, label: str, usage: str, **updates):
    values = {
        "whole_image_label": label, "intended_usage": usage,
        "review_note": "人工逐区域观察整张图像，审核范围为当前钢材表面检测定义。",
        "known_anomaly_class": None, "anomaly_is_local": None,
        "confirmed_manual_whole_image_review": True,
        "confirmed_not_based_on_model_absence": True,
        "confirmed_not_based_on_instance_false_positive": True,
        "actor_id": None, "expected_row_version": sample["row_version"],
    }
    values.update(updates)
    return service.submit_review(sample["sample_id"], **values)


def expect(error_type, operation, message: str) -> None:
    try:
        operation()
        raise AssertionError(message)
    except error_type:
        check(True, message)


def main() -> int:
    original_db = database.DATABASE_PATH
    original_root = service.SAMPLE_ROOT
    original_config = service.load_sample_config
    with tempfile.TemporaryDirectory(prefix="patchcore-samples-v1-", ignore_cleanup_errors=True) as temp:
        root = Path(temp)
        database.DATABASE_PATH = root / "test.sqlite3"
        service.SAMPLE_ROOT = root / "uploads" / "patchcore_samples"
        service.load_sample_config = lambda: {
            "deduplication": {"maximum_hamming_distance": 4},
            "readiness": {
                "minimum_train_good": 1, "minimum_validation_good": 1, "minimum_validation_anomaly": 1,
                "minimum_test_good": 1, "minimum_test_anomaly": 1, "minimum_source_groups": 1,
                "maximum_missing_metadata_ratio": 0.0,
            },
        }
        try:
            database.initialize_database()
            database.initialize_database()
            with database.get_connection() as connection:
                tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                check({"patchcore_samples", "patchcore_sample_events"}.issubset(tables), "sample tables migrate idempotently")
                baseline = {
                    "models": connection.execute("SELECT COUNT(*) FROM models").fetchone()[0],
                    "active": connection.execute("SELECT COUNT(*) FROM models WHERE is_active=1").fetchone()[0],
                    "inference": connection.execute("SELECT COUNT(*) FROM inference_records").fetchone()[0],
                    "reviews": connection.execute("SELECT COUNT(*) FROM review_tasks").fetchone()[0],
                    "candidates": connection.execute("SELECT COUNT(*) FROM case_candidates").fetchone()[0],
                    "cases": connection.execute("SELECT COUNT(*) FROM cases").fetchone()[0],
                }

            original = image_bytes(1)
            valid = upload(original, "valid.png")
            check(valid["status"] == "pending_review" and valid["whole_image_label"] == "unreviewed", "valid original uploads without automatic good label")
            check(valid["quality_status"] in {"pass", "warning"}, "upload reuses existing quality assessment")
            check(
                valid["quality"]["quality_v1"]["extensions"]["threshold_profile"] == "patchcore_samples"
                and valid["quality"]["quality_shadow"]["inference_blocked"] is False,
                "new PatchCore samples store the dedicated non-blocking V1 profile",
            )
            check(Path(service.SAMPLE_ROOT / valid["sample_id"] / "original.png").read_bytes() == original, "stored original bytes remain unchanged")
            events = service.list_events(valid["sample_id"])
            check([item["event_type"] for item in events] == ["SAMPLE_UPLOADED", "QUALITY_CHECKED", "REVIEW_STARTED"], "upload and quality state events are complete")
            check(all(item["actor_id"] is None for item in events), "missing authentication does not fabricate actor identity")

            overlay = upload(image_bytes(2), "steel_overlay.png", asset_role="result_overlay")
            check(overlay["status"] == "excluded" and "NOT_ORIGINAL_IMAGE" in overlay["exclusion_reasons"], "overlay is identified and excluded")
            mask = upload(image_bytes(3), "segmentation_mask.png", asset_role="segmentation_mask")
            heatmap = upload(image_bytes(4), "anomaly_heatmap.png", asset_role="anomaly_heatmap")
            check(mask["status"] == heatmap["status"] == "excluded", "mask and heatmap cannot enter review candidates")

            samples_before_block = database.fetch_one("SELECT COUNT(*) AS count FROM patchcore_samples")["count"]
            expect(service.PatchCoreSampleQualityBlocked, lambda: upload(image_bytes(5, size=(16, 16)), "tiny.png"), "technical size reject is refused before sample creation")
            check(database.fetch_one("SELECT COUNT(*) AS count FROM patchcore_samples")["count"] == samples_before_block, "technical reject creates no PatchCore sample row")

            warning = upload(image_bytes(6, maximum=25), "warning.png")
            check(warning["quality_status"] == "warning" and warning["status"] == "pending_review", "quality warning remains reviewable and recorded")
            warning_reviewed = review(warning, "uncertain", "holdout")
            check(warning_reviewed["whole_image_label"] == "uncertain" and warning_reviewed["inclusion_status"] == "excluded", "uncertain cannot become formal training data")

            synthetic = upload(image_bytes(7), "synthetic.png", source_type="synthetic_test")
            check(synthetic["status"] == "excluded", "synthetic_test cannot enter formal candidate review")
            public_good = upload(image_bytes(70), "public-good.png", source_type="public_dataset")
            public_anomaly = upload(image_bytes(71), "public-anomaly.png", source_type="public_dataset")
            public_uncertain = upload(image_bytes(72), "public-uncertain.png", source_type="public_dataset")
            for public_unknown in (public_good, public_anomaly, public_uncertain):
                check(public_unknown["status"] == "pending_review", "public dataset with unknown license remains reviewable")
                check(public_unknown["intended_usage"] == "unassigned", "license-blocked review starts with unassigned usage")
                check(public_unknown["inclusion_status"] == "excluded", "unknown public license blocks formal dataset inclusion")
                check(public_unknown["exclusion_reasons"] == ["PUBLIC_DATASET_LICENSE_UNKNOWN"], "public license blocker is recorded exactly")
            public_summary_before = service.get_summary()
            public_good = review(public_good, "good", "training_good")
            public_anomaly = review(public_anomaly, "anomaly", "validation_anomaly")
            public_uncertain = review(public_uncertain, "uncertain", "holdout")
            for public_reviewed in (public_good, public_anomaly, public_uncertain):
                check(public_reviewed["status"] == "reviewed" and public_reviewed["inclusion_status"] == "excluded", "license-blocked sample keeps a label without becoming eligible")
                check("PUBLIC_DATASET_LICENSE_UNKNOWN" in public_reviewed["exclusion_reasons"], "manual review preserves the public license blocker")
            public_summary_after = service.get_summary()
            check(public_summary_after["reviewed_good"] == public_summary_before["reviewed_good"] + 1, "reviewed_good counts license-blocked human labels")
            check(public_summary_after["reviewed_anomaly"] == public_summary_before["reviewed_anomaly"] + 1, "reviewed_anomaly counts license-blocked human labels")
            for key in ("training_good_candidates", "validation_good_candidates", "validation_anomaly_candidates", "test_good_candidates", "test_anomaly_candidates"):
                check(public_summary_after[key] == public_summary_before[key], f"{key} excludes license-blocked reviewed samples")
            previous_uncertain_note = public_uncertain["review_note"]
            public_uncertain = service.request_rereview(
                public_uncertain["sample_id"], reason="上次标签点选错误", actor_id=None,
                expected_row_version=public_uncertain["row_version"],
            )
            check(public_uncertain["status"] == "pending_review" and public_uncertain["whole_image_label"] == "unreviewed", "explicit rereview returns a reviewed sample to pending review")
            check(public_uncertain["intended_usage"] == "unassigned" and public_uncertain["review_note"] is None and public_uncertain["reviewed_at"] is None, "rereview clears only the current conclusion fields")
            check(public_uncertain["inclusion_status"] == "excluded" and public_uncertain["exclusion_reasons"] == ["PUBLIC_DATASET_LICENSE_UNKNOWN"], "rereview preserves source license blocking while removing review-derived exclusion")
            rereview_event = service.list_events(public_uncertain["sample_id"])[-1]
            check(rereview_event["event_type"] == "REREVIEW_REQUESTED" and rereview_event["payload"]["previous_whole_image_label"] == "uncertain", "rereview audit preserves the previous label")
            check(rereview_event["payload"]["previous_review_note"] == previous_uncertain_note and rereview_event["payload"]["reason"] == "上次标签点选错误", "rereview audit preserves the previous note and correction reason")
            expect(service.PatchCoreSampleConflictError, lambda: service.request_rereview(public_uncertain["sample_id"], reason="again", actor_id=None, expected_row_version=public_uncertain["row_version"]), "pending sample cannot request rereview again")
            public_uncertain = review(public_uncertain, "good", "training_good")
            check(public_uncertain["status"] == "reviewed" and public_uncertain["whole_image_label"] == "good", "reopened sample accepts a complete corrected review")
            check(public_uncertain["inclusion_status"] == "excluded" and "PUBLIC_DATASET_LICENSE_UNKNOWN" in public_uncertain["exclusion_reasons"], "corrected review still cannot remove the license blocker")
            expect(service.PatchCoreSampleError, lambda: upload(image_bytes(71), "formal.png", source_type="formal_case", source_case_id="CASE_MISSING"), "formal_case source must resolve to an existing traceable case")

            legacy_public_bytes = image_bytes(73)
            legacy_public = upload(legacy_public_bytes, "legacy-public.png", source_type="public_dataset")
            legacy_sha = legacy_public["image_sha256"]
            legacy_quality = json.dumps(legacy_public["quality"], sort_keys=True)
            with database.get_connection() as connection:
                connection.execute(
                    "UPDATE patchcore_samples SET status='excluded', intended_usage='excluded', row_version=row_version+1 WHERE sample_id=?",
                    (legacy_public["sample_id"],),
                )
                connection.execute(
                    "INSERT INTO patchcore_sample_events (event_id, sample_id, event_type, from_status, to_status, actor_id, payload_json, created_at) VALUES (?, ?, 'SAMPLE_EXCLUDED', 'quality_checked', 'excluded', NULL, ?, ?)",
                    ("PCSE_LEGACY_LICENSE_TEST", legacy_public["sample_id"], json.dumps({"reason_codes": ["PUBLIC_DATASET_LICENSE_UNKNOWN"]}), legacy_public["created_at"]),
                )
            restore_dry_run = service.restore_public_license_review_samples()
            check(restore_dry_run["dry_run"] and restore_dry_run["candidate_sample_ids"] == [legacy_public["sample_id"]], "restore defaults to dry-run and lists only safe legacy candidates")
            check(service.get_sample(legacy_public["sample_id"])["status"] == "excluded", "restore dry-run does not write state")
            restored = service.restore_public_license_review_samples(dry_run=False)
            restored_sample = service.get_sample(legacy_public["sample_id"])
            check(restored["restored_sample_ids"] == [legacy_public["sample_id"]], "explicit restore applies to the listed legacy sample")
            check(restored_sample["status"] == "pending_review" and restored_sample["intended_usage"] == "unassigned", "legacy public sample is restored to human review")
            check(restored_sample["inclusion_status"] == "excluded" and restored_sample["exclusion_reasons"] == ["PUBLIC_DATASET_LICENSE_UNKNOWN"], "restore preserves dataset exclusion and license blocker")
            check(restored_sample["image_sha256"] == legacy_sha and json.dumps(restored_sample["quality"], sort_keys=True) == legacy_quality, "restore preserves image hash and quality assessment")
            check(Path(service.SAMPLE_ROOT / legacy_public["sample_id"] / "original.png").read_bytes() == legacy_public_bytes, "restore preserves original image bytes")
            check(service.list_events(legacy_public["sample_id"])[-1]["event_type"] == "SAMPLE_RESTORED_AFTER_ROUTING_FIX", "restore writes an explicit audit event")
            check(service.restore_public_license_review_samples(dry_run=False)["restored_count"] == 0, "restore is idempotent")
            check(samples_before_block < database.fetch_one("SELECT COUNT(*) AS count FROM patchcore_samples")["count"], "subsequent reviewable samples remain independent of the refused technical input")

            no_model_basis = upload(image_bytes(8), "no-model-basis.png")
            expect(service.PatchCoreSampleError, lambda: review(no_model_basis, "good", "training_good", confirmed_not_based_on_model_absence=False), "YOLO no-detection cannot produce good")
            expect(service.PatchCoreSampleError, lambda: review(no_model_basis, "good", "training_good", confirmed_not_based_on_instance_false_positive=False), "instance false_positive cannot produce whole-image good")
            expect(service.PatchCoreSampleError, lambda: review(no_model_basis, "good", "training_good", review_note="短"), "good review note must define review scope")
            good = review(no_model_basis, "good", "training_good")
            check(good["label_scope"] == "whole_image" and good["inclusion_status"] == "eligible", "whole-image manual good enters only a candidate usage")
            expect(service.PatchCoreSampleConflictError, lambda: review(good, "good", "training_good"), "reviewed label cannot be silently changed")

            anomaly_sample = upload(image_bytes(9), "anomaly.png")
            anomaly = review(anomaly_sample, "anomaly", "validation_anomaly", known_anomaly_class=None, anomaly_is_local=None)
            check(anomaly["whole_image_label"] == "anomaly" and anomaly["known_anomaly_class"] is None, "anomaly needs no specific defect class or bbox")
            uncertain_sample = upload(image_bytes(10), "uncertain.png")
            expect(service.PatchCoreSampleError, lambda: review(uncertain_sample, "uncertain", "training_good"), "uncertain cannot use training_good")

            duplicate_payload = image_bytes(11)
            duplicate_a = upload(duplicate_payload, "dup-a.png")
            duplicate_b = upload(duplicate_payload, "dup-b.png")
            duplicate_a = service.get_sample(duplicate_a["sample_id"])
            check(duplicate_a["duplicate_group"] == duplicate_b["duplicate_group"] and duplicate_b["duplicate_sample_ids"], "exact duplicate is reported without deletion")
            with Image.open(io.BytesIO(duplicate_payload)) as image:
                near_array = np.array(image)
            near_array[0, 0, 0] ^= 1
            near_stream = io.BytesIO(); Image.fromarray(near_array).save(near_stream, format="PNG")
            near = upload(near_stream.getvalue(), "dup-near.png")
            check(near["duplicate_group"] == duplicate_b["duplicate_group"], "near duplicate perceptual hash joins the duplicate group")
            reviewed_duplicate = review(duplicate_a, "good", "validation_good")
            duplicate_b = service.get_sample(duplicate_b["sample_id"])
            check(duplicate_b["conflict_status"] == "potential", "pending duplicate is flagged for label consistency review")
            expect(service.PatchCoreSampleConflictError, lambda: review(duplicate_b, "anomaly", "validation_anomaly"), "conflicting duplicate label is rejected and blocks silent freezing")

            test_good_sample = upload(image_bytes(12), "test-good.png")
            test_anomaly_sample = upload(image_bytes(13), "test-anomaly.png")
            test_good = review(test_good_sample, "good", "test_good")
            test_anomaly = review(test_anomaly_sample, "anomaly", "test_anomaly")
            check(test_good["intended_usage"] == "test_good" and test_anomaly["intended_usage"] == "test_anomaly", "intended usage remains separate and label-consistent")

            summary = service.get_summary()
            check(summary["reviewed_good"] >= 3 and summary["reviewed_anomaly"] >= 2 and summary["reviewed_uncertain"] >= 1, "summary counts reviewed labels")
            check(summary["training_good_candidates"] >= 1 and summary["validation_anomaly_candidates"] >= 1, "summary counts usage candidates")
            check(summary["conflict_count"] >= 1 and not any((summary["ready_for_training"], summary["ready_for_threshold_calibration"], summary["ready_for_independent_test"])), "unresolved duplicate conflict independently blocks all readiness states")
            check("达到最低数量只表示可以开始实验" in summary["boundary_statement"], "summary states minimum-count boundary")

            excluded_manual = upload(image_bytes(14), "exclude.png")
            excluded_manual = service.exclude_sample(excluded_manual["sample_id"], reason="采集条件无法追溯", actor_id=None, expected_row_version=excluded_manual["row_version"])
            check(excluded_manual["status"] == "excluded", "pending sample can be explicitly excluded")
            archived = service.archive_sample(excluded_manual["sample_id"], note="归档保留审计", actor_id=None, expected_row_version=excluded_manual["row_version"])
            check(archived["status"] == "archived", "excluded sample can be archived")
            expect(service.PatchCoreSampleConflictError, lambda: service.archive_sample(archived["sample_id"], note="again", actor_id=None, expected_row_version=archived["row_version"]), "archived sample cannot be reactivated or archived twice")

            removable_bytes = image_bytes(74)
            removable = upload(removable_bytes, "remove-one.png")
            removable = service.archive_sample(removable["sample_id"], note="用户逐条移出候选池", actor_id=None, expected_row_version=removable["row_version"])
            check(removable["status"] == "archived" and removable["inclusion_status"] == "excluded", "pending sample can be soft-deleted one at a time")
            check(Path(service.SAMPLE_ROOT / removable["sample_id"] / "original.png").read_bytes() == removable_bytes, "soft delete preserves original image bytes")
            default_pool_ids = {item["sample_id"] for item in service.list_samples(limit=200)["items"]}
            archived_pool_ids = {item["sample_id"] for item in service.list_samples(status="archived", limit=200)["items"]}
            check(removable["sample_id"] not in default_pool_ids and removable["sample_id"] in archived_pool_ids, "default candidate pool hides archived samples while archived filter remains traceable")
            check(service.list_events(removable["sample_id"])[-1]["event_type"] == "SAMPLE_ARCHIVED", "single-sample soft delete writes an archive audit event")

            app = create_app()
            with TestClient(app) as client:
                api_summary = client.get("/api/patchcore-samples/summary")
                check(api_summary.status_code == 200 and api_summary.json()["success"], "summary API uses shared envelope")
                api_list = client.get("/api/patchcore-samples", params={"status": "pending_review"})
                check(api_list.status_code == 200 and "items" in api_list.json()["data"], "list API supports filters")
                api_detail = client.get(f"/api/patchcore-samples/{valid['sample_id']}")
                check(api_detail.status_code == 200 and "image_path" not in api_detail.text, "detail API hides private filesystem path")
                stale = client.post(f"/api/patchcore-samples/{good['sample_id']}/submit-review", json={
                    "whole_image_label": "good", "intended_usage": "training_good", "review_note": "再次审核不允许",
                    "confirmed_manual_whole_image_review": True, "confirmed_not_based_on_model_absence": True,
                    "confirmed_not_based_on_instance_false_positive": True, "expected_row_version": good["row_version"],
                })
                check(stale.status_code == 409, "illegal state transition returns 409")
                api_rereview = client.post(f"/api/patchcore-samples/{test_good['sample_id']}/request-rereview", json={
                    "reason": "API correction test", "actor_id": None, "expected_row_version": test_good["row_version"],
                })
                check(api_rereview.status_code == 200 and api_rereview.json()["data"]["status"] == "pending_review", "rereview API reopens one reviewed sample explicitly")
                api_upload = client.post("/api/patchcore-samples/upload", data={
                    "source_type": "laboratory_capture", "material_type": "steel", "process_type": "polishing",
                    "batch_id": "API-B", "production_line": "LAB", "acquisition_device": "CAM",
                    "camera_position": "TOP", "illumination": "LED", "asset_role": "original_image",
                }, files=[("files", ("api.png", image_bytes(15), "image/png"))])
                check(api_upload.status_code == 200 and api_upload.json()["data"]["count"] == 1, "valid original uploads through multipart API")

            with database.get_connection() as connection:
                after = {
                    "models": connection.execute("SELECT COUNT(*) FROM models").fetchone()[0],
                    "active": connection.execute("SELECT COUNT(*) FROM models WHERE is_active=1").fetchone()[0],
                    "inference": connection.execute("SELECT COUNT(*) FROM inference_records").fetchone()[0],
                    "reviews": connection.execute("SELECT COUNT(*) FROM review_tasks").fetchone()[0],
                    "candidates": connection.execute("SELECT COUNT(*) FROM case_candidates").fetchone()[0],
                    "cases": connection.execute("SELECT COUNT(*) FROM cases").fetchone()[0],
                }
            check(after == baseline, f"sample workflow does not train, activate, infer, or modify review/case records (before={baseline}, after={after})")
            print("PATCHCORE SAMPLE REVIEW V1 CHECK PASSED")
        finally:
            database.DATABASE_PATH = original_db
            service.SAMPLE_ROOT = original_root
            service.load_sample_config = original_config
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
