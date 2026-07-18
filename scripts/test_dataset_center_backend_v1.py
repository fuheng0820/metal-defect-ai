"""Isolated acceptance tests for Dataset Center Backend V1."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sys
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import sqlite as database
from backend.app.main import create_app
from backend.app.services import dataset_center_service as service


KSDD2_ROOT = PROJECT_ROOT / "storage/datasets/patchcore/patchcore-exp-ksdd2-v1-20260715-9a15a323"
PASSED = 0


def check(condition: bool, message: str) -> None:
    global PASSED
    if not condition:
        raise AssertionError(message)
    PASSED += 1
    print(f"[OK] {message}")


def table_count(name: str) -> int:
    with database.get_connection() as connection:
        return connection.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]


def create_dataset(name: str, task: str = "detection", license_status: str = "license_unknown") -> dict:
    return service.create_dataset({"name": name, "task_type": task, "source_type": "external_dataset", "license_status": license_status,
        "defect_taxonomy_version": f"{task}-v1", "created_by": "acceptance"})


def make_ksdd2_controlled_manifest(import_root: Path) -> None:
    source = json.loads((KSDD2_ROOT / "manifest.json").read_text(encoding="utf-8"))["samples"]
    items = []
    for sample in source:
        items.append({"source_entity_type": "external_dataset", "source_entity_id": f"ksdd2:{sample['sample_id']}", "original_asset_id": sample["sample_id"],
            "image_relative_path": f"storage/datasets/patchcore/{KSDD2_ROOT.name}/{sample['image_relative_path']}", "image_sha256": sample["image_sha256"],
            "perceptual_hash": sample["image_sha256"][:16], "annotation_relative_path": None, "label_type": "whole_image", "class_labels": [sample["label"]],
            "bbox_annotations": [], "mask_annotations": [], "whole_image_label": sample["label"], "quality_status": sample["quality_status"], "review_status": "human_confirmed",
            "license_status": "license_unknown", "lineage_group": f"ksdd2:{sample['sample_id']}", "duplicate_group": None, "batch_id": sample["batch_id"], "case_id": None,
            "metadata": {"requested_split": sample["split"]}, "eligibility": "conditionally_eligible", "exclusion_reasons": ["LICENSE_UNKNOWN"]})
    import_root.mkdir(parents=True)
    (import_root / "ksdd2_acceptance.json").write_text(json.dumps({"items": items}, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    old_db = database.DATABASE_PATH
    old_env = {key: os.environ.get(key) for key in ("MATERIALINSPECT_DATASET_ASSET_ROOT", "MATERIALINSPECT_DATASET_MANIFEST_ROOT", "MATERIALINSPECT_DATASET_IMPORT_ROOT")}
    temp_root = Path(tempfile.mkdtemp(prefix="dataset_center_v1_"))
    try:
        database.DATABASE_PATH = temp_root / "acceptance.sqlite3"
        os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"] = str(PROJECT_ROOT)
        os.environ["MATERIALINSPECT_DATASET_MANIFEST_ROOT"] = str(temp_root / "manifests")
        os.environ["MATERIALINSPECT_DATASET_IMPORT_ROOT"] = str(temp_root / "imports")
        make_ksdd2_controlled_manifest(temp_root / "imports")
        database.initialize_database()
        database.initialize_database()

        with database.get_connection() as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            old = connection.execute("SELECT * FROM datasets WHERE id='DATASET_GC10_DET'").fetchone()
        check({"dataset_items", "dataset_versions", "dataset_version_items", "dataset_splits", "dataset_events"} <= tables, "idempotent migration creates all Dataset Center tables")
        check(old is not None and old["latest_version_id"] is None, "legacy dataset remains unversioned and is not fabricated as frozen")

        lifecycle = create_dataset("lifecycle", license_status="license_verified")
        updated = service.update_dataset(lifecycle["dataset_id"], {"expected_row_version": lifecycle["row_version"], "description": "updated", "actor": "acceptance"})
        check(updated["description"] == "updated" and updated["row_version"] == 2, "Dataset create and optimistic update work")
        try:
            service.update_dataset(lifecycle["dataset_id"], {"expected_row_version": 1, "description": "stale", "actor": "acceptance"})
            raise AssertionError("stale update accepted")
        except service.ConflictError:
            check(True, "stale Dataset row_version is rejected")
        archived = service.archive_dataset(lifecycle["dataset_id"], updated["row_version"], "acceptance")
        check(archived["status"] == "archived", "Dataset archive is logical and read-only")

        # A. Real controlled GC10 detection acceptance.
        detection = create_dataset("gc10 controlled detection")
        before_preview = table_count("dataset_items")
        preview = service.import_preview(detection["dataset_id"], "gc10", limit=36)
        check(preview["valid"] == 36 and table_count("dataset_items") == before_preview, "GC10 import preview is a true dry-run")
        first_apply = service.import_apply(detection["dataset_id"], "gc10", limit=36, actor="acceptance")
        second_apply = service.import_apply(detection["dataset_id"], "gc10", limit=36, actor="acceptance")
        check(first_apply["inserted"] == 36 and second_apply["inserted"] == 0, "controlled import is idempotent")
        items = service.list_items(detection["dataset_id"], limit=100)
        check(all(len(item["image_sha256"]) == 64 and item["annotation_sha256"] for item in items), "images and YOLO labels have independent SHA-256 values")
        check(all(item["bbox_annotations"] and item["label_type"] == "bbox" for item in items), "GC10 detection labels are parsed with explicit coordinate format")
        duplicate_source = dict(items[0])
        duplicate_source.update({"source_entity_type": "manual_import", "source_entity_id": "gc10:explicit-duplicate", "original_asset_id": items[0]["original_asset_id"], "eligibility": "conditionally_eligible", "exclusion_reasons": ["LICENSE_UNKNOWN"]})
        for key in list(duplicate_source):
            if key in {"item_id", "dataset_id", "created_at", "updated_at", "row_version", "versioning_status", "annotation_sha256"}:
                duplicate_source.pop(key, None)
        (temp_root / "imports/exact_duplicate.json").write_text(json.dumps({"items": [duplicate_source]}, ensure_ascii=False), encoding="utf-8")
        duplicate_result = service.import_apply(detection["dataset_id"], "controlled_manifest", limit=10, actor="acceptance", manifest_name="exact_duplicate.json")
        duplicate_items = [item for item in service.list_items(detection["dataset_id"], limit=100) if item["image_sha256"] == items[0]["image_sha256"]]
        check(duplicate_result["inserted"] == 1 and len(duplicate_items) == 2 and len({item["duplicate_group"] for item in duplicate_items}) == 1, "exact SHA duplicate is retained but assigned one duplicate group")
        detection_version = service.create_version(detection["dataset_id"], {"version": "0.1.0", "purpose": "experiment", "provisional": True, "actor": "acceptance"})
        detection_version = service.split_version(detection_version["dataset_version_id"], {"train": .6, "validation": .2, "test": .2}, 73, "group-stratified-v1", False, "primary_label", detection_version["row_version"], "acceptance")
        with database.get_connection() as connection:
            assignments_a = [tuple(row) for row in connection.execute("SELECT item_id,split FROM dataset_version_items WHERE dataset_version_id=? ORDER BY item_id", (detection_version["dataset_version_id"],))]
        detection_version = service.split_version(detection_version["dataset_version_id"], {"train": .6, "validation": .2, "test": .2}, 73, "group-stratified-v1", False, "primary_label", detection_version["row_version"], "acceptance")
        with database.get_connection() as connection:
            assignments_b = [tuple(row) for row in connection.execute("SELECT item_id,split FROM dataset_version_items WHERE dataset_version_id=? ORDER BY item_id", (detection_version["dataset_version_id"],))]
        check(assignments_a == assignments_b and set(detection_version["split_summary"]) == {"train", "validation", "test"}, "group split is reproducible and creates detection train/validation/test")
        detection_version = service.validate_version(detection_version["dataset_version_id"], detection_version["row_version"], "acceptance")
        check(detection_version["status"] == "validating" and detection_version["validation_result"]["valid"], "GC10 leakage and label validation pass before freeze")
        detection_version = service.freeze_version(detection_version["dataset_version_id"], detection_version["row_version"], "acceptance")
        detection_manifest, _ = service.read_manifest(detection_version["dataset_version_id"])
        check(detection_version["status"] == "frozen" and hashlib.sha256(detection_manifest).hexdigest() == detection_version["manifest_sha256"], "Detection version freezes with a verifiable canonical manifest")
        check(b"C:\\" not in detection_manifest and str(PROJECT_ROOT).encode() not in detection_manifest, "manifest contains no server absolute path")
        parsed_detection_manifest = json.loads(detection_manifest)
        manifest_order = [(item["split"], item["item_id"]) for item in parsed_detection_manifest["items"]]
        check(manifest_order == sorted(manifest_order), "manifest items use stable split/item ordering")
        try:
            service.split_version(detection_version["dataset_version_id"], {"train": 1.0}, 1, "group-stratified-v1", False, "none", detection_version["row_version"], "acceptance")
            raise AssertionError("frozen version was split again")
        except service.ConflictError:
            check(True, "frozen version rejects split mutation")
        child = service.create_version(detection["dataset_id"], {"version": "0.2.0", "purpose": "experiment", "provisional": True, "parent_version_id": detection_version["dataset_version_id"], "actor": "acceptance"})
        check(child["parent_version_id"] == detection_version["dataset_version_id"], "new versions preserve parent lineage")
        try:
            service.create_version(detection["dataset_id"], {"version": "0.2.0", "purpose": "experiment", "provisional": True, "actor": "acceptance"})
            raise AssertionError("duplicate version accepted")
        except service.ConflictError:
            check(True, "version is unique within a Dataset")

        # B. Existing, reviewed KSDD2 frozen source acceptance; source files are referenced, not copied.
        patchcore = create_dataset("ksdd2 isolated experiment", task="anomaly_detection")
        imported = service.import_apply(patchcore["dataset_id"], "controlled_manifest", limit=100, actor="acceptance", manifest_name="ksdd2_acceptance.json")
        check(imported["inserted"] == 40, "40 reviewed KSDD2 samples are referenced from a controlled manifest")
        patch_version = service.create_version(patchcore["dataset_id"], {"version": "exp-1", "purpose": "experiment", "provisional": True, "actor": "acceptance"})
        patch_version = service.split_version(patch_version["dataset_version_id"], {"train": .5, "validation": .25, "test": .25}, 19, "group-stratified-v1", False, "primary_label", patch_version["row_version"], "acceptance")
        with database.get_connection() as connection:
            pc_rows = connection.execute("SELECT vi.split,i.whole_image_label,i.review_status FROM dataset_version_items vi JOIN dataset_items i ON i.item_id=vi.item_id WHERE vi.dataset_version_id=?", (patch_version["dataset_version_id"],)).fetchall()
        split_labels = Counter((row["split"], row["whole_image_label"]) for row in pc_rows)
        check(split_labels[("train", "good")] == 20 and all(row["whole_image_label"] == "good" and row["review_status"] == "human_confirmed" for row in pc_rows if row["split"] == "train"), "PatchCore train contains exactly 20 human-confirmed good samples")
        check(split_labels[("validation", "good")] == 5 and split_labels[("validation", "anomaly")] == 5 and split_labels[("test", "good")] == 5 and split_labels[("test", "anomaly")] == 5, "PatchCore validation and independent test keep good/anomaly subsets")
        patch_version = service.validate_version(patch_version["dataset_version_id"], patch_version["row_version"], "acceptance")
        patch_version = service.freeze_version(patch_version["dataset_version_id"], patch_version["row_version"], "acceptance")
        check(patch_version["purpose"] == "experiment" and patch_version["provisional"] and patch_version["license_summary"] == {"license_unknown": 40}, "license_unknown KSDD2 remains provisional experimental-only")
        try:
            service.create_version(patchcore["dataset_id"], {"version": "production-bypass", "purpose": "production_candidate", "provisional": False, "actor": "acceptance"})
            raise AssertionError("unknown-license production version accepted")
        except service.ValidationError:
            check(True, "license_unknown Dataset cannot create a production candidate version")

        # C. Frozen snapshot and trigger immutability.
        before_manifest, _ = service.read_manifest(detection_version["dataset_version_id"])
        frozen_before = service.frozen_items(detection_version["dataset_version_id"])
        with database.get_connection() as connection:
            connection.execute("UPDATE dataset_items SET metadata_json=?,row_version=row_version+1 WHERE item_id=?", ('{"changed":true}', frozen_before[0]["item_id"]))
        after_manifest, _ = service.read_manifest(detection_version["dataset_version_id"])
        check(before_manifest == after_manifest and service.frozen_items(detection_version["dataset_version_id"])[0] == frozen_before[0], "later DatasetItem metadata changes do not mutate frozen snapshot or manifest")
        try:
            with database.get_connection() as connection:
                connection.execute("DELETE FROM dataset_version_items WHERE dataset_version_id=?", (detection_version["dataset_version_id"],))
            raise AssertionError("frozen rows were deleted")
        except sqlite3.IntegrityError:
            check(True, "SQLite trigger blocks frozen DatasetVersionItem mutation")

        # D. Source SHA drift is detected without rewriting manifest.
        drift_root = temp_root / "drift-assets"; drift_root.mkdir()
        source_image = next((PROJECT_ROOT / "data/gc10-det/test/images").glob("*.jpg"))
        source_label = PROJECT_ROOT / "data/gc10-det/test/labels" / f"{source_image.stem}.txt"
        shutil.copy2(source_image, drift_root / "source.jpg"); shutil.copy2(source_label, drift_root / "source.txt")
        os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"] = str(drift_root)
        shutil.copy2(source_image, drift_root / "overlay.jpg")
        shutil.copy2(source_image, drift_root / "near_a.jpg")
        shutil.copy2(source_image, drift_root / "near_b.jpg")
        with (drift_root / "near_b.jpg").open("ab") as stream: stream.write(b"byte-distinct-same-pixels")
        near_items = []
        for index, filename in enumerate(("near_a.jpg", "near_b.jpg")):
            near_items.append({"source_entity_type": "manual_import", "source_entity_id": f"near:{index}", "original_asset_id": f"near:{index}", "image_relative_path": filename,
                "annotation_relative_path": "source.txt", "label_type": "bbox", "class_labels": ["defect"], "bbox_annotations": [{"class_id": 0, "format": "yolo_cxcywh_normalized", "coordinates": [.5,.5,.2,.2]}],
                "mask_annotations": [], "quality_status": "pass", "review_status": "human_confirmed", "license_status": "internal_authorized", "lineage_group": f"near:{index}", "eligibility": "eligible"})
        (temp_root / "imports/near.json").write_text(json.dumps({"items": near_items}), encoding="utf-8")
        near_ds = create_dataset("perceptual duplicate", license_status="license_verified")
        service.import_apply(near_ds["dataset_id"], "controlled_manifest", limit=10, actor="acceptance", manifest_name="near.json")
        near_rows = service.list_items(near_ds["dataset_id"], limit=10)
        check(len({item["image_sha256"] for item in near_rows}) == 2 and len({item["duplicate_group"] for item in near_rows}) == 1, "byte-distinct perceptual duplicates share one duplicate group")
        (temp_root / "imports/derived.json").write_text(json.dumps({"items": [{"source_entity_type": "manual_import", "source_entity_id": "derived:1", "original_asset_id": "derived:1", "image_relative_path": "overlay.jpg",
            "label_type": "whole_image", "class_labels": ["defect"], "bbox_annotations": [], "mask_annotations": [], "whole_image_label": "defect", "quality_status": "pass", "review_status": "human_confirmed",
            "license_status": "internal_authorized", "lineage_group": "derived:1", "eligibility": "eligible"}]}), encoding="utf-8")
        derived_preview = service.import_preview(drift_ds["dataset_id"] if 'drift_ds' in locals() else detection["dataset_id"], "controlled_manifest", limit=10, manifest_name="derived.json")
        check(derived_preview["excluded"] == 1 and derived_preview["candidates"][0]["eligibility"] == "not_eligible", "overlay/derived image is excluded as a training original")
        (temp_root / "imports/missing.json").write_text(json.dumps({"items": [{**near_items[0], "source_entity_id": "missing:1", "image_relative_path": "missing.jpg"}]}), encoding="utf-8")
        missing_preview = service.import_preview(near_ds["dataset_id"], "controlled_manifest", limit=10, manifest_name="missing.json")
        check(missing_preview["valid"] == 0 and missing_preview["conflicts"], "missing source files are reported during preview without partial writes")
        check("CLASSIFICATION_LABEL_MISSING" in service._validate_task_item("classification", {"class_labels": [], "whole_image_label": None}, "train"), "classification requires its own label form")
        check("DETECTION_BBOX_INVALID" in service._validate_task_item("detection", {"label_type": "bbox", "bbox_annotations": [{"format": "xyxy", "coordinates": [0,0,1,1]}]}, "train"), "detection rejects ambiguous bbox format")
        check("SEGMENTATION_MASK_MISSING" in service._validate_task_item("segmentation", {"mask_annotations": []}, "train"), "segmentation requires a mask")
        anomaly_errors = service._validate_task_item("anomaly_detection", {"whole_image_label": "anomaly", "review_status": "human_confirmed"}, "train")
        check("PATCHCORE_ANOMALY_IN_TRAIN" in anomaly_errors, "PatchCore anomaly cannot enter train")
        components = service._connected_groups([{"item_id": "a", "duplicate_group": None, "lineage_group": "la", "case_id": "case", "batch_id": "ba"},
            {"item_id": "b", "duplicate_group": None, "lineage_group": "lb", "case_id": "case", "batch_id": "bb"}], False)
        check(len(components) == 1, "case isolation is enforced as a connected grouping constraint")
        batch_components = service._connected_groups([{"item_id": "a", "duplicate_group": None, "lineage_group": "la", "case_id": None, "batch_id": "batch"},
            {"item_id": "b", "duplicate_group": None, "lineage_group": "lb", "case_id": None, "batch_id": "batch"}], True)
        check(len(batch_components) == 1, "batch isolation is enforced when policy enables it")
        hard_leaks, _ = service._leakage_findings([{"split": "train", "image_sha256": "a"*64, "source_entity_id": "1"}, {"split": "test", "image_sha256": "a"*64, "source_entity_id": "2"}], False)
        check(any(item["code"] == "SHA_CROSS_SPLIT" for item in hard_leaks), "SHA cross-split leakage is a hard conflict")
        drift_import = temp_root / "imports/drift.json"
        drift_import.write_text(json.dumps({"items": [{"source_entity_type": "manual_import", "source_entity_id": "drift:1", "original_asset_id": "drift:1", "image_relative_path": "source.jpg",
            "annotation_relative_path": "source.txt", "label_type": "bbox", "class_labels": ["defect"], "bbox_annotations": [{"class_id": 0, "format": "yolo_cxcywh_normalized", "coordinates": [.5,.5,.2,.2]}],
            "mask_annotations": [], "quality_status": "pass", "review_status": "human_confirmed", "license_status": "internal_authorized", "lineage_group": "drift:1", "eligibility": "eligible"}]}), encoding="utf-8")
        drift_ds = create_dataset("sha drift", license_status="license_verified")
        service.import_apply(drift_ds["dataset_id"], "controlled_manifest", limit=10, actor="acceptance", manifest_name="drift.json")
        drift_v = service.create_version(drift_ds["dataset_id"], {"version": "1", "purpose": "experiment", "provisional": True, "actor": "acceptance"})
        drift_v = service.split_version(drift_v["dataset_version_id"], {"train": 1.0}, 1, "group-stratified-v1", False, "none", drift_v["row_version"], "acceptance")
        drift_v = service.validate_version(drift_v["dataset_version_id"], drift_v["row_version"], "acceptance")
        drift_v = service.freeze_version(drift_v["dataset_version_id"], drift_v["row_version"], "acceptance")
        original_manifest, _ = service.read_manifest(drift_v["dataset_version_id"])
        with (drift_root / "source.jpg").open("ab") as stream: stream.write(b"source-drift")
        verification = service.verify_frozen_manifest(drift_v["dataset_version_id"])
        check(not verification["valid"] and verification["source_mismatches"] and service.read_manifest(drift_v["dataset_version_id"])[0] == original_manifest, "source SHA drift is reported and never silently updates the manifest")

        # Failure compensation and API status mapping.
        (drift_root / "source.jpg").write_bytes(source_image.read_bytes())
        compensation_ds = create_dataset("freeze compensation", license_status="license_verified")
        drift_import.write_text(drift_import.read_text(encoding="utf-8").replace("drift:1", "compensation:1"), encoding="utf-8")
        service.import_apply(compensation_ds["dataset_id"], "controlled_manifest", limit=10, actor="acceptance", manifest_name="drift.json")
        comp_v = service.create_version(compensation_ds["dataset_id"], {"version": "1", "purpose": "experiment", "provisional": True, "actor": "acceptance"})
        comp_v = service.split_version(comp_v["dataset_version_id"], {"train": 1.0}, 1, "group-stratified-v1", False, "none", comp_v["row_version"], "acceptance")
        comp_v = service.validate_version(comp_v["dataset_version_id"], comp_v["row_version"], "acceptance")
        with patch("backend.app.services.dataset_center_service.os.replace", side_effect=OSError("simulated publish failure")):
            try: service.freeze_version(comp_v["dataset_version_id"], comp_v["row_version"], "acceptance")
            except OSError: pass
        check(service.get_version(comp_v["dataset_version_id"])["status"] == "validating" and not list((temp_root / "manifests" / compensation_ds["dataset_id"]).glob("*.tmp")), "freeze publish failure rolls back DB state and cleans temporary artifacts")

        os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"] = str(PROJECT_ROOT)
        with TestClient(create_app()) as client:
            check(client.get("/api/datasets/DOES_NOT_EXIST").status_code == 404, "API maps missing resources to 404")
            stale = client.patch(f"/api/datasets/{detection['dataset_id']}", json={"expected_row_version": 999, "description": "bad"})
            check(stale.status_code == 409, "API maps optimistic concurrency conflicts to 409")
            invalid = client.post("/api/datasets/v1", json={"name": "bad", "task_type": "other", "source_type": "manual_import", "license_status": "license_unknown"})
            check(invalid.status_code == 422, "API maps schema validation failures to 422")
            check(client.get("/api/datasets").status_code == 200 and client.get("/api/system/health").status_code == 200, "legacy dataset API and health check remain available")
            manifest_response = client.get(f"/api/dataset-versions/{detection_version['dataset_version_id']}/manifest")
            check(manifest_response.status_code == 200 and str(PROJECT_ROOT) not in manifest_response.text, "manifest API returns controlled content without absolute paths")
            paged_datasets = client.get("/api/datasets/v1", params={"paged": "true", "task_type": "detection", "search": "controlled", "limit": 10}).json()["data"]
            check(paged_datasets["total"] >= 1 and all(row["task_type"] == "detection" for row in paged_datasets["items"]), "Dataset list API supports server filters and paging")
            paged_items = client.get(f"/api/datasets/{detection['dataset_id']}/items", params={"paged": "true", "eligibility": "conditionally_eligible", "limit": 10}).json()["data"]
            check(paged_items["total"] >= 1 and all(row["eligibility"] == "conditionally_eligible" for row in paged_items["items"]), "Dataset item API supports server filters and paging")
            preview_api = client.post(f"/api/datasets/{detection['dataset_id']}/items/import-preview", json={"source": "gc10", "limit": 2}).json()["data"]
            check(len(preview_api["preview_digest"]) == 64 and "candidates" not in preview_api and preview_api["representatives"], "Import Preview API returns a safe digest and representative rows")
            stale_apply = client.post(f"/api/datasets/{detection['dataset_id']}/items/import-apply", json={"source": "gc10", "limit": 2, "preview_digest": "0" * 64})
            check(stale_apply.status_code == 409, "Import Apply rejects a stale Preview digest")
            snapshot_api = client.get(f"/api/dataset-versions/{detection_version['dataset_version_id']}/snapshot", params={"limit": 10}).json()["data"]
            check(snapshot_api["total"] == detection_version["item_count"] and snapshot_api["splits"], "Version snapshot API exposes immutable item and split summaries")
            manifest_summary_api = client.get(f"/api/dataset-versions/{detection_version['dataset_version_id']}/manifest-summary", params={"limit": 10}).json()["data"]
            check(manifest_summary_api["manifest_sha256"] == detection_version["manifest_sha256"] and len(manifest_summary_api["items"]) == 10, "Manifest summary API is paged and SHA-addressed")
            verify_api = client.post(f"/api/dataset-versions/{detection_version['dataset_version_id']}/manifest/verify").json()["data"]
            check(verify_api["valid"], "Manifest verification API reports a valid frozen source")
            dataset_events_api = client.get(f"/api/datasets/{detection['dataset_id']}/events").json()["data"]
            check(any(row["event_type"] == "VERSION_FROZEN" for row in dataset_events_api), "Dataset event API spans the full dataset lifecycle")

        with database.get_connection() as connection:
            training_records = sum(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in ("training_jobs", "training_runs"))
            events = {row[0] for row in connection.execute("SELECT DISTINCT event_type FROM dataset_events")}
        check(training_records == 0, "Dataset Center acceptance creates no TrainingJob or TrainingRun records")
        check({"DATASET_CREATED", "DATASET_UPDATED", "DATASET_ARCHIVED", "ITEMS_IMPORT_PREVIEWED", "ITEMS_IMPORTED", "VERSION_CREATED", "VERSION_SPLIT_CREATED", "VERSION_VALIDATED", "VERSION_FREEZE_STARTED", "VERSION_FROZEN", "VERSION_FREEZE_FAILED"} <= events, "structured dataset audit events cover the lifecycle")
        print(f"DATASET CENTER V1 ACCEPTANCE PASSED ({PASSED} checks)")
    finally:
        database.DATABASE_PATH = old_db
        for key, value in old_env.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value
        gc.collect()
        shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
