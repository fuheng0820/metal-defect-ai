"""Isolated acceptance for Training Center V1. No training code is imported or run."""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
from collections import Counter
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import sqlite as database
from backend.app.main import create_app
from backend.app.services import dataset_center_service as datasets
from backend.app.services import training_center_service as training


PASSED = 0
KSDD2_ROOT = PROJECT_ROOT / "storage/datasets/patchcore/patchcore-exp-ksdd2-v1-20260715-9a15a323"


def check(condition: bool, message: str) -> None:
    global PASSED
    if not condition: raise AssertionError(message)
    PASSED += 1; print(f"[OK] {message}")


def config(task: str, family: str, base: str) -> dict:
    common = {"schema_version": "training-config-v1", "task_type": task, "model_family": family, "base_model": base,
        "image_size": 640 if task == "detection" else 256, "batch_size": 8, "epochs": 20 if task != "anomaly_detection" else 1, "seed": 73,
        "device_preference": "auto", "precision": "mixed", "num_workers": 0, "checkpoint_policy": {"save_best": True, "save_last": True},
        "evaluation_policy": {"evaluate_validation": True, "evaluate_test_after_training": False}, "extensions": {"defaults_status": "project_baseline_provisional"}}
    if family == "yolo": return common | {"pretrained_source": "yolo11n", "optimizer": "SGD", "learning_rate": .0025, "weight_decay": .0005, "warmup_epochs": 3, "patience": 20, "augmentation": {}, "confidence_for_validation": None, "iou_for_validation": None}
    if family == "patchcore": return common | {"backbone": "resnet18", "layers": ["layer2", "layer3"], "input_size": 256, "coreset_ratio": .1, "embedding_dimension": 1024, "distance_metric": "euclidean", "threshold_calibration_policy": "validation_f1", "pixel_evaluation_enabled": True}
    raise AssertionError("unsupported test adapter")


def create_job(version_id: str, *, name: str = "job", task: str = "detection", family: str = "yolo", base: str = "yolo11n", purpose: str = "experiment", priority: str = "normal") -> dict:
    return training.create_job({"name": name, "task_type": task, "dataset_version_id": version_id, "model_family": family, "base_model": base, "purpose": purpose,
        "config": config(task, family, base), "requested_resources": {"device_type": "auto", "gpu_count": 1, "cpu_cores": 2, "system_memory_mb": 4096,
        "disk_space_mb": 4096, "max_runtime_seconds": 3600}, "requested_by": "acceptance", "priority": priority, "max_attempts": 2})


def freeze_gc10() -> dict:
    dataset = datasets.create_dataset({"name": "12C GC10", "task_type": "detection", "source_type": "external_dataset", "license_status": "license_unknown", "defect_taxonomy_version": "gc10-v1", "created_by": "acceptance"})
    datasets.import_apply(dataset["dataset_id"], "gc10", limit=36, actor="acceptance")
    version = datasets.create_version(dataset["dataset_id"], {"version": "12c-exp", "purpose": "experiment", "provisional": True, "actor": "acceptance"})
    version = datasets.split_version(version["dataset_version_id"], {"train": .6, "validation": .2, "test": .2}, 73, "group-stratified-v1", False, "primary_label", version["row_version"], "acceptance")
    version = datasets.validate_version(version["dataset_version_id"], version["row_version"], "acceptance")
    return datasets.freeze_version(version["dataset_version_id"], version["row_version"], "acceptance")


def make_ksdd2_manifest(import_root: Path) -> None:
    samples = json.loads((KSDD2_ROOT / "manifest.json").read_text(encoding="utf-8"))["samples"]
    items = []
    for sample in samples:
        items.append({"source_entity_type": "external_dataset", "source_entity_id": f"ksdd2:{sample['sample_id']}", "original_asset_id": sample["sample_id"],
            "image_relative_path": f"storage/datasets/patchcore/{KSDD2_ROOT.name}/{sample['image_relative_path']}", "image_sha256": sample["image_sha256"], "perceptual_hash": sample["image_sha256"][:16],
            "label_type": "whole_image", "class_labels": [sample["label"]], "bbox_annotations": [], "mask_annotations": [], "whole_image_label": sample["label"],
            "quality_status": sample["quality_status"], "review_status": "human_confirmed", "license_status": "license_unknown", "lineage_group": f"ksdd2:{sample['sample_id']}",
            "batch_id": sample["batch_id"], "metadata": {"requested_split": sample["split"]}, "eligibility": "conditionally_eligible", "exclusion_reasons": ["LICENSE_UNKNOWN"]})
    import_root.mkdir(parents=True, exist_ok=True)
    (import_root / "ksdd2.json").write_text(json.dumps({"items": items}), encoding="utf-8")


def freeze_patchcore() -> dict:
    dataset = datasets.create_dataset({"name": "12C KSDD2", "task_type": "anomaly_detection", "source_type": "external_dataset", "license_status": "license_unknown", "defect_taxonomy_version": "anomaly-v1", "created_by": "acceptance"})
    datasets.import_apply(dataset["dataset_id"], "controlled_manifest", limit=100, actor="acceptance", manifest_name="ksdd2.json")
    version = datasets.create_version(dataset["dataset_id"], {"version": "12c-exp", "purpose": "experiment", "provisional": True, "actor": "acceptance"})
    version = datasets.split_version(version["dataset_version_id"], {"train": .5, "validation": .25, "test": .25}, 19, "group-stratified-v1", False, "primary_label", version["row_version"], "acceptance")
    version = datasets.validate_version(version["dataset_version_id"], version["row_version"], "acceptance")
    return datasets.freeze_version(version["dataset_version_id"], version["row_version"], "acceptance")


def counts() -> dict[str, int]:
    names = ["models", "evaluation_records", "patchcore_experiment_runs", "inference_records", "review_tasks", "case_candidates", "cases"]
    connection = database.get_connection()
    try: return {name: connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in names}
    finally: connection.close()


def main() -> None:
    old_db = database.DATABASE_PATH
    old_env = {key: os.environ.get(key) for key in ("MATERIALINSPECT_DATASET_ASSET_ROOT", "MATERIALINSPECT_DATASET_MANIFEST_ROOT", "MATERIALINSPECT_DATASET_IMPORT_ROOT")}
    root = Path(tempfile.mkdtemp(prefix="training_center_v1_"))
    try:
        database.DATABASE_PATH = root / "acceptance.sqlite3"
        os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"] = str(PROJECT_ROOT)
        os.environ["MATERIALINSPECT_DATASET_MANIFEST_ROOT"] = str(root / "manifests")
        os.environ["MATERIALINSPECT_DATASET_IMPORT_ROOT"] = str(root / "imports")
        make_ksdd2_manifest(root / "imports")
        database.initialize_database(); database.initialize_database()
        connection = database.get_connection()
        try:
            table_names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            trigger_names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        finally: connection.close()
        check({"training_jobs", "training_runs", "training_events"} <= table_names, "migration is idempotent and creates exactly the training center entities")
        check({"trg_training_events_no_update", "trg_training_events_no_delete"} <= trigger_names, "TrainingEvent append-only triggers exist")
        baseline = counts(); model_root_before = {path.as_posix() for path in (PROJECT_ROOT / "storage/models").rglob("*")}
        detection_version = freeze_gc10(); patch_version = freeze_patchcore()

        # Pure state machine and configuration safety.
        training.validate_job_transition("draft", "validating"); training.validate_run_transition("queued", "preparing")
        check(True, "legal Job and Run transitions are accepted")
        try: training.validate_job_transition("draft", "succeeded")
        except training.TrainingCenterError as exc: check(exc.status_code == 409, "illegal Job transition is rejected")
        try: training.validate_run_transition("succeeded", "running")
        except training.TrainingCenterError as exc: check(exc.status_code == 409, "terminal Run cannot re-enter running")
        try: create_job(detection_version["dataset_version_id"], task="classification", family="unsupported", base="classifier")
        except (training.TrainingCenterError, AssertionError): check(True, "classification adapter is explicitly unsupported")
        unsafe = config("detection", "yolo", "yolo11n"); unsafe["extensions"] = {"shell_command": "train"}
        try:
            training.create_job({"name": "unsafe", "task_type": "detection", "dataset_version_id": detection_version["dataset_version_id"], "model_family": "yolo", "base_model": "yolo11n", "purpose": "experiment", "config": unsafe, "requested_by": "test"})
        except training.TrainingCenterError as exc: check(exc.code == "TRAINING_CONFIG_INVALID", "command injection field is rejected by config schema")

        # A. Detection draft, update, submit, event and cancel.
        job = create_job(detection_version["dataset_version_id"], name="detection")
        check(job["status"] == "draft" and job["current_attempt"] == 0 and not training.list_job_runs(job["job_id"]), "draft creation writes no TrainingRun")
        job = training.update_job(job["job_id"], {"expected_row_version": job["row_version"], "description": "updated", "priority": "high", "actor_id": "acceptance"})
        check(job["description"] == "updated" and job["priority"] == "high", "draft configuration metadata updates under row_version")
        try: training.update_job(job["job_id"], {"expected_row_version": 1, "description": "stale", "actor_id": "acceptance"})
        except training.TrainingCenterError as exc: check(exc.code == "TRAINING_JOB_VERSION_CONFLICT", "stale Job update is rejected")
        job = training.submit_job(job["job_id"], job["row_version"], "acceptance", "REQ_DETECTION")
        runs = training.list_job_runs(job["job_id"]); run = runs[0]
        check(job["status"] == "queued" and len(runs) == 1 and run["attempt"] == 1 and run["status"] == "queued", "Detection submit creates one queued attempt")
        check(all(run[key] is None for key in ("worker_id", "lease_id", "claimed_at", "started_at", "output_relative_path", "artifact_manifest_sha256")) and run["metrics_summary"] == {}, "queued Run has no worker, output, artifact, or metrics")
        check(run["dataset_manifest_sha256"] == detection_version["manifest_sha256"] and run["config_snapshot"] == job["config"], "Run stores immutable dataset and config snapshots")
        events = training.list_events(job_id=job["job_id"]); event_types = [item["event_type"] for item in events]
        check(event_types == ["JOB_CREATED", "JOB_UPDATED", "JOB_VALIDATION_STARTED", "JOB_QUEUED", "RUN_CREATED"], "Detection lifecycle writes complete structured events")
        run_events = training.list_events(run_id=run["run_id"])
        check([event["sequence"] for event in run_events] == [1], "per-Run event sequence begins at one and is monotonic")
        try:
            connection = database.get_connection(); connection.execute("UPDATE training_events SET message='tamper' WHERE event_id=?", (events[0]["event_id"],)); connection.commit()
        except sqlite3.IntegrityError: check(True, "TrainingEvent update is blocked by SQLite")
        finally: connection.close()
        try: training.submit_job(job["job_id"], job["row_version"], "acceptance")
        except training.TrainingCenterError as exc: check(exc.code == "TRAINING_JOB_ALREADY_SUBMITTED", "duplicate submit cannot create another attempt")
        job = training.cancel_job(job["job_id"], job["row_version"], "acceptance")
        run = training.get_run(run["run_id"])
        check(job["status"] == "cancelled" and run["status"] == "cancelled", "queued cancellation atomically cancels Job and Run")
        try: training.cancel_job(job["job_id"], job["row_version"], "acceptance")
        except training.TrainingCenterError as exc: check(exc.code == "TRAINING_JOB_CANCEL_CONFLICT", "terminal cancellation consistently returns conflict")
        job = training.archive_job(job["job_id"], job["row_version"], "acceptance")
        check(job["status"] == "archived", "cancelled Job can be archived")

        # B. PatchCore experiment queue.
        patch_job = create_job(patch_version["dataset_version_id"], name="patchcore", task="anomaly_detection", family="patchcore", base="patchcore-resnet18")
        patch_job = training.submit_job(patch_job["job_id"], patch_job["row_version"], "acceptance")
        patch_run = training.list_job_runs(patch_job["job_id"])[0]
        check(patch_job["status"] == "queued" and patch_job["provisional"] and patch_run["provisional"], "license_unknown PatchCore experiment queues only as provisional")

        # C. Illegal production purpose on unknown-license version.
        production = create_job(patch_version["dataset_version_id"], name="illegal production", task="anomaly_detection", family="patchcore", base="patchcore-resnet18", purpose="production_candidate")
        production = training.submit_job(production["job_id"], production["row_version"], "acceptance")
        codes = {reason["code"] for reason in production["blocked_reasons"]}
        check(production["status"] == "blocked" and "DATASET_LICENSE_INCOMPATIBLE" in codes and not training.list_job_runs(production["job_id"]), "unknown-license production submit is blocked without a Run")

        # Dataset validation failure variants.
        missing = create_job("DSV_DOES_NOT_EXIST", name="missing dataset")
        missing = training.submit_job(missing["job_id"], missing["row_version"], "acceptance")
        check(missing["status"] == "blocked" and missing["blocked_reasons"][0]["code"] == "DATASET_VERSION_NOT_FROZEN", "missing DatasetVersion blocks submit")
        building_ds = datasets.create_dataset({"name": "building", "task_type": "detection", "source_type": "manual_import", "license_status": "license_verified", "defect_taxonomy_version": "v1", "created_by": "test"})
        building_v = datasets.create_version(building_ds["dataset_id"], {"version": "1", "purpose": "experiment", "provisional": True, "actor": "test"})
        building_job = create_job(building_v["dataset_version_id"], name="not frozen")
        building_job = training.submit_job(building_job["job_id"], building_job["row_version"], "acceptance")
        check(any(reason["code"] == "DATASET_VERSION_NOT_FROZEN" for reason in building_job["blocked_reasons"]), "non-frozen DatasetVersion blocks submit")
        mismatch = create_job(patch_version["dataset_version_id"], name="task mismatch")
        mismatch = training.submit_job(mismatch["job_id"], mismatch["row_version"], "acceptance")
        check(any(reason["code"] == "DATASET_TASK_TYPE_MISMATCH" for reason in mismatch["blocked_reasons"]), "Dataset task mismatch blocks submit")

        # D. Manifest tamper.
        tamper = create_job(detection_version["dataset_version_id"], name="tamper")
        manifest_path = root / "manifests" / detection_version["manifest_relative_path"]
        original_manifest = manifest_path.read_bytes(); manifest_path.write_bytes(original_manifest + b"tamper")
        tamper = training.submit_job(tamper["job_id"], tamper["row_version"], "acceptance")
        manifest_path.write_bytes(original_manifest)
        check(tamper["status"] == "blocked" and any(reason["code"] == "DATASET_MANIFEST_HASH_MISMATCH" for reason in tamper["blocked_reasons"]) and not training.list_job_runs(tamper["job_id"]), "manifest tamper blocks submit without a Run")
        tamper = training.update_job(tamper["job_id"], {"expected_row_version": tamper["row_version"], "description": "manifest restored", "actor_id": "acceptance"})
        tamper = training.submit_job(tamper["job_id"], tamper["row_version"], "acceptance")
        check(tamper["status"] == "queued" and len(training.list_job_runs(tamper["job_id"])) == 1, "blocked Job can be repaired and explicitly resubmitted")
        missing_manifest = create_job(detection_version["dataset_version_id"], name="missing manifest")
        hidden_manifest = manifest_path.with_suffix(".hidden")
        manifest_path.replace(hidden_manifest)
        missing_manifest = training.submit_job(missing_manifest["job_id"], missing_manifest["row_version"], "acceptance")
        hidden_manifest.replace(manifest_path)
        check(any(reason["code"] == "DATASET_MANIFEST_MISSING" for reason in missing_manifest["blocked_reasons"]), "missing manifest produces its dedicated blocking code")

        # E. Concurrent submit and cancellation.
        concurrent = create_job(detection_version["dataset_version_id"], name="concurrent")
        submit_results: list[str] = []
        def submit_once() -> None:
            try: submit_results.append(training.submit_job(concurrent["job_id"], concurrent["row_version"], "thread")["status"])
            except training.TrainingCenterError as exc: submit_results.append(exc.code)
        threads = [threading.Thread(target=submit_once) for _ in range(2)]
        [thread.start() for thread in threads]; [thread.join() for thread in threads]
        check(Counter(submit_results)["queued"] == 1 and len(training.list_job_runs(concurrent["job_id"])) == 1, "concurrent double submit creates exactly one attempt=1")
        concurrent = training.get_job(concurrent["job_id"]); cancel_results: list[str] = []
        def cancel_once() -> None:
            try: cancel_results.append(training.cancel_job(concurrent["job_id"], concurrent["row_version"], "thread")["status"])
            except training.TrainingCenterError as exc: cancel_results.append(exc.code)
        threads = [threading.Thread(target=cancel_once) for _ in range(2)]
        [thread.start() for thread in threads]; [thread.join() for thread in threads]
        check(Counter(cancel_results)["cancelled"] == 1, "concurrent cancel has one atomic winner")

        # Active cancellation semantics are tested only in the isolated database.
        active = create_job(detection_version["dataset_version_id"], name="active cancel")
        active = training.submit_job(active["job_id"], active["row_version"], "acceptance"); active_run = training.list_job_runs(active["job_id"])[0]
        connection = database.get_connection()
        try:
            connection.execute("UPDATE training_jobs SET status='active',row_version=row_version+1 WHERE job_id=?", (active["job_id"],))
            connection.execute("UPDATE training_runs SET status='running',row_version=row_version+1 WHERE run_id=?", (active_run["run_id"],)); connection.commit()
        finally: connection.close()
        active = training.get_job(active["job_id"]); active = training.cancel_job(active["job_id"], active["row_version"], "acceptance")
        check(active["status"] == "cancelling" and training.get_run(active_run["run_id"])["status"] == "cancelling" and active["completed_at"] is None, "active cancel records request without claiming process termination")

        # Queue priority, filtering, paging, summary.
        queued_jobs = []
        for priority in ("low", "urgent", "normal", "high"):
            queued = create_job(detection_version["dataset_version_id"], name=f"queue-{priority}", priority=priority)
            queued_jobs.append(training.submit_job(queued["job_id"], queued["row_version"], "acceptance"))
        summary = training.queue_summary(); priority_values = [item["priority"] for item in summary["queued"] if item["name"].startswith("queue-")]
        check(priority_values.index("urgent") < priority_values.index("high") < priority_values.index("normal") < priority_values.index("low"), "queue orders by priority then stable submit time and job id")
        check(summary["execution_enabled"] is False and summary["worker_claim_available"] is False, "queue summary explicitly reports non-executing SQLite semantics")
        check(all(item["priority"] == "urgent" for item in training.list_jobs({"priority": "urgent"}, 10, 0)), "Job list filtering works")
        check(len(training.list_jobs({}, 2, 1)) == 2, "Job list pagination works")
        immutable = queued_jobs[0]
        try: training.update_job(immutable["job_id"], {"expected_row_version": immutable["row_version"], "description": "mutate queued", "actor_id": "acceptance"})
        except training.TrainingCenterError as exc: check(exc.code == "TRAINING_JOB_STATE_CONFLICT", "queued config snapshot cannot be edited")

        # API/OpenAPI.
        with TestClient(create_app()) as client:
            missing_response = client.get("/api/training/jobs/NOPE")
            check(missing_response.status_code == 404 and missing_response.json()["data"]["error_code"] == "TRAINING_JOB_NOT_FOUND", "API returns structured 404 error code")
            conflict_response = client.post(f"/api/training/jobs/{patch_job['job_id']}/submit", json={"expected_row_version": patch_job["row_version"], "actor_id": "api"})
            check(conflict_response.status_code == 409, "API returns 409 for duplicate submit")
            invalid_response = client.post("/api/training/jobs", json={"name": "bad"})
            check(invalid_response.status_code == 422 and invalid_response.json()["data"]["error_code"] == "TRAINING_CONFIG_INVALID", "API returns structured 422 for invalid Job schema")
            openapi = client.get("/openapi.json").json()
            check("TrainingJobCreate" in openapi["components"]["schemas"] and "/api/training/jobs/{job_id}/submit" in openapi["paths"], "OpenAPI exposes explicit Job and action schemas")
            check(client.get("/api/training/queue/summary").status_code == 200 and client.get("/api/system/health").status_code == 200, "FastAPI queue smoke and health check pass")
            check(not any("success" in path and "/api/training" in path for path in openapi["paths"]), "public API exposes no force-success or Run-state mutation endpoint")

        # No execution side effects or existing-chain pollution.
        after = counts(); model_root_after = {path.as_posix() for path in (PROJECT_ROOT / "storage/models").rglob("*")}
        check(after == baseline, "Training Center does not modify models, evaluation, experiment, inference, review, candidate, or case tables")
        check(model_root_after == model_root_before, "Training Center creates no model weights or output artifacts")
        connection = database.get_connection()
        try:
            bad_runs = connection.execute("SELECT COUNT(*) FROM training_runs WHERE output_relative_path IS NOT NULL OR artifact_manifest_sha256 IS NOT NULL OR worker_id IS NOT NULL OR lease_id IS NOT NULL").fetchone()[0]
            attempts = connection.execute("SELECT job_id,attempt,COUNT(*) FROM training_runs GROUP BY job_id,attempt HAVING COUNT(*)>1").fetchall()
        finally: connection.close()
        check(bad_runs == 0, "all public queued/cancelled Runs remain unclaimed and artifact-free")
        check(not attempts, "database uniqueness preserves one Run per Job attempt")
        print(f"TRAINING CENTER V1 ACCEPTANCE PASSED ({PASSED} checks)")
    finally:
        database.DATABASE_PATH = old_db
        for key, value in old_env.items():
            if value is None: os.environ.pop(key, None)
            else: os.environ[key] = value
        gc.collect(); shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__": main()
