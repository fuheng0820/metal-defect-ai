"""Side-effect-free acceptance checks for Task 12A training contracts."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import ValidationError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas.training_contracts import (  # noqa: E402
    CandidateStatus,
    Dataset,
    DatasetItem,
    DatasetSplit,
    DatasetVersion,
    DeepLabSegmentationConfig,
    EvaluationRun,
    ModelCandidate,
    ModelRelease,
    PatchCoreTrainingConfig,
    PromotionDecision,
    ReleaseStatus,
    RequestedResources,
    ResourceLease,
    SplitAssignment,
    SplitIsolationPolicy,
    TaskType,
    TrainingArtifact,
    TrainingEvent,
    TrainingJob,
    TrainingRun,
    WorkerNode,
    YoloDetectionConfig,
    assert_transition,
    find_resource_lease_conflicts,
    find_split_leakage,
    required_evaluation_metrics,
    validate_resume_compatibility,
)


NOW = datetime(2026, 7, 17, 8, 0, tzinfo=timezone.utc)
HASH_A = "a" * 64
HASH_B = "b" * 64


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)
    print(f"[OK] {message}")


def expect_error(error_type: type[Exception], action, message: str) -> None:
    try:
        action()
    except error_type:
        check(True, message)
        return
    raise AssertionError(message)


def audit(source: str = "task12a_contract_test") -> dict:
    return {
        "created_at": NOW,
        "updated_at": NOW,
        "row_version": 1,
        "created_by": "tester",
        "updated_by": "tester",
        "source": source,
    }


def queued_run(**updates) -> TrainingRun:
    value = {
        **audit(),
        "run_id": "RUN_TEST_001",
        "job_id": "JOB_TEST_001",
        "attempt": 1,
        "status": "queued",
        "git_commit": "1183174d3d565ab898625577a0875407020aaa96",
        "random_seed": 42,
        "config_snapshot": {"adapter": "yolo", "epochs": 2},
        "dataset_manifest_sha256": HASH_A,
        "provisional": True,
    }
    value.update(updates)
    return TrainingRun.model_validate(value)


def main() -> int:
    dataset = Dataset(
        **audit(), dataset_id="DATASET_TEST", name="test", task_type="detection",
        defect_taxonomy_version="gc10-v1", source_type="reviewed_sources",
        license_status="verified", owner="tester",
    )
    item = DatasetItem(
        **audit(), item_id="ITEM_TEST", dataset_id=dataset.dataset_id,
        source_entity_type="formal_case", source_entity_id="CASE_TEST",
        original_asset_id="ASSET_TEST", image_sha256=HASH_A, annotation_sha256=HASH_B,
        label_type="bbox", class_labels=["crease"], quality_status="pass",
        review_status="completed", license_status="verified", lineage_group="LINEAGE_TEST",
        case_id="CASE_TEST", eligibility="eligible", status="eligible",
    )
    version = DatasetVersion(
        **audit(), dataset_version_id="DV_TEST_1", dataset_id=dataset.dataset_id,
        version="1.0.0", task_type="detection", manifest_sha256=HASH_A, item_count=1,
        class_distribution={"crease": 1}, split_summary={"train": 1},
        source_summary={"formal_case": 1}, quality_summary={"pass": 1},
        license_summary={"verified": 1}, taxonomy_version="gc10-v1",
        preprocessing_config={}, augmentation_policy={}, split_seed=42,
        split_algorithm_version="group-split-v1", status="frozen", frozen_at=NOW,
        frozen_by="tester", purpose="contract_test", provisional=True,
    )
    split = DatasetSplit(
        **audit(), split_id="SPLIT_TEST", dataset_version_id=version.dataset_version_id,
        name="train", status="frozen", item_count=1, manifest_sha256=HASH_B,
    )
    job = TrainingJob(
        **audit(), job_id="JOB_TEST_001", task_type="detection",
        dataset_version_id=version.dataset_version_id, model_family="yolo",
        config_snapshot={"adapter": "yolo", "epochs": 2},
        requested_resources=RequestedResources(device_type="cuda", gpu_count=1),
        requested_by="tester", status="queued", queued_at=NOW, purpose="contract_test",
    )
    run = queued_run()
    artifact = TrainingArtifact(
        **audit(), artifact_id="ART_TEST", run_id=run.run_id,
        artifact_type="best_weights", relative_path="training/RUN_TEST_001/best.safetensors",
        sha256=HASH_A, size_bytes=10, retention_policy="release_plus_90d",
    )
    evaluation = EvaluationRun(
        **audit(), evaluation_id="EVAL_TEST", model_artifact_id=artifact.artifact_id,
        dataset_version_id=version.dataset_version_id, task_type="detection", split="test",
        evaluator_version="evaluation-v1", status="succeeded", validated=True,
        metrics={key: 0.5 for key in required_evaluation_metrics(TaskType.DETECTION)},
    )
    candidate = ModelCandidate(
        **audit(), candidate_id="CAND_TEST", run_id=run.run_id,
        evaluation_id=evaluation.evaluation_id, model_family="yolo", task_type="detection",
        status="pending_review", promotion_eligibility="eligible",
    )
    release = ModelRelease(
        **audit(), release_id="REL_TEST", candidate_id=candidate.candidate_id,
        version="1.0.0", target_environment="staging", status="staged",
    )
    worker = WorkerNode(
        **audit(), worker_id="WORKER_TEST", hostname_alias="local-rtx2060",
        operating_system="windows", device_type="cuda", gpu_name="RTX 2060",
        gpu_memory_bytes=6 * 1024**3, cuda_version="12.1", capabilities=["yolo", "patchcore"],
        status="available", last_heartbeat=NOW, max_concurrent_jobs=1,
    )
    lease = ResourceLease(
        **audit(), lease_id="LEASE_TEST", worker_id=worker.worker_id, run_id=run.run_id,
        resource_type="gpu", resource_identifier="cuda:0", acquired_at=NOW,
        expires_at=NOW + timedelta(minutes=2), status="active",
    )
    event = TrainingEvent(
        **audit(), event_id="EVENT_TEST", run_id=run.run_id, event_type="JOB_QUEUED", sequence=1,
        occurred_at=NOW, message="queued", actor="tester",
    )
    decision = PromotionDecision(
        **audit(), decision_id="DEC_TEST", candidate_id=candidate.candidate_id,
        status="pending",
    )

    entities = [dataset, item, version, split, job, run, artifact, evaluation, candidate, release, worker, lease, event, decision]
    payload = json.loads(json.dumps([entity.model_dump(mode="json") for entity in entities]))
    check(len(payload) == 14 and all(isinstance(value, dict) for value in payload), "all 14 core entities serialize to JSON")
    check(payload[2]["manifest_sha256"] == HASH_A and payload[5]["dataset_manifest_sha256"] == HASH_A, "dataset and run preserve manifest identity")

    assert_transition("training_job", "draft", "queued")
    assert_transition("training_run", "queued", "preparing")
    assert_transition("training_run", "running", "cancelling")
    assert_transition("dataset_version", "validating", "frozen")
    assert_transition("model_candidate", "pending_review", "approved")
    assert_transition("model_release", "staged", "active")
    check(True, "legal state transitions are accepted")
    expect_error(ValueError, lambda: assert_transition("training_run", "succeeded", "running"), "terminal run cannot restart in place")
    expect_error(ValueError, lambda: assert_transition("dataset_version", "frozen", "building"), "frozen dataset version cannot reopen")
    expect_error(ValueError, lambda: assert_transition("model_release", "failed", "active"), "failed release cannot become active")

    expect_error(ValidationError, lambda: setattr(version, "item_count", 2), "DatasetVersion contract object is frozen")
    expect_error(
        ValidationError,
        lambda: DatasetItem(
            **audit(), item_id="ITEM_LICENSE", dataset_id="DATASET_TEST",
            source_entity_type="public_dataset", source_entity_id="PUBLIC_1",
            original_asset_id="ASSET_1", image_sha256=HASH_A, label_type="whole_image",
            quality_status="pass", review_status="completed", license_status="license_unknown",
            lineage_group="LINEAGE_1", eligibility="eligible", status="eligible",
        ),
        "unknown-license data cannot become formally eligible",
    )
    expect_error(
        ValidationError,
        lambda: TrainingArtifact(
            **audit(), artifact_id="BAD_ART", run_id=run.run_id, artifact_type="checkpoint",
            relative_path="C:/private/model.pkl", sha256=HASH_A, size_bytes=1, retention_policy="test",
        ),
        "artifact contract rejects absolute paths",
    )
    expect_error(
        ValidationError,
        lambda: TrainingJob(
            **audit(), job_id="BAD_JOB", task_type="detection", dataset_version_id="DV_TEST_1",
            model_family="yolo", config_snapshot={"command": "python arbitrary.py"},
            requested_resources=RequestedResources(), requested_by="tester", purpose="bad",
        ),
        "training config rejects arbitrary command submission",
    )

    yolo = YoloDetectionConfig(
        task_type="detection", dataset_version_id="DV_TEST_1", model_family="yolo",
        image_size=640, batch_size=2, epochs=2, optimizer="SGD", learning_rate=0.001, seed=42,
    )
    deeplab = DeepLabSegmentationConfig(
        task_type="segmentation", dataset_version_id="DV_SEG_1", model_family="deeplabv3plus",
        image_size=(256, 512), batch_size=2, epochs=2, optimizer="AdamW", learning_rate=0.001, seed=42,
    )
    patchcore = PatchCoreTrainingConfig(
        task_type="anomaly_detection", dataset_version_id="DV_PC_1", model_family="patchcore",
        image_size=256, batch_size=2, epochs=1, optimizer="none", learning_rate=0.001, seed=42,
        feature_layers=["layer2", "layer3"], coreset_sampling_ratio=0.1,
    )
    check(yolo.task_type != deeplab.task_type != patchcore.task_type, "task-specific training configs remain distinct")
    expect_error(
        ValidationError,
        lambda: YoloDetectionConfig(
            task_type="detection", dataset_version_id="DV", model_family="yolo",
            image_size=640, batch_size=2, epochs=2, optimizer="SGD", learning_rate=0.001,
            seed=42, coreset_sampling_ratio=0.1,
        ),
        "PatchCore coreset settings cannot leak into YOLO config",
    )

    assignments = [
        SplitAssignment(item_id="A", split="train", lineage_group="L1", batch_id="B1"),
        SplitAssignment(item_id="B", split="test", lineage_group="L1", batch_id="B2"),
        SplitAssignment(item_id="C", split="threshold_calibration", lineage_group="L3", batch_id="B3"),
    ]
    leaks = find_split_leakage(assignments)
    check(any(item["group_type"] == "lineage_group" for item in leaks), "split audit detects lineage leakage")
    check(not find_split_leakage(assignments[1:], SplitIsolationPolicy()), "isolated calibration and test assignments pass")

    conflicting_lease = ResourceLease(
        **audit(), lease_id="LEASE_OTHER", worker_id=worker.worker_id, run_id="RUN_OTHER",
        resource_type="gpu", resource_identifier="cuda:0", acquired_at=NOW,
        expires_at=NOW + timedelta(minutes=2), status="active",
    )
    check(len(find_resource_lease_conflicts([lease, conflicting_lease])) == 1, "single-GPU lease conflict is detected")

    interrupted = queued_run(status="interrupted", finished_at=NOW + timedelta(minutes=1), error_code=None)
    resumed = queued_run(run_id="RUN_TEST_002", attempt=2, resume_from_run_id=interrupted.run_id)
    validate_resume_compatibility(interrupted, resumed)
    check(True, "resume creates a new run with the same dataset manifest")
    changed_manifest = queued_run(run_id="RUN_TEST_003", attempt=2, resume_from_run_id=interrupted.run_id, dataset_manifest_sha256=HASH_B)
    expect_error(ValueError, lambda: validate_resume_compatibility(interrupted, changed_manifest), "resume cannot change dataset manifest")

    rolled_back = ModelRelease(
        **audit(), release_id="REL_ROLLBACK", candidate_id=candidate.candidate_id,
        version="1.0.1", target_environment="production", status=ReleaseStatus.ROLLED_BACK,
        released_at=NOW, released_by="approver", rollback_target_release_id="REL_STABLE",
    )
    check(rolled_back.rollback_target_release_id == "REL_STABLE", "rollback requires an explicit target release")
    expect_error(
        ValidationError,
        lambda: ModelRelease(
            **audit(), release_id="REL_BAD", candidate_id=candidate.candidate_id,
            version="bad", target_environment="production", status="rolled_back",
            released_at=NOW, released_by="approver",
        ),
        "rollback without a target is rejected",
    )

    detection_metrics = required_evaluation_metrics("detection")
    patchcore_metrics = required_evaluation_metrics("anomaly_detection")
    check("map50_95" in detection_metrics and "image_auroc" not in detection_metrics, "detection metrics are task-specific")
    check("image_auroc" in patchcore_metrics and "map50" not in patchcore_metrics, "PatchCore metrics are task-specific")
    check(candidate.status == CandidateStatus.PENDING_REVIEW and release.status == ReleaseStatus.STAGED, "training output is not active by default")

    print("TRAINING PLATFORM V1 CONTRACT TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
