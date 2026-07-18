"""Safe CLI for queue intent only; this script cannot execute training."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import sqlite as database
from backend.app.services import training_center_service as service
from backend.app.training import checkpoints, control_plane
from backend.app.training.retention import cleanup
from backend.app.training.run_logs import read_logs


def _baseline_config(task: str, family: str, base_model: str) -> dict[str, Any]:
    common = {"schema_version": "training-config-v1", "task_type": task, "model_family": family, "base_model": base_model,
              "image_size": 640 if task == "detection" else 256, "batch_size": 8, "epochs": 100 if task != "anomaly_detection" else 1,
              "seed": 20260717, "device_preference": "auto", "precision": "mixed", "num_workers": 0,
              "checkpoint_policy": {"save_best": True, "save_last": True}, "evaluation_policy": {"evaluate_validation": True, "evaluate_test_after_training": False},
              "extensions": {"defaults_status": "project_baseline_provisional"}}
    if (task, family) == ("detection", "yolo"):
        return common | {"pretrained_source": "yolo11n", "optimizer": "SGD", "learning_rate": .0025, "weight_decay": .0005, "warmup_epochs": 3,
                         "patience": 50, "augmentation": {}, "confidence_for_validation": None, "iou_for_validation": None}
    if (task, family) == ("segmentation", "deeplabv3plus"):
        return common | {"backbone": "resnet50", "pretrained_source": "imagenet", "optimizer": "AdamW", "learning_rate": .001, "weight_decay": .0001,
                         "loss": "dice_ce", "class_weights": None, "crop_size": 512, "augmentation": {}, "patience": 20}
    if (task, family) == ("anomaly_detection", "patchcore"):
        return common | {"backbone": "resnet18", "layers": ["layer2", "layer3"], "input_size": 256, "coreset_ratio": .1, "embedding_dimension": 1024,
                         "distance_metric": "euclidean", "threshold_calibration_policy": "validation_f1", "pixel_evaluation_enabled": True}
    raise service.TrainingCenterError("TRAINING_ADAPTER_UNSUPPORTED", "unsupported adapter", 422)


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def main() -> int:
    parser = argparse.ArgumentParser(description="Training Center V1 queue management; never executes training")
    parser.add_argument("action", choices=["create-draft", "validate", "submit", "list", "show", "cancel", "events", "queue-summary",
                                                   "show-run","tail-logs","list-checkpoints","verify-checkpoint","resume","retry","cancel-run","reconcile","cleanup-preview","cleanup-apply"])
    parser.add_argument("--apply", action="store_true", help="required for create, submit, and cancel")
    parser.add_argument("--database", type=Path, help="explicit SQLite database, primarily for isolated acceptance")
    parser.add_argument("--job-id")
    parser.add_argument("--run-id")
    parser.add_argument("--checkpoint-id")
    parser.add_argument("--cursor")
    parser.add_argument("--source",choices=["stdout","stderr","worker","events"])
    parser.add_argument("--target-total-epochs",type=int)
    parser.add_argument("--confirm")
    parser.add_argument("--dataset-version-id")
    parser.add_argument("--name", default="CLI training draft")
    parser.add_argument("--task-type", choices=["detection", "segmentation", "anomaly_detection", "classification"])
    parser.add_argument("--model-family", choices=["yolo", "deeplabv3plus", "patchcore", "unsupported"])
    parser.add_argument("--base-model")
    parser.add_argument("--purpose", choices=["experiment", "benchmark", "production_candidate"], default="experiment")
    parser.add_argument("--priority", choices=["low", "normal", "high", "urgent"], default="normal")
    parser.add_argument("--expected-row-version", type=int)
    args = parser.parse_args()

    if args.database:
        target = args.database.expanduser().resolve()
        if target.suffix.lower() not in {".sqlite", ".sqlite3", ".db"}:
            parser.error("--database must be an explicit SQLite file")
        database.DATABASE_PATH = target
    database.initialize_database()
    mutating = args.action in {"create-draft", "submit", "cancel", "resume", "retry", "cancel-run", "reconcile", "cleanup-apply"}
    if mutating and not args.apply:
        parser.error("this action changes queue state; rerun with --apply")
    try:
        if args.action == "create-draft":
            if not all((args.dataset_version_id, args.task_type, args.model_family, args.base_model)):
                parser.error("create-draft requires dataset version, task type, model family, and base model")
            config = _baseline_config(args.task_type, args.model_family, args.base_model)
            _print(service.create_job({"name": args.name, "task_type": args.task_type, "dataset_version_id": args.dataset_version_id, "model_family": args.model_family,
                "base_model": args.base_model, "purpose": args.purpose, "config": config, "requested_resources": {"device_type": "auto", "gpu_count": 1},
                "requested_by": "cli", "priority": args.priority}))
        elif args.action == "list": _print(service.list_jobs({}, 100, 0))
        elif args.action == "queue-summary": _print(service.queue_summary())
        elif args.action in {"show-run","tail-logs","list-checkpoints","resume","retry","cancel-run"}:
            if not args.run_id: parser.error(f"{args.action} requires --run-id")
            run=service.get_run(args.run_id)
            if args.action=="show-run": _print(run)
            elif args.action=="list-checkpoints": _print(checkpoints.list_checkpoints(args.run_id))
            elif args.action=="tail-logs":
                relative=Path(run.get("output_relative_path") or "")
                if not relative or relative.is_absolute() or ".." in relative.parts: raise service.TrainingCenterError("TRAINING_LOG_NOT_FOUND","training logs unavailable",404)
                _print(read_logs(PROJECT_ROOT/relative/"logs",source=args.source,cursor=args.cursor,limit=200))
            else:
                job=service.get_job(run["job_id"]);expected=args.expected_row_version or job["row_version"]
                if args.action=="resume":
                    if not args.checkpoint_id: parser.error("resume requires --checkpoint-id")
                    _print(service.resume_run(args.run_id,args.checkpoint_id,expected,"cli",target_total_epochs=args.target_total_epochs))
                elif args.action=="retry": _print(service.retry_run(args.run_id,expected,"cli"))
                else: _print(service.cancel_run(args.run_id,expected,"cli"))
        elif args.action=="verify-checkpoint":
            if not args.checkpoint_id: parser.error("verify-checkpoint requires --checkpoint-id")
            _print(checkpoints.verify_training_checkpoint(args.checkpoint_id,require_resumable=False))
        elif args.action=="reconcile": _print(control_plane.reconcile())
        elif args.action in {"cleanup-preview","cleanup-apply"}:
            _print(cleanup(PROJECT_ROOT/"runtime"/"training",apply=args.action=="cleanup-apply",confirm=args.confirm))
        else:
            if not args.job_id: parser.error(f"{args.action} requires --job-id")
            job = service.get_job(args.job_id)
            if args.action == "show": _print(job)
            elif args.action == "events": _print(service.list_events(job_id=args.job_id))
            elif args.action == "validate":
                reasons, version = service.validate_submission(job); _print({"valid": not reasons, "reasons": reasons, "dataset_version_id": version and version["dataset_version_id"]})
            elif args.action == "submit":
                expected = args.expected_row_version or job["row_version"]; _print(service.submit_job(args.job_id, expected, "cli"))
            elif args.action == "cancel":
                expected = args.expected_row_version or job["row_version"]; _print(service.cancel_job(args.job_id, expected, "cli"))
    except service.TrainingCenterError as exc:
        _print({"success": False, "error_code": exc.code, "message": str(exc)})
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
