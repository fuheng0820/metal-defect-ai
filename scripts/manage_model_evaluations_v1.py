"""Safe EvaluationRun/ModelCandidate CLI; it never executes adapters or registers models."""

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
from backend.app.schemas.evaluation_platform import CandidateCreate, EvaluationCreate
from backend.app.services import evaluation_platform_service as service


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def _need(parser: argparse.ArgumentParser, args: argparse.Namespace, *names: str) -> None:
    missing = [name for name in names if getattr(args, name.replace("-", "_"), None) in (None, "")]
    if missing:
        parser.error(f"{args.action} requires: {', '.join('--' + name for name in missing)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=[
        "create-evaluation", "submit-evaluation", "list-evaluations", "show-evaluation",
        "cancel-evaluation", "failure-cases", "comparison", "create-candidate",
        "list-candidates", "show-candidate", "approve-candidate", "reject-candidate", "decisions",
    ])
    parser.add_argument("--database", type=Path)
    parser.add_argument("--apply", action="store_true", help="required for state-changing operations")
    parser.add_argument("--evaluation-id")
    parser.add_argument("--candidate-id")
    parser.add_argument("--source-run-id")
    parser.add_argument("--source-artifact-id")
    parser.add_argument("--evaluation-dataset-version-id")
    parser.add_argument("--evaluation-split", choices=["validation", "test", "holdout"])
    parser.add_argument("--threshold-dataset-version-id")
    parser.add_argument("--threshold-split", choices=["validation", "threshold_calibration"])
    parser.add_argument("--candidate-version")
    parser.add_argument("--purpose", choices=["experiment", "benchmark", "production_candidate"])
    parser.add_argument("--expected-row-version", type=int)
    parser.add_argument("--review-note")
    parser.add_argument("--actor-id")
    parser.add_argument("--request-id")
    parser.add_argument("--status")
    parser.add_argument("--task-type", choices=["detection", "segmentation", "anomaly_detection"])
    parser.add_argument("--model-family", choices=["yolo", "deeplabv3plus", "patchcore"])
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()

    if args.database:
        target = args.database.expanduser().resolve()
        if target.suffix.lower() not in {".sqlite", ".sqlite3", ".db"}:
            parser.error("--database must name an explicit SQLite file")
        database.DATABASE_PATH = target
    database.initialize_database()
    mutating = {"create-evaluation", "submit-evaluation", "cancel-evaluation", "create-candidate", "approve-candidate", "reject-candidate"}
    if args.action in mutating and not args.apply:
        parser.error("this action changes evaluation state; rerun with --apply")

    try:
        if args.action == "create-evaluation":
            _need(parser, args, "source-run-id", "source-artifact-id", "evaluation-dataset-version-id", "evaluation-split")
            payload = EvaluationCreate.model_validate({
                "source_run_id": args.source_run_id, "source_artifact_id": args.source_artifact_id,
                "evaluation_dataset_version_id": args.evaluation_dataset_version_id, "evaluation_split": args.evaluation_split,
                "threshold_dataset_version_id": args.threshold_dataset_version_id, "threshold_split": args.threshold_split,
                "created_by": args.actor_id,
            })
            _print(service.create_evaluation(payload.model_dump(mode="json")))
        elif args.action == "list-evaluations":
            _print(service.list_evaluations({"status": args.status, "task_type": args.task_type, "model_family": args.model_family}, args.limit, args.offset))
        elif args.action in {"show-evaluation", "submit-evaluation", "cancel-evaluation", "failure-cases", "comparison"}:
            _need(parser, args, "evaluation-id")
            if args.action == "show-evaluation": _print(service.get_evaluation(args.evaluation_id))
            elif args.action == "failure-cases": _print(service.list_failure_cases(args.evaluation_id, args.limit, args.offset))
            elif args.action == "comparison": _print(service.comparison(args.evaluation_id))
            else:
                _need(parser, args, "expected-row-version")
                operation = service.submit_evaluation if args.action == "submit-evaluation" else service.cancel_evaluation
                _print(operation(args.evaluation_id, args.expected_row_version, args.actor_id, args.request_id))
        elif args.action == "create-candidate":
            _need(parser, args, "evaluation-id", "source-artifact-id", "candidate-version", "purpose")
            payload = CandidateCreate.model_validate({"evaluation_id": args.evaluation_id, "source_artifact_id": args.source_artifact_id,
                "candidate_version": args.candidate_version, "purpose": args.purpose, "created_by": args.actor_id})
            _print(service.create_candidate(payload.model_dump(mode="json")))
        elif args.action == "list-candidates":
            _print(service.list_candidates({"status": args.status, "purpose": args.purpose, "task_type": args.task_type, "model_family": args.model_family}, args.limit, args.offset))
        else:
            _need(parser, args, "candidate-id")
            if args.action == "show-candidate": _print(service.get_candidate(args.candidate_id))
            elif args.action == "decisions": _print(service.list_decisions(args.candidate_id))
            else:
                _need(parser, args, "expected-row-version")
                operation = service.approve_candidate if args.action == "approve-candidate" else service.reject_candidate
                _print(operation(args.candidate_id, args.expected_row_version, args.review_note, args.actor_id, args.request_id))
    except service.EvaluationError as exc:
        _print({"success": False, "error_code": exc.code, "message": str(exc), "details": exc.details})
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
