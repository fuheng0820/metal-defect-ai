"""Safe Dataset Center V1 CLI. Mutating commands require an explicit --apply."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database.sqlite import initialize_database
from backend.app.services import dataset_center_service as service


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=str))


def main() -> int:
    parser = argparse.ArgumentParser(description="Dataset Center V1 controlled operations")
    parser.add_argument("action", choices=["audit", "preview", "import", "create-dataset", "create-version", "split", "validate", "freeze", "verify"])
    parser.add_argument("--apply", action="store_true", help="required for every database or artifact mutation")
    parser.add_argument("--dataset-id")
    parser.add_argument("--version-id")
    parser.add_argument("--name")
    parser.add_argument("--version")
    parser.add_argument("--task-type", choices=sorted(service.TASK_TYPES))
    parser.add_argument("--purpose", choices=["experiment", "benchmark", "production_candidate"], default="experiment")
    parser.add_argument("--source", choices=["gc10", "severstal", "ksdd2_reviewed", "formal_cases", "review_conclusions", "controlled_manifest"])
    parser.add_argument("--manifest-name")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--expected-row-version", type=int)
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--ratios", default='{"train":0.7,"validation":0.15,"test":0.15}')
    args = parser.parse_args()
    initialize_database()

    if args.action == "audit":
        _print({"datasets": service.list_datasets_v1(), "controlled_sources": ["gc10", "severstal", "ksdd2_reviewed", "formal_cases", "review_conclusions", "controlled_manifest"], "dry_run": True})
        return 0
    if args.action == "preview":
        if not args.dataset_id or not args.source: parser.error("preview requires --dataset-id and --source")
        result = service.import_preview(args.dataset_id, args.source, limit=args.limit, manifest_name=args.manifest_name)
        result.pop("candidates", None); _print(result); return 0
    if not args.apply:
        parser.error("this action mutates state; rerun with --apply after reviewing the preview")
    if args.action == "create-dataset":
        if not args.name or not args.task_type: parser.error("create-dataset requires --name and --task-type")
        _print(service.create_dataset({"name": args.name, "task_type": args.task_type, "source_type": "manual_import", "license_status": "license_unknown", "defect_taxonomy_version": "unversioned", "created_by": "cli"}))
    elif args.action == "import":
        if not args.dataset_id or not args.source: parser.error("import requires --dataset-id and --source")
        _print(service.import_apply(args.dataset_id, args.source, limit=args.limit, actor="cli", manifest_name=args.manifest_name))
    elif args.action == "create-version":
        if not args.dataset_id or not args.version: parser.error("create-version requires --dataset-id and --version")
        _print(service.create_version(args.dataset_id, {"version": args.version, "purpose": args.purpose, "provisional": args.purpose == "experiment", "actor": "cli"}))
    elif args.action == "split":
        if not args.version_id or args.expected_row_version is None: parser.error("split requires --version-id and --expected-row-version")
        _print(service.split_version(args.version_id, json.loads(args.ratios), args.seed, "group-stratified-v1", False, "primary_label", args.expected_row_version, "cli"))
    elif args.action == "validate":
        if not args.version_id or args.expected_row_version is None: parser.error("validate requires --version-id and --expected-row-version")
        _print(service.validate_version(args.version_id, args.expected_row_version, "cli"))
    elif args.action == "freeze":
        if not args.version_id or args.expected_row_version is None: parser.error("freeze requires --version-id and --expected-row-version")
        _print(service.freeze_version(args.version_id, args.expected_row_version, "cli"))
    elif args.action == "verify":
        if not args.version_id: parser.error("verify requires --version-id")
        _print(service.verify_frozen_manifest(args.version_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
