"""Evaluate local YOLO weights against the local YOLO defect dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database.sqlite import initialize_database  # noqa: E402
from backend.app.services.evaluation_service import evaluate_yolo_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate local YOLO defect model.")
    parser.add_argument("--weights", default="storage/models/gc10_yolov8n_best.pt")
    parser.add_argument("--data", default="storage/datasets/yolo_defect/data.yaml")
    parser.add_argument("--output", default="storage/models/evaluation_runs")
    args = parser.parse_args()

    initialize_database()
    result = evaluate_yolo_model(args.weights, args.data, args.output, write_db=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
