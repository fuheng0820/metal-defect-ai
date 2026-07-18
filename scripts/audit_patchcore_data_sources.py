"""Read-only inventory of local sources relevant to PatchCore data governance."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def audit_sources(project_root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    root = Path(project_root).resolve()
    gc10 = root / "data" / "gc10-det"
    severstal = root / "data" / "severstal"
    yolo = root / "storage" / "datasets" / "yolo_defect"
    uploads = root / "runtime" / "uploads"
    gc10_stats = _yolo_stats(gc10)
    yolo_stats = _yolo_stats(yolo)
    severstal_stats = _severstal_stats(severstal)
    database_stats = _database_stats(root / "storage" / "materialinspect.sqlite3")
    upload_count = len(_images(uploads))
    manually_verified_normal = 0
    manually_verified_anomaly = 0
    if database_stats.get("completed_reviews", 0) or database_stats.get("formal_cases", 0):
        # ReviewConclusionV1 is instance-oriented and has no whole-image-normal field.
        # Counts remain zero until a source manifest supplies explicit scoped review evidence.
        manually_verified_normal = 0
        manually_verified_anomaly = 0
    return {
        "audit_version": "patchcore-source-audit-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": {
            "gc10_det": {**gc10_stats, "source_type": "public_dataset", "license_status": "license_unknown", "normal_eligibility": "not_eligible_all_current_images_have_defect_boxes"},
            "severstal": {**severstal_stats, "source_type": "public_dataset", "license_status": "license_unknown", "normal_eligibility": "not_eligible_without_internal_whole_image_review"},
            "yolo_defect_copy": {**yolo_stats, "source_type": "public_dataset", "license_status": "inherits_unknown", "normal_eligibility": "not_independent_duplicate_source"},
            "runtime_uploads": {"image_count": upload_count, "source_type": "production_unreviewed", "normal_eligibility": "not_eligible_without_whole_image_review"},
            "sqlite": database_stats,
        },
        "confirmed_counts": {
            "whole_image_normal": manually_verified_normal,
            "reviewed_anomaly_eligible_for_formal_validation": manually_verified_anomaly,
        },
        "readiness": {
            "ready_for_training": False,
            "ready_for_threshold_calibration": False,
            "ready_for_independent_test": False,
        },
        "warnings": [
            "Public dataset license terms have not been recorded in the local data contract.",
            "A missing public annotation is not an internal whole-image normal review.",
            "Detection false positives do not establish whole-image normality.",
        ],
    }


def _images(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return [item for item in root.rglob("*") if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES]


def _yolo_stats(root: Path) -> dict[str, int]:
    images = _images(root)
    nonempty = empty = missing = 0
    for image in images:
        candidates = [Path(str(image).replace("images", "labels")).with_suffix(".txt"), image.with_suffix(".txt")]
        label = next((item for item in candidates if item.is_file()), None)
        if label is None:
            missing += 1
        elif label.read_text(encoding="utf-8", errors="ignore").strip():
            nonempty += 1
        else:
            empty += 1
    return {"image_count": len(images), "nonempty_label_count": nonempty, "empty_label_count": empty, "missing_label_count": missing}


def _severstal_stats(root: Path) -> dict[str, int]:
    images = _images(root / "train_images")
    labels: dict[str, list[bool]] = defaultdict(list)
    csv_path = root / "train.csv"
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                image_id = row.get("ImageId") or str(row.get("ImageId_ClassId") or "").rsplit("_", 1)[0]
                encoded = str(row.get("EncodedPixels") or "").strip()
                if image_id:
                    labels[image_id].append(bool(encoded and encoded.lower() != "nan"))
    anomalous = sum(any(values) for values in labels.values())
    return {
        "train_image_count": len(images), "csv_image_count": len(labels), "csv_anomaly_image_count": anomalous,
        "not_listed_in_current_csv_count": max(0, len(images) - len(labels)),
    }


def _database_stats(path: Path) -> dict[str, Any]:
    result = {"exists": path.is_file(), "images": 0, "completed_reviews": 0, "case_candidates": 0, "formal_cases": 0, "whole_image_normal_field_available": False}
    if not path.is_file():
        return result
    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        for key, query in (
            ("images", "SELECT COUNT(*) FROM images"),
            ("completed_reviews", "SELECT COUNT(*) FROM review_tasks WHERE status = 'completed'"),
            ("case_candidates", "SELECT COUNT(*) FROM case_candidates"),
            ("formal_cases", "SELECT COUNT(*) FROM cases"),
        ):
            try:
                result[key] = int(connection.execute(query).fetchone()[0])
            except sqlite3.OperationalError:
                result[key] = 0
    finally:
        connection.close()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_sources(args.project_root)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
