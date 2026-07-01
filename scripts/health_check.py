"""Health check for the MaterialInspect AI competition MVP."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_PATHS = [
    "app/streamlit_app.py",
    "README.md",
    "docs/commercial_mvp_plan.md",
    "src/services/inference_service.py",
    "src/services/export_service.py",
    "results/gc10_yolo_baseline/predictions/",
    "results/severstal_segmentation_baseline/inspection_report.csv",
    "results/severstal_segmentation_baseline/predictions/",
]

REQUIRED_REPORT_FIELDS = [
    "image_id",
    "predicted_area_ratio",
    "connected_component_count",
    "max_component_area",
    "max_component_bbox_width",
    "max_component_bbox_height",
    "elongation_ratio",
    "risk_score",
    "risk_level",
    "risk_reason",
    "material_interpretation",
    "process_risk_hint",
    "reinspection_suggestion",
]


def check_required_paths() -> list[str]:
    missing: list[str] = []
    print("Checking required files and directories...")
    for relative_path in REQUIRED_PATHS:
        path = PROJECT_ROOT / relative_path
        if path.exists():
            print(f"[OK] {relative_path}")
        else:
            print(f"[MISSING] {relative_path}")
            missing.append(relative_path)
    return missing


def check_inspection_report() -> list[str]:
    issues: list[str] = []
    report_path = PROJECT_ROOT / "results/severstal_segmentation_baseline/inspection_report.csv"
    print("Checking inspection_report.csv...")

    if not report_path.exists():
        issues.append("inspection_report.csv is missing")
        return issues

    try:
        report_df = pd.read_csv(report_path, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001
        issues.append(f"inspection_report.csv cannot be read: {exc}")
        return issues

    print(f"[OK] inspection_report.csv readable, rows={len(report_df)}")

    missing_fields = [field for field in REQUIRED_REPORT_FIELDS if field not in report_df.columns]
    if missing_fields:
        for field in missing_fields:
            print(f"[MISSING FIELD] {field}")
        issues.extend(f"missing report field: {field}" for field in missing_fields)
    else:
        print("[OK] all required report fields present")

    return issues


def main() -> int:
    missing_paths = check_required_paths()
    report_issues = check_inspection_report()
    issues = [*missing_paths, *report_issues]

    if issues:
        print("HEALTH CHECK FAILED")
        print("Missing or invalid items:")
        for issue in issues:
            print(f"- {issue}")
        return 1

    print("HEALTH CHECK PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
