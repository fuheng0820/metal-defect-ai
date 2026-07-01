"""Heuristic risk scoring for Severstal predicted defect masks."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


REQUIRED_INPUT_FIELDS = [
    "image_id",
    "predicted_area_pixels",
    "predicted_area_ratio",
    "connected_component_count",
    "max_component_area",
    "max_component_bbox_width",
    "max_component_bbox_height",
    "elongation_ratio",
]

OUTPUT_FIELDS = [
    "image_id",
    "predicted_area_ratio",
    "connected_component_count",
    "max_component_area",
    "max_component_bbox_width",
    "max_component_bbox_height",
    "elongation_ratio",
    "norm_area_ratio",
    "norm_component_count",
    "norm_max_component_area",
    "norm_elongation_ratio",
    "risk_score",
    "risk_level",
    "risk_reason",
]

SCORING_FORMULA = (
    "risk_score = 0.45 * norm_area_ratio + "
    "0.25 * norm_component_count + "
    "0.20 * norm_elongation_ratio + "
    "0.10 * norm_max_component_area"
)


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Score Severstal heuristic risk from predicted-mask geometry.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "defect_quantification.csv",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "risk_score.csv",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "risk_summary.json",
    )
    return parser.parse_args()


def safe_float(value: str | float | int | None) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(parsed) or math.isinf(parsed):
        return 0.0
    return parsed


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def load_quantification_rows(input_csv: Path) -> list[dict[str, str]]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    with input_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header: {input_csv}")
        missing = [field for field in REQUIRED_INPUT_FIELDS if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"Input CSV missing required fields: {missing}")
        return list(reader)


def risk_level(score: float) -> str:
    if score < 0.33:
        return "low"
    if score < 0.66:
        return "medium"
    return "high"


def risk_reason(score: float, contributions: dict[str, float]) -> str:
    if score < 0.10:
        return "low predicted defect burden"

    reason_labels = {
        "norm_area_ratio": "high predicted area ratio",
        "norm_component_count": "many connected components",
        "norm_elongation_ratio": "elongated defect morphology",
        "norm_max_component_area": "large maximum component",
    }
    ranked = sorted(contributions.items(), key=lambda item: item[1], reverse=True)
    selected = [key for key, value in ranked if value > 0.0][:2]
    if not selected:
        return "low predicted defect burden"
    return "; ".join(reason_labels[key] for key in selected)


def score_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    max_component_areas = [max(safe_float(row["max_component_area"]), 0.0) for row in rows]
    max_component_area_denominator = max(max_component_areas, default=0.0)

    scored_rows: list[dict[str, str]] = []
    for row in rows:
        predicted_area_ratio = clip(safe_float(row["predicted_area_ratio"]), 0.0, 1.0)
        connected_component_count = max(safe_float(row["connected_component_count"]), 0.0)
        max_component_area = max(safe_float(row["max_component_area"]), 0.0)
        max_component_bbox_width = max(safe_float(row["max_component_bbox_width"]), 0.0)
        max_component_bbox_height = max(safe_float(row["max_component_bbox_height"]), 0.0)
        elongation_ratio = max(safe_float(row["elongation_ratio"]), 0.0)

        norm_area_ratio = predicted_area_ratio
        norm_component_count = min(connected_component_count, 20.0) / 20.0
        norm_max_component_area = (
            max_component_area / max_component_area_denominator
            if max_component_area_denominator > 0.0
            else 0.0
        )
        norm_elongation_ratio = min(elongation_ratio, 20.0) / 20.0

        weighted_contributions = {
            "norm_area_ratio": 0.45 * norm_area_ratio,
            "norm_component_count": 0.25 * norm_component_count,
            "norm_elongation_ratio": 0.20 * norm_elongation_ratio,
            "norm_max_component_area": 0.10 * norm_max_component_area,
        }
        score = sum(weighted_contributions.values())

        scored_rows.append(
            {
                "image_id": row["image_id"],
                "predicted_area_ratio": f"{predicted_area_ratio:.12g}",
                "connected_component_count": f"{connected_component_count:.12g}",
                "max_component_area": f"{max_component_area:.12g}",
                "max_component_bbox_width": f"{max_component_bbox_width:.12g}",
                "max_component_bbox_height": f"{max_component_bbox_height:.12g}",
                "elongation_ratio": f"{elongation_ratio:.12g}",
                "norm_area_ratio": f"{norm_area_ratio:.12g}",
                "norm_component_count": f"{norm_component_count:.12g}",
                "norm_max_component_area": f"{norm_max_component_area:.12g}",
                "norm_elongation_ratio": f"{norm_elongation_ratio:.12g}",
                "risk_score": f"{score:.12g}",
                "risk_level": risk_level(score),
                "risk_reason": risk_reason(score, weighted_contributions),
            }
        )
    return scored_rows


def write_risk_csv(output_csv: Path, rows: list[dict[str, str]]) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_summary_json(summary_json: Path, scored_rows: list[dict[str, str]]) -> None:
    total_count = len(scored_rows)
    low_count = sum(1 for row in scored_rows if row["risk_level"] == "low")
    medium_count = sum(1 for row in scored_rows if row["risk_level"] == "medium")
    high_count = sum(1 for row in scored_rows if row["risk_level"] == "high")
    denominator = max(total_count, 1)
    summary = {
        "total_count": total_count,
        "low_count": low_count,
        "medium_count": medium_count,
        "high_count": high_count,
        "low_ratio": low_count / denominator,
        "medium_ratio": medium_count / denominator,
        "high_ratio": high_count / denominator,
        "scoring_formula": SCORING_FORMULA,
        "notes": [
            "Current risk score is a heuristic auxiliary ranking for review prioritization.",
            "It is not an industrial acceptance or rejection standard.",
            "Severstal defect labels are anonymous defect_1 to defect_4.",
            "No real mechanical performance, corrosion, fatigue, or enterprise QA conclusion is introduced.",
            "All geometry parameters are derived from predicted masks.",
            "Size units are pixels at the 256x512 model output scale.",
        ],
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")


def main() -> int:
    args = parse_args()
    try:
        rows = load_quantification_rows(args.input_csv)
        scored_rows = score_rows(rows)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    write_risk_csv(args.output_csv, scored_rows)
    write_summary_json(args.summary_json, scored_rows)
    print(f"Scored {len(scored_rows)} Severstal prediction masks.")
    print(f"Risk CSV: {args.output_csv}")
    print(f"Risk summary JSON: {args.summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
