"""Generate cautious inspection report text from Severstal heuristic risk scores."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


INPUT_FIELDS = [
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
]

OUTPUT_FIELDS = [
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

KNOWLEDGE_RULES = {
    "high predicted area ratio": {
        "material_interpretation": "较高缺陷面积占比说明表面受影响区域较大，可能降低表面完整性，并增加局部服役风险。",
        "process_risk_hint": "可能与表面处理异常、氧化皮残留、轧制或加工过程中的局部损伤有关。",
        "reinspection_suggestion": "建议优先进行人工复检，必要时结合显微观察或表面粗糙度测量。",
    },
    "many connected components": {
        "material_interpretation": "多个离散缺陷区域说明缺陷分布较分散，可能代表表面质量波动或多点损伤。",
        "process_risk_hint": "可能与表面污染、夹杂压入、局部清洗异常或设备状态波动有关。",
        "reinspection_suggestion": "建议检查缺陷是否沿轧制方向或局部区域聚集，并结合批次记录复核。",
    },
    "elongated defect morphology": {
        "material_interpretation": "细长或线状缺陷更容易造成局部应力集中，在交变载荷下可能成为疲劳裂纹萌生位置。",
        "process_risk_hint": "可能与轧辊划伤、输送摩擦、表面异物压入或切割/加工损伤有关。",
        "reinspection_suggestion": "建议重点复查缺陷长度、连续性和深度，必要时进行截面观察。",
    },
    "large maximum component": {
        "material_interpretation": "最大缺陷连通域较大说明存在较集中的局部损伤区域，可能对表面完整性产生明显影响。",
        "process_risk_hint": "可能与局部加工异常、表面层剥落或较大面积污染/损伤有关。",
        "reinspection_suggestion": "建议优先复检该区域，并确认缺陷是否穿透或扩展至基体内部。",
    },
    "low predicted defect burden": {
        "material_interpretation": "当前预测结果显示缺陷面积和形貌风险较低，但仍需结合实际应用要求判断。",
        "process_risk_hint": "暂未显示明显高风险表面异常。",
        "reinspection_suggestion": "建议按常规流程复核。",
    },
}

RISK_LEVEL_URGENCY = {
    "low": "当前风险等级为低，建议按常规流程复核，通常无需加急处理。",
    "medium": "当前风险等级为中，建议在后续质检流程中优先关注，必要时于 48 小时内完成复检。",
    "high": "当前风险等级为高，建议优先安排人工复检，并结合显微观察或工艺记录进行确认。",
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Generate Severstal inspection report CSV.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "risk_score.csv",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "inspection_report.csv",
    )
    return parser.parse_args()


def load_rows(input_csv: Path) -> list[dict[str, str]]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    with input_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header: {input_csv}")
        missing = [field for field in INPUT_FIELDS if field not in reader.fieldnames]
        if missing:
            raise ValueError(f"Input CSV missing required fields: {missing}")
        return list(reader)


def split_risk_reasons(risk_reason: str) -> list[str]:
    reasons = [reason.strip() for reason in risk_reason.split(";")]
    return [reason for reason in reasons if reason]


def ordered_unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    unique_items = []
    for item in items:
        if item not in seen:
            unique_items.append(item)
            seen.add(item)
    return unique_items


def rules_for_reason_text(risk_reason: str) -> list[dict[str, str]]:
    matched_rules = []
    for reason in split_risk_reasons(risk_reason):
        rule = KNOWLEDGE_RULES.get(reason)
        if rule is not None:
            matched_rules.append(rule)

    if not matched_rules:
        matched_rules.append(KNOWLEDGE_RULES["low predicted defect burden"])
    return matched_rules


def join_rule_text(rules: list[dict[str, str]], field: str) -> str:
    return "；".join(ordered_unique([rule[field] for rule in rules]))


def build_report_row(row: dict[str, str]) -> dict[str, str]:
    rules = rules_for_reason_text(row.get("risk_reason", ""))
    risk_level = row.get("risk_level", "").strip().lower()
    urgency = RISK_LEVEL_URGENCY.get(
        risk_level,
        "当前风险等级未明确，建议结合人工复检流程进行审慎判断。",
    )

    base_suggestion = join_rule_text(rules, "reinspection_suggestion")
    reinspection_suggestion = f"{base_suggestion}；{urgency}"

    return {
        "image_id": row["image_id"],
        "predicted_area_ratio": row["predicted_area_ratio"],
        "connected_component_count": row["connected_component_count"],
        "max_component_area": row["max_component_area"],
        "max_component_bbox_width": row["max_component_bbox_width"],
        "max_component_bbox_height": row["max_component_bbox_height"],
        "elongation_ratio": row["elongation_ratio"],
        "risk_score": row["risk_score"],
        "risk_level": row["risk_level"],
        "risk_reason": row["risk_reason"],
        "material_interpretation": join_rule_text(rules, "material_interpretation"),
        "process_risk_hint": join_rule_text(rules, "process_risk_hint"),
        "reinspection_suggestion": reinspection_suggestion,
    }


def write_report(output_csv: Path, rows: list[dict[str, str]]) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    args = parse_args()
    try:
        rows = load_rows(args.input_csv)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    report_rows = [build_report_row(row) for row in rows]
    write_report(args.output_csv, report_rows)
    print(f"Generated {len(report_rows)} inspection report rows.")
    print(f"Inspection report CSV: {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
