# Milestone 04: Severstal Inspection Report Generation

## Scope

This milestone seals the fourth stage of the project: generating an auxiliary inspection report from Severstal heuristic risk scores.

No model was retrained in this stage. `best_model.pt` was not modified. GC10 files were not modified. `risk_score.csv` was not modified. No frontend was added.

## Input File

```text
results/severstal_segmentation_baseline/risk_score.csv
```

The input contains predicted-mask risk scoring outputs, including geometric features, `risk_score`, `risk_level`, and `risk_reason`.

## Output File

```text
results/severstal_segmentation_baseline/inspection_report.csv
```

The output contains one report row per prediction sample.

## Report Fields

`inspection_report.csv` fields:

```text
image_id
predicted_area_ratio
connected_component_count
max_component_area
max_component_bbox_width
max_component_bbox_height
elongation_ratio
risk_score
risk_level
risk_reason
material_interpretation
process_risk_hint
reinspection_suggestion
```

Field meanings:

```text
material_interpretation: cautious material-facing explanation matched from risk_reason.
process_risk_hint: possible process or inspection direction matched from risk_reason.
reinspection_suggestion: rule-based reinspection advice plus risk-level urgency text.
```

## Risk Reason Rule Matching

The report generator uses a lightweight rule table keyed by `risk_reason`.

Covered reasons:

```text
high predicted area ratio
many connected components
elongated defect morphology
large maximum component
low predicted defect burden
```

For each matched reason, the script adds:

```text
material_interpretation
process_risk_hint
reinspection_suggestion
```

All wording is intentionally cautious. The report uses terms such as "可能", "提示", and "建议" and avoids deterministic process attribution or material failure claims.

## Multiple Risk Reasons

If `risk_reason` contains multiple reasons, for example:

```text
many connected components; elongated defect morphology
```

the script matches each reason independently and joins the matched texts with the Chinese semicolon:

```text
；
```

This means the report does not keep only the first reason. It combines all matched rule explanations while avoiding contradictory conclusions.

## Risk Level Urgency

`risk_level` is only used to append reinspection urgency text. It is not used to infer a material failure mechanism.

Urgency rules:

```text
low: 当前风险等级为低，建议按常规流程复核，通常无需加急处理。
medium: 当前风险等级为中，建议在后续质检流程中优先关注，必要时于 48 小时内完成复检。
high: 当前风险等级为高，建议优先安排人工复检，并结合显微观察或工艺记录进行确认。
```

## Text Safety Review

The generated `inspection_report.csv` text fields were checked for the following inappropriate deterministic phrases:

```text
确定
必然
一定
直接导致
工业判废
预测强度
预测寿命
预测腐蚀速率
由某工艺导致
```

No occurrences were found in:

```text
material_interpretation
process_risk_hint
reinspection_suggestion
```

## Boundaries

The current report is an auxiliary quality-inspection report. It is not equivalent to an enterprise final inspection conclusion.

The report does not predict material properties, does not perform deterministic process tracing, and does not provide industrial acceptance or rejection decisions.

All quantitative parameters come from predicted masks. The current workflow was validated on 20 exported prediction samples, so it demonstrates the report generation pipeline but does not represent the full validation-set risk distribution.

## Conclusion

The fourth stage converts Severstal risk scoring outputs into structured inspection-report text. The module provides a cautious bridge from predicted mask geometry and heuristic risk scores to review-oriented material interpretation, process risk hints, and reinspection suggestions.
