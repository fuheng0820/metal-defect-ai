# Commercial MVP Demo Plan

## Overview

The commercial MVP upgrades the Streamlit interface into a product-oriented presentation layer named `MaterialInspect AI`.

The goal is to support competition demonstration and project review without retraining models or changing frozen results. The app reads existing outputs under `results/` and presents the detection, segmentation, quantification, risk ranking, and inspection-report workflow in a clearer product structure.

## Entry Point

```text
app/streamlit_app.py
```

Run from the project root:

```powershell
streamlit run app/streamlit_app.py
```

If needed:

```powershell
python -m streamlit run app/streamlit_app.py
```

Dependencies:

```powershell
pip install streamlit pandas pillow
```

No network-dependent runtime dependency is introduced.

## Input Files

The MVP only reads existing result files:

```text
results/gc10_yolo_baseline/predictions/
results/severstal_segmentation_baseline/inspection_report.csv
results/severstal_segmentation_baseline/predictions/
```

It does not require raw GC10 or Severstal datasets for display. It does not require local `.pt` model checkpoints for display.

## Page Structure

### Dashboard

Shows:

```text
project positioning
GC10 prediction sample count
Severstal prediction image count
inspection report sample count
GC10 detection metrics
Severstal segmentation metrics
low / medium / high risk distribution
```

This page is designed for a quick reviewer-facing overview of the prototype.

### Sample Gallery

Shows:

```text
GC10 detection prediction image
Severstal segmentation sample
optional full Severstal four-panel view
```

The page handles missing directories and missing images with user-facing warnings instead of crashing.

### Inspection Report

For a selected Severstal `image_id`, shows:

```text
original image
true mask
predicted mask
overlay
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

The report text comes from `inspection_report.csv` and uses cautious wording such as "可能", "提示", and "建议".

### Model & Limitations

Shows:

```text
GC10 YOLOv8n detection metrics
Severstal U-Net binary segmentation metrics
input/output result paths
current system boundaries
```

The page states that the current prototype is for auxiliary inspection and review prioritization, not final enterprise acceptance decisions.

## Current Metrics Displayed

GC10 detection:

```text
mAP@0.5 = 0.6966
mAP@0.5:0.95 = 0.3530
Precision = 0.6741
Recall = 0.6608
```

Severstal segmentation:

```text
Dice = 0.565233
IoU = 0.421589
Pixel Precision = 0.665346
Pixel Recall = 0.546807
```

Risk distribution is computed from the currently available `inspection_report.csv`.

## Boundaries

The MVP:

```text
does not train models
does not modify .pt weights
does not delete or overwrite files under results/
does not regenerate risk_score.csv
does not regenerate inspection_report.csv
does not change the risk scoring formula
does not perform material performance inference
does not perform deterministic process tracing
does not replace enterprise final inspection decisions
```

All geometric quantities are derived from predicted masks at the `256x512` output scale. Physical units require a real image scale or imaging resolution.

## Robustness Rules

The app handles these cases:

```text
missing GC10 prediction directory
empty GC10 prediction directory
missing inspection_report.csv
missing Severstal prediction directory
missing original / true_mask / pred_mask / overlay image for a selected image_id
missing required report columns
empty report CSV
```

In each case, it shows a clear message and keeps the interface running.

## Future Upgrade Directions

Potential next steps:

```text
connect full validation-set Severstal report generation
add authenticated enterprise sample upload after model packaging
add reviewer export as PDF or DOCX report
add configurable risk-weight calibration using expert labels
add physical unit conversion after imaging resolution is available
add enterprise batch-level summary pages
add model-card and dataset-card pages for compliance review
```

These upgrades should remain separate from the frozen baseline results unless a new experiment milestone is explicitly started.
