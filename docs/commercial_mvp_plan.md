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

The current navigation order is:

```text
Dashboard
Upload & Analyze
Sample Gallery
Inspection Report
Demo Script
Model & Limitations
```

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

### Upload & Analyze

Shows:

```text
image upload entry
uploaded file name
uploaded image width and height
uploaded image format
uploaded original image preview
local GC10 detector checkpoint status
local Severstal segmenter checkpoint status
analysis status placeholder
```

This page checks local readiness for future real-time inference. It does not run inference in the current phase.

Model checkpoint paths checked:

```text
results/gc10_yolo_baseline/train/weights/best.pt
results/severstal_segmentation_baseline/train/best_model.pt
```

Current behavior:

```text
does not generate detection boxes
does not generate segmentation masks
does not generate risk levels
does not generate material explanations
does not use random placeholder results
does not ask an LLM to judge uploaded image defects
```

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

### Demo Script

Shows a reviewer-facing presentation flow:

```text
Step 1: project positioning
Step 2: model result display
Step 3: single-sample inspection report
Step 4: Markdown report export
Step 5: system boundaries
```

This page is designed for competition defense and live demonstration. It organizes the existing pages into a concise walkthrough without enabling new inference or modifying results.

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

## Phase 2: Upload & Analyze Entry

Phase 2 adds a user-facing upload entry for product interaction demonstration.

Implemented:

```text
single-image upload
image preview and metadata display
local model-weight availability check
clear status message for missing, partial, or complete local checkpoint availability
explicit placeholder analysis status
```

Not implemented in this phase:

```text
real-time defect detection
real-time segmentation
real-time risk scoring
real-time inspection report generation
```

The page is intentionally conservative. It avoids creating unverified predictions from uploaded images. A later inference phase can connect true local inference once the project explicitly starts a new milestone for model loading, preprocessing, prediction, and report generation.

## Phase 3: Markdown Report Export

Phase 3 adds single-sample Markdown report export from the `Inspection Report` page.

Implemented:

```text
selected image_id report export
Markdown content assembled from the selected inspection_report.csv row
quantification metrics
risk level and risk reason
material_interpretation
process_risk_hint
reinspection_suggestion
boundary statement
source file path notes
safe Markdown filename generation
```

The exported report is generated from structured quantification fields and existing rule-based report fields. It does not call a model, does not ask an LLM to create new material conclusions, and does not modify result files.

Current boundaries:

```text
not a PDF export
not an industrial acceptance or rejection report
not a material performance prediction
not deterministic process tracing
not a replacement for enterprise quality decisions
```

This export is intended as a portable review artifact for competition demonstration and offline inspection-result communication.

## Phase 4: Demo Script and Presentation Workflow

Phase 4 adds competition presentation packaging.

Implemented:

```text
Demo Script page
five-step defense walkthrough
Dashboard recommended presentation route
Inspection Report recommended sample ids
medium-risk sample priority
low-risk comparison sample
```

The recommended sample logic reads only `inspection_report.csv`:

```text
prefer a medium risk sample
if no medium sample exists, use the highest risk_score sample
also show a low risk sample for comparison when available
```

Current boundaries:

```text
real-time inference is still disabled
uploaded images are not analyzed by a model
no new predictions are generated
no risk scores are recalculated
no result files are modified
```

The system remains an offline results presentation and auxiliary inspection-report demonstration built from already generated samples and reports.

## Phase 5: Stability Freeze and Presentation Readiness

Phase 5 freezes the current competition-facing MVP as `Competition MVP v1.0`.

Included in v1.0:

```text
Dashboard overview
Upload & Analyze entry
Sample Gallery
Inspection Report
single-sample Markdown report export
Demo Script presentation workflow
Model & Limitations boundary page
health check script
demo script document
```

Stability checks:

```text
core app files exist
service files exist
required result folders exist
inspection_report.csv can be read
required inspection_report.csv fields are present
```

Current boundaries:

```text
real-time inference remains disabled
uploaded images are not analyzed by a model
no new predictions are generated
no model checkpoints are modified
no result CSV files are modified
no risk scoring formula is changed
```

Future industrialization needs:

```text
model inference service
standardized image preprocessing
enterprise data calibration
expert review labels
enterprise quality inspection conclusions
image scale, ruler, or imaging-resolution calibration
deployment monitoring and audit trail
```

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
