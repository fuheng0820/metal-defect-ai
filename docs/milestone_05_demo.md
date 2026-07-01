# Milestone 05: Streamlit Minimal Demo

## Scope

This milestone seals the minimal runnable Demo stage. The Demo is a display layer for existing results only.

It does not train models, does not run prediction scripts, does not regenerate CSV files, and does not modify frozen result files.

## Entry Point

Demo script:

```text
app/streamlit_app.py
```

Run from the project root:

```powershell
streamlit run app/streamlit_app.py
```

If the `streamlit` command is not available on PATH, use:

```powershell
python -m streamlit run app/streamlit_app.py
```

Dependencies:

```powershell
pip install streamlit pandas pillow
```

## Demo Structure

The Demo contains two tabs:

```text
Tab 1: GC10 缺陷检测展示
Tab 2: Severstal 风险报告展示
```

All paths are relative to the project root.

## Tab 1: GC10 Detection Display

Input directory:

```text
results/gc10_yolo_baseline/predictions/
```

The tab reads existing GC10 prediction images and lets the user select one image for display.

Displayed module information:

```text
Module: GC10-DET + YOLOv8n
Function: metal surface defect category recognition and coarse localization
```

Displayed frozen metrics:

| Metric | Value |
|---|---:|
| mAP@0.5 | 0.6966 |
| mAP@0.5:0.95 | 0.353 |
| Precision | 0.6741 |
| Recall | 0.6608 |

Boundary shown in the Demo:

```text
GC10 YOLOv8n is used for coarse defect localization. Bounding boxes cannot provide pixel-level defect geometry. Pixel-level quantification is handled by the Severstal segmentation workflow.
```

If the prediction directory is missing or contains no images, the Demo shows a user-facing warning instead of crashing.

## Tab 2: Severstal Risk Report Display

Input files:

```text
results/severstal_segmentation_baseline/inspection_report.csv
results/severstal_segmentation_baseline/predictions/
```

The tab lets the user select an `image_id` from `inspection_report.csv`.

For each selected sample, the Demo attempts to display:

```text
*_original.jpg
*_true_mask.png
*_pred_mask.png
*_overlay.jpg
```

If one of these images is missing, the Demo displays the available images and reports which expected image is unavailable.

Displayed report fields:

```text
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

## Demo Boundary Text

The Severstal tab explicitly states:

```text
The current Severstal report is based on 20 prediction samples.
Risk scoring is a heuristic auxiliary ranking method.
It is not an industrial rejection standard.
It does not predict material properties.
It does not perform deterministic process tracing.
Geometric parameters come from predicted masks at the 256x512 output scale.
```

## Files Read by the Demo

The Demo reads:

```text
results/gc10_yolo_baseline/predictions/
results/severstal_segmentation_baseline/inspection_report.csv
results/severstal_segmentation_baseline/predictions/
```

## Files Not Modified

The Demo must not modify:

```text
results/gc10_yolo_baseline/
results/severstal_segmentation_baseline/train/best_model.pt
results/severstal_segmentation_baseline/risk_score.csv
results/severstal_segmentation_baseline/inspection_report.csv
```

## Current Status

The Demo has passed the basic health check:

```text
GC10 predictions directory is readable.
Severstal inspection_report.csv is readable.
Severstal prediction images can be matched by image_id.
Missing image cases are handled with friendly messages.
All inspection report fields are displayed.
Boundary statements are visible in the page.
```

## Conclusion

The Streamlit Demo provides a minimal, runnable visualization layer for the sealed project results. It demonstrates the complete prototype flow from GC10 detection examples to Severstal segmentation-derived risk reports without modifying model checkpoints or generated result files.
