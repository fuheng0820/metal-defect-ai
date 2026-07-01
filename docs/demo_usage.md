# Minimal Demo Usage

This demo is a Streamlit display layer for already generated results. It does not train models, does not run prediction scripts, and does not regenerate CSV files.

## Dependencies

If Streamlit, pandas, or Pillow are missing, install them with:

```powershell
pip install streamlit pandas pillow
```

## Run

Run from the project root:

```powershell
cd C:\Users\86972\Desktop\AI材料创新大赛\metal-defect-ai
streamlit run app/streamlit_app.py
```

## Pages

The demo has two tabs.

### GC10 缺陷检测展示

Reads existing prediction images from:

```text
results/gc10_yolo_baseline/predictions/
```

It displays one selected prediction image and the frozen GC10 baseline metrics:

```text
mAP@0.5 = 0.6966
mAP@0.5:0.95 = 0.353
Precision = 0.6741
Recall = 0.6608
```

Boundary: GC10 YOLOv8n is used for coarse defect localization and category recognition. Pixel-level quantification is provided by the Severstal segmentation workflow.

### Severstal 风险报告展示

Reads:

```text
results/severstal_segmentation_baseline/inspection_report.csv
results/severstal_segmentation_baseline/predictions/
```

For each selected `image_id`, it displays available images:

```text
*_original.jpg
*_true_mask.png
*_pred_mask.png
*_overlay.jpg
```

It also displays:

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

Boundary: the Severstal report is based on 20 prediction samples. Risk scoring is a heuristic auxiliary ranking method, not an industrial rejection standard. It does not predict material properties and does not perform deterministic process tracing. Geometric parameters come from predicted masks and use pixel units at the 256x512 output scale.

## Files Not Modified

The demo only reads existing files. It should not modify:

```text
results/gc10_yolo_baseline/
results/severstal_segmentation_baseline/train/best_model.pt
results/severstal_segmentation_baseline/risk_score.csv
results/severstal_segmentation_baseline/inspection_report.csv
```
