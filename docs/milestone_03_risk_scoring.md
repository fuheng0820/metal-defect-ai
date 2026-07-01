# Milestone 03: Severstal Quantification and Heuristic Risk Scoring

## Scope

This milestone seals the third stage of the project: correcting Severstal mask quantification fields and building a heuristic risk scoring module from predicted segmentation masks.

No model was retrained in this stage. `best_model.pt` was not modified. GC10 detection files and `results/gc10_yolo_baseline/` were not modified.

## Input and Outputs

Input file:

```text
results/severstal_segmentation_baseline/defect_quantification.csv
```

Output files:

```text
results/severstal_segmentation_baseline/risk_score.csv
results/severstal_segmentation_baseline/risk_summary.json
```

## Quantification Fields

`defect_quantification.csv` contains the following fields:

```text
image_id
predicted_area_pixels
predicted_area_ratio
connected_component_count
max_component_area
max_component_bbox_width
max_component_bbox_height
elongation_ratio
```

Field meanings:

```text
image_id: prediction sample id parsed from the predicted mask file name.
predicted_area_pixels: predicted defect pixel area.
predicted_area_ratio: predicted defect area divided by the full predicted mask area.
connected_component_count: number of predicted defect connected components.
max_component_area: area of the largest predicted connected component.
max_component_bbox_width: bounding box width of the largest connected component.
max_component_bbox_height: bounding box height of the largest connected component.
elongation_ratio: direction-invariant elongation ratio of the largest component bbox.
```

All geometric parameters are derived from predicted masks. Their units are pixels at the current model output scale, `256x512`.

## Elongation Correction

The original elongation definition `width / height` is direction-sensitive. A vertically elongated defect would produce a small value, while a horizontally elongated defect would produce a large value, even if both defects have similar line-like morphology.

The corrected definition is direction-invariant:

```text
elongation_ratio = max(width, height) / max(min(width, height), 1)
```

This means:

```text
horizontal elongated defects -> high elongation_ratio
vertical elongated defects -> high elongation_ratio
square or near-round defects -> close to 1
no connected component -> 0
```

The metric is used to describe line-like or extended defect morphology, not the physical direction of the defect.

## Risk Formula

The heuristic risk score is:

```text
risk_score = 0.45 * norm_area_ratio
           + 0.25 * norm_component_count
           + 0.20 * norm_elongation_ratio
           + 0.10 * norm_max_component_area
```

The current Severstal labels are anonymous `defect_1` to `defect_4`, so no defect-class severity term is introduced.

## Normalization

Normalization rules:

```text
norm_area_ratio = clip(predicted_area_ratio, 0, 1)
norm_component_count = min(connected_component_count, 20) / 20
norm_elongation_ratio = min(elongation_ratio, 20) / 20
norm_max_component_area = max_component_area / max(max_component_area in current CSV)
```

If the maximum `max_component_area` in the current CSV is 0, `norm_max_component_area` is set to 0 for all rows.

## Risk Levels

Risk level thresholds:

```text
low: risk_score < 0.33
medium: 0.33 <= risk_score < 0.66
high: risk_score >= 0.66
```

## Current Summary

Current `risk_summary.json`:

```text
total_count = 20
low_count = 18
medium_count = 2
high_count = 0
low_ratio = 0.9
medium_ratio = 0.1
high_ratio = 0.0
```

Important interpretation:

```text
total_count=20 is based on the exported prediction samples only.
It does not represent the full validation-set risk distribution.
```

## Boundaries

This risk scoring module is a heuristic auxiliary ranking method for review prioritization.

It is not an industrial acceptance or rejection standard. It does not predict material properties. It does not perform deterministic process tracing. Because Severstal labels are anonymous `defect_1` to `defect_4`, no defect-category severity factor is included.

All geometric parameters come from predicted masks, with pixel units at the `256x512` model output scale. Physical dimensions require an image scale, calibration target, or imaging resolution.

## Conclusion

The Severstal segmentation quantification results can now be converted into structured inputs for risk scoring. The risk scoring module provides an initial closed loop from defect mask to review-priority ranking. Future calibration should use expert annotations or enterprise quality inspection conclusions.
