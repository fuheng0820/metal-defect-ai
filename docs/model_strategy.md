# Model Strategy

## Current runtime path

```text
GC10 YOLOv8n local detector -> optional Severstal U-Net mask -> geometry -> rule risk -> HTML report
```

The active detector is `GC10 YOLOv8n Baseline`. It uses only a local weight
file at `storage/models/gc10_yolov8n_best.pt`; the service never downloads
weights or starts training.

The detector uses the complete GC10-DET ten-class taxonomy:

```text
punching_hole
welding_line
crescent_gap
water_spot
oil_spot
silk_spot
inclusion
rolled_pit
crease
waist_folding
```

## Segmentation and anomaly boundaries

- The Severstal U-Net is a binary segmentation fallback. It provides a
  suspected surface-defect mask, not GC10-DET defect classes.
- When U-Net geometry is paired with a GC10 image, the result is labelled
  `provisional_unet_cross_dataset` in the API and report. It is usable for
  review prioritisation only, not calibrated production metrology.
- DeepLabV3+ and PatchCore are registered future integrations. They are not
  deployable without independently validated local weights and data.

## Deployment policy

- Only a registered, local, deployable detection model with an existing
  artifact can become the active detector.
- If the active detector cannot run, the platform returns to the U-Net
  `surface_defect` fallback rather than inventing a defect class or confidence.
- Risk levels support review priority only. They are not national standards,
  industry rejection criteria, or a final quality decision.
