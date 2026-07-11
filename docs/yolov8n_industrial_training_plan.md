# YOLOv8n Industrial Trial Training Plan

## Positioning

Current active detector: `GC10 YOLOv8n Baseline`.

This stage optimizes YOLOv8n for low-miss trial production assistance on GC10-DET. It is not an automatic reject model and must not be described as a final industrial quality decision system without real production data, factory acceptance criteria, and long-term line validation.

## Data Split

Use fixed-seed stratified random split.

Do not use group-aware split for GC10-DET. The standard GC10-DET package available in this project does not provide reliable batch, coil, production-line, or sequence identifiers. Treat the 2292 images as independent samples.

Run leakage audit only as a diagnostic:
- report near-duplicate filenames or perceptual-hash matches;
- do not infer unprovided batch groups;
- do not remove samples unless exact or near-exact duplicates are confirmed.

## Augmentation Policy

Apply augmentation only to the training set. Do not augment validation or test sets.

Photometric augmentations:
- gamma
- CLAHE
- light noise
- light blur

Do not add HSV augmentation in the external augmentation pipeline, because YOLO training already applies internal `hsv_h`, `hsv_s`, and `hsv_v` augmentation.

Geometry augmentations:
- rotation within `+-5 degrees`
- translation up to `10%`
- scale from `0.8` to `1.2`

Do not apply shear or perspective augmentation. They can distort metal defect morphology and make rectangular YOLO bbox transformation less reliable for this dataset.

Rare-class oversampling:
- prioritize images containing `rolled_pit`, `crease`, and `waist_folding`;
- keep class IDs unchanged;
- do not create unrealistic defect shapes.

## BBox Validity Standard

After augmentation, every YOLO label must satisfy:
- `x_center` and `y_center` are in `[0, 1]`;
- `width` and `height` are in `[0.001, 1]`;
- the bbox does not exceed image boundaries after clipping;
- augmented bbox area is at least `50%` of the original bbox area;
- `class_id` is unchanged.

Reject augmented samples that fail these checks.

## Training Schedule

Do not run multi-seed training for the current YOLOv8n stage. The observed YOLOv8n seed variance is expected to be below 3 points, so multi-seed runs are not worth the time cost for this phase.

Run order:
1. Train `imgsz=640`, `seed=20260706`.
2. Evaluate the 640 model.
3. Only if `mAP50 > 0.80`, train `imgsz=768`.

Do not run `imgsz=896`. On the current RTX 2060 / Windows setup, `imgsz=896` with `batch=4` is considered unstable and not part of the production training path.

Required training parameters:
- `cos_lr=true`
- `close_mosaic=15`
- `workers=0`
- low-miss evaluation target
- local weights only; do not auto-download large models in production scripts

Recommended command shape:

```powershell
python scripts/train_yolov8n_industrial.py --imgsz 640 --seed 20260706 --cos-lr
```

If the 640 result satisfies `mAP50 > 0.80`:

```powershell
python scripts/train_yolov8n_industrial.py --imgsz 768 --seed 20260706 --cos-lr
```

## Deployment Gate

Compare every candidate against the current active baseline:
- Precision: `0.81685`
- Recall: `0.75709`
- mAP50: `0.82548`
- mAP50-95: `0.51670`
- average inference time: `3.42 ms`

Deploy a candidate only if:
- recall is not worse than baseline, or improves enough to justify a precision tradeoff;
- `mAP50 > 0.80`;
- per-class results do not regress severely on `rolled_pit`, `crease`, or `waist_folding`;
- test-set evaluation confirms the validation result;
- failure cases are archived into hard-case folders.

## Industrial Boundary

This model can support defect category recognition and rough localization for review prioritization. It cannot replace enterprise quality standards, industry reject criteria, or final human quality decisions.

The current platform still uses U-Net fallback masks for geometric quantification. YOLO boxes and U-Net masks must be interpreted as separate outputs until a production-grade segmentation model is trained.
