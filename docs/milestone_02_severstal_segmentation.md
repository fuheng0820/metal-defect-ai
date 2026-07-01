# Milestone 02: Severstal U-Net Binary Segmentation Baseline

## Scope

This milestone seals the Severstal Steel Defect Detection segmentation baseline. The stage covers data checking, fixed train/val split generation, RLE mask decoding, binary mask visualization, U-Net binary segmentation training, prediction samples, and predicted-mask geometry quantification.

No GC10 files were modified in this stage. No YOLO model was retrained. This milestone does not include risk scoring, material explanation, inspection-report generation, frontend logic, or any new model.

## Dataset

Input data location:

```text
data/severstal/
├── train_images/
├── train.csv
└── splits/
```

The project uses the Kaggle Severstal format. The local `train.csv` contains:

```text
ImageId
ClassId
EncodedPixels
```

The implemented checker also supports the common Kaggle combined-column format:

```text
ImageId_ClassId
EncodedPixels
```

## Data Check Summary

The full image count is read from `data/severstal/train_images/`. Defective images are identified from non-empty `EncodedPixels` rows in `train.csv`.

| Item | Count |
|---|---:|
| Total images | 12568 |
| Defective images | 6666 |
| Non-defective images | 5902 |

Defect-class image counts:

| Class | Count |
|---|---:|
| defect_1 | 897 |
| defect_2 | 247 |
| defect_3 | 5150 |
| defect_4 | 801 |

Data checking script:

```text
src/segmentation/check_severstal_dataset.py
```

Sample mask visualization output:

```text
results/severstal_segmentation_baseline/sample_masks/
```

The current sample-mask folder contains 80 visualization files, including original images, class masks, binary masks, and overlays.

## Fixed Train/Val Split

The train/val split is fixed and saved as CSV files:

```text
data/severstal/splits/train_split.csv
data/severstal/splits/val_split.csv
```

Split strategy:

```text
train = 80%
val = 20%
random seed = 42
split unit = ImageId
```

The split files contain:

```text
ImageId
has_defect
defect_1
defect_2
defect_3
defect_4
```

Current split summary:

| Split | Images | Defective | Non-defective |
|---|---:|---:|---:|
| train | 10054 | 5333 | 4721 |
| val | 2514 | 1333 | 1181 |

Class distribution:

| Split | defect_1 | defect_2 | defect_3 | defect_4 |
|---|---:|---:|---:|---:|
| train | 719 | 198 | 4120 | 642 |
| val | 178 | 49 | 1030 | 159 |

ImageId leakage check:

```text
Train/val ImageId leakage: none
```

The training script reads the fixed split files directly. It does not randomly split the dataset during training.

## RLE and Binary Mask Logic

Severstal `EncodedPixels` masks are decoded from Kaggle RLE format. The implementation keeps four-class mask decoding ability for inspection and visualization.

The current baseline trains binary segmentation only:

```text
background = 0
defect = 1
```

Binary mask merge rule:

```text
binary_mask = defect_1 OR defect_2 OR defect_3 OR defect_4
```

If any defect class has value 1 at a pixel, the binary mask value is 1. If all four class masks are 0, the binary mask remains background.

Utility file:

```text
src/segmentation/severstal_utils.py
```

## Training Configuration

Training script:

```text
src/segmentation/train_unet_severstal.py
```

Smoke test command:

```powershell
python src/segmentation/train_unet_severstal.py --epochs 2 --batch 4 --imgsz 256 --device auto
```

Formal baseline command:

```powershell
python src/segmentation/train_unet_severstal.py --epochs 30 --batch 4 --height 256 --width 512 --device auto
```

The original image size is `256x1600`. The formal baseline uses `256x512` rectangular input to preserve more horizontal morphology than a direct `256x256` square resize.

Resize rules:

```text
image resize: bilinear
mask resize: nearest
```

## Training Results

Training output directory:

```text
results/severstal_segmentation_baseline/train/
```

Key files:

```text
best_model.pt
last_model.pt
metrics.csv
```

Best validation metrics from the 30-epoch baseline:

| Metric | Value |
|---|---:|
| best Dice | 0.565233 |
| best IoU | 0.421589 |
| Pixel Precision | 0.665346 |
| Pixel Recall | 0.546807 |
| train_loss at best epoch | 0.681399 |
| val_loss at best epoch | 0.772394 |

Best epoch:

```text
epoch = 29
```

The best checkpoint is:

```text
results/severstal_segmentation_baseline/train/best_model.pt
```

## Prediction and Quantification

Prediction script:

```text
src/segmentation/predict_unet_severstal.py
```

Prediction output:

```text
results/severstal_segmentation_baseline/predictions/
```

The current prediction folder contains 80 image files, corresponding to 20 prediction samples with:

```text
*_original.jpg
*_true_mask.png
*_pred_mask.png
*_overlay.jpg
```

Quantification script:

```text
src/segmentation/quantify_severstal_masks.py
```

Quantification output:

```text
results/severstal_segmentation_baseline/defect_quantification.csv
```

Current quantification fields:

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

The CSV currently contains 20 rows, one per exported prediction sample. All geometric values come from predicted masks at the `256x512` model output scale. Physical size conversion requires a real imaging scale or resolution.

## Boundaries

This milestone only establishes the Severstal binary segmentation and predicted-mask quantification baseline.

It does not perform four-class semantic segmentation. It does not include risk scoring, material performance prediction, deterministic process tracing, or industrial acceptance/rejection decisions.

The segmentation result is a baseline-level pixel mask. Its purpose is to support geometry extraction and downstream review prioritization, not to serve as a final enterprise inspection conclusion.

## Conclusion

The Severstal U-Net binary segmentation baseline is runnable and reproducible with fixed train/val splits. It successfully converts RLE labels into binary masks, trains a baseline model, exports prediction samples, and produces structured geometry features from predicted masks.

This milestone provides the pixel-level foundation required for the later heuristic risk scoring and auxiliary inspection-report stages.
