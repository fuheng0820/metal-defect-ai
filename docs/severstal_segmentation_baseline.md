# Severstal Steel Defect Detection 分割 Baseline

本阶段只做 Severstal 数据检查、RLE mask 可视化、U-Net 二分类分割 baseline、预测样例和缺陷面积量化。不做材料解释、风险评分、知识库或前端 demo。

## 数据格式

数据放置位置：

```text
data/severstal/
├── train_images/
│   ├── 0002cc93b.jpg
│   ├── 0007a71bf.jpg
│   └── ...
└── train.csv
```

脚本支持两种 `train.csv` 字段格式：

```text
ImageId,ClassId,EncodedPixels
```

或 Kaggle 常见原始格式：

```text
ImageId_ClassId,EncodedPixels
```

对于 `ImageId_ClassId`，脚本会从最后一个下划线拆分，例如：

```text
0002cc93b.jpg_1 -> ImageId=0002cc93b.jpg, ClassId=1
```

`EncodedPixels` 为空、空字符串或 `nan` 时，表示该图像在该类别下无缺陷 mask。

## 固定 Split

第一次运行数据检查脚本时，会生成固定划分：

```text
data/severstal/splits/train_split.csv
data/severstal/splits/val_split.csv
```

默认策略：

```text
train = 80%
val = 20%
random seed = 42
```

split 粒度是 `ImageId`，同一张图不能同时出现在 train 和 val 中。split CSV 字段为：

```text
ImageId
has_defect
defect_1
defect_2
defect_3
defect_4
```

当前原型阶段使用 `has_defect + defect_1..defect_4 multi-hot` 的近似分层固定划分。若 split 文件已经存在，数据检查、训练和预测都会复用已有 split。

## RLE 与 Binary Mask

Severstal 的 `EncodedPixels` 使用 Kaggle RLE 格式，由成对的 `start length` 组成。`start` 从 1 开始，mask 按列优先顺序展开，因此解码时按 Fortran order reshape 回图像尺寸。

原始图像尺寸为：

```text
height = 256
width = 1600
```

4 类缺陷为：

```text
1 -> defect_1
2 -> defect_2
3 -> defect_3
4 -> defect_4
```

当前 U-Net baseline 只做二分类分割：

```text
background = 0
defect = 1
```

binary mask 合并规则：

```text
binary_mask = defect_1 OR defect_2 OR defect_3 OR defect_4
```

任意类别在某个像素为 1，则 binary mask 对应像素为 1；四类都为 0 的像素保持 background=0。当前阶段保留 4 类 mask 解码能力用于检查和可视化，但训练默认只使用 OR 合并后的 binary mask。

## 输入尺寸

原始图像是 `256x1600` 的长条钢板图。直接压缩到 `256x256` 会损失横向缺陷形貌信息。

Smoke test 可使用：

```powershell
python src/segmentation/train_unet_severstal.py --epochs 2 --batch 4 --imgsz 256 --device auto
```

正式 baseline 推荐矩形输入：

```powershell
python src/segmentation/train_unet_severstal.py --epochs 30 --batch 4 --height 256 --width 512 --device auto
```

resize 规则：

```text
image resize: bilinear
mask resize: nearest
```

图像和 mask 使用相同的 `height x width`。当前 U-Net 有 3 次下采样，因此输入高度和宽度需要能被 8 整除。

## 数据检查

运行：

```powershell
python src/segmentation/check_severstal_dataset.py
```

输出包括总图像数、有缺陷/无缺陷图像数、`defect_1..4` 分布、train/val 分布、ImageId leakage 检查，以及样例 mask 可视化。

可视化输出：

```text
results/severstal_segmentation_baseline/sample_masks/
```

每个样例包含：

```text
*_original.jpg
*_class_mask.png
*_defect_1.png
*_defect_2.png
*_defect_3.png
*_defect_4.png
*_binary_mask.png
*_binary_overlay.jpg
```

## 训练结果

训练输出：

```text
results/severstal_segmentation_baseline/train/
├── best_model.pt
├── last_model.pt
└── metrics.csv
```

`metrics.csv` 记录每个 epoch 的：

```text
train_loss
val_loss
Dice
IoU
Pixel Precision
Pixel Recall
```

## 预测

运行：

```powershell
python src/segmentation/predict_unet_severstal.py
```

脚本会加载：

```text
results/severstal_segmentation_baseline/train/best_model.pt
```

并读取 checkpoint 中保存的 `input_height` 和 `input_width`。对于正式 baseline，预测输出尺度为 `256x512`。

预测样例输出：

```text
results/severstal_segmentation_baseline/predictions/
```

每张样例包含：

```text
*_original.jpg
*_true_mask.png
*_pred_mask.png
*_overlay.jpg
```

## 缺陷量化

运行：

```powershell
python src/segmentation/quantify_severstal_masks.py
```

脚本读取：

```text
results/severstal_segmentation_baseline/predictions/*_pred_mask.png
```

并输出：

```text
results/severstal_segmentation_baseline/defect_quantification.csv
```

当前 CSV 字段为：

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

字段含义：

```text
image_id: 从预测 mask 文件名解析出的样例编号，不包含完整路径。
predicted_area_pixels: 预测缺陷像素面积。
predicted_area_ratio: 预测缺陷面积占整张预测 mask 的比例。
connected_component_count: 预测 mask 中的缺陷连通域数量。
max_component_area: 最大缺陷连通域面积。
max_component_bbox_width: 最大缺陷连通域 bounding box 宽度。
max_component_bbox_height: 最大缺陷连通域 bounding box 高度。
elongation_ratio: max_component_bbox_width / max_component_bbox_height，用于表征缺陷线状或延展性倾向。
```

这些量化参数来自预测 mask，不是人工标注 mask。当前正式 baseline 的预测 mask 尺寸为模型输出尺度 `256x512`，因此面积、bbox width 和 bbox height 都是该输出尺度下的像素单位。如需转换为真实物理尺寸，需要真实标尺或成像分辨率。

## 推荐运行顺序

```powershell
python src/segmentation/check_severstal_dataset.py
python src/segmentation/train_unet_severstal.py --epochs 2 --batch 4 --imgsz 256 --device auto
python src/segmentation/train_unet_severstal.py --epochs 30 --batch 4 --height 256 --width 512 --device auto
python src/segmentation/predict_unet_severstal.py
python src/segmentation/quantify_severstal_masks.py
```

当前阶段只验证 Severstal 二分类分割 baseline 和面积量化链路，不生成材料解释或风险评分。
