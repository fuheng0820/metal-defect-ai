# GC10-DET YOLOv8 Detection Baseline

本阶段只验证 **GC10-DET + YOLOv8 缺陷检测 baseline**。不包含 Severstal 分割、NEU 分类、风险评分、材料知识库或前端 demo。

## 1. 数据集放置位置

请手动将 GC10-DET 数据集放到：

```text
data/gc10-det/
```

推荐使用 YOLO detection 格式，并提前划分为 `train`、`val`、`test` 三个 split：

```text
metal-defect-ai/
├── data/
│   └── gc10-det/
│       ├── train/
│       │   ├── images/
│       │   │   ├── xxx.jpg
│       │   │   └── ...
│       │   └── labels/
│       │       ├── xxx.txt
│       │       └── ...
│       ├── val/
│       │   ├── images/
│       │   └── labels/
│       ├── test/
│       │   ├── images/
│       │   └── labels/
│       └── names.txt              # 可选；每行一个类别名
```

每个 YOLO 标签文件与图片同名，例如：

```text
train/images/000001.jpg
train/labels/000001.txt
```

标签文件每一行格式：

```text
class_id x_center y_center width height
```

其中 `x_center`、`y_center`、`width`、`height` 必须是归一化到 `[0, 1]` 的坐标。

## 2. 类别名称

`configs/gc10_yolo.yaml` 当前使用 10 类 GC10-DET 默认类别：

```text
punching_hole, welding_line, crescent_gap, water_spot, oil_spot,
silk_spot, inclusion, rolled_pit, crease, waist_folding
```

如果你的数据集类别顺序不同，请同步修改：

```text
configs/gc10_yolo.yaml
data/gc10-det/names.txt
```

## 3. 运行数据检查

如果你下载到的是原始 GC10-DET VOC/XML 版本，先转换成 YOLO 格式：

```powershell
python src/detection/prepare_gc10_yolo.py --source "<GC10-DET解压目录>" --overwrite
```

在项目根目录运行：

```powershell
cd metal-defect-ai
python src/detection/check_gc10_dataset.py
```

脚本会检查：

- `data/gc10-det/` 下是否存在 YOLO 格式的 `images` 和 `labels`；
- 图像数量；
- 标签文件数量；
- 类别名称；
- 标签是否满足 YOLO 格式；
- 随机 5 张带 bbox 的标注可视化。

标注可视化输出到：

```text
results/gc10_yolo_baseline/sample_labels/
```

## 4. 开始训练

先安装依赖：

```powershell
pip install ultralytics pillow
```

然后运行：

```powershell
python src/detection/train_yolo_gc10.py
```

默认训练参数：

```text
model: yolov8n.pt
epochs: 50
imgsz: 640
batch: auto
```

可覆盖参数：

```powershell
python src/detection/train_yolo_gc10.py --model yolov8n.pt --epochs 50 --imgsz 640 --batch auto
```

如果没有 GPU，脚本会提示 CPU 训练会很慢。

训练结果保存到：

```text
results/gc10_yolo_baseline/train/
```

常用输出包括：

```text
results/gc10_yolo_baseline/train/weights/best.pt
results/gc10_yolo_baseline/train/results.csv
results/gc10_yolo_baseline/train/confusion_matrix.png
results/gc10_yolo_baseline/train/PR_curve.png
```

训练结束后脚本会输出：

```text
mAP50
Precision
Recall
```

也可以在 `results.csv` 中查看完整训练过程指标。

## 5. 进行预测

训练完成后运行：

```powershell
python src/detection/predict_yolo_gc10.py
```

脚本默认加载：

```text
results/gc10_yolo_baseline/train/weights/best.pt
```

默认预测：

```text
data/gc10-det/test/images/
```

预测图保存到：

```text
results/gc10_yolo_baseline/predictions/
```

脚本会至少处理前 20 张测试图片，并在终端输出每张图的：

```text
预测类别
置信度
bbox 坐标
```

## 6. 如果数据集不是 YOLO 格式

如果检查脚本发现 VOC XML、COCO JSON、CSV 或其他非 YOLO 标注，会报错并提示需要先转换。

下一步转换原则：

- VOC XML：读取 `object/name` 和 `bndbox`，把像素坐标转换成 YOLO 归一化 `class_id x_center y_center width height`；
- COCO JSON：读取 `images`、`annotations`、`categories`，把 COCO 的 `[x, y, width, height]` 转成 YOLO 归一化格式；
- 转换后确保每张图片对应一个同名 `.txt` 标签文件；
- 再按 `train/val/test` 组织目录。

本阶段先不在仓库内写转换脚本，等你放入实际 GC10-DET 版本后，再根据它的真实标注格式写对应转换逻辑。
