# Milestone 01: GC10-DET YOLOv8n 缺陷检测 Baseline

## 里程碑范围

本里程碑只覆盖 GC10-DET 数据集上的 YOLOv8n 目标检测 baseline。当前阶段不包含 Severstal 分割、NEU 分类、风险评分、材料知识库或前端 demo。

本阶段目标是验证金属表面缺陷检测链路是否可行，包括原始 GC10-DET 标注转换、YOLO 格式数据检查、YOLOv8n 训练、预测样例生成和 baseline 诊断分析。

## 数据集转换结果

原始 GC10-DET VOC/XML 标注已转换为 YOLO 检测格式，数据放置在 `data/gc10-det/`。

| Split | Images | Labels |
|---|---:|---:|
| train | 1600 | 1600 |
| val | 456 | 456 |
| test | 236 | 236 |

转换过程中跳过的空 XML 文件：

- `img_02_4406772100_00175.xml`
- `img_06_3402617700_00988.xml`

YOLO 类别共 10 类：

| ID | Class |
|---:|---|
| 0 | punching_hole |
| 1 | welding_line |
| 2 | crescent_gap |
| 3 | water_spot |
| 4 | oil_spot |
| 5 | silk_spot |
| 6 | inclusion |
| 7 | rolled_pit |
| 8 | crease |
| 9 | waist_folding |

## 训练配置

- Model: YOLOv8n
- Checkpoint: `yolov8n.pt`
- Epochs: 50
- Image size: 640
- Dataset config: `configs/gc10_yolo.yaml`
- Best checkpoint: `results/gc10_yolo_baseline/train/weights/best.pt`

本里程碑已冻结训练结果，后续文档整理和诊断分析不重新训练、不覆盖 `best.pt`。

## Baseline 训练指标

50 epochs 训练完成后的主指标如下：

| Metric | Value |
|---|---:|
| mAP@0.5 | 0.6966 |
| mAP@0.5:0.95 | 0.3530 |
| Precision | 0.6741 |
| Recall | 0.6608 |

训练结果目录：

- `results/gc10_yolo_baseline/train/`

## Test Split 诊断指标

基于已训练的 `best.pt`，在 GC10-DET test split 上进行诊断评估，宏平均指标如下：

| Metric | Value |
|---|---:|
| Precision macro | 0.6719 |
| Recall macro | 0.6160 |
| mAP@0.5 macro | 0.6375 |
| mAP@0.5:0.95 macro | 0.3082 |

诊断结果目录：

- `results/gc10_yolo_baseline/analysis/`

## 强类别与弱类别

当前 baseline 表现较强的类别：

- `punching_hole`
- `welding_line`
- `crescent_gap`

当前 baseline 表现较弱的类别：

- `rolled_pit`
- `inclusion`
- `crease`

弱类别主要表现为召回不足和小目标/纹理不稳定导致的漏检。类别级诊断表明，当前模型对结构明显、边界清晰的缺陷更稳定，对小面积、低对比度或形态变化大的缺陷仍不够可靠。

## 预测与可视化结果

预测样例已保存到：

- `results/gc10_yolo_baseline/predictions/`

诊断分析中额外生成了三类样例：

- `results/gc10_yolo_baseline/analysis/true_positive_examples/`
- `results/gc10_yolo_baseline/analysis/false_positive_examples/`
- `results/gc10_yolo_baseline/analysis/false_negative_examples/`

这些样例可用于后续申报书和 PPT 中展示 baseline 的成功案例、典型误检和典型漏检。

## 当前结论

GC10-DET + YOLOv8n 检测 baseline 已经可行。当前结果证明了数据转换、训练、评估和预测流程可以完整跑通，能够作为项目第一阶段的检测可行性验证。

但需要注意，YOLO 检测框只能支持缺陷的粗定位。对于材料缺陷的面积、边界、形状和严重程度等像素级量化需求，仅靠 bbox 检测框不够精细。

因此，后续如果项目需要进入更细粒度的缺陷量化，应在 GC10 检测 baseline 冻结后，单独开展 Severstal 分割模块，用像素级 mask 支撑更精确的缺陷面积和形态分析。Severstal 分割应作为后续独立阶段推进，不应与本里程碑的 GC10 检测 baseline 混写或混评。

## 结果文件路径

本里程碑引用的关键结果文件路径如下：

- 训练结果：`results/gc10_yolo_baseline/train/`
- 最优权重：`results/gc10_yolo_baseline/train/weights/best.pt`
- 预测样例：`results/gc10_yolo_baseline/predictions/`
- 诊断分析：`results/gc10_yolo_baseline/analysis/`
- baseline 摘要：`results/gc10_yolo_baseline/baseline_metrics_summary.md`
- 诊断报告：`docs/gc10_baseline_analysis.md`

## Milestone 状态

Milestone 01 已完成并冻结：

- GC10-DET 数据已转换为 YOLO 格式；
- YOLOv8n baseline 已完成 50 epochs 训练；
- 预测样例已生成；
- test split 诊断分析已完成；
- 强弱类别和主要局限已明确。
