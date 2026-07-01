# GC10-DET YOLOv8n Baseline 诊断分析

## 当前 baseline 指标

以下是 50 epochs baseline 完成后记录的主指标。本次诊断只读取已有 `best.pt`，没有重新训练，也没有修改模型权重。

| 指标 | 数值 |
|---|---:|
| mAP@0.5 | 0.6966 |
| mAP@0.5:0.95 | 0.3530 |
| Precision | 0.6741 |
| Recall | 0.6608 |

本次诊断重新加载 `results/gc10_yolo_baseline/train/weights/best.pt`，并在 `data/gc10-det/test/images/` 上进行预测与误差归因。

## 本次 test split 诊断指标

以下指标来自 `split=test` 的 Ultralytics 评估输出，作为本次诊断参考；它不替代上面的已完成 baseline 主指标。

| 指标 | 数值 |
|---|---:|
| test Precision macro | 0.6719 |
| test Recall macro | 0.6160 |
| test mAP@0.5 macro | 0.6375 |
| test mAP@0.5:0.95 macro | 0.3082 |

## 每个类别表现

| 类别 | 真实框数 | 预测框数 | TP | FP | FN | P@0.25 | R@0.25 | AP50 | AP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| punching_hole | 36 | 41 | 35 | 6 | 1 | 0.853659 | 0.972222 | 0.964670 | 0.520789 |
| welding_line | 49 | 59 | 42 | 17 | 7 | 0.711864 | 0.857143 | 0.818477 | 0.380551 |
| crescent_gap | 33 | 33 | 29 | 4 | 4 | 0.878788 | 0.878788 | 0.918532 | 0.586962 |
| water_spot | 35 | 31 | 24 | 7 | 11 | 0.774194 | 0.685714 | 0.736300 | 0.447169 |
| oil_spot | 72 | 59 | 41 | 18 | 31 | 0.694915 | 0.569444 | 0.684996 | 0.302412 |
| silk_spot | 91 | 72 | 50 | 22 | 41 | 0.694444 | 0.549451 | 0.597140 | 0.282319 |
| inclusion | 36 | 22 | 13 | 9 | 23 | 0.590909 | 0.361111 | 0.330872 | 0.138338 |
| rolled_pit | 10 | 5 | 3 | 2 | 7 | 0.600000 | 0.300000 | 0.311126 | 0.102653 |
| crease | 12 | 4 | 4 | 0 | 8 | 1.000000 | 0.333333 | 0.407579 | 0.112648 |
| waist_folding | 14 | 14 | 6 | 8 | 8 | 0.428571 | 0.428571 | 0.605008 | 0.208132 |

## 容易混淆或漏检的类别

以下统计来自 `results/gc10_yolo_baseline/analysis/confusion_pairs.csv`，其中 `background` 表示漏检或无对应真实框的误检：

- 真实 `silk_spot` 被预测为 `background`：41
- 真实 `oil_spot` 被预测为 `background`：31
- 真实 `inclusion` 被预测为 `background`：23
- 真实 `background` 被预测为 `silk_spot`：21
- 真实 `background` 被预测为 `oil_spot`：18
- 真实 `background` 被预测为 `welding_line`：16
- 真实 `water_spot` 被预测为 `background`：10
- 真实 `crease` 被预测为 `background`：8

AP50 最弱的类别：`rolled_pit` AP50=0.311126, `inclusion` AP50=0.330872, `crease` AP50=0.407579, `silk_spot` AP50=0.597140。

按当前置信度阈值统计，Recall 较弱的类别：`rolled_pit` R=0.300000, `crease` R=0.333333, `inclusion` R=0.361111, `waist_folding` R=0.428571。

从类别表现看，`punching_hole`、`welding_line`、`crescent_gap` 等结构明显的缺陷较容易检测；`inclusion`、`rolled_pit` 等小目标、稀疏样本或纹理不稳定类别更容易漏检，也更容易被相近表面缺陷吸收。

## 典型误检样例

已保存样例：

- 目录：`results/gc10_yolo_baseline/analysis/false_positive_examples/`
- 图片数量：10

这些图片展示了模型预测了缺陷框，但在 IoU >= 0.50 条件下没有匹配到同类真实框的情况，可用于分析误检来源。

## 典型漏检样例

已保存样例：

- 目录：`results/gc10_yolo_baseline/analysis/false_negative_examples/`
- 图片数量：10

这些图片展示了真实存在但未被模型正确匹配的缺陷，是后续改进 recall 和弱类别表现的重点依据。

## 检测正确样例

已保存样例：

- 目录：`results/gc10_yolo_baseline/analysis/true_positive_examples/`
- 图片数量：10

这些样例可作为 PPT 或 demo 中展示 baseline 可行性的证据。

## 对项目后续的影响

当前 baseline 已经能证明 GC10-DET 数据转换、YOLOv8 训练、GPU 环境、评估和预测链路是可行的，可以作为第一阶段技术验证结果。但类别级诊断显示，10 类缺陷的表现并不均衡：强类别适合用于早期展示，弱类别需要在申报材料中作为当前局限与后续优化方向说明。

在扩大任务范围之前，建议仍围绕 GC10 检测做以下工作：

- 重点复核 `inclusion` 和 `rolled_pit` 的漏检样例。
- 针对低频、小目标类别考虑类别均衡采样或定向增强。
- 若要继续提升检测性能，应另开 GC10-only 对照实验，不覆盖当前 baseline。
- demo 展示时可以单独调置信度阈值，但 baseline 指标应保持不变。

## 是否建议进入 Severstal 分割模块

暂不建议现在进入 Severstal 分割模块。当前结果足以证明 GC10 检测 baseline 可行，但弱类别和漏检模式还需要先诊断清楚并固化到报告中。下一步应继续围绕 GC10 检测做误差分析或一次受控改进实验；Severstal 分割应等当前 detection baseline 冻结后再作为独立模块讨论，不能和本阶段 GC10 检测混在一起。

## 输出文件

- 分析目录：`results/gc10_yolo_baseline/analysis/`
- 整体 test 指标：`results/gc10_yolo_baseline/analysis/overall_metrics.csv`
- 类别指标：`results/gc10_yolo_baseline/analysis/class_metrics.csv`
- 混淆矩阵图片：`results/gc10_yolo_baseline/analysis/confusion_matrix.png`
- 混淆矩阵 CSV：`results/gc10_yolo_baseline/analysis/confusion_matrix.csv`
- Ultralytics test 评估输出：`results/gc10_yolo_baseline/analysis/ultralytics_test_val/`
