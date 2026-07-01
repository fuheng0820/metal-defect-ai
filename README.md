# 面向金属表面质检的缺陷智能检测、量化表征与知识增强风险评估系统

## 项目定位

本项目是面向金属材料表面质检的 AI 原型系统，目标是验证“缺陷检测、像素级分割、几何量化、启发式风险评分、材料解释与辅助质检报告”这一端到端流程的可行性。

当前系统用于辅助质检和复检优先级排序，不等同于工业判废系统，不做材料性能预测，也不做确定性工艺追溯。

## 系统功能

- GC10-DET 缺陷检测：识别金属表面缺陷类别并进行粗定位。
- Severstal 缺陷分割：对钢材表面缺陷进行二分类像素级分割。
- 缺陷几何量化：从预测 mask 中计算面积、连通域、最大连通域 bbox 和延展性指标。
- 启发式风险评分：基于预测 mask 的几何和形貌特征生成复检优先级。
- 材料解释与复检建议：基于风险原因生成谨慎的材料解释、工艺风险提示和复检建议。
- Streamlit Demo 展示：展示 GC10 检测结果和 Severstal 风险报告。

## 技术路线

```text
图像输入 -> 缺陷检测 -> 缺陷分割 -> 几何量化 -> 风险评分 -> 材料解释 -> 可视化报告
```

## 数据集说明

- GC10-DET：用于目标检测 baseline，验证金属表面缺陷类别识别与粗定位能力。
- Severstal Steel Defect Detection：用于二分类分割、像素级量化和风险评分流程。

两个数据集不强行混合训练，而是模块化使用：GC10 负责检测能力验证，Severstal 负责分割、量化和报告链路验证。当前 Demo 中 Severstal 报告基于 20 张预测样例，不代表完整验证集风险分布。

## 已完成结果

### GC10 检测 Baseline

```text
数据：2292 张有效图像
train: 1600
val: 456
test: 236
模型：YOLOv8n
训练：50 epochs
mAP@0.5 = 0.6966
mAP@0.5:0.95 = 0.353
Precision = 0.6741
Recall = 0.6608
```

### GC10 Test Split 诊断

```text
Precision macro = 0.6719
Recall macro = 0.6160
mAP@0.5 macro = 0.6375
mAP@0.5:0.95 macro = 0.3082
强类别：punching_hole、welding_line、crescent_gap
弱类别：rolled_pit、inclusion、crease
```

### Severstal 分割 Baseline

```text
总图像数：12568
有缺陷图像：6666
无缺陷图像：5902
train split: 10054
val split: 2514
ImageId leakage: none
模型：U-Net binary segmentation
训练：30 epochs
input: 256x512
best Dice = 0.565233
best IoU = 0.421589
Pixel Precision = 0.665346
Pixel Recall = 0.546807
```

### 风险评分

风险评分基于：

```text
results/severstal_segmentation_baseline/defect_quantification.csv
```

已生成：

```text
results/severstal_segmentation_baseline/risk_score.csv
results/severstal_segmentation_baseline/risk_summary.json
```

当前 `risk_summary.json`：

```text
total_count = 20
low_count = 18
medium_count = 2
high_count = 0
```

注意：`total_count=20` 是基于 20 张预测样例，不代表完整数据集或完整验证集的风险分布。

## Demo 使用方法

安装依赖：

```powershell
pip install streamlit pandas pillow
```

从项目根目录运行：

```powershell
streamlit run app/streamlit_app.py
```

Demo 只读取已有结果，不训练模型，不生成新预测，不重新生成 CSV。

## 项目目录结构

```text
app/
  streamlit_app.py
src/
  detection/
  segmentation/
  risk_score/
  report/
docs/
results/
  gc10_yolo_baseline/
  severstal_segmentation_baseline/
```

## 项目边界

- 当前系统用于辅助质检和复检优先级排序。
- 不等同于工业判废标准。
- 不做材料性能预测。
- 不做确定性工艺追溯。
- 几何参数来自预测 mask。
- 若要转为真实物理尺寸，需要图像标尺或成像分辨率。
- 后续可接入企业数据、专家标注或性能数据进行校准。
