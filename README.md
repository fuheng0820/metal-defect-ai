# 面向金属表面质检的缺陷智能检测、量化表征与知识增强风险评估系统

## 项目定位

本项目是面向金属材料表面质检的 AI 原型系统，目标是验证“缺陷检测、像素级分割、几何量化、启发式风险评分、材料解释与辅助质检报告”这一端到端流程的可行性。

当前系统用于辅助质检和复检优先级排序，不作为企业最终接收或拒收依据，不进行材料性能推断，也不做确定性工艺追溯。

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

## Commercial MVP Demo

当前 Streamlit 入口已升级为比赛展示用的商业级 MVP 界面，标题为 `MaterialInspect AI`。

运行方式：

```powershell
pip install streamlit pandas pillow
streamlit run app/streamlit_app.py
```

如果 `streamlit` 命令不可用，可使用：

```powershell
python -m streamlit run app/streamlit_app.py
```

该 MVP 不需要原始数据集和模型权重即可展示已保存的 `results/` 样例。它只读取：

```text
results/gc10_yolo_baseline/predictions/
results/severstal_segmentation_baseline/inspection_report.csv
results/severstal_segmentation_baseline/predictions/
```

页面结构：

- Dashboard：展示项目定位、GC10 指标、Severstal 指标、报告样例数量和风险分布。
- Upload & Analyze：支持上传金属表面图片预览，并自动检查本地检测/分割模型权重是否存在。
- Sample Gallery：展示 GC10 检测样例和 Severstal 分割样例。
- Inspection Report：按 `image_id` 展示原图、真实 mask、预测 mask、overlay、量化指标、风险等级、材料解释、工艺风险提示和复检建议。
- Demo Script：提供比赛答辩推荐演示流程。
- Model & Limitations：展示模型指标、适用边界和当前系统限制。

Upload & Analyze 当前边界：

- 支持 `jpg`、`jpeg`、`png`、`bmp`、`tif`、`tiff` 图片上传预览。
- 显示上传文件名、图像尺寸、图像格式和原图预览。
- 自动检查本地模型权重：
  - `results/gc10_yolo_baseline/train/weights/best.pt`
  - `results/severstal_segmentation_baseline/train/best_model.pt`
- 当前阶段不伪造实时推理结果。
- 当前阶段不生成检测框、分割 mask、风险等级或材料解释。
- 完整流程展示仍基于已生成样例。
- 后续可在本地权重存在时接入真实推理流程。

### 报告导出

在 `Inspection Report` 页面选择一个 Severstal `image_id` 后，可以下载该样品对应的 Markdown 辅助质检报告。

导出说明：

- 报告来自已有 `results/severstal_segmentation_baseline/inspection_report.csv`。
- 报告包含量化指标、风险等级、主要风险来源、材料解释、工艺风险提示、复检建议和边界声明。
- 导出过程不重新训练模型。
- 导出过程不重新生成预测。
- 导出过程不修改 `risk_score.csv`、`inspection_report.csv` 或其他结果文件。
- 当前导出为 Markdown，不生成 PDF。

### 比赛演示路线

现场答辩建议按以下顺序展示：

1. Dashboard 看系统总览、关键指标和风险分布。
2. Sample Gallery 看 GC10 检测样例和 Severstal 分割样例。
3. Inspection Report 看单样品质检报告，优先选择推荐展示样品。
4. 下载 Markdown 报告，用于说明结果归档和人工复核流程。
5. Model & Limitations 说明系统边界，包括不作为企业最终接收或拒收依据、不进行材料性能推断、不做确定性工艺追溯。

## Competition MVP v1.0

当前版本冻结为比赛展示版 `Competition MVP v1.0`。该版本定位为离线结果展示和报告生成版本，实时推理流程尚未启用。

当前功能：

- Dashboard：展示系统总览、核心指标、风险分布和推荐演示路线。
- Upload & Analyze：支持上传图片预览和本地模型权重状态检查，但不生成实时推理结果。
- Sample Gallery：展示已有 GC10 检测样例和 Severstal 分割样例。
- Inspection Report：展示单样品质检报告，并支持 Markdown 报告下载。
- Demo Script：提供比赛答辩演示流程。
- Model & Limitations：说明模型指标、系统边界和后续工业化条件。

推荐演示路线：

```text
Dashboard -> Demo Script -> Upload & Analyze -> Sample Gallery -> Inspection Report -> 导出报告 -> Model & Limitations
```

健康检查：

```powershell
python scripts/health_check.py
```

启动 Demo：

```powershell
streamlit run app/streamlit_app.py
```

如果端口被占用：

```powershell
streamlit run app/streamlit_app.py --server.port 8502
```

MVP 边界：

- 不训练模型。
- 不修改 `.pt` 权重。
- 不重新生成 `risk_score.csv` 或 `inspection_report.csv`。
- 不改变已有风险评分公式。
- 不作为企业最终接收或拒收依据。
- 不进行材料性能推断。
- 不进行确定性工艺追溯。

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
- 不作为企业最终接收或拒收依据。
- 不进行材料性能推断。
- 不做确定性工艺追溯。
- 几何参数来自预测 mask。
- 若要转为真实物理尺寸，需要图像标尺或成像分辨率。
- 后续可接入企业数据、专家标注或性能数据进行校准。
