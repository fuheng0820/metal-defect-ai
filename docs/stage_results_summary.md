# Stage Results Summary

## Milestone 01–05 总览

| Milestone | 阶段名称 | 输入 | 方法 | 输出 | 关键指标 | 结论 | 文件路径 |
|---|---|---|---|---|---|---|---|
| 01 | GC10-DET 缺陷检测 baseline 与诊断 | GC10-DET YOLO 格式数据，train/val/test split | YOLOv8n，50 epochs，目标检测；test split 诊断分析 | 检测模型、预测样例、训练指标、类别诊断、混淆分析 | mAP@0.5 = 0.6966；mAP@0.5:0.95 = 0.353；Precision = 0.6741；Recall = 0.6608；test macro mAP@0.5 = 0.6375；强类别：punching_hole、welding_line、crescent_gap；弱类别：rolled_pit、inclusion、crease | GC10 检测 baseline 可行，可用于缺陷类别识别与粗定位；检测框仍需分割模块补充像素级量化 | `docs/milestone_01_gc10_detection.md`；`docs/gc10_baseline_analysis.md`；`results/gc10_yolo_baseline/train/`；`results/gc10_yolo_baseline/predictions/`；`results/gc10_yolo_baseline/analysis/` |
| 02 | Severstal 分割与量化 baseline | Severstal `train_images/`、`train.csv`、固定 train/val split | U-Net binary segmentation，30 epochs，输入 256x512；RLE 解码；binary mask OR 合并；连通域量化 | 分割模型、预测 mask、量化 CSV | 总图像 12568；有缺陷 6666；无缺陷 5902；train = 10054；val = 2514；ImageId leakage = none；best Dice = 0.565233；best IoU = 0.421589；Pixel Precision = 0.665346；Pixel Recall = 0.546807 | Severstal 分割 baseline 可运行，能够从预测 mask 提取结构化几何指标 | `docs/milestone_02_severstal_segmentation.md`；`docs/severstal_segmentation_baseline.md`；`results/severstal_segmentation_baseline/train/`；`results/severstal_segmentation_baseline/predictions/`；`results/severstal_segmentation_baseline/defect_quantification.csv` |
| 03 | 启发式风险评分 | `defect_quantification.csv` | 面积占比、连通域数量、最大连通域面积、方向无关延展性指标加权评分 | `risk_score.csv`、`risk_summary.json` | total_count = 20；low = 18；medium = 2；high = 0；risk_score = 0.45 area + 0.25 count + 0.20 elongation + 0.10 max area | 已形成从预测 mask 几何特征到复检优先级排序的启发式闭环；20 张样例不代表完整验证集风险分布 | `docs/milestone_03_risk_scoring.md`；`docs/risk_scoring_baseline.md`；`results/severstal_segmentation_baseline/risk_score.csv`；`results/severstal_segmentation_baseline/risk_summary.json` |
| 04 | 材料解释与辅助质检报告 | `risk_score.csv` | 基于 `risk_reason` 的轻量规则库；多原因中文分号合并；`risk_level` 补充复检紧急程度 | `inspection_report.csv` | 20 条报告；文本字段已检查，未发现“确定、必然、工业判废、预测强度”等不严谨措辞 | 已将风险评分转化为谨慎的材料解释、工艺风险提示和复检建议；报告仅为辅助质检参考 | `docs/milestone_04_inspection_report.md`；`docs/inspection_report_baseline.md`；`results/severstal_segmentation_baseline/inspection_report.csv` |
| 05 | Streamlit 最小可运行 Demo | GC10 预测图；Severstal `inspection_report.csv` 和预测样例 | Streamlit 双 Tab 展示；只读取已有结果 | GC10 检测展示；Severstal 风险报告展示 | GC10 预测图 20 张；Severstal 预测图 80 张；报告样例 20 条 | Demo 展示层已跑通，可展示检测、分割量化、风险评分和辅助质检报告闭环；不训练模型、不生成新结果 | `docs/milestone_05_demo.md`；`docs/demo_usage.md`；`app/streamlit_app.py` |

## Demo 展示层

| 模块 | 输入 | 展示内容 | 路径 |
|---|---|---|---|
| GC10 检测展示 | `results/gc10_yolo_baseline/predictions/` | 已有 YOLO 检测预测图、GC10 冻结指标、模块边界说明 | `app/streamlit_app.py`；`docs/milestone_05_demo.md` |
| Severstal 风险报告展示 | `results/severstal_segmentation_baseline/inspection_report.csv`；`results/severstal_segmentation_baseline/predictions/` | 原图、真实 mask、预测 mask、overlay、风险字段、材料解释、工艺风险提示、复检建议 | `app/streamlit_app.py`；`docs/milestone_05_demo.md` |

运行方式：

```powershell
streamlit run app/streamlit_app.py
```

## 总体结论

项目已完成从缺陷检测到分割量化、启发式风险评分、辅助质检报告和最小 Demo 展示的原型闭环。

当前系统适用于辅助质检和复检优先级排序，不等同于工业判废标准，不做材料性能预测，不做确定性工艺追溯。后续若进入工业场景，需要接入企业真实质检结论、专家标注、图像标尺或成像分辨率进行校准。
