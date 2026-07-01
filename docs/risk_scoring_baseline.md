# Severstal 启发式风险评分 Baseline

本模块只基于 Severstal U-Net 预测 mask 的几何和形貌量化结果，生成复检优先级排序。它不是工业判废标准，不做材料性能预测，不做确定性工艺追溯，也不引入材料知识库。

## 输入文件

输入来自预测 mask 的量化 CSV：

```text
results/severstal_segmentation_baseline/defect_quantification.csv
```

要求字段：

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

这些字段来自 `results/severstal_segmentation_baseline/predictions/*_pred_mask.png`，不是人工标注 mask。

## 输出文件

运行：

```powershell
python src/risk_score/score_severstal_risk.py
```

输出：

```text
results/severstal_segmentation_baseline/risk_score.csv
results/severstal_segmentation_baseline/risk_summary.json
```

## 特征定义

`area_feature` 来自 `predicted_area_ratio`，表示预测缺陷面积占输出 mask 总面积的比例。该值会被裁剪到 `[0, 1]`。

`count_feature` 来自 `connected_component_count`，表示预测 mask 中的缺陷连通域数量。归一化方式：

```text
norm_component_count = min(connected_component_count, 20) / 20
```

这样可以避免极端碎片化 mask 过度支配风险评分。

`max_area_feature` 来自 `max_component_area`，表示最大预测缺陷连通域面积。归一化方式是使用当前 CSV 中 `max_component_area` 的最大值做 min-max 缩放；如果最大值为 0，则该项全部为 0。

`elongation_feature` 来自修正后的方向无关 `elongation_ratio`：

```text
elongation_ratio = max(bbox_width, bbox_height) / max(min(bbox_width, bbox_height), 1)
```

它不区分缺陷是横向还是纵向，只表征最大连通域外接框的细长程度。横向细长和纵向细长缺陷都会得到较高值；方形或近圆形缺陷接近 1。

归一化方式：

```text
norm_elongation_ratio = min(elongation_ratio, 20) / 20
```

裁剪到 20 是为了避免单个极端细长预测完全支配风险评分。

## 风险评分公式

当前 Severstal 标签是匿名 `defect_1..4`，因此不引入类别严重度 `C_s`。本阶段风险评分仅基于预测 mask 的几何和形貌特征：

```text
risk_score = 0.45 * norm_area_ratio
           + 0.25 * norm_component_count
           + 0.20 * norm_elongation_ratio
           + 0.10 * norm_max_component_area
```

权重逻辑：

```text
0.45 area: 面积占比是最直接的缺陷负担指标。
0.25 count: 连通域数量反映碎片化和多点缺陷。
0.20 elongation: 细长/线状缺陷可能提示延展性形貌。
0.10 max area: 最大连通域面积补充描述局部主缺陷规模。
```

## 风险等级

```text
risk_score < 0.33 -> low
0.33 <= risk_score < 0.66 -> medium
risk_score >= 0.66 -> high
```

## Risk Reason

如果 `risk_score` 很低，`risk_reason` 输出：

```text
low predicted defect burden
```

否则从以下归一化特征的加权贡献中选择贡献最大的前 1 到 2 项：

```text
norm_area_ratio -> high predicted area ratio
norm_component_count -> many connected components
norm_elongation_ratio -> elongated defect morphology
norm_max_component_area -> large maximum component
```

`risk_reason` 只解释当前启发式评分中贡献最大的几何/形貌因素，不代表材料失效机理结论。

## 模块边界

当前模块仅用于复检优先级排序。

它不等同于工业判废标准，不做材料性能预测，不做确定性工艺追溯，也不引入真实力学性能、腐蚀、疲劳或企业质检结论。

所有几何参数均来自预测 mask。当前正式 baseline 的预测输出尺度为 `256x512`，因此 `predicted_area_pixels`、`max_component_area`、`max_component_bbox_width` 和 `max_component_bbox_height` 都是 `256x512` 输出尺度下的像素单位。如需真实物理尺寸，需要接入图像标尺或成像分辨率。

后续可用专家标注或企业质检结论进行监督式校准。
