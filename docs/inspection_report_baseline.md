# Severstal Inspection Report Baseline

本模块基于 Severstal 风险评分结果生成辅助质检报告 CSV。它只做规则化文本生成，不重新训练模型，不修改 `best_model.pt`，不修改 GC10 文件，不添加前端，也不引入材料知识库系统。

## 输入文件

```text
results/severstal_segmentation_baseline/risk_score.csv
```

输入字段包括：

```text
image_id
predicted_area_ratio
connected_component_count
max_component_area
max_component_bbox_width
max_component_bbox_height
elongation_ratio
risk_score
risk_level
risk_reason
```

## 输出文件

运行：

```powershell
python src/report/generate_severstal_report.py
```

输出：

```text
results/severstal_segmentation_baseline/inspection_report.csv
```

输出字段包括：

```text
image_id
predicted_area_ratio
connected_component_count
max_component_area
max_component_bbox_width
max_component_bbox_height
elongation_ratio
risk_score
risk_level
risk_reason
material_interpretation
process_risk_hint
reinspection_suggestion
```

## Rule Knowledge Base

当前规则知识库是脚本内的轻量规则表，按 `risk_reason` 匹配。规则覆盖以下风险原因：

```text
high predicted area ratio
many connected components
elongated defect morphology
large maximum component
low predicted defect burden
```

每条规则包含三个文本字段：

```text
material_interpretation
process_risk_hint
reinspection_suggestion
```

所有文本使用谨慎措辞，例如“可能”“提示”“建议”。报告不写确定性工艺归因，不写材料一定失效，不写达到工业判废标准，也不预测材料强度、疲劳寿命或腐蚀速率。

## Material Interpretation

`material_interpretation` 根据 `risk_reason` 对应规则生成，用于解释预测 mask 所提示的缺陷形貌可能带来的表面完整性或局部服役风险。

示例：

```text
elongated defect morphology -> 细长或线状缺陷更容易造成局部应力集中，在交变载荷下可能成为疲劳裂纹萌生位置。
```

该字段不等同于失效机理判定。

## Process Risk Hint

`process_risk_hint` 根据 `risk_reason` 对应规则生成，用于提示可能需要排查的工艺或过程因素。

示例：

```text
many connected components -> 可能与表面污染、夹杂压入、局部清洗异常或设备状态波动有关。
```

该字段只提供排查方向，不表示确定由某工艺导致。

## Reinspection Suggestion

`reinspection_suggestion` 由两部分组成：

```text
1. risk_reason 对应的复检建议；
2. risk_level 对应的复检紧急程度补充。
```

`risk_level` 只用于补充复检紧急程度，不用于直接推断材料失效机制。

紧急程度补充规则：

```text
low -> 当前风险等级为低，建议按常规流程复核，通常无需加急处理。
medium -> 当前风险等级为中，建议在后续质检流程中优先关注，必要时于 48 小时内完成复检。
high -> 当前风险等级为高，建议优先安排人工复检，并结合显微观察或工艺记录进行确认。
```

## Multiple Risk Reasons

如果 `risk_reason` 包含多个原因，例如：

```text
many connected components; elongated defect morphology
```

脚本会分别匹配两个规则，并用中文分号“；”连接对应文本：

```text
material_interpretation = 规则B解释；规则C解释
process_risk_hint = 规则B提示；规则C提示
reinspection_suggestion = 规则B建议；规则C建议；risk_level 紧急程度补充
```

脚本不会只取第一个 reason，也不会主动生成互相矛盾的结论。

## Module Boundary

当前报告是辅助质检报告，用于复检优先级和人工复核参考，不等同于企业最终检测结论。

当前报告不做材料性能预测，不做确定性工艺追溯，不给出工业判废结论。后续如果需要形成正式质检标准，需要结合专家标注、企业质检结论、真实成像标尺和材料服役要求进行校准。
