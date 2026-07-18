# Hard Cases 归档说明

失败样本统一放在：

```text
storage/datasets/hard_cases/
```

分类规则：

- `false_positive/`: 误检样本，模型检出但人工确认无缺陷或非目标缺陷。
- `false_negative/`: 漏检样本，人工确认有缺陷但模型未检出。
- `class_confusion/`: 类别混淆样本，例如 water_spot 与 oil_spot，或 inclusion 与 rolled_pit 混淆。
- `bad_mask/`: 分割不准样本，例如 mask 漏掉主体区域或覆盖明显背景。

后续这些样本用于构建 `dataset_v2`，重新训练 YOLOv8n 检测模型、SegFormer 分割模型或 PatchCore 异常检测模型。

## 平台回流方式

在 Records 页面点击单条记录的“回流”按钮，选择：
- `false_positive`
- `false_negative`
- `class_confusion`
- `bad_mask`

系统会复制该记录的原图、结果图、mask、热力图、HTML 报告和 `metadata.json` 到对应目录。`metadata.json` 包含记录编号、原始预测类别、风险等级、使用模型、人工修正类别和复核备注。

回流只做样本归档，不会自动训练、覆盖当前模型或改变原识别记录。永久删除某条识别记录时，对应 hard case 归档也会同步删除，避免留下不可追溯样本。
