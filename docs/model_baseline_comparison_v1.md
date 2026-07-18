# 模型基线比较 V1

基线解析只读取当前 active detector、active PatchCore；segmentation 没有 active 模型时明确返回 unavailable。12G-1 不改变这些 active 记录。

比较必须有该 active 模型在同一 `evaluation_dataset_version_id`、split、task、evaluator version 和 threshold 来源下完成的 EvaluationRun，并通过 `extensions.baseline_model_id` 建立受控关联。条件不兼容时 `comparison_valid=false`、列出原因且 metrics 为空；绝不伪造提升百分比。

每个可比指标包含 candidate/baseline 值、absolute delta、baseline 非零时的 relative delta、regression 和 significance warning。V1 规则均为项目 provisional 基线，不是工业标准：Detection 关注 mAP50-95、recall、false negatives；Segmentation 关注 mIoU、Dice 和关键类；PatchCore 关注 image AUPRC、specificity、false positives 与 threshold 稳定性。统计显著性未建立时必须明确提示。
