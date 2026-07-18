# Evaluation Failure Cases V1

失败样本是 EvaluationRun 的可追溯证据，不自动进入人工复核、案例库或训练集。默认只保存配置上限内的 Top-K，避免复制无限图片。记录包含 item、split、failure type、ground-truth/prediction 摘要、score/class、受控 source reference 和可选 preview artifact；不返回绝对服务器路径。

Detection 类型为 false_positive、false_negative、class_confusion、localization_error；Segmentation 为 under/over_segmentation、class_confusion、boundary_error；PatchCore 为 false_positive、false_negative、localization_mismatch。若指标声明存在 FP/FN 且配置要求保存失败样本，却没有可追溯记录，则不能创建候选。

preview 属于 EvaluationArtifact，只用于复核展示，不能视作训练原图。所有 artifact 使用相对路径、SHA-256 和 canonical manifest。没有像素 GT 时 PatchCore 不生成虚假的 pixel AUROC/AUPRC 或 region overlap，而是在 limitations 中声明缺失。
