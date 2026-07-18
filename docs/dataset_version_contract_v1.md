# DatasetVersion V1 契约

## 逻辑集合与来源项

Dataset是可编辑的逻辑集合，不等于目录。DatasetItem引用原始来源实体和original_asset_id，分别记录image_sha256、perceptual_hash、annotation_sha256及标签结构。复制文件不能切断来源关系。

禁止规则：结果overlay、mask、heatmap、报告截图不能作为original image；quality pass不等于good；模型未检出不等于normal；PatchCore good只来自整图人工确认；许可证未知项只能进入明确标记的隔离实验，不能成为正式eligible。

## 稳定manifest

manifest使用UTF-8 JSON、固定schema_version、键排序、紧凑分隔符和按`item_id`稳定排序。SHA-256覆盖完整规范化字节。每行至少包含：item/source/asset ID、图像/标注SHA、标签摘要、lineage与duplicate group、batch/case/source/material/camera组、质量、审核、许可证、eligibility、split和父增强关系。

冻结过程：building收集候选 → validating重新计算文件/标注SHA、准入和泄漏 → 写临时manifest并fsync → 计算manifest SHA → 短事务创建frozen Version/Split并更新Dataset.latest_version_id。任何失败进入invalid，不发布半成品。

## split隔离

强制组：同item、原始/增强lineage、感知近重复组和case不得跨split。batch默认隔离；source dataset、material/process、camera/line可按策略升级为隔离组。策略及例外必须进入版本快照。

标准split为train、validation、threshold_calibration、test、holdout。正式test首次使用后继续冻结；threshold_calibration与test绝对分开。不能使用test选阈值或超参数后再把同一结果称为独立test。

PatchCore额外要求：train只含人工审核good；validation/test anomaly必须独立；空GT或YOLO未检出不能生成good。Detection、segmentation、classification各自使用对应标注，不复用PatchCore整图标签替代任务标签。

## 不变性和归档

frozen后禁止修改item集合、split、taxonomy、preprocessing、augmentation、seed、algorithm version及摘要。修正产生新版本和parent_version_id。version在dataset内唯一。archived仅隐藏新job选择，不删除manifest、文件或被run/release引用的证据。

## 12B验收测试设计

- 同版本号并发冻结只有一次成功；
- frozen后增删/改item或split全部409；
- manifest输入顺序变化不改变SHA；任一字段变化必改变SHA；
- image和annotation分别篡改均被发现；
- lineage、感知重复、case和batch跨split被拒；
- threshold_calibration和test重复被拒；
- 原图/增强图跨split被拒并能追到父item；
- asset_role为overlay/mask/heatmap/report的图片拒绝作为original；
- PatchCore未审核good、模型推断normal、许可证未知正式eligible均被拒；
- 归档版本仍可验证旧TrainingRun的manifest SHA。

