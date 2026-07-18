# 数据集划分与泄漏策略 V1

## 稳定分组划分

划分输入是 building version 当前可用 Item、比例、seed、算法版本、batch 隔离策略和分层策略。先建立不可拆 group，再把整个 group 分配到 split；排序键为 `SHA-256(seed:algorithm_version:group_key)`，相同版本输入可复现。

group 优先级为 duplicate group、lineage group、case、可选 batch、最后 source entity。分层只能在 group 隔离之后改善比例；极小类别无法覆盖所有 split 时写 `SMALL_CLASS_IMPERFECT_SPLIT` warning，不伪造理想比例。每个 split 保存目标比例、实际比例和偏差。

Detection/Segmentation 使用 train/validation/test。test 不得成为 augmentation source。PatchCore anomaly group 不允许分配到 train；train 最终还必须通过“人工确认 good”验证。threshold calibration 与 test 的 source item 必须互斥。

## 冻结前 hard checks

- 图片 SHA、感知哈希、lineage、case 跨 split；
- 策略启用时的 batch 跨 split；
- 标注 SHA 异常跨 split 复用；
- calibration/test source 重叠；
- 派生 mask/overlay/heatmap/report/result/prediction 冒充原图；
- Detection bbox、Segmentation mask 或任务标签缺失/非法；
- PatchCore anomaly 进入 train，或 good 未经人工确认；
- technical blocked 质量项；
- production candidate 中非授权许可证或策略禁止的 warning；
- test 被 augmentation policy 引用。

hard conflict 使版本进入 invalid；warning 原样进入 validation result。不存在“先随机图片、发现冲突后静默移动”的流程。

