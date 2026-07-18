# ModelCandidate V1 契约

ModelCandidate 是“评估证据包等待人工复核”，不是模型注册记录。它只能引用 succeeded EvaluationRun 已评估的同一 registered TrainingArtifact；失败、取消、orphan、产物不全、SHA 不一致、hard leakage 或指标 schema 不完整均不能创建。

状态只有 `pending_review / approved / rejected / archived`。approve 的含义仅为“材料已经人工确认，可进入以后单独的发布评审”；它不写 `models`，不发布、不激活，也不证明生产有效。当前无认证，`actor_id` 可以为 null，系统不伪造审核人身份。每次决定要求 `expected_row_version`，并追加不可更新、不可删除的 PromotionDecision 快照。

purpose 约束：

- `experiment` 可容纳明确的 provisional、license_unknown 或 engineering fixture，但 `promotion_eligibility=false`。
- `benchmark` 可作为受控基准材料；未验证评估不能创建，且不等于生产可激活。
- `production_candidate` 要求兼容许可、独立 test/holdout、无泄漏、非 provisional、非 engineering smoke、完整失败样本/限制、兼容且无关键回归的基线比较；任一阻断原因都会拒绝创建。

候选版本只接受标识符，不接受文件路径。服务端重新读取源 run、artifact、evaluation 和 dataset 事实，调用方不能提交权重或覆盖 promotion_eligibility。
