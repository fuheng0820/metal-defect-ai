# Human Review Workflow V1

## 对象边界

`InspectionResultV1.review` 是模型结果中的复核建议摘要，不代表正式任务已经创建。`ReviewTask` 是独立的人工复核业务对象，`ReviewEvent` 是其不可变的状态审计链。人工结论只写入 `review_tasks`，不得覆盖 `result_json`、`result_v1_json`、原始预测标签或图像。

新推理在 `inference_records`（含 V1 快照）事务提交成功后执行自动路由。路由唯一入口是已生成的 `InspectionResultV1.review.required`：false 不创建，true 幂等创建正式任务。路由不重新计算检测置信度、风险或质量规则，也不会自动开始任务。

`ReviewTask` 通过 `record_id` 关联不可变 V1 快照。`review_id` 和任务动态状态不写回 V1，避免人工业务状态改变原始模型证据。路由失败不会回滚检测记录、改变旧 `/api/inference/image` 响应或重新执行模型/报告。

## 状态机

合法转换只有：

- `pending → in_review`
- `pending → cancelled`
- `in_review → completed`
- `in_review → cancelled`

不允许 pending 直接完成、重新打开 cancelled、修改 completed 或退回历史状态。非法转换和版本冲突返回 HTTP 409。第一版不提供删除或重新打开。

## 结论语义

- `confirmed`：人工复核确认原检测结论，但不等于产品合格。
- `corrected`：人工更正检测标签，必须提供 `final_label`。
- `unresolved`：现有证据不足以形成结论。
- `rejected`：人工拒绝采用原检测结论；不自动解释为产品不合格。

`final_label` 仅保存人工确实给出的结论，不会回写模型输出。

## 结构化结论 V1

`review_tasks.conclusion_json` 是人工结论的结构化事实来源。它包含 record 级 `record_decision`、逐 defect 的人工判定、总体说明、服务端复核时间和 `provisional=false`。每个原始缺陷都必须有且只有一个复核状态：

- `confirmed`：确认缺陷实例及原类别；
- `corrected`：缺陷存在但类别需修正，必须提供 `final_class`；
- `false_positive`：原检测框被判定为误检，`final_class` 必须为空；这不表示产品合格；
- `unresolved`：证据不足，暂无法确认，不得直接作为确定训练标签。

record 级 `confirmed/corrected/unresolved/rejected` 与原 outcome 兼容。confirmed 要求全部缺陷确认；corrected 至少包含一个类别修正或误检；unresolved 至少包含一个未确认缺陷；rejected 表示样本、质量或证据不适合形成有效结论，必须有总体说明，且不表示产品不合格或判废。

历史 `final_label` 字段继续保留，但只是兼容摘要：仅单缺陷 corrected 可以写入该类别。多缺陷结论、误检、未确认或 rejected 均不得伪造单一 final_label。读取方应始终以 `conclusion_json` 为准。

完成服务按原 V1 的 `defect_id` 验证归属、唯一性、类别和完整覆盖。历史缺失或重复 defect_id 使用 `legacy_index:{n}` 稳定引用，并在 conclusion warnings 中记录 `LEGACY_DEFECT_INDEX_REFERENCE_USED`；原始 V1 不会因此被修改。

当前不支持新增缺陷框、修改 bbox/mask、合并、拆分或重画标注。这些能力应由后续独立标注编辑器提供。

## 创建与幂等

一个 `record_id` 只允许一个任务，由数据库唯一约束保证。重复创建返回已有任务并标记 `created=false`。记录必须真实存在；V1 的 `review.required=true` 时可以创建，否则必须显式传入 `manual=true`。默认优先级和原因来自 V1 review 摘要。

## 审计和并发

系统记录 `CREATED`、`STARTED`、`COMPLETED`、`CANCELLED`。事件包含原状态、新状态、时间、可空 actor 和受限结构化 payload。状态更新和事件插入在同一 SQLite 事务内。`row_version` 提供最小乐观锁；客户端可传 `expected_row_version`，冲突返回 409。

payload 不保存图片、权重、完整检测 JSON、服务器绝对路径或用户目录。

取消请求现在必须提供非空 `cancel_reason`（最多1000字符）。原因、状态变化和 CANCELLED 事件在同一事务中写入，取消仍不等于删除。旧的不带原因请求将返回 422；前端需要在下一阶段同步新契约。

自动创建的 CREATED payload 包含 `automatic=true`、路由版本、触发来源与原因、confidence 状态/决策、风险等级和 schema 版本；`actor_id` 保持 null。来源规则为：仅 confidence 证据触发记 `confidence`，仅风险规则触发记 `risk`，共同触发记 `combined`；required=true 但证据分类不完整时保守记 `combined` 并添加 warning。优先级继承 V1 review，缺失时使用 `configs/review_routing.yaml` 的集中默认值并记录 `REVIEW_PRIORITY_DEFAULTED`。

## 当前限制

- 当前没有身份认证和权限系统。`actor_id` 和 `assigned_to` 可空，传入的 actor 只是未经认证的调用方声明，不能作为可信身份依据。生产部署前必须增加认证、授权和身份审计。
- `hard_cases` 是旧的困难样本回流结构，`review_tasks` 是正式复核实体，二者暂时独立。完成复核不会自动创建 hard case。
- 当前不提供自动重试队列、历史记录扫描或批量回填。路由失败会写入受限的 `AUTO_REVIEW_ROUTING_FAILED` 操作日志；后续应增加显式 dry-run 的对账与重试机制。
- 当前不接入案例库或未知缺陷流程，也不会自动写入 hard_cases。
- confidence 的 `block` 只表示证据不足以支持自动处理，不表示产品不合格。图像质量 reject 同样不表示产品不合格；当前质量门拒绝发生在记录持久化前，因此没有记录时不会触发路由。若未来持久化了 required=true 的拒绝摘要，路由将按摘要处理。
