# 案例候选池工作流 V1

## 1. 业务实体边界

四类实体必须保持分离：

1. `inference_records` 保存模型原始检测快照，候选流程不覆盖 `result_json` 或 `result_v1_json`。
2. `review_tasks` 与 `review_events` 保存人工判断过程和最终 `ReviewConclusionV1`。
3. `case_candidates` 保存由检测证据与已完成复核结论组合出的、可供后续复用审核的安全摘要。
4. 正式训练样本必须在未来经过数据审核、标注生成和数据集版本冻结后产生。

候选获得 `approved` 只表示可以进入后续数据准备流程，不表示已经进入训练集。本版本不创建数据集项、标签文件、数据集版本或训练任务。

## 2. 创建时机与事务

复核任务先在自己的事务中完成并写入 `COMPLETED` 事件。事务提交后，系统用独立短事务调用 `create_case_candidate_from_review(review_id)`。同一 `review_id` 具有唯一约束，重复调用返回原候选且不增加第二条 `CREATED` 事件。

候选创建失败不会回滚已完成的复核。失败写入 `operation_logs`，action 为 `AUTO_CASE_CANDIDATE_CREATION_FAILED`，当前没有后台重试。显式 `POST /api/case-candidates/from-review/{review_id}` 可用于人工对账，但本版本不扫描或回填历史记录。

## 3. 状态机

合法转换为：

```text
pending_review -> approved -> archived
pending_review -> rejected -> archived
```

`approved` 不能回到 `pending_review`，`rejected` 不能直接变为 `approved`，`archived` 不可重新启用。状态更新要求 `expected_row_version`，更新与事件写入同一事务。重复审批、过期版本和非法转换返回 409。

审批需要 `approval_note`；拒绝需要 `rejection_reason`。拒绝候选只表达其不适合进入后续数据准备流程，不表达产品不合格。归档只允许来自 `approved` 或 `rejected`。

## 4. candidate_type

- `confirmed_case`：全部缺陷为 confirmed，或成功执行检测的无缺陷确认。
- `corrected_case`：至少一个 corrected，且没有 unresolved。
- `false_positive_case`：修正只由 false_positive 构成，可包含其他 confirmed 实例。
- `unresolved_case`：缺陷判断全部为 unresolved。
- `rejected_sample`：record_decision 为 rejected。
- `mixed_case`：确定结论与 unresolved 同时存在，或无法归入上述稳定类别。

## 5. training_eligibility

集中判定结果为 `eligible`、`conditionally_eligible`、`not_eligible` 或 `unknown`。`completed` 本身不等于 `eligible`。

`eligible` 要求有效结构化结论、原图文件存在、缺陷引用可追溯、保留实例类别明确、没有 unresolved/rejected、没有自由文本类别校验风险，并保留足够检测标注与模型版本信息。

以下情况保守判为 `conditionally_eligible`：

- corrected 的 final_class 尚未经过类别目录校验；
- 使用 `legacy_index:n` 兼容引用；
- 缺少检测模型版本；
- bbox 不能完整支撑检测任务；
- false_positive 仍需负样本专项审核。

unresolved、rejected、缺失原图、缺陷无法对应或最终类别不完整判为 `not_eligible`。`unknown` 为未来无法可靠评估的历史兼容数据预留；系统不会把未知情况静默提升为可训练。

## 6. 各训练任务适用性

`task_eligibility_json` 独立表达 classification、detection、segmentation 和 anomaly_detection，每项使用 `eligible`、`conditional`、`not_eligible` 或 `unknown`。

- classification：confirmed 且类别明确时可用；自由文本 corrected 在规范化前为 conditional；纯 false_positive 不形成分类标签。
- detection：bbox 完整的 confirmed 可用；corrected 因本轮没有人工编辑 bbox，保持 conditional；false_positive 仅作为待审核负样本候选。
- segmentation：只有 mask 引用存在时才可能为 conditional，本轮不把辅助或跨数据集 mask 自动认定为正式分割标签。
- anomaly_detection：默认 unknown；false_positive 明确为 not_eligible，绝不自动作为 PatchCore 正常样本。

## 7. 类别规范化

候选保留人工提交的原始 `final_class`。自由文本修正默认：

- `normalized_class = null`；
- `class_validation_status = unvalidated`；
- 总体训练可用性最高为 `conditionally_eligible`。

审批 API 可以显式提交 `{原始类别: 规范类别}` 映射。映射完整时分类适用性可更新为 eligible，但检测适用性仍可能因 bbox 未经复核而保持 conditional。当前版本不建立类别目录、不自动创造类别，也不根据字符串相似度猜测映射。

## 8. 候选摘要与安全边界

候选保存安全原图 URL、原始类别/bbox/mask 状态/几何摘要、人工结论、风险、可信度、质量、模型标识、训练适用性和原因。它不保存图片字节、完整原始 result JSON、模型权重路径或服务器绝对路径。

## 9. API

- `GET /api/case-candidates`
- `GET /api/case-candidates/{candidate_id}`
- `GET /api/case-candidates/{candidate_id}/events`
- `POST /api/case-candidates/from-review/{review_id}`
- `POST /api/case-candidates/{candidate_id}/approve`
- `POST /api/case-candidates/{candidate_id}/reject`
- `POST /api/case-candidates/{candidate_id}/archive`

列表支持 status、candidate_type、training_eligibility、record_id、review_id、limit 和 offset。

## 10. 审计与身份限制

`case_candidate_events` 记录 CREATED、APPROVED、REJECTED、ARCHIVED。当前系统没有正式身份认证，`actor_id` 保持可空，不能伪造系统用户或管理员身份。

## 11. 与 hard_cases 的关系

`hard_cases` 是旧功能，和 `case_candidates` 完全独立。本工作流不读取、迁移或同步写入 hard_cases。未来如需迁移，应建立显式命令、默认 dry-run，并提供幂等与对账报告。
