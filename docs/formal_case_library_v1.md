# 正式案例库 V1

## 1. 实体边界

系统中的五层数据必须保持分离：

1. `inference_records`：不可变的原始检测结果，V1 结构为 `InspectionResultV1`。
2. `review_tasks`：人工复核过程与最终 `ReviewConclusionV1`。
3. `case_candidates`：由 completed 复核生成的审核中间层。`approved` 只表示允许继续数据准备。
4. `cases`：长期保存、可查询、可发布和可归档的正式案例资产。
5. dataset item：未来经过标注审核和数据集版本冻结后形成的训练样本，本版本不创建。

因此，approved candidate 不等于正式案例，published case 也不等于训练样本。正式案例只提供后续检索、统计和数据准备的可追溯来源。

## 2. 数据表

### cases

`cases` 以 `case_id` 为稳定标识，`candidate_id` 唯一。它保留 `record_id`、`review_id`、`candidate_id` 三个来源 ID，以及：

- 案例状态、类型和版本；
- 可人工补充的标题、材料、牌号、工艺、批次和设备信息；
- 多缺陷最终类别、缺陷、几何、质量、风险、可信度和模型摘要；
- 安全图片与 artifact URL；
- 不可变的结构化人工结论和候选审核摘要；
- 各训练任务适用性、证据状态和训练相关性；
- 乐观锁 `row_version` 及时间字段。

正式案例不保存模型权重路径、服务器绝对路径、完整数据库 JSON 原文或用户目录。

### case_versions

每个内容版本保存完整安全快照、变更说明和可空 `actor_id`。创建时写入版本 1；draft 元数据每次更新时 `case_version + 1` 并写入新快照。`UNIQUE(case_id, case_version)` 防止重复版本。

发布和归档不改变案例内容，因此不增加 `case_version`，只增加并发控制用的 `row_version` 并写审计事件。

### case_events

事件包括：

- `CASE_CREATED`
- `CASE_UPDATED`
- `CASE_PUBLISHED`
- `CASE_ARCHIVED`

事件和对应写操作处于同一事务，保存状态转换、内容版本、有限摘要及可空操作人。当前系统没有身份认证，调用方未提供 actor 时保持 `null`，系统不伪造管理员或用户身份。

## 3. 创建与来源规则

正式案例通过显式 `create_case_from_candidate(candidate_id)` 创建。选择显式创建而不是审批后自动创建，可以保持候选审批事务独立，并避免新案例逻辑影响现有复核和候选链路。

创建规则：

- candidate 必须存在且状态为 `approved`；
- 同一 candidate 重复调用返回原 case，不增加版本或事件；
- record 必须存在；
- review 必须为 `completed` 并具有有效结构化结论；
- record、review、candidate 的来源 ID 必须一致；
- candidate 与 review 中的结构化结论必须一致；
- 默认创建 `draft`、`case_version=1`、`row_version=1`；
- 创建不修改 record、review 或 candidate；
- 不创建 dataset item、标签文件或训练任务。

候选创建案例后即使独立归档，也不会删除或修改既有正式案例。rejected candidate 不能创建正式案例；`unresolved_case` 和 `rejected_sample` 只有在候选被显式批准后才可形成案例资产。

## 4. 状态机

合法转换为：

```text
draft -> published -> archived
draft ------------> archived
```

禁止 published 退回 draft、archived 重新启用、重复发布和重复归档。所有更新、发布和归档均要求 `expected_row_version`；过期版本或非法转换返回 409。

draft 可更新 `title`、`material_type`、`material_grade`、`process_type`、`batch_id` 和 `equipment_info`。更新必须提供 `change_note`，并增加内容版本。record、review、candidate、原始检测证据和人工结论均不可更新。published 和 archived 不允许直接编辑。

发布要求：

- 当前状态为 draft；
- title 非空；
- material_type 非空，确实未知时应明确填写 `unknown`；
- case_type 合法；
- evidence_status 不能为 unknown；
- publish_note 非空。

归档允许来自 draft 或 published，archive_reason 必填，案例不被删除。

## 5. 多缺陷最终类别摘要

`final_class_summary_json` 不使用单一 `final_label`，而是保存：

- confirmed 类别计数；
- corrected 原始自由文本类别计数；
- 规范化 corrected 类别计数；
- false_positive 数量；
- unresolved 数量；
- 原始类别到规范类别的显式映射；
- 类别校验状态；
- 每个 defect 的原类别、人工决定、原始修正类别、规范类别、有效最终类别和说明。

系统不自动创建类别，也不使用字符串相似度猜测类别映射。

## 6. evidence_status

证据状态只描述案例证据完整度，不判断产品合格与否。

- `sufficient`：有安全原图引用，结构化结论可验证，所有 defect 引用可追溯，类别已校验，模型版本和分割证据没有已知缺口。
- `partial`：类别未校验、模型版本缺失、使用 `legacy_index`、检测框未人工复核、误检仍需负样本审核、unresolved/rejected 有明确说明，或部分分割证据缺失。
- `insufficient`：原图缺失、defect 无法对应、结构化结论损坏，或 unresolved/rejected 缺少说明。
- `unknown`：为未来无法可靠评估的历史数据预留。当前创建流程对可验证来源给出前三种明确结果。

发布只禁止 `unknown`；发布不会提升或改写 evidence_status。

## 7. training_relevance

训练相关性基于候选训练适用性保守映射：

| candidate training_eligibility | case training_relevance |
| --- | --- |
| eligible | recommended |
| conditionally_eligible | conditional |
| not_eligible | not_recommended |
| unknown | unknown |

`unresolved_case` 和 `rejected_sample` 始终为 `not_recommended`。各任务的 classification、detection、segmentation 和 anomaly_detection 适用性另存于 `task_eligibility_json`，不会被总体字段覆盖。案例发布不改变任何训练相关字段。

## 8. API

- `GET /api/cases`
- `GET /api/cases/{case_id}`
- `POST /api/cases/from-candidate/{candidate_id}`
- `PATCH /api/cases/{case_id}`
- `POST /api/cases/{case_id}/publish`
- `POST /api/cases/{case_id}/archive`
- `GET /api/cases/{case_id}/events`

列表支持 status、case_type、material_type、process_type、training_relevance、evidence_status、final_class、record_id、candidate_id、limit 和 offset。`final_class` 在结构化类别摘要中精确匹配文本值。

错误沿用统一响应包络。不存在返回 404，非法状态或版本冲突返回 409，Schema 或业务校验失败返回 422。

## 9. 与旧结构和未来功能的关系

旧 `hard_cases` 与正式案例库完全独立：本版本不读取、不迁移、不双写、不删除。未来导入必须使用独立、默认 dry-run、可幂等且可对账的迁移工具。

本版本没有相似案例检索、向量数据库、正式类别目录、dataset item、数据集版本、标签生成、训练启动或 PatchCore 接入。材料和工艺信息可能为空，后续只能在 draft 阶段由人工补充。
