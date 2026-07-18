# 任务 8A-1：只读 AI 智能体输入契约与证据链审计

## 1. 审计结论

本轮审计基于实际代码、SQLite 只读查询和前端适配器检查，不以 README 作为运行事实。当前平台已有足够的结构化结果供第一版只读智能体使用，但现有通用详情接口并不都适合直接作为智能体输入。智能体必须经过“来源白名单 → 字段投影 → 脱敏 → 证据引用 → `AgentContextV1` 校验”，不得直接读取数据库行或把任意 API 响应整体转交给模型。

本轮没有实现 LLM、智能体 API 或前端功能，也没有写数据库。SQLite 审计前后 SHA-256 均为：

`5D0D207E4BDAFA32894253BA8C8BB1673D5AE32B0DE642E7742A0D5371A9A7AF`

实际数据概况（审计时点 2026-07-16）：

| 实体 | 行数 | 可验证程度 |
|---|---:|---|
| `inference_records` | 20 | 可用实际记录验证 |
| `reports` | 20 | 可用实际记录验证 |
| `patchcore_experiment_runs` | 1 | 可用实际实验运行验证 |
| `operation_logs` | 52 | 可用实际日志验证 |
| `models` | 5 | 可用实际模型记录验证 |
| `review_tasks` / `review_events` | 0 / 0 | 仅能按 schema、服务与测试审计 |
| `case_candidates` / events | 0 / 0 | 仅能按 schema、服务与测试审计 |
| `cases` / versions / events | 0 / 0 / 0 | 仅能按 schema、服务与测试审计 |

因此，不能声称人工复核、候选案例和正式案例在当前这份数据库中已有可供智能体消费的真实业务样本。缺失数据必须形成 warning，不能用示例或推测补齐。

## 2. 数据源审计矩阵

| 模块 | 当前入口或存储 | 可进入上下文的内容 | 必须排除或降级的内容 | 结论 |
|---|---|---|---|---|
| `InspectionResultV1` | `GET /api/records/{id}/inspection-result` | 公开版 V1 的质量、检测、量化、风险、可信度、复核预留、公开 artifact URL | `source_path`、`weights_path`、artifact `path`、扩展中的绝对路径 | 首选正式检测来源 |
| `inference_records` | SQLite、记录服务 | 只能由服务投影为公开 V1；可引用记录 ID、创建时间、状态 | `result_json`、`result_v1_json`、原始数据库行 | 智能体不得直连表 |
| record 详情 API | `GET /api/records/{id}` | 不直接使用 | 该接口展开 legacy `result_json`，字段边界过宽 | 禁止作为 Agent 输入 |
| review | review detail API 与服务 | 任务状态、优先级、路由原因摘要、逐缺陷结论计数、记录级人工结论、时间 | 原始事件 `payload`、内部路径、完整快照 | 只允许白名单摘要 |
| case candidate | candidate detail API 与服务 | 状态、来源 ID、质量等级、证据完整性、建议用途摘要 | 完整 `original_prediction`、完整 `review_conclusion`、event payload | 候选不是正式案例，必须标注临时性 |
| formal case | case detail API 与服务 | 版本、状态、类型、证据状态、训练相关性、最终类别摘要 | 完整 snapshot/event payload、私有路径 | 即使 published 也不是正式标准答案 |
| reports | report API、`reports` | 是否可用、公开 `report_url`、创建时间、类型 | `report_path`、HTML 中未结构化内容作为新事实 | 报告只是展示派生物，不增加证据权重 |
| PatchCore 实验 | experiment model/run API | 实验模型身份、运行状态、原始距离分数、阈值比较、数据集/域匹配、限制 | 模型 artifact 路径、错误中的路径、把分数称为概率或未知缺陷 | 只能作为隔离实验结果解释 |
| system health | `GET /api/system/health` | 观测时间、总体状态、数据库/检测器/分割器可用性、激活模型 ID | 凭一次健康检查推断长期可用性 | 必须带观测时间和 freshness |
| 前端详情适配器 | inspection/review/candidate/formal case adapters | 证明前端已按结构化字段和公开 URL 消费 | 不能把前端 adapter 当安全边界；legacy inspection adapter 有重复对象键 | 后端必须独立执行投影和校验 |
| 公共路径脱敏 | result/review/case/experiment services | `/storage/`、`/api/`、`http(s)` 公开 URL | 盘符路径、UNC、Unix 服务路径、weights/source/report/dataset/artifact path | 已有局部保护，但尚未形成统一边界 |
| `operation_logs` | `GET /api/system/logs`、SQLite | 未来最多允许 log ID、action、operator、created_at 的必要摘要 | 当前 API 的原始 `detail` | 当前接口禁止直接输入智能体 |

补充事实：PatchCore 当前记录为 experimental、`active=false`、`validated=false`，基于 KSDD2 小样本，非冷轧钢生产模型。无正式 PatchCore 模型可被智能体表述为生产能力。

## 3. AgentContextV1

权威机器可校验定义位于 `backend/app/schemas/agent_context.py`。顶层字段如下：

- `context_version`：固定 `1.0`；
- `request_id`、`query`；
- 四类可空选择器：record、review、case、experiment run；
- 可空的 `inspection_result`、可信度、风险、复核、案例、PatchCore、报告和系统状态摘要；
- `evidence_refs`：上下文内唯一的证据目录；
- `warnings`、`data_freshness`、`access_scope`、`extensions`。

强制规则：

1. 所有摘要至少有一个 `evidence_id`，且必须解析到本上下文的 `evidence_refs`；
2. `inspection_result` 存在时，必须有对应 record 的 EvidenceRef，且 record ID 与选择器一致；
3. review、case、PatchCore run 的摘要 ID 必须与选择器一致；
4. 禁止原始 JSON 列名、非空私有路径字段和服务器绝对路径进入上下文任意扩展；
5. access scope 固定为只读，数据库写、外部副作用和 LLM 均固定为 false；
6. 风险、可信度、PatchCore 和案例语义通过不可改写的 literal 字段固化。

`extensions` 只是版本兼容扩展口，不是绕过白名单的通道；它同样受递归脱敏和原始字段禁入校验。

## 4. EvidenceRef

每条 EvidenceRef 包含稳定证据 ID、证据类型、来源实体/ID、JSON field path、显示标签、短值摘要、可空公开 artifact URL、时间、证据可信层级、限制、可用性。`sensitive` 固定为 false；敏感证据应在装配阶段被排除，而不是标记后继续传递。

`confidence` 表示证据来源强弱，不是统计概率。其 `is_probability` 固定为 false。

推荐证据 ID 示例：

```text
EV_record.REC_001.risk
EV_record.REC_001.defect.D001.geometry
EV_review.REV_001.record_decision
EV_case.CASE_001.version.2.summary
EV_patchcore.RUN_001.score
EV_health.request_001.detector
```

未来生成层的每个事实性结论必须引用一个或多个 EvidenceRef，例如：

```json
{
  "text": "该记录需要人工复核。",
  "evidence_ids": ["EV_record.REC_001.review"],
  "uncertainty": "复核要求来自规则路由，不等同于产品不合格。"
}
```

本轮只定义输入侧证据目录；输出 claim schema 和逐句引用校验应在后续实现 LLM 层时单独落地，不能仅依赖提示词。

## 5. 允许与禁止的数据访问

### 允许的只读来源

- 公开版 `InspectionResultV1`；
- review detail 经专用投影后的摘要；
- case candidate/formal case 经白名单投影后的摘要；
- report 公开 URL 与元数据摘要；
- PatchCore 实验 model/run 经专用投影后的摘要；
- system health 的时点快照；
- operation log 未来的最小投影，不含 detail。

### 明确禁止

- 直接 SQL 或 ORM 整行读取后传给 LLM；
- `GET /api/records/{id}` 的完整响应；
- `result_json`、`result_v1_json`、`payload_json`、`snapshot_json`、`metadata_json`、`metrics_json` 原文；
- review/candidate/case event 的完整 payload；
- operation log 的 `detail`；
- `source_path`、`weights_path`、`artifact_path`、`report_path`、`image_path`、`dataset_path` 等服务器路径；
- POST、PATCH、DELETE 端点以及任何生成报告、启动推理、创建复核、审批案例、激活模型等副作用；
- 把 HTML 报告文本重新解释成超出结构化结果的新事实。

## 6. 语义和不确定性边界

| 数据 | 允许表述 | 必须同时说明 | 禁止表述 |
|---|---|---|---|
| YOLO confidence | 模型对该检测类别的原始置信分数 | 未校准，不能直接视作真实概率 | “有 92% 概率确有缺陷” |
| confidence summary | 工程规则给出的可信度状态/分数 | 可能为运行时派生；不是概率 | “系统结论准确率为 85%” |
| risk score | 启发式风险/复核优先级 | 非产品标准，需结合人工与工艺规范 | “产品合格/不合格” |
| segmentation/quantification | 像素域测量和当前 mask 的几何量 | mask 缺失、分割失败或域不匹配时应降级 | 在无有效 mask 时声称精确面积 |
| review | 某次人工复核结论 | human-authored；unresolved/cancelled 不能当定论 | 把路由原因当人工结论 |
| candidate/formal case | 历史参考案例及其版本 | 案例库不是规范或标准答案 | “案例证明当前记录必然属于某类” |
| PatchCore score | 原始 patch 距离及是否超过实验阈值 | experimental、provisional、模型域和验证状态 | “未知缺陷概率”或“发现了未知缺陷” |
| health | 某时点组件可用性 | 只代表 observed_at 时刻 | 推断长期稳定或检测质量 |
| report | 对结构化结果的展示 | 派生内容，不是独立证据 | 用报告重复计权增强结论 |

以下情况必须写入 `warnings` 或对应 EvidenceRef 的 `limitations`：来源不存在、数据过期、模型/分割未执行、人工结论未完成、案例证据不足、跨数据域、运行失败、artifact 不可用、可信度为运行时派生、字段来自兼容性回填。

## 7. 数据新鲜度

`data_freshness.assembled_at` 是上下文装配时间；`source_observed_at` 应分别记录：

- inspection：记录 `created_at`；
- review：最近 `updated_at` 或 `completed_at`；
- case：当前版本的更新时间；
- PatchCore：run 的完成/更新时间；
- report：报告 `created_at`；
- health：本次请求实际观测时间。

`stale` 不能用一个全局固定阈值替代业务判断。历史检测、复核和案例本来就是不可变或版本化事实；health 则应视为短时快照。第一版装配器应按来源设置阈值，并在 `notes` 中给出具体陈旧原因。

## 8. 建议的只读装配架构

```mermaid
flowchart LR
    Q["查询与已选择实体 ID"] --> V["选择器与只读权限校验"]
    V --> A["来源白名单适配器"]
    A --> P["字段投影与公共路径脱敏"]
    P --> E["EvidenceRef 构建器"]
    E --> C["AgentContextV1 校验"]
    C --> F["冻结的只读上下文"]
    F -. "后续任务，未实现" .-> L["LLM"]
    L -.-> G["逐结论证据引用校验"]
```

建议后续新增独立 `agent_context_service`，只调用现有服务的显式只读投影函数，不复用返回宽泛字典的通用详情函数。该服务不得接收任意表名、任意 field path 或任意 URL，也不得在缺数据时触发检测、报告生成、复核创建或实验推理。

## 9. 当前缺口与进入下一阶段的门槛

1. 尚无统一的 agent-facing 只读装配服务/API；
2. record legacy detail、event payload、operation log detail、report path 仍存在于现有通用接口，必须靠专用投影隔离；
3. 路径脱敏分散在多个服务，语义接近但实现不统一；
4. 当前数据库没有 review/candidate/case 实例，需准备真实、非伪造的验收样本后再做端到端验证；
5. 当前设置中的认证/授权不足以作为智能体数据权限边界，后续需要实体级访问校验；
6. 尚未定义输出 `AgentClaimV1` 和逐结论引用检查器；
7. 尚未定义上下文体积预算、截断策略和证据选择排序。

在以上门槛解决前，可以安全使用本轮 schema 生成和验证纯内存上下文，但不应把任何现有详情接口直接接到 LLM。

## 10. 验收方法

运行纯内存契约测试：

```powershell
python scripts/test_agent_context_v1.py
```

测试不连接数据库，覆盖有效上下文、schema 必填字段、只读 access scope、悬空证据、原始 JSON、绝对路径、私有 artifact/source path，以及风险、案例、PatchCore 的禁止语义。
