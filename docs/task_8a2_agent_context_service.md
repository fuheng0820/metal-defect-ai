# 任务 8A-2：只读 AgentContextV1 装配服务与聚合 API

## 实现范围

本轮实现 `AgentContextV1` 的只读上下文装配服务和 GET 聚合 API，不包含 LLM、前端、数据库迁移或业务数据写入。

核心服务：`backend/app/services/agent_context_service.py`

- `build_record_context(record_id)`
- `build_review_context(review_id)`
- `build_case_context(case_id)`
- `build_experiment_context(run_id)`
- `build_system_context()`
- `build_combined_context(...)`

服务先解析 case/review 的实体关系，再读取关联 record；任何显式 ID 与关联 ID 不一致都会返回选择错误，禁止拼接不属于同一证据链的业务实体。

## 读取优先级

检测结果只调用 `record_service.get_inspection_result_v1()`：

1. 优先验证并使用持久化 `result_v1_json`；
2. V1 缺失或损坏时，从 legacy `result_json` 在内存中转换；
3. 历史可信度缺失时在内存中按当前规则派生；
4. 转换和派生结果不回写、不修改历史记录；
5. 装配前再次通过 `inspection_result_to_public_dict()` 清除私有路径。

通用 `GET /api/records/{record_id}` 没有被复用。

## 窄字段投影

为避免“读取后再删除”的宽边界，新增加了两个只读投影：

- `get_report_metadata_public(record_id)`：SQL 只选择 `report_id`、`record_id`、`report_url`、`created_at`，不选择 `report_path`；
- `list_operation_logs_public(limit)`：SQL 只选择 `log_id`、`action`、`operator`、`created_at`，不选择 `detail`。

review、case、PatchCore 只抽取形成摘要所需的白名单字段；不读取 event 接口，不向上下文复制 conclusion/snapshot/event payload。PatchCore run 中的 source hash、device、error_message 等非必要字段不会进入上下文。

## API

统一前缀：`/api/agent-contexts`

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/records/{record_id}` | 检测、风险、可信度和报告上下文 |
| GET | `/reviews/{review_id}` | 复核摘要及关联检测上下文 |
| GET | `/cases/{case_id}` | 案例摘要、关联复核和检测上下文 |
| GET | `/experiments/{run_id}` | PatchCore 隔离实验上下文 |
| GET | `/system` | 健康快照；可带公开操作日志摘要 |
| GET | `/combined` | 按所选 ID 聚合兼容证据链 |

公共参数：

- `query`：最长 4000 字符；
- `request_id`：最长 128 字符；
- `include_system`：是否附带当前健康快照；
- system/combined 的 `operation_log_limit`：0–100，只有 system 被包含时有效。

成功响应沿用统一 envelope：

```json
{
  "success": true,
  "message": "只读检测上下文已装配。",
  "data": {
    "context_version": "1.0",
    "request_id": "AGREQ_...",
    "evidence_refs": []
  }
}
```

不存在的实体返回 404；选择器冲突、记录不可解析或契约校验失败返回 422。错误同样使用 `{success, message, data}` envelope，且不会包含内部异常路径。

## 证据策略

检测上下文至少产生记录概况、图像质量、风险、可信度和逐缺陷 EvidenceRef；报告、复核、案例、PatchCore、health 和公开操作日志分别产生独立 EvidenceRef。摘要中的 `evidence_ids` 必须解析到同一上下文目录。

固定语义包括：

- 可信度是未校准工程规则，不是概率；
- 风险是启发式复核优先级，不是产品合格结论；
- 案例是历史参考，不是标准答案；
- PatchCore 是隔离实验，分数是原始 patch 距离；超过阈值不等于发现未知缺陷；
- health 只是装配时点快照，不代表长期稳定或模型质量。

## 验收

```powershell
python scripts/test_agent_context_v1.py
python scripts/test_agent_context_service_v1.py
python -m compileall backend/app
```

服务验收使用当前真实 record、report、PatchCore run 和 operation logs，检查：

- 单记录、实验、系统和 combined 装配；
- GET API envelope 与 404 错误 envelope；
- EvidenceRef 完整性；
- 不存在原始 JSON、event payload、log detail、report path 或非空私有路径；
- PatchCore 模型保持 `active=false`、`validated=false`；
- SQLite 文件 SHA-256 在全部读取前后保持一致。

由于当前数据库没有真实 review、candidate、formal case 数据，本轮不能声称这三类上下文通过了真实业务数据验收；其装配逻辑依据现有 schema 和读取服务实现，待出现真实记录后补充端到端验证。
