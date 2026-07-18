# 证据约束的只读 AI 分析服务 V1

## 1. 设计目标

分析服务只接收用户问题和被选择的业务实体 ID。服务端先调用 `agent_context_service` 构建并校验 `AgentContextV1`，LLM 永远不能直接访问 SQLite、legacy record 详情、事件 payload、operation log detail、报告 HTML、服务器文件或任意查询接口。

完整流程：

```text
AgentAnalyzeRequest
→ AgentContextV1 只读装配
→ 确定性基础 claims
→ 语义化上下文裁剪
→ 可选 provider
→ 结构化候选解析
→ evidence / coverage / 安全过滤
→ AgentAnswerV1
→ provider 异常时 deterministic fallback
```

本服务没有工具调用、写操作、图片多模态、开放式搜索、知识图谱或向量数据库能力。

## 2. AgentAnswerV1

`backend/app/schemas/agent_answer.py` 定义：

- `AgentClaimV1`：事实、推导、建议、不可用或冲突结论；
- `RecommendedActionV1`：只能使用第一版允许的七类人工确认建议；
- `AgentAnswerV1`：状态、摘要、claims、建议、实际引用的 EvidenceRef、系统限制、provider 元数据、证据覆盖率和 fallback 状态。

强制规则：

- factual、derived 至少引用一条证据；
- conflicting 至少引用两条证据；
- derived、advisory、unavailable、conflicting 必须提供 limitations；
- action 必须引用证据、要求人工确认，且不能包含可执行命令；
- claim/action 引用必须存在于 answer 的 `evidence_refs`；
- 输出文本禁止绝对路径、API key 和 HTML/script。

`summary` 由系统写入固定的非事实性总览，不采用 provider 自由文本；需要追溯的业务事实必须放在 claims 中。

## 3. Provider 抽象

`backend/app/ai/agent/provider.py` 提供厂商无关的 `AgentProvider` 协议：

```python
async def generate_answer(request: ProviderRequest) -> dict[str, Any]
```

业务服务不依赖厂商 SDK。当前仅提供可选的 `openai_compatible` HTTP adapter，厂商字段被隔离在 provider 目录中，业务 schema 不包含 `choices`、`messages` 等字段。请求中不提供 tools。

Provider 通过 `configs/agent_config.yaml` 选择。API key 和 endpoint 只从该配置指定的环境变量读取，status API 不返回两者，也不记录是否为空之外的任何密钥信息。

当前安全默认值：

```yaml
enabled: false
provider: disabled
allow_external_provider: false
fallback_enabled: true
retain_full_prompt: false
evidence_required: true
minimum_evidence_coverage: 0.8
```

因此当前项目没有实际配置或调用外部 LLM，离线环境仍可工作。

## 4. Prompt 版本

当前固定版本：`materialinspect-readonly-v2`。V2 在原只读证据约束上进一步禁止模型记忆补充、未提供的标准/牌号/参数、tool/function calls 和未声明输出字段；provider 配置见 `docs/agent_llm_provider_v1.md`。

系统 prompt 明确限制：

- 只能使用传入上下文；
- factual/derived 必须引用 EvidenceRef；
- 不得将风险解释成合格或不合格；
- 不得将模型分数解释成概率；
- PatchCore 高分不等于未知缺陷；
- YOLO 未检出不等于没有缺陷；
- 不得编造标准、材料性能、论文或工艺参数；
- 不得声称已修改、审批、训练、激活或执行其他操作；
- 数据不足时必须输出 unavailable。

Prompt 只包含 JSON 结构化投影，不包含完整 `AgentContextV1`、图片二进制、报告 HTML、原始数据库 JSON 或文件路径。

## 5. 上下文裁剪

裁剪不是对整个 JSON 字符串做字符截断。服务按以下顺序装配完整 JSON 对象：

1. 查询和所选实体 ID；
2. 确定性基础 claim 与其 EvidenceRef，按 claim/evidence 原子加入；
3. risk、confidence、review；
4. 检测、缺陷、量化和图像质量；
5. PatchCore；
6. case、report、system；
7. 未被基础 claim 使用的其余 EvidenceRef。

超出 `max_context_chars` 的块会整体省略。被裁掉的 EvidenceRef 不会继续出现在基础 claim 或被允许出现在 provider 输出中。发生裁剪时返回 `context_truncated` warning。

## 6. Evidence coverage

Provider 输出先作为不可信候选处理。服务会：

1. 检查 claim/action 结构；
2. 检查 evidence ID 是否属于实际发送给 provider 的证据集合；
3. 删除悬空引用、无证据 factual/derived、少于两条证据的 conflicting；
4. 删除缺少限制说明的 derived/advisory/unavailable/conflicting；
5. 计算 `有效 claim 数 / provider 候选 claim 数`；
6. coverage 低于配置阈值时返回 `partial`；
7. 没有任何合法 claim 或输出不是对象时改用 deterministic fallback。

免责说明不能挽救缺少证据或语义越界的 claim。

## 7. 安全过滤

生成前后均限制：

- Windows、UNC 和常见 Unix 服务绝对路径；
- API key 格式；
- HTML/script；
- `result_json`、`payload_json`、`snapshot_json`、`report_path` 等原始字段；
- 未提供的 GB/T、ISO、ASTM 标准编号；
- 未提供的强度、疲劳寿命、腐蚀速率等材料性能数据；
- 风险判定产品合格/不合格或判废；
- PatchCore 概率、发现或确认未知缺陷；
- “未检出所以无缺陷”；
- 声称已经修改、审批、训练、激活、删除或写入；
- shell、PowerShell、SQL 写命令等可执行建议。

命中后删除对应 claim/action 并加入 warning；必要时返回 partial、refused 或 fallback。

## 8. Deterministic fallback

以下情况触发 fallback：

- provider 未启用或密钥未配置；
- provider 超时；
- 网络或 provider 错误；
- 输出不是 JSON 对象；
- 输出没有合法的证据约束 claim。

fallback 从 `AgentContextV1` 直接生成 `AgentAnswerV1`，覆盖检测状态、缺陷数和类别、图像质量、风险、可信度、人工复核可用性、PatchCore、报告和系统状态。每条事实仍引用 EvidenceRef，`fallback_used=true`，provider 明确标记为 `deterministic_fallback`，不会伪装成 LLM 回答。

Fallback 不生成根因、工艺优化或自动判废建议。

## 9. API

### POST `/api/agent/analyze`

唯一允许的输入字段：

```json
{
  "query": "总结这条检测记录。",
  "record_id": "REC_...",
  "review_id": null,
  "case_id": null,
  "experiment_run_id": null,
  "include_system_status": false
}
```

至少提供一个实体 ID，或明确设置 `include_system_status=true`。请求不接受原始 context、自定义 system prompt、API key、文件路径或任意数据库查询。额外字段由 strict schema 返回 422，验证错误只返回字段位置和消息，不回显被拒绝的值。

状态码：

- 200：completed、partial、refused 或有结构化说明的 unavailable；
- 404：实体不存在；
- 422：请求、实体组合或上下文不合法；
- 503：provider 不可用且 fallback 被禁用，或安全配置不可读取。

### GET `/api/agent/capabilities`

公开支持主题、禁止能力和允许的 action type。

### GET `/api/agent/status`

公开 enabled/provider/model、是否配置、fallback、证据阈值和 prompt 版本；不公开 endpoint、环境变量内容或 API key。

## 10. 支持的问题范围

支持：

- 当前图片检测到了什么；
- 为什么需要人工复核；
- 如何理解风险与可信度；
- PatchCore 实验结果的含义；
- 当前证据是否完整；
- 下一步需要人工检查什么；
- 汇总检测记录；
- 实验结果能否用于生产；
- 报告和系统健康状态。

暂不支持：开放百科、无上下文标准查询、论文检索、工艺优化计算、性能预测、系统状态修改和跨数据库自由搜索。此类问题返回 `refused`。

## 11. 数据保留与审计

第一版不新增数据库表，不将对话、prompt、context 或 answer 写入业务数据库。

仅使用 Python 结构化日志记录：request ID、provider、model、prompt version、实体 ID、延迟、状态、fallback、coverage、错误码和时间。禁止记录 API key、endpoint、用户问题正文、完整 prompt、完整 answer、原始 context、图片内容或服务器路径。

## 12. 当前限制

- 未实际配置外部 LLM；当前运行使用 deterministic fallback；
- provider 成功路径由离线 fake provider 验证；
- 当前数据库没有真实 review、candidate、formal case 行，不能声称这些路径通过真实数据验收；
- 不支持图片多模态输入；
- 不支持知识库、工具调用或开放式网络访问；
- 分析建议不能替代材料工程师和现场质检人员判断。

## 13. 验收

```powershell
python scripts/test_agent_context_v1.py
python scripts/test_agent_context_service_v1.py
python scripts/test_agent_reasoning_service_v1.py
python -m compileall backend/app
```

Agent reasoning 测试使用真实 record 和 PatchCore run，模拟 provider 成功、超时和非法响应，并验证业务表逐行摘要及 SQLite SHA-256 前后不变。HTTP 测试使用不运行 FastAPI lifespan 的 ASGI transport，避免触发数据库初始化或 seed。

## 14. 任务 8A-4 前端建议

- 前端只提交 query 和实体 ID，不保存或拼装 AgentContext；
- claims 逐条展示 EvidenceRef 标号，并提供证据摘要展开区；
- 显著展示 status、fallback、coverage、context_truncated 和人工复核标记；
- PatchCore、风险、可信度和案例使用固定边界提示；
- recommended action 只显示为人工建议，不渲染为可自动执行按钮；
- refused/unavailable/503 使用不同空状态，不把 fallback 误标为在线 AI；
- 不在浏览器存储 API key、system prompt、完整 prompt 或敏感上下文。
