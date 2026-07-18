# 可选 OpenAI-compatible LLM Provider V1

## 1. 架构与默认状态

业务层只依赖 `AgentProvider` 协议。第一版提供 `OpenAICompatibleProvider`，使用标准 HTTP JSON 请求，不依赖厂商 SDK，也不把业务服务绑定到特定模型厂商。

默认配置为：

```yaml
mode: optional
provider: openai_compatible
base_url: https://api.deepseek.com
model: deepseek-v4-pro
allow_external_provider: true
fallback_enabled: true
```

当前比赛联调配置面向 DeepSeek OpenAI-compatible 接口。只有进程环境中存在 API Key 时才会访问外部 LLM；无 Key 时继续使用 `deterministic_fallback`。启用 provider 不会增加工具、数据库、搜索、知识图谱或图片读取权限。

## 2. 三种运行模式

- `disabled`：永不调用外部 LLM，始终使用确定性 fallback。
- `optional`：只有 `allow_external_provider=true` 且环境变量完整时才调用；配置缺失、超时、限流、网络故障、非法响应或安全拒绝时自动 fallback。
- `required`：仅用于受控测试。必须设置 `fallback_enabled=false`；provider 不可用时 `/api/agent/analyze` 返回 503。默认不得在比赛或生产演示中使用。

无网络环境不影响 disabled 或 optional fallback。

## 3. 环境变量

密钥和 provider 地址不写入 YAML、SQLite、前端或 Git。部署前由进程环境提供：

```text
MATERIALINSPECT_AGENT_API_KEY=
MATERIALINSPECT_AGENT_BASE_URL=
MATERIALINSPECT_AGENT_MODEL=
```

`BASE_URL` 应为兼容服务的 API 根地址，例如以 `/v1` 结尾；适配器自动追加 `/chat/completions`。也兼容已经以 `/chat/completions` 结尾的地址。

远程地址必须使用 HTTPS。本机 mock 服务允许 `http://127.0.0.1`、`http://localhost` 或 `http://[::1]`。URL 不允许包含用户名、密码、query 或 fragment，防止状态和异常中泄露敏感参数。

示例启用步骤：

1. 确认 `configs/agent_config.yaml` 保持 `mode: optional`、`allow_external_provider: true` 和 `fallback_enabled: true`。
2. 在启动平台的同一进程环境中设置上述三个变量；不得从聊天内容复制凭据给自动化工具。
3. 重启平台。
4. 通过 `GET /api/agent/status` 检查 `configured=true`；该接口不会主动探测外部网络。
5. 发起一次只读分析后，检查 `reachable`、`last_error_code` 及回答中的 `fallback_used`。

不得创建包含真实密钥的 `.env` 文件。

## 4. 请求边界

外发内容只来自经过裁剪和校验的 AgentContext 语义投影，包括当前问题、实体短标识、结构化摘要、规则化 claims 和 EvidenceRef 投影。调用前检查：

- 字符数和 evidence 数量上限；
- 绝对路径、API key 特征、HTML/script；
- `result_json`、`payload_json`、`report_path` 等原始字段；
- JSON 可序列化性。

不会发送原始数据库行、完整 result JSON、事件 payload、操作日志 detail、报告 HTML、图片二进制或服务器路径。

外部服务仍会收到经过脱敏的业务上下文和用户问题，可能涉及数据出境、第三方保留和隐私风险。部署方必须根据所在地区、数据类别、合同和供应商政策自行完成合规评估；未完成评估时应保持 `allow_external_provider=false`。

## 5. Prompt V2

固定版本为 `materialinspect-readonly-v2`，明确要求：

- 只使用当前上下文，不使用模型记忆补充事实；
- factual/derived 必须引用证据；
- 不足使用 unavailable，冲突使用 conflicting；
- 不编造标准编号、材料牌号、工艺参数或性能数据；
- 风险不是合格/不合格结论；
- PatchCore 分数不是概率，高分不能确认未知缺陷；
- YOLO 未检出不能推导为无缺陷；
- 不声称执行操作；
- 建议必须由人工确认；
- 禁止 tool calls、function calling、SQL、shell、PowerShell、HTML、Markdown 和自由文本。

## 6. 结构化响应与后处理

请求使用 `response_format={"type":"json_object"}`。Provider 必须返回单个 JSON 对象，且只能包含声明的 summary、claims、recommended_actions、limitations 和人工复核标记。

服务端随后执行：

1. JSON 与响应大小校验；
2. 顶层、claim 和 action 字段白名单；
3. AgentClaimV1 / RecommendedActionV1 类型约束；
4. evidence_id 存在性与 conflicting 双证据校验；
5. action_type 白名单及人工确认约束；
6. 越界语义、路径、密钥、HTML、虚构标准和命令过滤；
7. evidence coverage 计算；
8. AgentAnswerV1 最终校验。

混合响应中的违规 claim/action 会被删除，并将回答标为 partial 或给出安全过滤警告；若没有任何有效 evidence-backed claim、出现 tool call、结构非法或悬空证据，则整个 provider 结果被拒绝并进入 fallback。

## 7. 失败分类与 fallback

当前区分：

- `PROVIDER_NOT_CONFIGURED`
- `PROVIDER_EXTERNAL_NOT_ALLOWED`
- `PROVIDER_CONFIGURATION_INVALID`
- `PROVIDER_REQUEST_SAFETY_REJECTED`
- `PROVIDER_TIMEOUT`
- `PROVIDER_RATE_LIMITED`
- `PROVIDER_AUTHENTICATION_FAILED`
- `PROVIDER_SERVICE_ERROR`
- `PROVIDER_INVALID_RESPONSE`
- `PROVIDER_RESPONSE_SAFETY_REJECTED`

Optional 模式下这些错误不会向普通用户暴露异常堆栈，而是生成符合 AgentAnswerV1 的确定性回答。前端明确显示本次是否使用真实 LLM、fallback 原因或响应安全拒绝，绝不把 fallback 伪装成外部模型回答。

Provider 不无限重试，当前 `max_retries=0`。调用由异步超时和进程内 semaphore 保护，默认最多两个并发外部请求；同步 HTTP 工作在线程池执行，不阻塞 FastAPI 事件循环。

## 8. 状态 API

`GET /api/agent/status` 安全返回：

- `enabled`、`mode`、`provider_name`、`model`
- `configured`、`reachable`
- `fallback_enabled`、`prompt_version`
- `last_error_code`
- 证据约束与保留策略标记

`reachable=null` 表示本进程尚未产生可达性观测。接口不主动访问 provider，也不返回 API key、base URL、请求头、环境变量内容或异常堆栈。

## 9. 隐私、日志与保留

- `retain_full_prompt=false`
- `retain_full_response=false`
- 问题、context、完整 prompt 和完整回答不写业务数据库
- operation_logs 不保存对话正文
- 只记录 request ID、实体 ID、provider、model、版本、延迟、状态、coverage 和安全错误码
- API key、base URL、请求头和 provider 原始错误不进入元数据日志

开发调试也不得打印完整 prompt、response 或 Authorization header。

## 10. 离线测试

```powershell
python scripts/test_agent_llm_provider_v1.py
python scripts/test_agent_reasoning_service_v1.py
python scripts/test_agent_context_service_v1.py
node scripts/test_frontend_agent_v1.mjs
```

Provider 测试使用本机随机端口 mock HTTP server，覆盖成功、缺配置、超时、429、服务错误、非法 JSON、自由文本、悬空证据、无证据事实、语义越界、tool calls、required 503、密钥脱敏和数据库只读性，不依赖真实联网或真实 API key。

## 11. 当前不支持

- 工具调用和 function calling
- 联网搜索、论文检索和开放百科
- 知识图谱、向量数据库和 RAG
- 图片多模态输入
- 自动复核、审批、训练、模型激活和业务数据修改
- 长期对话记忆
