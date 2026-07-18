# DeepSeek Agent 本机联调验收 V1

验收日期：2026-07-16

## 配置

- Provider 类型：OpenAI-compatible HTTP
- 服务：DeepSeek
- OpenAI-compatible 基地址：`https://api.deepseek.com`
- 模型：`deepseek-v4-pro`
- 模式：`optional`
- `allow_external_provider=true`
- `fallback_enabled=true`
- Prompt：`materialinspect-readonly-v2`

`/anthropic` 属于 Anthropic 兼容格式，本项目 OpenAI-compatible provider 不使用该路径。

## 当前进程环境检查

- API key configured：false
- base URL configured：false
- model configured：false

检查仅判断环境变量名称是否存在，没有读取或记录变量内容、长度、前后缀或哈希。

## 联调结果

| 上下文 | 真实外部调用成功 | AgentAnswerV1 | Evidence 引用 | Coverage | Fallback |
| --- | --- | --- | --- | ---: | --- |
| 正式检测记录 | 否：当前进程未配置凭据 | 通过 | 通过 | 1.0 | configuration missing fallback |
| PatchCore 实验运行 | 否：当前进程未配置凭据 | 通过 | 通过 | 1.0 | configuration missing fallback |
| System-only | 否：当前进程未配置凭据 | 通过 | 通过 | 1.0 | configuration missing fallback |

真实 DeepSeek 调用尚未完成，不能声明 provider 可达或真实模型回答通过。当前结果证明无 Key 时三类上下文均保持可用且不会误发外部请求。

隔离失败 provider 测试结果：optional 模式成功触发 `service_error_fallback`，AgentAnswerV1、Evidence 引用与语义过滤均通过，coverage 为 1.0。该测试没有修改用户环境变量。

## 已完成的离线 Provider 回归

本机 mock HTTP 测试已覆盖：

- OpenAI-compatible 合法 JSON；
- AgentAnswerV1 与 evidence coverage；
- factual/derived 证据约束；
- 429、认证错误、超时、服务错误和非法 JSON fallback；
- 自由文本、tool calls、悬空 evidence 和越界结论拒绝；
- required 模式失败映射 503；
- optional 模式失败保持服务可用。

Mock 测试不访问 DeepSeek 或其他外部服务。

## 安全检查

- 未将 API Key 写入 YAML、代码、文档、SQLite 或 `.env`；
- 联调脚本不接受命令行 Key；
- 不打印 Authorization、请求体、完整响应或异常堆栈；
- 前端和 status API 不返回 Key 或 base URL；
- 日志只允许最小元数据，不记录 prompt/context/response；
- 未生成包含凭据的截图、acceptance JSON 或测试产物；
- 本轮未产生业务数据库写入。

## 安全联调命令

用户应在自己控制的 PowerShell 进程中设置环境变量后直接运行：

```powershell
python scripts/test_agent_provider_connection.py
```

不得把 Key 作为参数，也不得将终端环境或凭据截图发送到聊天。脚本只输出 provider 可达性、模型名、状态分类、Schema、Evidence coverage、fallback 和 latency。

## 当前限制

- 当前 Codex 进程没有检测到联调环境变量，因此没有执行真实 DeepSeek 请求；
- 外部服务会接收经过裁剪和脱敏的用户问题及结构化上下文，部署方仍需评估隐私、数据出境、供应商保留和费用；
- 不支持工具调用、联网搜索、知识图谱、向量数据库、多模态图片或业务写操作。
