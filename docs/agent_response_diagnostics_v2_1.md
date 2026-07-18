# Agent Provider 响应诊断 V2.1

本诊断只用于只读 Provider 联调，不属于 `AgentAnswerV1` 业务 Schema，也不向前端增加字段。

每次收到 Provider 响应后，服务在 Python 结构化日志中记录 `agent_provider_response_diagnostics`。内容仅包括校验布尔值、字段名、稳定规则码、字符数、耗时、证据覆盖率、上下文压缩计数，以及被拒绝项目的 topic、claim_type 和最多 80 字符的脱敏摘要。不得记录完整 Prompt、完整响应、AgentContext、Authorization、API Key 或服务器路径。

诊断阶段：

1. HTTP 与 JSON：`provider_http_success`、`json_parse_valid`、`response_char_count`。
2. 结构：`schema_valid`、`unknown_fields`、`missing_required_fields`、`claim_types_valid`。
3. 证据：`evidence_ids_valid`、三类 claim 证据约束、`evidence_coverage`。
4. 行动与语义：`recommended_actions_valid`、`semantic_filter_valid`、`rejected_rule_codes`。
5. 运行：`provider_latency_ms`、`latency_ms`、`fallback_reason`。
6. 压缩：`prompt_chars_before_compression`、`prompt_chars_after_compression`、证据数量前后值。

稳定错误码包括：

- `PROVIDER_RESPONSE_NOT_JSON`
- `PROVIDER_SCHEMA_INVALID`
- `PROVIDER_MISSING_REQUIRED_FIELD`
- `PROVIDER_UNKNOWN_FIELD`
- `PROVIDER_UNKNOWN_EVIDENCE_ID`
- `PROVIDER_FACTUAL_CLAIM_WITHOUT_EVIDENCE`
- `PROVIDER_DERIVED_CLAIM_WITHOUT_EVIDENCE`
- `PROVIDER_CONFLICTING_CLAIM_INSUFFICIENT_EVIDENCE`
- `PROVIDER_UNSUPPORTED_ACTION_TYPE`
- `PROVIDER_EVIDENCE_COVERAGE_LOW`
- `PROVIDER_FORBIDDEN_QUALIFICATION`
- `PROVIDER_FORBIDDEN_ANOMALY_PROBABILITY`
- `PROVIDER_FORBIDDEN_UNKNOWN_DEFECT_CLAIM`
- `PROVIDER_EXECUTION_CLAIM`
- `PROVIDER_RESPONSE_TOO_LARGE`

`scripts/test_agent_provider_connection.py` 会在每个顺序联调结果中附带相同的安全诊断，不输出原始响应。
