# Training Runtime Observability V1

每个 attempt 使用 `runtime/training/runs/<run_id>/logs/`，包含滚动的 `runner.stdout.log`、`runner.stderr.log`、`worker.log` 和 `structured_events.jsonl`。记录是 UTF-8 JSONL，字段为时间、source、level、message；每片默认 2 MiB、最多 8 片，只追加不覆盖。Runner stdout/stderr 由专用线程实时消费，因此不会先落未脱敏 raw 文件，也不会因 pipe 无消费者阻塞。

集中脱敏覆盖 Authorization/Bearer、API Key/DeepSeek Key、token/secret/password 赋值、Windows/Linux 用户目录、SQLite/数据库绝对路径、runtime 路径及 URL credential query；SHA-256 保留。API 返回前再次过滤。日志写入失败以 `TRAINING_LOG_WRITE_FAILED` 终止 attempt，不能伪造成功。

`TrainingEvent` 是状态与进度真值，日志只用于诊断。进度被限制在 0–1 且非终止异常事件单调不降；Runner只按 epoch/固定心跳写 SQLite，不按 batch 写。`GET /api/training/runs/{run_id}/events?after_sequence=` 提供事件轮询，`/logs` 与 `/logs/tail?source=&after_cursor=` 提供跨分片游标轮询。cursor 不接受路径，非法值返回 422，单次最多 1000 条。

12F 可每 1–3 秒轮询 events，并为每个 source 保存独立 `next_cursor`；终态后停止高频轮询。SQLite V1 不承诺多主机高频流式事件，未提供 SSE/WebSocket。
