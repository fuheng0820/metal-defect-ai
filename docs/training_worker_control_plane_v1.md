# Training Worker 控制面 V1

Worker 由 `python -m backend.app.training.worker --once|--loop` 独立启动；FastAPI 不创建线程或子进程。V1 只支持本机 `local_sqlite`，持久 `worker_id` 与每次启动生成的 `process_instance_id` 分离，数据库只保存脱敏主机别名。生产配置默认 `enabled=false`，平台启动不会自动启动 Worker。

领取通过 SQLite `BEGIN IMMEDIATE` 短事务完成：按优先级、排队时间和 run_id 排序，同时提交 run `preparing`、job `active`、Worker 计数、资源租约与 `RUN_CLAIMED`。大 manifest 复核在领取事务之后执行。公共 API 仅提供 Worker 与资源的 GET 摘要，不暴露 claim、heartbeat 或状态写接口。
