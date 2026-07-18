# Training Retry and Cancel V1

Retry 与 resume 不同：`POST /runs/{run_id}/retry` 从冻结 DatasetVersion 和相同 config snapshot 重新开始，不加载 checkpoint。PatchCore 只能 retry，并重新构建 memory bank、重新标定 threshold；不得称为 resume。retry/resume 均消耗 attempt，初始 attempt=1，受 `max_attempts`、`UNIQUE(job_id,attempt)`、`BEGIN IMMEDIATE`、job row_version 和 latest_run_id 共同约束；并发请求只允许一个胜出。没有自动重试、OOM 自动改 batch 或自动创建 attempt。

queued run 直接 cancelled；preparing/running/evaluating 先进入 cancelling。Worker 写 `CANCEL_SIGNAL_SENT`，Linux 对独立 process group 发 SIGTERM，Windows 对 `CREATE_NEW_PROCESS_GROUP` 发 CTRL_BREAK；grace period 后使用 psutil 精确枚举本 run 子树并 kill，回退也只处理受控进程组，并写 `CANCEL_FORCE_TERMINATED`。重复取消 cancelling/cancelled 是幂等的。最终释放 lease、保留日志，且取消分支在成功登记之前返回，不能再写 `RUN_SUCCEEDED`。

CLI `manage_training_jobs_v1.py` 支持 show-run、tail-logs、list-checkpoints、verify-checkpoint、resume、retry、cancel-run；所有写操作要求 `--apply`。
