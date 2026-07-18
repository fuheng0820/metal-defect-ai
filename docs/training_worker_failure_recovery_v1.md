# Training Worker 异常恢复 V1

`python -m backend.app.training.worker --reconcile` 检测过期 Worker、lease 和 run 心跳。`preparing/running/evaluating/cancelling` run 失联后进入 `orphaned`，job 进入 `failed`，写入 `RUN_ORPHANED` 并过期租约。该操作幂等且不自动重排队、不创建 retry、不伪造 cancelled，也不承诺终止其他主机进程。health 始终只读，不触发 reconcile。
