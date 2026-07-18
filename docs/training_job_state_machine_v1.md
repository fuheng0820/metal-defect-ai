# TrainingJob 与 TrainingRun 状态机 V1

## Job

允许迁移：draft→validating/cancelled；validating→queued/blocked/cancelled；blocked→validating/cancelled；queued→active/cancelling/cancelled；active→succeeded/failed/cancelling；cancelling→cancelled/failed；succeeded/failed/cancelled→archived。

公共 12C API 最远只能正常推进到 queued。queued→active 仅为 12D 内部 claim 契约保留；公共 API 没有对应入口。非法迁移返回 409。

## Run

允许迁移：queued→preparing/cancelling/cancelled；preparing→running/failed/cancelling；running→evaluating/failed/cancelling/interrupted；evaluating→succeeded/failed/cancelling；cancelling→cancelled/failed；orphaned→failed。

succeeded、failed、cancelled 不可复活。interrupted/orphaned 的后续执行必须创建新的 attempt 和 run_id；12C 不提供 retry/resume。

## 取消和并发

draft/blocked 可直接 cancelled。未领取 queued Job 和 Run 在一个事务内 cancelled。active 取消只进入 cancelling 并设置 `cancel_requested=true`，明确 `cancellation_complete=false`，不声称训练进程已终止。终态重复取消统一返回 409。

所有写操作使用 expected row version。Job 在 validating 状态充当 submit 互斥门；`UNIQUE(job_id,attempt)` 是第二层防护。事件和对应状态修改同事务提交。

TrainingEvent 禁止 UPDATE/DELETE；Run sequence 唯一递增。Job 全事件按 SQLite append 顺序读取，Run 事件按 sequence 读取。

