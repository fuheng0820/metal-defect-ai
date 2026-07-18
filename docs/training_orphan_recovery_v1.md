# Training Orphan Recovery V1

Worker 启动或显式 `--reconcile` 检查 stale worker、expired lease、run heartbeat、worker process instance 与 lease instance。确认控制面失联后，活动 run 进入 orphaned、lease expired、job failed，并追加 `RUN_ORPHANED`；health 仍为只读，不触发 reconcile。系统绝不自动 retry/resume。

Runner 在安全 checkpoint 完成后原子发布 `artifacts/recovery_last.pt` 和固定 schema 的 `state/recovery_checkpoint.json`。reconcile 只扫描这个受控相对位置；文件必须完整、非 symlink、位于 run 根。随后计算 SHA、补登 TrainingArtifact 和 `failure_recovery` checkpoint，再写审计事件。未知文件、临时文件和 PatchCore 未完成 memory bank 不登记。补登记不会把 run 改成 succeeded，用户仍需显式 resume。

产物采用文件临时写入/flush/close/rename、SHA、数据库登记、canonical manifest、run manifest SHA、终态事件的顺序。重复登记按 `(run_id,relative_path)` 幂等，已登记文件内容变化会失败。
