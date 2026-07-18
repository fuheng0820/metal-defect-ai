# Training Log Retention V1

默认策略建议：succeeded 日志 90 天，failed/cancelled/orphaned 日志 180 天；审计事件和 artifact manifest 长期保留。best、最后一个 resumable checkpoint、config、dataset manifest、environment、taxonomy 永不由 V1 清理器删除。大型非最佳 checkpoint 的后续策略必须先确认没有 resume/audit 引用。

本轮清理服务只把过期 `.tmp` 或 controlled temporary/tmp 目录文件列为候选。`cleanup-preview` 默认 dry-run；`cleanup-apply --apply --confirm DELETE_CONTROLLED_TEMPORARY_FILES` 才会删除，并在 resolve 后再次验证目标仍位于传入 runtime root。它不删除生产训练产物，也不提供公共删除 API。

实施前审计结论：现有 Job/Run/Event 已有 attempt、max_attempts、resume_from_run_id 与 run sequence 唯一约束；Artifact 仅有通用 SHA 元数据；YOLO/DeepLab 每轮保存 last/best，PatchCore 只有阶段产物；stdout/stderr 原先结束后才从 raw 合并；取消只 terminate/kill 根进程；orphan reconcile 已能改终态但不能恢复 checkpoint；API 已有 events/artifacts，无日志/checkpoint/resume/retry。12E 在不修改前端和模型发布链的前提下补齐这些缺口。
