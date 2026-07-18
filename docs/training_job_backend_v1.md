# 训练任务中心 V1 后端

## Job、Run 与边界

TrainingJob 表示用户的训练意图和可编辑草稿；TrainingRun 表示一次独立 attempt。创建 draft 不创建 Run，成功 submit 才创建一个 `attempt=1,status=queued` 的 Run。TrainingEvent 是 append-only 审计流，不依赖解析 message 推导状态。

12C 是非执行队列：没有 Worker、资源租约、后台线程、子进程、训练函数、输出目录、checkpoint、模型候选或模型发布。adapter registry 只保存 `(task_type,model_family) → adapter_id` 描述，全部标记 `executable_in_12c=false`。

## 创建与提交

创建先用严格 Pydantic Schema 规范化配置和资源请求，保存 draft 并在同一事务写 `JOB_CREATED`。draft/blocked 可编辑，使用 expected row version；queued 后配置不可编辑。

Submit 分为三个短阶段：

1. `BEGIN IMMEDIATE` 核对状态和 row version，推进到 validating，写 `JOB_VALIDATION_STARTED`，提交事务。
2. 在事务外读取并验证 frozen DatasetVersion 和 manifest。
3. 再次短事务核对 Job row version、DatasetVersion frozen 状态和 SHA。失败则 blocked 并写结构化原因；成功则创建唯一 attempt=1 queued Run、更新 Job、写 `JOB_QUEUED/RUN_CREATED`。

该设计避免读取大 manifest 时持有 SQLite 写锁，也使并发双 submit 只有一个请求能占有 validating 状态。

## 数据集入口

唯一入口是 frozen `dataset_version_id`。提交校验 status、manifest 文件及 SHA、任务类型、split、12B validation result、taxonomy、purpose、license、provisional 状态、绝对路径和 manifest/VersionItem 快照一致性。Job 不读取可变 DatasetItem，也不接受目录路径。

## API

`/api/training/jobs` 提供创建、列表、详情、更新、submit、cancel、archive、attempt 和 event 查询；`/api/training/runs` 只读；`/api/training/queue/summary` 只读。不存在公共 claim、强制成功、失败注入或 Run 状态修改 API。所有响应使用统一 envelope，错误 data 包含稳定 `error_code`。

