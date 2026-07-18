# Training Center V1 前端

## 范围

12F-2 只实现训练控制面前端，不创建模型候选、Release、Publish 或 Active 状态，也不修改训练算法、训练状态机和 DatasetVersion。页面只允许选择 `frozen` DatasetVersion，并以结构化字段创建 TrainingJob 草稿。

路由：

- `#/Training`：队列、任务、最近运行、资源摘要和创建向导。
- `#/TrainingJobs/{job_id}`：任务事实、配置、阻塞原因、attempt 链和显式操作。
- `#/TrainingRuns/{run_id}`：真实进度、事件、脱敏日志、Checkpoint、Artifact、Retry/Resume/Cancel。
- `#/TrainingWorkers`：Worker、Adapter 能力、主机资源摘要和活动 ResourceLease，只读。
- 兼容 `training`、`training-jobs`、`training-runs`、`training-workers` 小写入口。

## 创建与提交

创建向导按 DatasetVersion、Adapter、通用参数、任务专属参数、资源和审核分组。打开向导会暂停首页自动刷新，避免重绘覆盖用户输入。创建操作只写入 `draft`，不会创建 Run、领取资源或启动 Worker；用户必须在 Job 详情页再次确认并显式提交。

Adapter 能力来自 `GET /api/training/adapters` 的后端探测结果。当前固定映射为：

- detection → `yolo-v1`
- segmentation → `deeplabv3plus-v1`
- anomaly_detection → `patchcore-v1`
- classification → 明确不支持

表单不接受 JSON、命令、模块名、脚本、环境变量或任意路径。无认证环境允许 `requested_by` 留空，并显示“未记录（无认证）”。

## 并发、轮询与错误

- Job 更新、提交、取消、归档以及 Run 取消均提交后端要求的 Job `row_version`。
- Retry/Resume 使用 `expected_job_row_version`；409 时保留用户输入并提示重新读取服务器状态。
- 首页 8 秒、活动 Run 3 秒、Worker 页 10 秒轮询；页面隐藏时暂停，终态 Run 停止轮询。
- 打开创建向导或填写 Run 故障恢复表单时暂停相应重绘，避免用户输入丢失。
- Run 事件使用 `after_sequence` 增量读取；单一日志 source 使用 `after_cursor`，保留最近 500 条。选择全部 source 时不发送 cursor。
- 每次路由进入均使用 AbortController，并用请求序号丢弃过时响应。
- 进度仅来自后端 Run，同一 attempt 内只做单调显示保护，不生成模拟进度。

## 安全展示

Worker 页不显示 hostname、用户名、命令行、环境变量或本地路径。Artifact 只显示文件 basename、类型、大小和哈希摘要。环境区域使用安全字段白名单；日志由后端统一脱敏和游标读取。

当没有在线 Worker 时，页面允许保存草稿，并明确提示排队不会自动执行。运维启动命令仅作为固定只读文本展示：

```text
python -m backend.app.training.worker --loop
```

## 验收

自动化入口：

```text
node scripts/test_frontend_training_center_v1.mjs
python scripts/test_training_center_frontend_api_v1.py
python scripts/test_training_job_backend_v1.py
python scripts/test_training_worker_control_plane_v1.py
python scripts/test_training_reliability_v1.py
```

浏览器验收使用一次性 SQLite 数据库和 1280×800 视口，覆盖首页、冻结版本向导、草稿创建、Job 详情、queued Run、取消终态、日志空态、Checkpoint/Artifact 空态、离线 Worker 与 Adapter 能力；验收后删除一次性数据库并停止临时服务。

真实适配器补充验收中，DeepLabV3+ 1 epoch 及从 checkpoint 继续到 epoch 2 已通过。当前 Windows 机器上的 YOLO 首个 CPU epoch 可完成，但进入后续 resume 时解释器原生退出；独立真实适配器流程在 YOLO CUDA 阶段也会原生退出，PatchCore 独立真实训练进程同样出现原生退出。该已知环境问题不被 UI 伪装成成功，临时目录需要由验收收尾逻辑清理；前端 Retry/Resume/Cancel 契约和控制面原子性由上述可靠性测试覆盖。

