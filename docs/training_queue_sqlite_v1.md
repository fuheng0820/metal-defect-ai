# SQLite 训练队列 V1

## 语义

队列是 `training_jobs.status=queued` 和关联 queued Run 的数据库视图，不是高吞吐消息系统。排序为 urgent、high、normal、low，再按 submitted time 和 job ID 稳定排序。urgent 只影响排序，不绕过配置、数据、许可证或安全验证。

blocked、cancelled、archived 不出现在可领取队列。Queue summary 返回状态计数、排序后的 queued Job，并明确 `execution_enabled=false`、`worker_claim_available=false`。

## SQLite 限制

写入使用 `BEGIN IMMEDIATE` 短事务。manifest 哈希和快照检查在事务外完成，提交前再次核对 row version 和 manifest SHA。事件按状态边界写入，不按 batch 高频写入。

12D 应增加内部 Worker claim API、WorkerNode 和 ResourceLease，并在单一短事务中把 queued Run 改为 preparing、写 worker/lease 和 `RUN_CLAIMED`。公共 API 不得复用 claim 接口。多节点或高并发运行应迁移到 PostgreSQL/独立队列，不能把 SQLite 当分布式锁服务。

## CLI

`scripts/manage_training_jobs_v1.py` 支持 create-draft、validate、submit、list、show、cancel、events、queue-summary。修改操作必须 `--apply`。CLI 可显式选择隔离 SQLite 文件，但不接受脚本路径、shell、API key 或训练命令，也不会调用训练代码。

