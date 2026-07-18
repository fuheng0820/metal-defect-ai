# Training Resource Lease V1

每个 run 获取一个 `worker_slot`，并获取一个 `cpu_slot` 或内部选择的 `gpu:0`。SQLite 部分唯一索引保证同一资源标识最多一个 active lease；V1 限制单 Worker 并发为 1、GPU 数为 0 或 1。心跳延长 lease TTL，正常完成、失败、取消和 Worker 停止都会释放租约；进程崩溃由过期与 reconcile 标记为 expired。用户配置不能指定 GPU 字符串，也不会设置用户提供的 `CUDA_VISIBLE_DEVICES`。
