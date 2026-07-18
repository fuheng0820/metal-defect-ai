# Activation Atomic Switch V1

激活采用两阶段边界：先校验 registry、预加载真实适配器并执行固定 fixture 自检，再持有 slot 切换锁，以短 SQLite 事务更新带版本号的 ActiveModelAssignment，随后交换运行时缓存并做发布后健康检查。数据库和内存不能宣称完全原子；失败由显式补偿恢复旧 assignment 与旧缓存。

推理通过 slot 引用获取实例。切换前已开始的请求持有旧实例，新请求取得新实例；旧实例仅在引用归零后卸载。每条正式新记录保存 model id、version、release id、manifest SHA 与 assignment version。
