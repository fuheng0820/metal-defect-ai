# Model Startup Recovery V1

启动时逐 slot 读取 ActiveModelAssignment，验证 Release 和 registry SHA，预加载真实模型，校验缓存身份并更新 health，同时写 Startup Recovery ActivationAttempt 和事件。不得静默选择最新或最高分候选。

若 active 产物损坏，只允许使用 `known_good_fallbacks` 中明确配置、同任务、已 staging 且完整的 Release；成功时记录 fallback 并提升 assignment version。无合法 fallback 时 slot 标记 `unavailable`，health 明确暴露故障且不伪造 active。legacy baseline 保持兼容，不自动迁移或重写。
