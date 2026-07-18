# Explicit Model Rollback V1

Rollback 是显式高风险操作，不是修改 `models.is_active`。目标只能是同 slot、已完成 staging、未归档且 registry 完整的历史 Release。流程创建 ActivationAttempt，重新预加载与自检目标，执行版本化 assignment 切换、缓存交换和健康检查；原 Release 标记 `rolled_back`，目标成为 `active`。

失败保留尝试、事件和产物，并补偿到操作前状态。Rollback 不删除当前 Release、历史事件或权重，也不接受任意外部路径。
