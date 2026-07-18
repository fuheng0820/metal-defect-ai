# Model Release Platform V1

Candidate 人工批准不等于模型发布。生产 Release 必须重新校验用途、晋级资格、许可证、非 provisional、独立评估、数据泄漏与训练产物 SHA。状态机为 `draft → registered → staged → activating → active`，并保留 `blocked/failed/superseded/rolled_back/archived` 审计状态。

发布和激活默认关闭，认证要求默认开启。注册不会激活模型，staging 不写正式推理记录。现有 legacy 模型保留且不伪造 Candidate、Evaluation 或 Release 历史。生产启用前必须具备认证授权、隔离验收、受控配置、可恢复 registry 和 health 监控。
