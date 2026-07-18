# Model Release Frontend V1

入口包括 `#/ModelCandidates`、候选详情、`#/ModelReleases`、Release 详情、`#/ModelAssignments` 和 `#/ModelRegistry`，并保留旧 Model/Evaluation 页面。候选页展示阻断原因且不提供绕过按钮；向导只接受名称、语义版本、目标环境和发布说明，不接受权重、路径、命令或资格修改。

Release 页按状态提供 Validate、Register、Stage、Activate、Rollback、Archive。高风险操作展示 slot、当前 Active、manifest 与 assignment version，防重复提交并处理 409 后刷新。默认禁用被作为安全配置展示，不被当作系统故障，页面不会修改 YAML 或执行 shell。
