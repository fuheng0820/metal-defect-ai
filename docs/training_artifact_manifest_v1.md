# Training Artifact Manifest V1

`training_artifacts` 保存 run、类型、run 内相对路径、SHA-256、大小、可见性和 retention policy。注册拒绝绝对路径、`..`、符号链接和 run 根外文件。清单按相对路径稳定排序；清单自身 SHA 写入 `training_runs.artifact_manifest_sha256`。权重仅是 private 训练产物，不进入 models、ModelCandidate、发布或 active 链路。
