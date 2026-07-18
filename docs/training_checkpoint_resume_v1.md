# Training Checkpoint and Resume V1

`training_checkpoints` 通过 `artifact_id` 一对一依附 `TrainingArtifact`，保存 adapter、类型、epoch/global_step、指标、DatasetVersion/manifest/config/taxonomy 摘要、adapter/framework 版本、complete/resumable 与元数据。登记只接受 run 根内非符号链接文件，先关闭并原子发布文件，再计算 SHA、写 artifact、写 checkpoint，最后才发 `CHECKPOINT_SAVED`。

验证服务检查 artifact 与文件存在、run 根约束、无 symlink 逃逸、SHA、adapter、冻结数据 manifest、config snapshot、taxonomy、complete/resumable 和版本声明。它不接受用户路径或上传 pickle；恢复路径只从登记记录解析。DeepLab checkpoint 在受控 Runner 生成时已确认 model、optimizer、scheduler、scaler（配置启用时）、epoch、global_step 与 best metric。YOLO 只把 Ultralytics 最终 strip 之前原子保存的完整 last 登记为 resumable，best 仅用于选择。PatchCore 阶段产物全部 `resumable=false`。

能力矩阵：YOLO checkpoint/resume/graceful cancel=true，恢复类型为完整 last；DeepLabV3+ checkpoint/resume/graceful cancel=true，恢复类型为 full checkpoint；PatchCore checkpoint/stage artifact=true、resume=false、retry-from-scratch=true。

`POST /api/training/runs/{run_id}/resume` 必须指定 checkpoint、job row_version 和操作者。源 run 只能是 failed/interrupted/orphaned，或策略允许且有完整 checkpoint 的 cancelled；创建新的 run_id/attempt，旧 run 不变。核心配置完全一致，只白名单允许提高目标 epochs；差异写入 compatibility report。无自动 resume。
