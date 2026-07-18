# 训练平台 V1 总体架构

## 目标与边界

V1统一链路为：来源资产 → DatasetItem候选 → 人工审核 → 不可变DatasetVersion → TrainingJob → 独立Worker/TrainingRun → TrainingArtifact → 独立EvaluationRun → ModelCandidate → PromotionDecision → ModelRelease → 显式激活或回滚。

任务类型严格分为classification、detection、segmentation、anomaly_detection。首批adapter建议为YOLO、DeepLabV3+和PatchCore；classification只保留契约。四类标签、配置、指标与发布门槛不得互换。

12A只提供纯Schema和设计：不建表、不提供API、不创建Worker、不训练、不激活、不改前端。

## 核心实体

所有持久实体都有主键、status、created_at、updated_at、row_version、created_by、updated_by和source。公开DTO与内部实体分离，内部相对路径不得原样成为公开绝对路径。

| 实体 | 主键 | 关联 | 不可变字段 | 可变字段 | 归档策略 |
| --- | --- | --- | --- | --- | --- |
| Dataset | dataset_id | latest_version_id | task_type、创建来源 | 名称、描述、owner、status、latest_version_id | archived，不级联删版本 |
| DatasetItem | item_id | dataset_id、来源实体/asset | 来源ID、各SHA、lineage | 审核/eligibility/status、排除原因 | archived；被版本引用后不可硬删 |
| DatasetVersion | dataset_version_id | dataset_id、parent | frozen后的全部manifest与策略 | building/validating阶段只通过构建服务更新 | frozen只能archived |
| DatasetSplit | split_id | dataset_version_id | frozen manifest、item集合、隔离策略 | building状态摘要 | 随版本归档，test不得删除 |
| TrainingJob | job_id | dataset_version_id | task、模型族、提交时配置/资源快照 | draft字段、priority、cancel_requested、status | cancelled/archived保留意图 |
| TrainingRun | run_id | job_id、worker、resume run | attempt、dataset manifest、初始配置/git/seed | heartbeat、status、错误和摘要 | 永不覆盖；失败/恢复均保留 |
| TrainingArtifact | artifact_id | run_id | type、SHA、size、相对路径 | visibility、retention、status | 按retention归档/受控删除 |
| EvaluationRun | evaluation_id | artifact、dataset version | artifact与数据集身份、evaluator | status、metrics、validated、limitations | 永久保留发布所引用评估 |
| ModelCandidate | candidate_id | run、evaluation、baseline | 模型族/task/证据关联 | 审批状态、note、blocking reasons | rejected可归档，不删除证据 |
| ModelRelease | release_id | candidate、rollback target | version、candidate、目标环境 | staged/active/rollback结果 | active/superseded/rollback链永久保留 |
| WorkerNode | worker_id | leases/runs | 注册身份 | heartbeat、status、capabilities | offline后保留历史引用 |
| ResourceLease | lease_id | worker、run | 资源身份和acquired_at | expires/released/status | 到期保留审计；不复用ID |
| TrainingEvent | event_id | run_id | sequence、type、occurred_at、payload | 无；append-only | 与run共同保留 |
| PromotionDecision | decision_id | candidate_id | 决策证据快照 | pending到批准/拒绝 | append-only或归档 |

## 服务边界

1. API服务：验证Schema、创建Dataset/Job、请求取消、查询状态；不import训练框架执行训练。
2. Dataset Builder：解析受信来源adapter，计算哈希、去重、group split、稳定manifest并冻结。
3. Scheduler：短事务领取queued run，检查Worker能力并创建有TTL的ResourceLease。
4. Worker：只执行预注册adapter；在事务外准备数据和训练；按epoch/时间写结构化事件和heartbeat。
5. Artifact Store：只接收受控相对路径和允许类型，落盘后计算SHA与manifest。
6. Evaluation Worker：与训练解耦，只读model artifact和冻结split。
7. Promotion Service：比较active baseline、校验门槛和人工审批；永不自动激活。
8. Release Manager：staged预加载、健康检查、短事务切换release指针；失败保留旧active。

本机、SCNET和天翼云使用相同TrainingRun/Worker/Artifact契约，只允许Worker capability和environment_snapshot不同。

## Worker协议

- Worker定期注册/heartbeat，声明OS、GPU、显存、CUDA、adapter能力和并发数；
- Scheduler以短`BEGIN IMMEDIATE`领取run并创建租约；单GPU默认一个重训练run；
- Worker领取后验证dataset manifest、config schema、git与环境，再发`TRAINING_STARTED`；
- heartbeat和租约续期按固定间隔，训练进程不持有SQLite连接；
- heartbeat超时先标记orphaned并让租约过期，不能在旧run上重新开始；
- 云端产物先写隔离目录，完整manifest SHA验证后才标记available；
- SQLite阶段只适合单机轻量调度，多节点应替换PostgreSQL和队列，但实体/事件契约保持不变。

## 配置与adapter

通用配置固定dataset_version_id、model_family、pretrained_source标识、尺寸、batch、epoch、优化器、学习率、scheduler、weight decay、warmup、early stopping、seed、workers、device、precision、augmentation、checkpoint和evaluation policy。

任务配置分层：YOLO只接收检测字段；DeepLabV3+接收encoder/loss/segmentation字段；PatchCore接收backbone、feature layers、coreset和阈值标定split。用户不能提交command、script_path、shell、环境变量、API key或任意路径。adapter从后端allowlist选择固定入口。

## 前端信息架构（12F实施）

- 数据集中心：Dataset、来源候选、版本、manifest、split、类别、质量、许可证；
- 训练中心：Job、Run、真实事件进度、日志、取消、重试/恢复；
- 模型评估：任务专属指标、曲线、失败案例、active baseline比较；
- 模型发布：candidate、审批、staged、active、rollback链。

进度只能来自TrainingEvent；没有事件时显示“等待Worker/暂无进度”，禁止估算或mock。

## 12B—12G边界

- 12B：Dataset、Item、Version、Split建表与构建/冻结；不训练。
- 12C：Job、Run、Event状态机和API；只排队，不执行。
- 12D：独立Worker、租约和YOLO/DeepLab/PatchCore adapter；开始受控执行。
- 12E：日志、节流进度、取消、checkpoint、新run恢复和失败恢复。
- 12F：数据集/训练中心前端，只消费真实API状态。
- 12G：独立评估、Candidate、审批、Release、激活和回滚。

