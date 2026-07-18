# PatchCore实验室 V1

## 边界

PatchCore实验室用于本地离线实验和比赛演示。它只接受数据库中已注册、产物完整且明确标记为`experimental`的PatchCore模型。实验模型不需要成为active，因为实验服务按用户显式选择的`model_id`加载产物；它不会临时切换active模型，也不调用正式`inference_service`或正式PatchCore缓存。

正式推理会生成`InspectionResultV1`和`inference_records`，并可能进入风险、可信度、人工复核和案例流程。实验推理只写入独立的`patchcore_experiment_runs`表，图片产物保存在`storage/outputs/patchcore_experiments/<run_id>/`，不生成正式`record_id`、检测报告、复核任务、候选或案例。

## 结果语义

- `anomaly_score`是PatchCore原始欧氏最近邻距离，不是概率，不同模型之间不能直接比较。
- `threshold`来自模型产物，不允许由实验请求覆盖。
- `is_anomalous=true`只表示分数超过当前实验模型的暂定阈值。
- `is_anomalous=false`只表示分数未超过暂定阈值，不表示产品正常、无缺陷或合格。
- 阈值缺失时`threshold`和`is_anomalous`均为空，不生成阈值结论。
- 热图按单图范围可视化，不能视为精确缺陷分割边界。

## 数据与许可证限制

当前模型只使用40张KolektorSDD2样本：20张训练good、5张validation good、5张validation anomaly、5张test good和5张test anomaly。test仅10张，每个样本都会显著影响指标。KolektorSDD2不是目标冷轧钢带产线，指标不能外推到生产场景。

当前本地副本许可证仍为`needs_manual_verification`，因此`license_verified=false`、`production_use_allowed=false`、`commercial_use_allowed=false`。模型禁止生产激活，不能用于自动判废或未知缺陷规则。

## 比赛演示

1. 启动本地前后端，打开“PatchCore实验室”。
2. 进入实验模型详情，先查看数据规模、评估指标和限制。
3. 选择一张图片并运行隔离实验。
4. 展示原始异常距离分数、暂定阈值、热图、叠加图和实验水印。
5. 在独立实验历史中回看运行，不转人工复核、案例或训练集。

代码升级后如旧服务仍占用端口，可运行`powershell -ExecutionPolicy Bypass -File scripts/start_local_platform.ps1 -Restart`，确保前后端重新加载当前版本。

## 持久化与清理

运行元数据保存在SQLite表`patchcore_experiment_runs`，公共安全引用指向`storage/outputs/patchcore_experiments/`。当前无认证环境下不提供网页删除接口，以保留可追溯性。管理员后续清理时应同时按`run_id`删除数据库行和对应目录，并保留必要的备份或审计记录。

V1不支持批量实验、视频流、实验结果转复核/案例/训练数据，也不支持修改阈值或未知缺陷自动路由。
