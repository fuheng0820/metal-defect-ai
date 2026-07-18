# 模型独立评估平台 V1

12G-1 将训练与评估拆成两个不可互相替代的事实：`TrainingRun` 证明一次训练尝试及其产物，`EvaluationRun` 只读取已登记、SHA-256 复核成功的最终产物，并在冻结数据上生成独立证据。评估由 `scripts/run_evaluation_worker_v1.py` 的独立进程领取；FastAPI 只创建、提交、查询和取消任务，不执行框架代码。

EvaluationRun 固定经历 `draft → queued → preparing → running → succeeded`，并支持 `failed/cancelling/cancelled/orphaned/archived`。领取复用 WorkerNode 和 ResourceLease，训练与评估使用相同资源标识实现 GPU 互斥；输出固定在 `runtime/evaluations/<evaluation_id>/`，不会修改 TrainingRun 目录或模型产物。Worker 心跳失联会留下 `EVALUATION_ORPHANED`，不会修写源训练状态。

创建和提交时都会复核：源 run 必须 succeeded；完整训练产物集合、canonical manifest 与文件 SHA 一致；数据版本必须 frozen、任务一致、split 为 validation/test/holdout；清单和源文件有效。检测到状态/产物矛盾时返回 `TRAINING_RUN_ARTIFACT_INCONSISTENT` 并追加训练审计事件，不自动“修复” run。

固定适配器是 `yolo-v1`、`deeplabv3plus-v1`、`patchcore-v1`。实际框架评估再运行于受控子进程，入口、模块和参数白名单固定，禁用 `shell=True`，不接收任意权重路径、脚本、pickle 或指标函数。Windows 原生退出会记录失败，不会用残留文件合成成功。

独立 test/holdout 是正式候选的优先证据。validation 可以形成实验评估，但不能自动满足生产晋级。YOLO/DeepLab 的阈值或后处理只能来自 validation/calibration；PatchCore 的 anomaly score 保持原始距离语义，不解释为概率。没有独立 calibration、license_unknown、极小样本或工程 fixture 时，必须保留 provisional/limitation，不能称为“已验证”。

本轮不写 `models`，不创建 ModelRelease，不注册、发布、激活或回滚模型，也不修改前端。12G-2 才可在单独审计后设计注册、staging、激活和回滚。
