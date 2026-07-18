# Training Runner Contract V1

`TrainingRunnerV1` 固定定义环境/配置校验、Dataset 验证、prepare、execute、取消、cleanup 与结果收集。12D-1 初始阶段三个生产 Runner 均为不可用；完成 12D-2/12D-3 隔离验收后，YOLO、DeepLabV3+、PatchCore 均报告 `runner_available=true`。可用仅表示训练链路通过，不允许自动写 models、创建候选或切换 active 模型。

隔离验收可在 `--test-mode` 且 `test_adapter_enabled=true` 时注册 `controlled-test-v1`。它用固定模块、参数数组和 `shell=False` 在子进程中模拟成功、失败、等待取消或崩溃，不调用模型或 GPU。12D-2 应在相同固定注册表中逐个接入真实 adapter，并补充环境探测、产物清单校验和模型候选流程；远程 SCNET/天翼云还需要新增经过认证的 transport，不能复用本轮的 SQLite 身份假设。
