# Training Adapters V1

固定注册表仅允许 `detection/yolo`、`segmentation/deeplabv3plus`、`anomaly_detection/patchcore`。调用方不能提交模块、脚本、命令、环境变量或设备编号。Worker 根据 active lease 选择 `cpu` 或 `cuda`，校验冻结 DatasetVersion、源文件 SHA 和配置快照后，才在 run 目录启动固定子模块。

YOLO、DeepLabV3+ 与 PatchCore 均已通过隔离小样本工程验收，`runner_available=true`。DeepLabV3+ 使用独立 ResNet50、ASPP、低层投影和 decoder，不复用或冒充 U-Net；材料化同时支持受控 PNG mask 与 Severstal column-major RLE。
