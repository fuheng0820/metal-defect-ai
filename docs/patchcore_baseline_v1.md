# PatchCore 离线基线 v1

## 范围与边界

本基线把原有 PatchCore 占位模块升级为可训练、可保存、可重新加载和可执行单图推理的离线模块。它尚未接入 FastAPI、`InspectionResultV1`、数据库、前端、案例库或未知缺陷业务规则，也不会注册或替换当前生产模型。

PatchCore 是只使用经确认正常样本的异常检测方法。本实现以 ImageNet 预训练 ResNet18 的 `layer2` 和 `layer3` 作为中间特征，将后层特征插值到首层 patch 网格，局部平均后拼接为 patch embedding。训练时用确定性的 greedy k-center 选取 coreset，形成 memory bank；推理时计算每个 patch 到 memory bank 的欧氏最近邻距离，并将距离图插值、平滑回原图尺寸。

## 正常样本数据契约

最低目录结构为：

```text
dataset_root/
└── train/
    └── good/
        ├── normal_001.png
        └── normal_002.png
```

`validation/good`、`validation/anomaly`、`test/good` 和 `test/anomaly` 可选，v1 不用它们自动声称 AUROC 或工业阈值结果。`train/good` 中的每张图必须经过人工或受控流程明确确认为正常表面。脚本只检查扩展名、可解码性、最小尺寸、内容重复、空目录和损坏文件；它不会自动判断图像语义，也无法可靠确认是否含标注或结果叠加图。

GC10 缺陷图、未经审核的缺陷图和 `false_positive` 案例不得自动转成正常样本。

## 配置与依赖

默认配置为 `configs/patchcore_config.yaml`，关键参数均在其中，包括 backbone、权重标识、特征层、输入尺寸、归一化、coreset 比例、最近邻数、批大小、设备、随机种子、高斯平滑和分数聚合方式。

首次使用请安装 `requirements.txt`。默认预训练权重在本机 torchvision 缓存不存在时可能需要联网下载；模型产物不保存 pickle，也不执行任意 Python 对象反序列化。

## 训练

先只审计配置和数据，不创建产物：

```powershell
python scripts/train_patchcore.py --config configs/patchcore_config.yaml --dataset-root D:\approved_normal_dataset --dry-run
```

正式构建离线产物：

```powershell
python scripts/train_patchcore.py --config configs/patchcore_config.yaml --dataset-root D:\approved_normal_dataset --output-dir storage/models/patchcore --model-id steel-normal-v1 --device auto
```

默认拒绝覆盖已有同名目录。只有明确传入 `--overwrite` 才替换；构建过程使用临时目录，写完并通过重新加载自检后才发布最终目录。失败不会留下带有效 `manifest.json` 的假模型目录，也不会更改 `configs/model_config.yaml`。

## 标准模型产物

```text
storage/models/patchcore/<model_id>/
├── config.json
├── backbone_weights.npz
├── memory_bank.npy
├── coreset_indices.npy
├── model_metadata.json
├── training_summary.json
├── threshold.json
└── manifest.json
```

`backbone_weights.npz`、`memory_bank.npy` 和 coreset 索引都是禁用 pickle 的数值数组。backbone 权重随产物保存，保证离线重载不会退化为随机初始化，也不要求重新下载权重。manifest 记录配置摘要、数据清单摘要、形状、样本数、版本、设备、随机种子和各产物 SHA-256；加载时会校验配置摘要、memory bank 形状和文件校验和。

## 单图推理

```powershell
python scripts/infer_patchcore.py --model-dir storage/models/patchcore/steel-normal-v1 --image D:\inspection\sample.png --output-dir D:\patchcore-output --device cpu --save-heatmap --save-json
```

输出包括：

- `*_patchcore_anomaly_map.npy`：原图尺寸的原始像素级异常距离图；
- `*_patchcore_anomaly_heatmap.png`：对该异常图按单图 min-max 着色的可视化，尺寸与原图一致；
- `*_patchcore_result.json`：标准结果（仅指定 `--save-json` 时保存）。

异常图不是分割模型 mask，也不是旧分割着色图。热图只用于观察，不覆盖原图；JSON 同时记录着色前的 `raw_min`、`raw_max` 和可视化归一化方式。

## 分数和阈值语义

`anomaly_score` 是图中最大 patch 的原始欧氏最近邻距离，不是概率，也不能跨模型直接比较。v1 未使用独立且带标签的正常/异常验证集做阈值标定，所以标准产物写入：

```json
{"threshold": null, "provisional": false, "calibration_status": "not_calibrated"}
```

因此推理结果中的 `threshold` 和 `is_anomalous` 均为 `null`，系统不会仅凭分数强制给出正常/异常结论。以后即便增加正常样本分位数等临时阈值，也必须标为 `provisional=true`，不能称为工业判定阈值。

## 测试限制

`scripts/test_patchcore_baseline.py` 临时生成少量纹理图和局部色块，只验证数据审计、特征/coreset 流程、产物完整性、重载、CPU 推理、结果稳定性、异常图和热图尺寸、无阈值边界以及损坏产物拒绝。合成测试不代表真实钢材异常检测精度，不产生正式模型，不支持 AUROC 或实时性能结论。

运行：

```powershell
python scripts/test_patchcore_baseline.py
```

后续任务 7B 如需接入，应显式管理 `PatchCoreDetector` 生命周期，在服务启动或模型切换时加载一次 memory bank，将 `PatchCoreInferenceResult` 映射到 V1；接入前还应完成真实正常样本训练、独立异常验证集评估、阈值标定、并发和 GPU 内存测试。
