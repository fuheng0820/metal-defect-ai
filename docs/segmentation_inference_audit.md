# Severstal 分割模型实时推理接入审计

## 1. 审计范围

- 审计时间：2026-07-02T09:59:27
- 审计命令：`python scripts/audit_segmentation_inference.py`
- 审计目标：判断现有 Severstal U-Net 分割 baseline 是否具备后续接入真实 `segmentation_service.run_segmentation` 的条件。
- 本轮只做审计，不接入真实推理，不生成 mask，不生成 overlay，不生成风险等级，不生成报告。

## 2. Checkpoint 审计

- checkpoint 路径：`results/severstal_segmentation_baseline/train/best_model.pt`
- checkpoint 是否存在：True
- `torch.load(..., map_location="cpu")` 是否成功：True
- checkpoint 类型：`builtins.dict`
- 顶层 keys：
  - `epoch`
  - `imgsz`
  - `input_height`
  - `input_width`
  - `model_state_dict`
  - `metrics`
- 是否包含 `model_state_dict`：True
- 是否包含 `optimizer_state_dict`：False
- 是否包含 `epoch`：True
- 是否包含 `metrics`：True
- 是否包含 `best_dice`：False
- 是否包含 `best_iou`：False
- checkpoint 记录输入尺寸：
  - `input_height = 256`
  - `input_width = 512`

参数 key 样例和 shape：

| key | shape |
|---|---:|
| `enc1.block.0.weight` | `[32, 3, 3, 3]` |
| `enc1.block.0.bias` | `[32]` |
| `enc1.block.1.weight` | `[32]` |
| `enc1.block.1.bias` | `[32]` |
| `enc1.block.1.running_mean` | `[32]` |
| `enc1.block.1.running_var` | `[32]` |
| `enc1.block.1.num_batches_tracked` | `[]` |
| `enc1.block.3.weight` | `[32, 32, 3, 3]` |
| `enc1.block.3.bias` | `[32]` |
| `enc1.block.4.weight` | `[32]` |

未记录完整参数内容。

## 3. 代码证据

### 模型结构定义

项目内找到可执行 U-Net 结构定义：

- `src/segmentation/train_unet_severstal.py`
  - `class ConvBlock(nn.Module)`
  - `class UNet(nn.Module)`
  - 编码端：`enc1`、`enc2`、`enc3`、`bottleneck`
  - 解码端：`ConvTranspose2d` 上采样和 skip connection 拼接
  - 输出层：`nn.Conv2d(base_channels, out_channels, kernel_size=1)`

审计脚本实例化 `UNet()` 后比较 `model.state_dict()` 与 checkpoint `model_state_dict`：

- `model_key_match = True`
- `missing_model_keys_count = 0`
- `unexpected_checkpoint_keys_count = 0`

### 训练脚本

项目内找到 Severstal 训练脚本：

- `src/segmentation/train_unet_severstal.py`

关键证据：

- `SeverstalSegmentationDataset`
- `DataLoader`
- RLE 标注读取和 binary mask 构造
- `BCEWithLogitsLoss`
- `dice_loss`
- `compute_metrics` 中包含 Dice、IoU、Pixel Precision、Pixel Recall
- checkpoint 保存 `epoch`、`imgsz`、`input_height`、`input_width`、`model_state_dict`、`metrics`

### 预处理流程

项目内找到训练和预测侧一致的预处理逻辑：

- 图像读取后 `convert("RGB")`
- 输入尺寸为 `height=256`、`width=512`
- 图像 resize 使用 `Image.BILINEAR`
- mask resize 使用 `Image.NEAREST`
- 图像数组转换为 `np.float32`
- 像素缩放到 `[0, 1]`：`np.asarray(image_resized, dtype=np.float32) / 255.0`
- 张量布局转换为 CHW：`torch.from_numpy(image_array).permute(2, 0, 1)`

未发现额外 mean/std normalization；当前可恢复的训练预处理为 RGB + resize + `/255.0`。

### 推理脚本和后处理

项目内找到预测脚本：

- `src/segmentation/predict_unet_severstal.py`

关键证据：

- 默认模型路径：`results/severstal_segmentation_baseline/train/best_model.pt`
- `torch.load(args.model_path, map_location=device)`
- `UNet().to(device)`
- `model.load_state_dict(checkpoint["model_state_dict"])`
- `model.eval()`
- `torch.no_grad()`
- 输出后处理：`torch.sigmoid(logits)`
- mask 阈值：`prob > args.threshold`
- 默认 threshold：`0.5`
- 输出样例包括 `_pred_mask.png` 和 `_overlay.jpg`

## 4. 真实推理接入条件判断

判断规则要求同时满足：

- 找到可执行模型结构定义。
- checkpoint 可加载。
- checkpoint 与模型结构参数 key 能对应。
- 找到或能明确恢复训练预处理流程。
- 找到输出后处理方式，例如 sigmoid + threshold。
- 能确认输入尺寸和通道方式。

本次审计结论：

```text
inference_ready=True
```

理由：

- 已找到可执行 `UNet` 模型结构。
- checkpoint 存在且可用 `torch.load(..., map_location="cpu")` 读取。
- checkpoint `model_state_dict` 与 `UNet().state_dict()` 参数 key 完整匹配。
- 训练和预测脚本均表明输入为 RGB 图像，resize 到 `256x512`，像素缩放到 `[0, 1]`。
- 预测脚本包含 `sigmoid + threshold` 后处理，默认阈值为 `0.5`。
- checkpoint 中记录了 `input_height=256`、`input_width=512`。

## 5. 当前未接入项

虽然 `inference_ready=True`，但当前 `src/services/segmentation_service.py` 仍是安全 adapter，尚未接入真实推理。它仍应在未实现前返回 `not_implemented`，避免前端展示未经真实推理产生的 mask、overlay、风险等级或报告。

## 6. 下一步建议

下一步可以实现真实 `segmentation_service.run_segmentation`：

- 从 `src/segmentation/train_unet_severstal.py` 复用或迁移 `UNet` 结构。
- 加载 `results/severstal_segmentation_baseline/train/best_model.pt` 的 `model_state_dict`。
- 使用 checkpoint 中的 `input_height=256`、`input_width=512`。
- 复现预测脚本中的 RGB、bilinear resize、`/255.0`、CHW、batch 维度预处理。
- 使用 `torch.sigmoid(logits)` 和 threshold `0.5` 生成真实二值 mask。
- overlay 必须基于真实 mask 生成。
- 不修改 checkpoint，不写入 `results/`，所有实时产物应继续写入 `runtime/`。

## v1.5 第 8 步：真实分割推理接入结果

- 是否已实现 `run_segmentation` 真实推理：是。
- 模型结构来源：`src/segmentation/unet_model.py`，结构从 `src/segmentation/train_unet_severstal.py` 的 `ConvBlock` 和 `UNet` 迁移，保持 checkpoint 参数 key 兼容。
- 使用 checkpoint：`results/severstal_segmentation_baseline/train/best_model.pt`
- 输入尺寸：`height=256`、`width=512`
- 预处理：
  - PIL 图像转 RGB。
  - resize 到 `(width=512, height=256)`。
  - 转 `np.float32`。
  - 像素缩放到 `[0, 1]`，即 `/255.0`。
  - 转为 torch tensor，shape 为 `[1, 3, 256, 512]`。
- 后处理：
  - 使用 `torch.sigmoid(logits)`。
  - 使用阈值 `0.5`。
  - 输出二值 mask，尺寸为 `256x512`，mask 值为 `0/1`，保存/展示时转为 `0/255` 的 PIL `L` 图。
- overlay：
  - 只基于真实 `pred_mask` 生成。
  - 可视化时将 mask resize 到原图尺寸并叠加红色半透明区域。
- 当前限制：
  - 该分割模型是 Severstal baseline，推理结果仍需人工复核。
  - 几何量仍是模型输出 mask 的像素尺度或归一化面积占比。
  - 系统不预测材料强度、疲劳寿命或腐蚀速率。
  - 系统不做确定性工艺追溯。
  - 若模型加载或推理失败，服务返回 `success=False` 和明确失败原因，不生成假 mask、overlay、风险等级或报告。

## v1.5 第 9 步：端到端实时分析闭环验证

- 使用的测试脚本：`scripts/test_realtime_inspection_once.py`
- 测试输入样例：优先读取 `results/severstal_segmentation_baseline/predictions/*_original.jpg` 或 `*_original.png`，找不到时使用纯灰 RGB 图。
- 固定测试编号：`INSPECT-E2E-TEST`
- 是否生成 pred_mask：是，保存到 `runtime/predictions/INSPECT-E2E-TEST/pred_mask.png`
- 是否生成 overlay：是，保存到 `runtime/predictions/INSPECT-E2E-TEST/overlay.png`
- 是否生成报告：是，保存到 `runtime/reports/INSPECT-E2E-TEST/inspection_report.md`
- 是否写入 history：是，追加到 `runtime/history/inspection_history.jsonl`
- 风险结果来源：`risk_service.calculate_risk(features)`，其中 `features` 来自真实 U-Net `pred_mask` 的 `quantification_service.quantify_mask` 量化结果。
- 报告来源：`report_service.build_realtime_report` 和 `build_realtime_markdown_report`，输入为真实 mask 量化结果和启发式风险评分结果。
- 结论：端到端闭环不伪造 mask、overlay、风险等级或报告。若分割失败，`run_realtime_inspection` 会返回 `success=False`，不继续量化、评分或报告生成。
