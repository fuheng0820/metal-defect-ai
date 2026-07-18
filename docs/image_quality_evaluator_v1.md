# 统一图片质量评估器 V1 与 Shadow-run 校准审计

## 1. 边界

`backend/app/services/image_quality_evaluator.py` 实现 CPU-only、确定性的 `ImageQualityAssessmentV1` 评估器。输入经一次安全解码、一次 EXIF 方向归一化和一次规范指标计算后，交给 `image_quality_policy.py` 集中生成 issue、status 和 decision。

本轮没有替换 `image_quality_service.py`，没有接入上传或推理 API，没有修改前端、数据库 Schema、历史记录、PatchCore 业务规则、risk、confidence 或人工复核规则。新结果仅用于测试和只读 shadow-run。

## 2. 实施前核查结论

- 后端实际质量入口包括独立质量 API、`inference_service`、PatchCore 样本服务和 PatchCore 数据集构建器，当前均调用旧 `decode_and_assess_image`。
- 普通上传 API 另用 `validate_image_upload` 做空文件、20 MB、MIME 与 Pillow verify，形成重复解码/校验。
- Streamlit、训练/检查脚本、PatchCore、检测与分割代码还存在多个直接 `Image.open`；这些是模型或离线数据入口，不在 10B 中改写。
- 旧质量服务使用 Pillow + NumPy，已应用 `ImageOps.exif_transpose`，允许 L/RGB/RGBA，20 MB、4,000 万像素、最小 32×32。
- 旧 sharpness 是水平与垂直一阶差分方差之和；V1 是 Laplacian variance，两者量纲和数值不可直接比较。
- PatchCore 样本和数据集构建当前复用旧指标，但没有独立算法实现；阈值仍来自旧顶层配置。
- 10A 的 V1 policy 配置已经区分 `inference` 与 `patchcore_samples`，本轮新增 evaluator 参数并进行启动级缓存与校验。
- 可用真实数据包括 20 条检测记录原图、KSDD2 审核数据集 40 张非掩膜图片、GC10-DET 2,292 张和 Severstal 12,568 张。

## 3. 接口与输入

```python
evaluate_image_quality(
    image_source,
    profile="inference",
    metadata=None,
) -> ImageQualityAssessmentV1
```

支持 `bytes/bytearray`、`BytesIO` 或其他二进制流、`PIL.Image`，以及仅供内部调用的 `Path/os.PathLike`。本轮没有把 Path 输入暴露给任何 API。错误对象与审计产物只记录文件 basename 或 sample_id，不记录服务器绝对路径。

配置由带 `lru_cache(maxsize=1)` 的 `load_policy_config()` 读取一次；不支持热加载。缺失键、错误方向、倒置 warning/reject、非法分位数或裁切阈值都会显式安全失败。

## 4. 安全解码

1. 对 byte/path 输入在 Pillow 解码前检查文件大小。
2. `Image.open` 后、`load` 前读取宽高并检查最大宽、高和最大像素数，避免超限图片完整展开。
3. 将 `DecompressionBombWarning` 提升为异常，同时捕获 Pillow bomb error、损坏、非图片和 truncated image。
4. 不信任扩展名或 MIME；格式来自 Pillow 对内容的识别。
5. 拒绝空文件、零像素、多帧图像、超限文件/像素和不支持通道。
6. 在指标计算前执行 EXIF orientation，记录归一化 warning。
7. 支持 L、RGB、RGBA、palette、1-bit 和可安全读取的 16-bit；palette 根据透明信息物化为 RGB/RGBA 语义。
8. 16-bit 单通道按 0–65535 线性缩放到 0–255，不按单张图片 min/max 拉伸。
9. F/I 数值输入对 NaN/Inf 使用有界替换，所有输出经有限数清理；JSON 使用 `allow_nan=False` 验证。
10. 解码失败返回 blocking reject，不会生成 failed 后继续推理；内部 evaluator 异常返回 failed/unavailable。

## 5. 20 项指标公式

除尺寸、文件和元数据外，所有视觉指标复用同一个 `float32` 灰度数组。

| 指标 | V1 定义 |
| --- | --- |
| width_px / height_px | EXIF 归一化后像素宽高 |
| aspect_ratio | width / height，无量纲 |
| file_size_bytes | byte/path 输入的原始字节数；纯 PIL 输入为 null |
| mean_brightness | Pillow RGB→L 后 8-bit 灰度均值，0–255 |
| brightness_percentile_low/high | 灰度 P1/P99；分位数来自配置 |
| contrast_std | 全图灰度总体标准差 |
| dynamic_range | P99 − P1，0–255 |
| sharpness_laplacian_variance | 内部像素四邻域离散 Laplacian `U+D+L+R−4C` 的总体方差 |
| entropy | 256-bin 8-bit 灰度直方图 Shannon entropy，bit/pixel，范围 0–8 |
| clipped_dark_ratio | `gray <= 20` 的像素比例；阈值来自配置 |
| clipped_bright_ratio | `gray >= 235` 的像素比例；阈值来自配置 |
| near_uniform_ratio | 每像素水平/垂直后向绝对差的最大值 `<= 2` 的比例 |
| edge_density | 上述最大梯度 `>= 20` 的像素比例 |
| grayscale_fraction | RGB 三通道 `max−min <= 2` 的像素比例；原生灰度为 1 |
| alpha_fraction | alpha `< 255` 的像素比例；无 alpha 时为 null |
| decode_success | 完整安全解码成功为 true |
| channel_count | 物化内容通道：L=1、RGB/P=3、RGBA/透明P=4 |
| bit_depth | 1、8 或 16；F 输入记录为 32 |

所有浮点指标最多保留 6 位小数。Laplacian variance 受尺寸、缩放、纹理与倍率影响，不能与旧 first-difference sharpness 或其他数据集的绝对数值直接互换。

## 6. Profile 与判定

`configs/image_quality.yaml` 中 `quality_gate_v1.metric_parameters` 定义公式参数，`profiles.inference` 和 `profiles.patchcore_samples` 定义业务阈值。两者共用指标方向、issue code 和聚合核心，但阈值独立。

Evaluator 不拼接最终状态。`image_quality_policy.assess_metrics()` 生成结构化 issues，`aggregate_issues()` 唯一决定：blocking → reject，非阻断 warning/error → warning，无问题 → pass。blocking 只读取配置中的 `reject_blocking`。

每个 assessment 写入 config_version、evaluator_version、profile、完整应用规则快照和 `provisional=true`。

## 7. Legacy 适配

`image_quality_legacy_adapter.py` 集中实现：

- `image_quality_v1_to_legacy_dict()`：映射 status、decision、quality_level、checks、issues 和旧指标名，并附完整 `quality_assessment_v1`。
- `legacy_quality_to_v1()`：读取历史 quality_level/status 和旧指标，不伪造新指标。

V1→旧结构如必须填充 `sharpness`，同时写入 `sharpness_semantics=laplacian_variance_v1_not_legacy_first_difference`。旧→V1 不把旧 sharpness 填入 `sharpness_laplacian_variance`，而是放入 extensions 并添加 acquisition warning。

## 8. Shadow-run 方法

`scripts/audit_image_quality_v1.py` 对同一 payload 分别调用旧服务和新 evaluator；新 evaluator 还用另一个 profile 运行一次，以测量 profile 差异。脚本只读取数据库中的 image_url，不更新任何表，不创建 inference record，并在前后计算数据库 SHA-256 验证未写入。

默认样本：20 条检测原图、40 张 KSDD2、GC10 train/val/test 各 10 张确定性等距样本、20 张 Severstal 确定性等距样本、18 个合成边界样本，共 128 个。合成样本只用于算法边界，不用于阈值有效性证明。

输出位于 `runtime/image_quality_audit/<session_id>/`：

- `summary.json`：分来源状态、issue、分位数、混淆矩阵、冲突率、profile 差异、极值与性能。
- `metrics.csv`：逐图旧/新指标与状态。
- `conflicts.csv`：状态、决策、issue 和 sharpness 语义差异。

输出不复制图片、不包含绝对路径、不修改数据库。

## 9. 本轮真实数据结果

本轮审计样本共 128：pass 42、warning 74、reject 12；12 个 reject 全部来自 synthetic edge cases。总体旧新状态/决策差异率均为 10.94%，真实数据没有新 reject。

| 来源 | 样本数 | pass | warning | reject | 旧新状态差异 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 当前检测记录 | 20 | 17 | 3 | 0 | 0% |
| KSDD2 审核样本 | 40 | 0 | 40 | 0 | 0% |
| GC10 代表样本 | 30 | 9 | 21 | 0 | 20% |
| Severstal 代表样本 | 20 | 13 | 7 | 0 | 0% |
| synthetic edge cases | 18 | 3 | 3 | 12 | 44.44% |

主要冲突：

1. 新 Laplacian variance 与旧一阶差分 sharpness 数值不可比较，这是所有可解码图片的预期语义差异。
2. GC10 有 6 张从旧 warning 变为新 pass，主要来自 sharpness 公式变化和更完整的指标组合。
3. KSDD2 40 张全部因 `contrast_std < 20` warning，说明当前 PatchCore contrast baseline 与该窄灰度分布不匹配，但不构成自动调参依据。
4. synthetic 的纯色、透明、解码失败、极端尺寸和极端曝光在新策略下按 10A blocking 边界 reject；真实数据无 reject。

## 10. 候选阈值观察（未提交）

- KSDD2 contrast_std 的 P1/P50/P99 约为 7.47/9.15/16.13，当前 PatchCore warning min=20 导致 100% warning。候选研究范围可先放在 7–12，但必须结合训练稳定性、异常检测误报和人工复核标签再确定。
- GC10 contrast_std 的 P25/P50/P75 约为 9.81/17.59/40.89，单一 inference 阈值 25 会产生较多 warning。更合理的方向是使用 dataset-specific override，而不是下调全局阈值。
- GC10 Laplacian variance P1/P5 约为 15.77/20.29；当前 warning min=30 仅触发少量模糊提示，暂不建议改动。
- 检测记录和 Severstal 未出现 reject，现有技术安全边界没有观察到真实样本误伤；样本量仍不足以证明生产可靠性。

上述仅为 provisional 候选观察，没有自动修改 YAML。

## 11. 性能与后续接入

最终 128 样本审计总耗时约 14.18 s；新 evaluator 单图均值 47.69 ms、P95 117.50 ms。小于等于 0.5 MP 的 92 张均值 25.84 ms、P95 52.85 ms；大于 2 MP 的 33 张均值 112.94 ms、P95 241.10 ms。主要 NumPy 数组字节和最大约 49.13 MB；这是灰度、梯度、Laplacian、RGB/alpha 数组的保守求和，不是进程 RSS。

评估器不依赖 GPU，不重复解码同一输入，灰度数组在全部指标间复用。未来接入 FastAPI 时必须放入 threadpool，不在事件循环直接执行。

10C 建议先增加 API/InspectionResult 的 shadow 双写开关和分布监控，不改变 legacy 决策；在获得“质量指标—模型误检/漏检—人工复核”关联数据后，审批 dataset-specific profile，再讨论逐步启用门控。
