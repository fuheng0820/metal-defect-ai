# PatchCore 后端运行时接入 v1

## 接入范围

本版本将任务 7A 的 PatchCore 数值模型产物接入现有 `models` 表、`/api/models` 路由、后端单图推理和 `InspectionResultV1`。它没有修改前端、YOLO/分割模型、风险公式、可信度规则或未知缺陷候选逻辑，也不会自动创建或激活模型。

## 注册与产物校验

模型产物必须位于项目的 `storage/models` 下。注册接口：

```http
POST /api/models/patchcore/register
Content-Type: application/json

{
  "model_id": "steel-patchcore-v1",
  "name": "Steel PatchCore V1",
  "version": "1.0",
  "artifact_path": "storage/models/patchcore/steel-normal-v1"
}
```

注册会在 CPU 上完整加载并验证：manifest、config、backbone 数值权重、memory bank、必要元数据、artifact version、config digest、memory bank shape、backbone/feature layer 支持以及 manifest 中所有 SHA-256。非临时阈值还要求 `threshold.json` 与 manifest 同时明确标记 `validated`。失败不会插入可用模型记录；成功记录为 `validated`、`is_active=false`，不会自动激活。

模型表沿用现有结构并增加 `artifact_version`、`config_digest`、`metadata_json`、`validated`、`validation_error` 和 `validated_at`。没有建立第二套模型注册系统。

已注册模型可重新验证：

```http
POST /api/models/steel-patchcore-v1/validate
```

## 显式激活与事务

```http
POST /api/models/steel-patchcore-v1/activate
```

激活前重新校验产物。切换在 SQLite 事务中完成，同一 `anomaly_detection` 类型最多一个 active 模型，并写入现有 `operation_logs`。验证失败发生在切换前，因此旧 PatchCore 保持 active。检测模型和 PatchCore 按模型类型分别 active，激活 PatchCore 不修改 `configs/model_config.yaml`，也不改变当前 YOLO/分割状态。

## 加载、缓存与资源控制

运行配置位于 `configs/patchcore_runtime.yaml`：

- `enabled`：是否启用 PatchCore 运行时；
- `device`：`auto`、`cpu` 或 CUDA 设备；
- `allow_cpu_fallback`：CUDA 加载或推理失败时是否显式回退 CPU；
- `model_cache_enabled`：是否复用已加载 detector 和 memory bank；
- `save_anomaly_heatmap`：是否保存真实 PatchCore 热图；
- `inference_timeout`：软超时预算，超出时记录 warning；
- `fail_open`：失败时是否允许主检测继续，默认 `true`；
- `output_format`：当前只支持 `png`；
- `runtime_version`：运行配置版本。

模块导入不会加载模型或占用 GPU。首次命中 active 模型时在锁内延迟加载；缓存键包含注册 model ID、config digest 和设备配置。active 模型变化后，下一次请求会释放旧缓存并加载新模型。推理记录加载耗时、推理耗时、设备、memory bank 大小、输入尺寸与 cache hit。当前只做顺序执行和锁保护，尚未验证产线实时性能。

CUDA 回退不会静默发生，结果的 `warnings` 会包含 `PATCHCORE_CPU_FALLBACK...`。`fail_open=true` 时，无 active 模型、校验漂移、显存不足、加载失败或单图推理失败都不会丢失 YOLO/分割结果，也不会生成伪异常分数。

## 主推理与 V1 映射

主流程复用图像质量检查已解码的 PIL RGB 图像：

```text
质量检查 → YOLO/分割/量化 → PatchCore → V1 → 可信度 → 报告 → 同记录持久化
```

PatchCore 不重新保存或解码原图。结果写入同一 `record_id` 的 `result_json` 与 `result_v1_json`：

- `model_runs.anomaly`：enabled、executed、model ID/name/version、status、duration、warnings；
- `anomaly`：原始距离分数、threshold、is_anomalous、状态、消息、provisional 和热图引用；
- `artifacts.anomaly_heatmap`：PatchCore 热图；
- `artifacts.visualization_heatmap`：继续表示原分割可视化，两者不会复用。

旧 `/api/inference/image` 字段未删除，并兼容增加 `anomaly_used`、`anomaly_score`、`anomaly_threshold`、`is_anomalous`、`anomaly_status`、`anomaly_message`、`anomaly_provisional` 和 `anomaly_heatmap_url`。`null` 决不会转换为 `false`。

## 分数和阈值

PatchCore `anomaly_score` 是原始欧氏 patch 最近邻距离，不是概率，V1 不再把它限制在 `[0,1]`。

任务 7A 标准产物没有独立标定阈值。因此运行时保持：

```json
{
  "threshold": null,
  "is_anomalous": null,
  "provisional": true
}
```

并返回消息：“异常分数已计算，但模型尚未完成独立阈值标定，不能据此自动判断异常或正常。” 后端没有临时硬编码阈值，也不会根据高分自动创建未知缺陷候选。

## 热图和公共路径

生产热图单独保存为：

```text
storage/outputs/<record_id>/anomaly_heatmap.png
```

原分割可视化仍为 `heatmap.png`，mask 仍为 `mask.png`。PatchCore 热图与原图尺寸一致，使用临时文件原子替换；保存失败只添加 warning，不删除有效异常分数。公共结果只返回 `/storage/outputs/...` URL，不返回物理绝对路径；模型目录和数据库未挂载为静态资源。

## 健康状态

`GET /api/system/health` 的 `patchcore` 字段提供：已验证注册模型数、active model ID、加载状态、产物验证状态、设备、memory bank shape、阈值状态、最近加载耗时和最近加载错误。它不暴露权重、memory bank 或用户目录的物理路径。

## 当前限制

专项测试使用临时合成纹理和小型无预训练权重模型，只证明注册、激活、缓存、推理、热图和持久化流程正确，不代表真实钢材检测精度。当前没有正式 active PatchCore 模型，没有真实正常钢材训练集、独立异常验证集、工业阈值标定或产线吞吐验证；未知缺陷判定及前端展示留待后续任务。
