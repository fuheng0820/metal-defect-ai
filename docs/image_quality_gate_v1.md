# 图片质量门控 V1 契约、边界与兼容设计

## 1. 目标与范围

本轮建立 `ImageQualityAssessmentV1`、集中式状态聚合规则、版本化阈值配置、兼容映射和测试基线。新策略仅接收已经计算好的指标，不负责图像解码，也未接入上传、推理、PatchCore、报告、Agent 或前端。它不是行业质量标准，不改变历史数据。

明确不在本轮实施：修改推理路由、阻断当前上传、修改前端、迁移或重算数据库记录、引入深度学习质量模型、改变 confidence/risk/人工复核规则，以及把 quality pass 自动转换为 PatchCore good 标签。

## 2. 现状审计

### 2.1 实现与调用位置

| 范围 | 当前实现 | 当前行为 |
| --- | --- | --- |
| 质量计算核心 | `backend/app/services/image_quality_service.py` | Pillow 解码，NumPy 计算指标，返回旧质量字典 |
| 阈值 | `configs/image_quality.yaml` 顶层旧配置 | 代码默认值与 YAML 双份存在；旧配置版本为 1.0 |
| 独立预检 API | `backend/app/api/image_quality_api.py` | 调用旧核心；reject 返回 422；不建推理记录 |
| 普通上传 API | `backend/app/api/upload_api.py`、`backend/app/utils/image_upload.py` | 仅校验空文件、20 MB、MIME 和 Pillow 可解码，不计算亮度等质量指标 |
| 推理 API | `backend/app/api/inference_api.py` → `backend/app/services/inference_service.py` | 推理服务重复调用旧质量核心；旧 gate_decision=reject 时在模型前阻断 |
| PatchCore 样本 | `backend/app/services/patchcore_sample_service.py` | 复用旧质量核心；reject 自动 excluded，warning 进入待复核；禁止 reject 标为 good |
| PatchCore 数据集构建 | `scripts/build_patchcore_dataset.py` | 再次直接调用旧质量核心；保存旧 metrics/status/issues |
| InspectionResultV1 | `backend/app/schemas/inspection_result.py`、`result_normalizer.py` | 旧结构含 status、score、gate_decision、metrics、checks、字符串 issues 等 |
| 报告 | `backend/app/services/report_adapter.py` | 只展示 status、brightness、contrast、sharpness 和字符串 issues |
| AI Agent | `agent_context_service.py`、`backend/app/ai/agent/service.py` | 读取旧 status/gate_decision/score；不自行重算 |
| 置信度 | `backend/app/services/confidence_service.py` | 将旧质量状态作为置信度组件输入 |
| 前端 | `frontend/src/adapters/inspectionResult.js`、`qualityPrecheck.js`、Detection/PatchCoreSamples 页面 | 适配旧 gate_decision、旧指标名和 quality_level |
| 历史记录 | `result_json` 经 `result_normalizer.py` 读取 | 支持旧 quality_level、brightness、contrast、sharpness；不重算历史图片 |

### 2.2 当前实际指标

旧核心计算 width、height、pixel_count、image_mode、channel_count、format、file_size_bytes、brightness_mean、dark_pixel_ratio、bright_pixel_ratio、contrast 和 sharpness。旧 sharpness 是水平/垂直一阶差分方差之和，并不是本契约定义的 Laplacian variance。旧 score 是基于亮度、曝光、对比度和清晰度的暂定加权分。

### 2.3 已发现的语义冲突与重复

1. 旧决策枚举为 `allow / allow_with_warning / reject / unknown`；新契约固定为 `allow_inference / allow_with_review / block_inference / unavailable`。
2. 旧 issue 既有 checks 对象，又有字符串 issues；无法稳定表达 severity、operator、blocking 和行动建议。
3. 旧 `quality_level=good/review/reject` 与 `status=pass/warning/reject` 并存，前端和 normalizer 各自映射。
4. 旧 sharpness 指标名称没有表达算法，而 V1 明确要求 `sharpness_laplacian_variance`；二者不得直接冒充同一数值。
5. 文件大小、解码和格式在上传工具与质量服务中重复校验；推理、独立预检、PatchCore 样本和数据集构建又分别调用质量服务。
6. 旧 YAML 阈值与 `image_quality_service.py` 的代码默认值重复；配置缺失时旧实现会使用默认值，而 V1 契约对配置缺失采取安全失败。
7. 普通上传 API 和推理 API 的质量语义不同：前者只做技术校验，后者执行完整旧质量检查。
8. 报告、Agent、置信度和前端只理解旧字段，不能完整解释结构化 blocking 原因。
9. PatchCore 与推理目前共享同一旧阈值，没有业务 profile；V1 配置将算法语义统一、阈值 profile 分离。
10. 旧实现已经在推理前硬阻断，这与本任务“本轮仅建立契约、不接主链”的目标不同。本轮不撤销也不改写该既有行为，只保证新 V1 策略不新增任何接入。

## 3. ImageQualityAssessmentV1

定义位于 `backend/app/schemas/image_quality.py`。顶层字段如下：

- `schema_version`：固定 `1.0`。
- `status`：`pass / warning / reject / unavailable / failed`。
- `decision`：`allow_inference / allow_with_review / block_inference / unavailable`。
- `metrics`：规范指标对象；未取得的可空指标保持 null，不伪造数值。
- `issues`：稳定、结构化的问题数组。
- `thresholds`：本次实际 profile、config_version 和规则快照。
- `image_metadata`：文件名、MIME、格式、颜色模式、帧数和来源。
- `acquisition_warnings`、`recommended_actions`：采集提示和去重后的行动建议。
- `evaluated_at`、`evaluator_version`、`provisional`、`extensions`：审计与演进字段。

Pydantic 校验器强制 status/decision 一致，并禁止 blocking issue 聚合为非 reject，也禁止 pass 隐藏 warning/error issue。

## 4. 指标定义与单位

| 指标 | 定义与单位 |
| --- | --- |
| width_px / height_px | 解码后宽高，像素 |
| aspect_ratio | width_px / height_px，无量纲 |
| file_size_bytes | 原始文件字节数 |
| mean_brightness | 8-bit 灰度均值，0–255 |
| brightness_percentile_low/high | 8-bit 灰度低/高分位值，0–255；具体分位应由 evaluator_version 说明 |
| contrast_std | 8-bit 灰度标准差 |
| dynamic_range | 指定高低分位之差，0–255 |
| sharpness_laplacian_variance | 灰度 Laplacian 响应方差，非归一化代理值 |
| entropy | 灰度直方图 Shannon entropy，bit/pixel |
| clipped_dark_ratio / clipped_bright_ratio | 暗端/亮端裁切像素比例，0–1 |
| near_uniform_ratio | 局部变化低于 evaluator 阈值的像素比例，0–1 |
| edge_density | 边缘像素占比，0–1 |
| grayscale_fraction | RGB 通道近似相等的像素比例，0–1，可空 |
| alpha_fraction | 非完全不透明像素比例，0–1，可空 |
| decode_success | 是否成功解码，布尔值 |
| channel_count | 解码后通道数 |
| bit_depth | 每通道位深，bit，可空 |

Laplacian variance 对尺寸、纹理、缩放和成像倍率敏感。亮度与对比度受相机响应、照明、曝光和材料反射率影响。不同数据集不能直接共用绝对阈值。

## 5. issue code

V1 固定定义：`IMAGE_DECODE_FAILED`、`IMAGE_EMPTY`、`IMAGE_TOO_SMALL`、`IMAGE_TOO_LARGE`、`IMAGE_ASPECT_RATIO_OUT_OF_RANGE`、`IMAGE_UNSUPPORTED_CHANNELS`、`IMAGE_LOW_BRIGHTNESS`、`IMAGE_HIGH_BRIGHTNESS`、`IMAGE_LOW_CONTRAST`、`IMAGE_BLURRED`、`IMAGE_DARK_CLIPPING`、`IMAGE_BRIGHT_CLIPPING`、`IMAGE_NEAR_UNIFORM`、`IMAGE_LOW_INFORMATION`、`IMAGE_ALPHA_EXCESSIVE`、`IMAGE_FILE_TOO_LARGE`、`IMAGE_METADATA_INCOMPLETE`、`IMAGE_QUALITY_EVALUATION_FAILED`。

每个 issue 必须包含 code、severity、metric、observed_value、threshold、operator、message、blocking、recommended_action。severity 固定为 info/warning/error；blocking=true 必须使用 error。

## 6. 聚合与阻断边界

集中聚合函数位于 `image_quality_policy.aggregate_issues`：

1. 任一 blocking issue → `reject / block_inference`。
2. 无 blocking，但存在 warning 或非阻断 error → `warning / allow_with_review`。
3. 只有 info 或没有 issue → `pass / allow_inference`。
4. evaluator 异常 → `failed / unavailable`；策略禁用 → `unavailable / unavailable`。二者都不得伪装成 pass。

技术硬阻断仅用于空文件、解码失败、严重尺寸不足/超限、不支持通道、极端宽高比、文件安全超限，以及配置明确标为 blocking 的极端纯色或信息完全不足。一般亮度偏差、轻度裁切、低对比度和模糊默认只 warning。严重模糊是否 blocking 由 profile 的 `reject_blocking` 明确控制。

## 7. 阈值配置与 provisional 原则

`configs/image_quality.yaml` 保留旧顶层配置，新增隔离的 `quality_gate_v1`：

- `config_version / schema_version / evaluator_version / enabled / provisional`；
- 固定 `decision_mapping`；
- `profiles.inference` 与 `profiles.patchcore_samples`；
- dimensions、aspect_ratio、file_size、channels；
- 每项 metric 的 direction、独立 warning/reject 阈值、issue code、blocking 和建议；
- 预留 `dataset_specific_overrides`。

校验要求 reject 阈值严格比 warning 更极端，range 的 reject 区间必须严格包住 warning 区间。配置缺失、键缺失、方向错误、阈值倒置或 profile 不存在时不会回退到未知阈值并返回 pass：加载错误会显式抛出，运行期 profile 错误生成 failed/unavailable。

当前亮度、对比度、清晰度、熵和裁切阈值全部 `provisional=true`，只是项目工程基线，未经真实产线数据验证，不得称为工业标准。质量 warning 不等于图片不可用；质量 pass 也不等于缺陷检测一定可靠。

## 8. InspectionResultV1 兼容

现有 `ImageQuality` 旧字段保持不变，并新增可空 `quality_assessment_v1` 双写槽。`legacy_quality_mapping()` 定义未来接入时的确定性映射：

- 新 status 在 pass/warning/reject 时写入旧 status；unavailable/failed 映射旧 unknown。
- 新 decision 分别映射旧 allow/allow_with_warning/reject/unknown。
- 规范 metrics 写入旧 metrics；结构化 issues 同时保留在 `quality_assessment_v1`，旧 issues 只写 code 列表。
- threshold config_version、evaluator_version、完整规则快照保存在新契约内。

历史记录缺少新字段时继续由 normalizer 读取旧 quality_level 和旧平铺指标，`quality_assessment_v1` 保持 null，不反推、不伪造、不重写数据库。本轮没有启用双写。

## 9. PatchCoreSamples 兼容

V1 规定推理图和 PatchCore 样本未来共用同一指标定义、issue code、Schema 和聚合核心，但通过 `inference` 与 `patchcore_samples` 使用独立阈值 profile。任何 profile 都不得反转指标方向。quality reject 不能产生 good 标签；warning 仍可进入人工复核；whole-image good 必须来自明确人工/数据协议结论，不能由 quality pass 自动生成。

现有 PatchCore 运行链本轮未修改，仍使用旧 `image_quality_service`。

## 10. 测试基线与后续计划

`scripts/test_image_quality_gate_contract_v1.py` 覆盖 pass/warning/reject、blocking 优先、空图/解码失败、极小图、亮度两侧 warning/reject、模糊及配置化严重模糊、低对比度、纯色/低信息、非法/缺失配置、完整 issue 字段、status/decision 一致、profile 独立、Schema round-trip、InspectionResultV1 双写槽和历史字段兼容。该测试不调用 API、推理模型或数据库。

后续建议：

- 10B：实现规范指标 evaluator，并用离线标注数据校准不同设备/材料/profile；仍先 shadow run，不阻断。
- 10C：为 API、InspectionResult、报告、Agent 和前端实施版本化双写/双读，观察 warning/reject 分布与误伤率。
- 10D：经独立验证和人工审批后，逐步启用门控；对 blocking、回滚、监控和配置发布建立治理流程。
