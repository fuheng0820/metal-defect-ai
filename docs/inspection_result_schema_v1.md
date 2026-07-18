# InspectionResultV1

## 4A-2 optional confidence field

`confidence: ConfidenceAssessmentV1 | null` is an optional top-level field. Schema version remains `1.0`; older V1 documents without the field continue to parse. Legacy `result_json` and the SQLite table shape are unchanged because the snapshot is embedded only in `result_v1_json`.

New inference order is: model execution and artifacts, legacy response construction, V1 normalization, confidence assessment/review-summary merge, report generation, then the existing dual write. The legacy `/api/inference/image` response remains unchanged. `GET /api/records/{record_id}/inspection-result` exposes the optional confidence object through its existing response model and public path sanitizer.

A persisted confidence is an auditable snapshot under `config_version` and `config_digest`. A `runtime_derived` value is a temporary interpretation of historical evidence under current rules and may differ after configuration changes; it is not silently persisted. The review summary is only a recommendation reservation, not evidence that a human review task exists or has completed.

`InspectionResultV1` 是检测结果的内部、版本化领域模型。本阶段只提供 Schema 和兼容转换器，不改变现有 API、SQLite `result_json`、HTML 报告或前端字段。

## 顶层结构

- `schema_version`: 固定为 `1.0`。
- `record_id/request_id/batch_id/created_at/status/processing_mode`: 记录和执行元数据。
- `image`: 输入图像信息。
- `quality`: 已有基础质量指标；`evaluated` 表示是否实际计算，不代表质量门禁已实现。
- `model_runs`: detection、segmentation、anomaly 三类模型的启用、执行和状态信息。
- `defects`: 缺陷实例、`xyxy` 像素框、几何和实例风险。
- `quantification`: 图像级量化摘要。
- `anomaly`: 异常检测结果。
- `risk`: 当前图像级风险摘要。
- `review`: 人工复核预留结构。
- `artifacts`: 原图、结果图、分割 mask、异常热图和报告引用。
- `warnings/errors/extensions`: 边界说明、失败和旧字段保留区。

## 单位与状态语义

当前 bbox 使用 `xyxy` 像素坐标。几何量化主要是像素尺度或归一化面积比例；没有真实标尺时不得解释为 mm、μm 或面积物理单位。

模型状态区分 `not_executed`、`succeeded`、`failed`、`unavailable` 和 `unknown`。缺失数值保持 `null`，不默认成 0、正常或成功。检测已成功但 `defects=[]` 表示没有发现已知缺陷，不等同于模型未执行。

## 兼容原则

转换器可接收当前推理返回 dict 和解析后的历史 `result_json`。SQLite 独立列中的 `created_at`、`image_name`、`image_id` 等通过可选 `record_metadata` 合并；缺失时保持为空，不反推或伪造。未知旧字段进入 `extensions`。

当前 `heatmap_image_url` 是由分割 mask 生成的可视化图，映射到 `visualization_heatmap`，不映射为 `anomaly_heatmap`。

## 当前边界

- 图像质量只有亮度、对比度和清晰度代理指标，完整质量门控尚未实现。
- 风险评分是启发式规则，统一标记为 provisional。
- PatchCore 尚未真实接入；未执行时 anomaly score、判断和异常热图均为空。
- U-Net 使用 Severstal 权重辅助 GC10 量化，跨数据集证据仍属于 provisional。
- 人工复核字段只是结构预留，不表示复核业务已经实现。

## 下一轮建议

任务 2B 应先在推理服务内部构建 V1 对象并做双写/对照验证，再决定 API 和数据库迁移。迁移必须保留旧响应兼容期，并为 `result_json` 增加明确的 schema version，而不是一次性重写历史记录。

## 2B-1 后端兼容接入

新推理记录继续保存原 `result_json`，并在同一 `inference_records` INSERT 中写入可空的 `schema_version` 和 `result_v1_json`。V1 规范化失败时保留旧结果，V1 两列为空并记录 warning。

读取时优先校验已存储的 V1；缺失或损坏时，合并 SQLite 独立元数据并从旧结果运行时转换，默认不写回。公共接口为 `GET /api/records/{record_id}/inspection-result`，响应映射器会移除内部文件路径；原记录接口和推理响应保持不变。

## 2B-2B HTML 报告适配层

单图 HTML 报告采用 `InspectionResultV1 → InspectionReportViewModel → HTML`。模板只消费报告 ViewModel，不负责旧字段兼容或知识库查询。新推理先预计算稳定报告 URL，再构建 V1 和报告 ViewModel，最终仍只写入 `storage/reports/<record_id>/inspection_report.html` 一次。

历史旧结果可先运行时转换为 V1 后生成报告；转换失败时只生成包含可确认基础信息和明确 warning 的最小报告，不伪造缺陷、风险或量化值。`knowledge_base.yaml` 只在报告适配器中按明确缺陷类别查询；未知类别使用中性 fallback。分割可视化与异常检测热图保持分离，PatchCore 未执行时不输出异常分数、异常结论或异常热图。
