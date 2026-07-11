# API

所有 JSON API 都使用：

```json
{"success": true, "message": "...", "data": {}}
```

错误返回保持相同结构，并使用合适的 HTTP 状态码。HTML 报告内容端点除外；其不存在时也返回 JSON 错误。

## 核心接口

- `POST /api/inference/image`: multipart 图片、`mode`、`model_id`、可选 `batch_id`。仅 `fast` 调用真实 YOLOv8n + 可用的 U-Net 辅助量化；批量检测由前端逐张顺序调用该接口，每张图片独立保存记录和报告。
- `GET /api/models`: 模型注册表与运行状态。
- `POST /api/models/{model_id}/activate`: 仅允许可用的目标检测模型激活。
- `GET /api/datasets`: 数据集注册表。
- `GET /api/datasets/yolo/status`: YOLO 数据集检查报告。
- `POST /api/evaluation/yolo`: 请求体为 `{ "model_id": "gc10_yolov8n_baseline", "dataset_id": "DATASET_GC10_DET" }`。
- `GET /api/evaluation/records`: 评估记录。
- `GET /api/records`: 兼容旧调用，返回最近识别记录。
- `GET /api/records/search`: 支持 `keyword`、`risk_level`、`model_id`、`date_from`、`date_to`、`page`、`page_size`，返回 `{items, total, page, page_size, filters}`。
- `GET /api/records/search`: 还支持 `include_legacy=true`。默认隐藏已归档的历史/mock/旧模型记录。
- `GET /api/records/batches/{batch_id}`: 返回某个批次的汇总、风险分布、缺陷分布和逐图记录。
- `POST /api/records/batches/{batch_id}/export`: 生成批次级 HTML 汇总报告和 CSV 明细，返回 `html_report_url`、`csv_url`。
- `POST /api/records/archive-legacy`: 请求体 `{ "dry_run": true|false }`，将旧模型、mock 和旧占位模式记录标记为 `legacy`，不删除图片或报告。
- `GET /api/records/hard-cases`: 返回已回流的 hard cases，支持 `case_type` 和 `limit`。
- `POST /api/records/hard-cases`: 请求体 `{ "record_id": "REC_xxx", "case_type": "false_positive|false_negative|class_confusion|bad_mask", "corrected_class": "...", "note": "..." }`。接口会复制原图、结果图、mask、热力图和 HTML 报告到 `storage/datasets/hard_cases/`，并写入 metadata。
- `DELETE /api/records/{record_id}`: 永久删除单条识别记录，并同步删除该记录的 uploads、outputs、reports 产物目录。
- `POST /api/records/delete`: 请求体 `{ "record_ids": ["REC_xxx"] }`，永久删除指定记录列表。
- `POST /api/records/purge`: 请求体 `{ "filters": {...}, "expected_count": 10, "confirm": true }`，永久删除当前筛选结果；`expected_count` 不匹配时拒绝执行。
- `GET /api/reports`、`GET /api/system/dashboard`。

删除接口只处理项目受控的 `storage/uploads`、`storage/outputs`、`storage/reports` 下对应记录目录，避免误删模型、数据集或数据库文件。当前没有登录体系，本地用户按管理员处理。

如果记录已回流 hard case，永久删除该记录时也会删除对应 hard case 表行和 `storage/datasets/hard_cases/<case_type>/<record_id>/` 目录，避免留下孤儿样本。

正式模式默认 `runtime_policy.allow_mock_fallback=false`。当真实快速检测链路不可用时，`POST /api/inference/image` 返回错误 JSON，不生成 mock 识别记录或报告。开发调试时可显式设置环境变量 `MATERIALINSPECT_ALLOW_MOCK_FALLBACK=1` 临时启用 mock fallback。

`POST /api/reports/{record_id}/pdf` 当前返回 HTTP 501。当前正式报告是 HTML；PDF 需要后续加入渲染依赖后再启用。

推理结果包含 `detector_used`、`segmenter_used`、`fallback_used`、`model_info`、`quantification_status` 和每个缺陷的类别、bbox、置信度、量化与风险字段。

公开文件仅位于 `/storage/uploads/`、`/storage/outputs/`、`/storage/reports/`。
