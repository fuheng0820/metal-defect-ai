# 数据集中心 V1 后端

## 边界

Dataset Center V1 管理逻辑 Dataset、来源可追溯的 DatasetItem、不可变 DatasetVersion、分组 DatasetSplit 和 DatasetEvent。它不运行训练、不创建 TrainingJob/TrainingRun、不注册或激活模型，也不复制完整源数据。

旧 `datasets` 表保留 `id/name/task_type/dataset_path/image_count/class_count/annotation_status`，以幂等加列补充 V1 元数据。旧 `/api/datasets` 和 `POST /api/datasets` 保持原响应；V1 创建与列表使用 `/api/datasets/v1`。旧记录没有版本时明确返回 `legacy/unversioned`，不伪造冻结版本。

新增表为 `dataset_items`、`dataset_versions`、`dataset_version_items`、`dataset_splits`、`dataset_events`。冻结版本项由服务状态校验和 SQLite trigger 双重保护。Dataset 归档和 Version 归档均为逻辑归档。

## 来源和导入

允许的 adapter 为 GC10、Severstal、已审核 KSDD2、正式案例、人工复核结论和 `storage/dataset_import_manifests` 下按名称选择的受控 JSON manifest。API 不接受目录、外部 URL 或脚本路径。导入默认 preview；只有 apply 才使用单一短事务写入 Item 和事件。`(dataset_id, source_entity_type, source_entity_id)` 保证幂等，SHA 完全重复和感知近重复进入 duplicate group，但不会被静默删除。

每项分别保存图片和标注 SHA-256、受控相对路径、来源实体、original asset、lineage、duplicate、batch、case、质量、人工审核、许可证和 eligibility。mask、overlay、heatmap、report、result、prediction 等派生资产名称会被排除。质量 pass 不产生 good，模型未检出不产生 normal；PatchCore good 必须已有人工确认。

## 标签与 eligibility

- classification：需要 whole-image label 或 class labels。
- detection：需要 bbox；V1 使用显式 `yolo_cxcywh_normalized`，四个坐标在 `[0,1]`，宽高大于零；若版本配置 taxonomy classes，则类别必须在其中。
- segmentation：需要 mask/RLE；文件 mask 必须与原图同尺寸，RLE 的声明尺寸必须匹配原图。
- anomaly detection：只允许 good/anomaly；train 只允许人工确认 good，uncertain 无法通过验证。

`eligible`、`conditionally_eligible`、`not_eligible`、`unknown` 分开保存。未验证许可证会被降为 conditional，不能通过字段伪装成正式 eligible。实验版本可显式接收 conditional；生产候选只接收 eligible。

## API

Dataset API 提供详情、乐观锁 PATCH、归档、Item 列表、import preview/apply、Version 创建和列表。`/api/dataset-versions` 提供详情、split、validate、freeze、manifest、events 和 archive。修改请求必须包含 `expected_row_version`；404/409/422 分别表示不存在、状态/版本冲突和输入/业务验证失败。manifest 由受控根目录读取，不返回本机绝对路径。

## CLI 与 SQLite

`scripts/dataset_center_cli.py` 的 audit/preview 默认只读；其他动作必须显式 `--apply`。CLI 参数只有预定义 action/source/task，不接受 Python、shell、URL 或任意路径。

SQLite 仅适合单机/轻量写入。导入、状态迁移和事件采用短事务；不会在哈希扫描期间持有事务。12C 只能保存 `dataset_version_id` 和已冻结 `manifest_sha256`，不得读取可变 DatasetItem 或目录当前内容。

