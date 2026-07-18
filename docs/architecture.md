# 平台架构

```text
Frontend -> FastAPI -> YOLOv8n detection -> optional U-Net mask
                         |                    |
                         -> record/report <- quantification/risk
```

## 执行原则

`model_id` 从检测页面传入后，由模型注册表解析为实际权重；记录、报告和返回对象都保存实际执行的模型 ID。只有目标检测模型可以设为当前检测模型。

YOLOv8n 输出 GC10-DET 10 类的类别、bbox 和置信度。U-Net 仅作为辅助分割器；其 mask 会映射回原图坐标，并按每个 YOLO bbox 单独量化。缺失 mask 时，系统不伪造像素级量化或风险分数。

批量检测首版由前端生成 `batch_id`，并按顺序逐张调用 `POST /api/inference/image`。后端仍以单图为原子事务保存记录、图像产物和 HTML 报告；停止操作只阻止下一张开始，不中断正在执行的推理。该设计避免长请求和并发显存竞争，但暂不具备刷新恢复、后台任务队列或合并批次报告能力。

批次详情通过 `GET /api/records/batches/{batch_id}` 聚合已成功保存的单图记录。失败项目前只存在于前端当次批量会话中，刷新后不会恢复；后续若要工业级批处理，需要新增后端 batch_jobs / batch_items 表。

批次导出通过 `POST /api/records/batches/{batch_id}/export` 生成 HTML 汇总和 CSV 明细，保存到 `storage/reports/batches/<batch_id>/`。批次导出不合并单图报告；单图 HTML 报告仍是每张图片的正式追溯报告。

## 存储

`storage/uploads`、`storage/outputs` 和 `storage/reports` 是唯一公开静态目录。`storage/models`、`storage/datasets` 和 `storage/materialinspect.sqlite3` 不对浏览器公开。

识别记录删除会同步删除 `inference_records`、`images`、`reports` 行及对应的 uploads、outputs、reports 目录。删除服务只允许处理这些受控目录下的记录目录，并写入操作日志摘要。

历史清理由 `record_status` 管理：`active` 是当前平台默认展示记录，`legacy` 是旧模型、mock 或旧占位模式记录。归档不删除任何文件，Records/Reports/Dashboard 默认隐藏 legacy，必要时可显式 `include_legacy=true` 查看。

正式模式默认禁止 mock fallback。真实快速检测不可用时 API 返回错误，不生成假识别记录；开发调试才允许通过 `MATERIALINSPECT_ALLOW_MOCK_FALLBACK=1` 临时开启。

Hard cases 回流链路：人工在 Records 页面标记误检、漏检、类别混淆或 mask 不准后，系统复制该记录的原图、结果图、mask、热力图、HTML 报告和 metadata 到 `storage/datasets/hard_cases/<case_type>/<record_id>/`。这些样本只作为 dataset_v2 候选，不会自动触发训练。

## 模型状态

- `gc10_yolov8n_baseline`: 当前唯一可部署检测模型。
- `unet`: 已启用的辅助分割 fallback。
- `deeplabv3plus`、`patchcore`: 仅保留扩展接口，不能激活或推理。

## 模型迭代闭环

数据集检查 -> 候选训练 -> 独立评估 -> 部署门禁 -> 设置 active_model -> 检测记录 -> hard cases 回流。
