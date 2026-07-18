# MaterialInspect AI

金属表面缺陷辅助检测 MVP。系统用于缺陷识别、复检优先级排序和检测记录追溯；不作为国家标准、行业判废标准或企业最终质检结论。

## 当前可用能力

- GC10-DET 10 类 YOLOv8n 检测：类别、bbox、置信度。
- Severstal U-Net 二分类辅助 mask：疑似区域定位和基础几何量化。
- 规则风险评分、HTML 报告、SQLite 识别记录、数据集与模型注册表。
- FastAPI 后端与静态前端控制台。

当前激活检测模型：`storage/models/gc10_yolov8n_best.pt`。

GC10-DET 类别固定为：`punching_hole`、`welding_line`、`crescent_gap`、`water_spot`、`oil_spot`、`silk_spot`、`inclusion`、`rolled_pit`、`crease`、`waist_folding`。

`surface_defect` 仅用于 U-Net fallback 的通用疑似区域，不属于 YOLOv8n 的正式类别。

## 启动

Windows推荐直接双击项目根目录的`启动MaterialInspect平台.cmd`，或使用桌面上的“启动MaterialInspect平台”快捷方式。脚本会检查端口、启动缺失的前后端服务、等待服务就绪并自动打开`http://127.0.0.1:5173/`；重复双击不会重复启动服务。运行日志保存在`runtime/logs/`。

也可以分别手工启动：

```powershell
pip install -r requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

另开一个终端：

```powershell
python -m http.server 5173 -d frontend
```

访问 `http://127.0.0.1:5173`。

## 图片测试流程

1. 打开“检测中心”。
2. 选择 `GC10 YOLOv8n Baseline`。
3. 一次选择 1-20 张 PNG、JPG、BMP、TIFF 或 WebP 图片，单文件不超过 20 MB。
4. 点击“开始检测”，系统会按顺序逐张执行快速检测。
5. 查看批次进度、成功/失败数量、高风险数量、检测框、置信度、U-Net 辅助 mask、量化状态和 HTML 报告。

快速检测的实际执行模型、请求模型和输出文件路径都会保存到 SQLite 记录中。

## 识别记录管理

记录页支持关键词、风险等级、模型和日期筛选，也支持分页、单条删除、勾选删除和清空当前筛选结果。删除是永久操作，会同步清理对应记录的原图、结果图、mask、热力图和 HTML 报告；当前没有登录体系，本地用户默认按管理员处理。

记录页默认只展示 `active` 记录。旧模型、mock、旧占位模式记录可通过“归档历史记录”标记为 `legacy`，该操作不会删除任何文件；勾选“显示归档”后仍可查看这些历史记录。批量检测记录可点击批次编号进入批次详情页。

批次详情页支持生成批次级 HTML 汇总和 CSV 明细，文件保存到：

```text
storage/reports/batches/<batch_id>/
```

Records 页面支持将复核问题回流到 hard cases：

```text
storage/datasets/hard_cases/
  false_positive/
  false_negative/
  class_confusion/
  bad_mask/
```

回流时会复制原图、结果图、mask、热力图、HTML 报告和 `metadata.json`，用于后续数据集清洗。该操作不会自动训练模型。

正式模式默认禁用 mock fallback：

```yaml
runtime_policy:
  allow_mock_fallback: false
```

真实快速检测不可用时接口会返回错误，不会生成 mock 识别记录。开发调试时可临时设置 `MATERIALINSPECT_ALLOW_MOCK_FALLBACK=1`。

PDF 报告当前未启用，`POST /api/reports/{record_id}/pdf` 返回 501。当前正式追溯报告为 HTML。

历史记录归档脚本：

```powershell
python scripts/archive_legacy_records.py
python scripts/archive_legacy_records.py --apply
```

## 存储边界

浏览器只能访问以下公开产物：

- `storage/uploads/`
- `storage/outputs/`
- `storage/reports/`

模型、数据集和 SQLite 数据库保留在私有本地路径，FastAPI 不会作为静态资源公开。

## 量化与风险边界

YOLOv8n 提供对象类别和框。U-Net mask 会映射到原图坐标，并在每个 YOLO 框内独立量化。由于当前 U-Net 使用 Severstal 数据训练，尚未在 GC10-DET 上完成独立分割验证，因此相关面积、长度和风险只用于辅助复检排序。

报告必须遵守：

> 该风险等级用于辅助复检优先级判断，不等同于国家标准、行业判废标准或企业最终质检结论。

## 数据集结构

```text
storage/datasets/yolo_defect/
  data.yaml
  images/train
  images/val
  images/test
  labels/train
  labels/val
  labels/test
```

检查数据集：

```powershell
python scripts/check_yolo_dataset.py
```

Run platform smoke checks without training:

```powershell
python scripts/platform_smoke_check.py
```

评估当前 YOLOv8n 基线：

```powershell
python scripts/evaluate_yolo.py
```

训练脚本保留但本阶段不执行。新候选模型必须通过验证集、测试集和部署门禁，不能覆盖当前基线。

质量评估升级说明：[ImageQualityEvaluatorV1 影子接入与回滚](docs/image_quality_shadow_integration_v1.md)、[有限技术阻断策略](docs/image_quality_technical_enforcement_v1.md)。

## 后续路线

- 用真实产线样本和 hard cases 校准 YOLOv8n。
- 训练并验证独立的多类别分割模型。
- 加入 PatchCore 未知异常检测。
- 真实评估任务队列、PDF 报告、视频与实时相机检测。
