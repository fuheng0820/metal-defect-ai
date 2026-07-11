# MaterialInspect AI v1.5 产品计划

## 1. v1.5 目标

v1.5 目标是“实时上传分析版”：

```text
上传图片 -> 分割推理 -> mask -> overlay -> 几何量化 -> 风险评分 -> 材料解释 -> 报告下载
```

## 2. 非目标

- 不迁移到 React。
- 不迁移到 FastAPI。
- 不做登录系统。
- 不做云端数据库。
- 不接企业 MES。

## 3. 分阶段开发顺序

1. 第一步：项目护栏和规范文件。（已完成）
2. 第二步：runtime 存储目录和 storage_service。（已完成）
3. 第三步：quantification_service 和 risk_service。（已完成）
4. 第四步：report_service。（已完成）
5. 第五步：inference_service 实时分析入口与 segmentation adapter。（已完成）
6. 第六步：Upload & Analyze 接入实时分析入口。（已完成）
7. 第七步：segmentation inference audit。（已完成）
8. 第八步：真实 Severstal U-Net 分割推理接入。（已完成）
9. 第九步：端到端实时分析闭环验证。（已完成）
10. 第十步：Upload & Analyze 真实结果展示验收与修复。（已完成）
10.5. 第 10.5 步：图像尺寸链路审计与显示修复。（已完成）
11. 第十一步：Dashboard 实时历史统计与 Realtime Reports 页面。（已完成）
12. 第十二步：Batch Analyze 批量实时分析页面。（已完成）
13. 第十三步：产品级界面整理与答辩演示路线重写。（已完成）

当前阶段已经建立实时分析统一入口。若缺少可执行且已验证的分割模型实现，系统会安全返回 unavailable / not_implemented 状态，不会伪造 mask、风险等级或报告。

Upload & Analyze 页面已经接入 `run_realtime_inspection`。如果实时分割模型尚未具备可执行条件，页面会显示 unavailable 原因，不会伪造 mask、风险等级或报告。后续如果补充分割模型结构和真实 checkpoint 加载逻辑，页面可以直接展示完整实时分析结果。

第七步只做推理可行性审计，不接入真实推理，不生成 mask、overlay、风险等级或报告。后续是否能接入真实分割推理，以 `docs/segmentation_inference_audit.md` 的 `inference_ready` 结论为准。

第八步已基于审计结论接入真实 Severstal U-Net 分割推理。只有模型真实推理成功时才生成 mask、overlay、量化结果、风险评分和报告；推理失败时系统返回清楚失败原因，不伪造结果。

第九步已验证 `run_realtime_inspection` 的完整闭环：真实分割、量化、风险评分、报告生成、报告保存和 history 写入。端到端测试脚本为 `scripts/test_realtime_inspection_once.py`。运行时生成的 `runtime/` 产物不应提交。

第十步已完成 Upload & Analyze 展示层验收与最小修复。页面可以展示真实 pred_mask、overlay、量化指标、启发式风险评分、报告内容、Markdown 下载和最近实时历史记录。所有实时结果来自 `run_realtime_inspection` 的真实端到端输出；当前几何量仍为像素尺度，风险评分仍是启发式复检优先级排序。

第 10.5 步已完成图像尺寸链路审计与显示修复。上传原图保存保留用户上传尺寸；模型推理使用固定 `512x256` 的输入副本；`pred_mask` 尺寸为 `512x256`；`overlay` 保持原图尺寸。几何量来自模型输出 mask，当前为像素尺度结果。

第十一步已完成工作台化展示增强。Dashboard 已能读取 runtime history 并展示实时分析总数、风险分布、平均缺陷面积占比、最近分析时间和最近任务表；Realtime Reports 页面可查看实时分析记录、图像产物和 Markdown 报告。该页面不重新运行推理，不伪造记录，`runtime/` 产物不应提交。

第十二步已完成 Batch Analyze 批量实时分析页面。该页面支持多图上传，每张图片逐张调用 `run_realtime_inspection`，批量结果来自真实 U-Net `pred_mask` 的量化结果；失败样品不会被伪造风险等级或报告。每张成功实时分析记录会写入 `runtime/history`，批量生成的 `runtime/` 产物不应提交。

第十三步已完成产品级界面整理与答辩演示路线重写。本轮只优化 Streamlit 展示层、页面文案、布局和答辩流程；未修改模型权重、推理逻辑、风险评分公式或 `results/`，也未伪造 mask、风险等级、报告或历史记录。

## 4. 验收标准

- health_check 通过。
- compileall 通过。
- 不破坏现有离线展示功能。
- 不修改 results/ 文件。
- 不伪造预测结果。
