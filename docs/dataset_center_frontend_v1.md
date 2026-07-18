# 数据集中心 V1 前端

## 范围与入口

数据集中心只管理 Dataset、DatasetItem、DatasetVersion、DatasetSplit、Manifest 和 DatasetEvent。它不会创建 TrainingJob/TrainingRun，不会运行训练，不会注册或激活模型，也不会创建候选、发布或修改 active 状态。

Hash Router 入口：

- `#/Datasets`：数据集列表、筛选、分页和创建。
- `#/Datasets/{dataset_id}`：数据集详情、数据项、导入、版本和审计事件。
- `#/DatasetVersions/{version_id}`：版本快照、Split、验证、冻结、Manifest 和审计事件。
- `#/Dataset`、小写旧路由仍进入同一个数据集中心页面；旧记录明确显示 `Legacy / 未版本化`，不会伪装成 frozen。

## 推荐操作顺序

1. 创建 draft Dataset。创建不会自动导入、创建版本或冻结。
2. 在详情页选择受控来源，先执行 Import Preview，核对新增、重复、冲突、排除、许可证和标签问题。
3. 勾选确认后执行 Import Apply。Apply 携带 Preview digest；来源状态变化会返回 409，必须重新 Preview。
4. 创建 building DatasetVersion，明确 purpose、父版本、预处理、增强策略和 provisional 边界。
5. 在版本页设置比例、seed、算法版本、分层和 batch 隔离，创建 Split。
6. 执行验证，检查硬冲突和警告。前端只展示后端结论，不自行计算 eligibility、泄漏或许可证结果。
7. 只有后端验证通过时才显示冻结确认区。再次确认后冻结为不可变版本。
8. 冻结后查看分页 Manifest 摘要，复制 SHA、执行源文件/SHA 校验或受控下载完整 Manifest。

## 状态与错误处理

- `building` 仅表示构建中，不能显示为可训练。
- `validating` 表示验证已执行且等待冻结；不能普通编辑。
- `frozen` 不可修改；后续变化必须创建新版本。
- `archived` 只读。
- Dataset 更新、归档、Split、验证和冻结都提交真实 `expected_row_version`。
- 409：提示数据已被其他操作更新，重新读取服务端状态，不自动覆盖用户输入。
- 422：显示后端字段或业务规则错误。
- 网络和 5xx：保留页面上下文并显示明确错误，可由用户重试。
- 页面请求使用 `AbortController`，路由切换时丢弃旧响应；提交期间按钮禁用，避免重复提交。

## 安全与语义边界

- 导入来源仅限后端登记的 GC10、Severstal、reviewed KSDD2、正式案例、人工复核样本和受控 Manifest 名称。
- 页面不接受服务器目录、URL、YAML、Python 路径或 shell 命令。
- 数据项不显示绝对路径，也不直接展开完整 bbox/mask JSON。
- `unknown` 不显示为 eligible；quality pass 不等于 good；`license_unknown` 不显示为已授权。
- PatchCore train 仅允许后端确认的人工审核 good；validation/test anomaly 不代表生产 defect 判定。
- `license_unknown` 只允许后端明确批准的隔离 experiment/provisional 流程。
- Manifest 页面使用分页摘要，避免在浏览器一次渲染完整大文件。

## 验收命令

```powershell
node scripts/test_frontend_dataset_center_v1.mjs
python scripts/test_dataset_center_backend_v1.py
python scripts/platform_smoke_check.py
```

前端检查覆盖适配器、路由、API 客户端、关键工作流、响应式布局和禁止边界。后端验收使用临时 SQLite、临时 Manifest 与临时产物目录，完成后清理；不会创建 TrainingJob 或 TrainingRun。
