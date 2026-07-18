# PatchCore真实数据集协议 V1

## 1. 目的与边界

PatchCore通过比较待测图像局部特征与正常样本 memory bank 的距离产生异常证据。因此，训练集中任何未确认异常、结果叠加图或标签范围不清的样本都会直接污染“正常”参照。本协议只治理数据来源、审核、质量、去重、划分和版本，不训练模型、不标定阈值、不注册或激活模型。

模型无检测结果、PatchCore低分或某个检测框被判为误检，都不能生成正常标签。正常标签只能由可追溯的人工审核产生。

## 2. 当前数据源审计（2026-07-13）

| 来源 | 实际发现 | 可作为整图人工正常 | 结论 |
|---|---:|---:|---|
| `data/gc10-det` | 2,292张，2,292张均有非空缺陷框标签 | 0 | GC10当前副本是缺陷图来源，不得作为`train/good` |
| `data/severstal/train_images` | 12,568张 | 0 | 当前`train.csv`只列出6,666张带RLE缺陷的图；其余文件未在本项目中形成可追溯的整图人工正常审核，不能自动纳入 |
| `storage/datasets/yolo_defect` | 2,292张，全部有非空YOLO标签 | 0 | GC10派生副本，不是独立来源，必须与原始图隔离去重 |
| YOLO增强数据集 | 8,625张派生图 | 0 | 增强图与源图必须同组，不得作为PatchCore正式原图 |
| `runtime/uploads` | 6张 | 0 | 生产/演示上传，未取得整图正常人工审核 |
| SQLite `images` | 20条 | 0 | 有来源引用，但当前复核、案例候选和正式案例均为0条 |
| 合成测试样本 | 仅测试时临时创建 | 0 | 只能验证代码，不进入正式版本 |

由此，当前可确认的正常样本为0，可确认并可直接进入独立异常验证集的样本也为0。公开数据存在原始缺陷标签，但当前许可证、内部复核与材料/工艺元数据契约尚未闭合。

## 3. 标签范围

- `whole_image`：人工确认整张原图在约定检测范围内无目标缺陷。只有此范围的`good`可进入PatchCore `train/good`。
- `region`：只确认局部区域，不能推导整图正常。
- `defect_instance`：只确认单个检测实例。`false_positive`属于这一层时，只说明该框不是目标缺陷，不说明图中其他区域正常。

标签值为`good`、`anomaly`或`uncertain`。`unresolved`、`rejected`及范围不明确的样本统一排除，不用模型输出补标签。

## 4. 来源类型与纳入规则

- `manually_verified_normal`：具有审核人引用、整图`good`结论、合格原图和基础材料/工艺信息时，才可成为正常候选。
- `manually_verified_anomaly`：具有可追溯审核时，可进入异常验证或测试候选，不能进入训练集。
- `production_unreviewed`：只进入审计，不进入正式划分。
- `public_dataset`：必须记录名称、来源、原始标签和许可证。许可证未知时标记`license_unknown`；构建器不会复制或硬链接此类样本。
- `synthetic_test`：永远排除正式版本。
- `legacy_unknown`：永远排除正式划分，直至补齐来源和审核。

正式案例、案例候选和复核结论只能作为候选证据来源。本工具不修改这些记录，不自动纳入published case，不把`false_positive_case`改成`good`。

## 5. Source manifest与冻结manifest

源清单由数据管理员和审核流程提供。每条至少包含：

```json
{
  "sample_id": "PCS_000001",
  "image_id": "可空",
  "case_id": "可空",
  "record_id": "可空",
  "source_type": "manually_verified_normal",
  "source_dataset": "steel-line-a-202607",
  "source_path": "相对源清单的位置或项目内路径",
  "label": "good",
  "label_scope": "whole_image",
  "review_status": "confirmed",
  "reviewer_reference": "审核任务或签核记录ID",
  "material_type": "steel",
  "material_grade": "可空",
  "process_type": "cold_rolling",
  "acquisition_device": "可空",
  "batch_id": "建议提供",
  "acquisition_sequence": "建议提供",
  "asset_role": "original_image",
  "split": "可空，由工具按组确定",
  "license": {
    "status": "internal_authorized",
    "competition_display": "allowed",
    "redistribution": "forbidden",
    "commercial_use": "internal_only"
  }
}
```

构建器补充SHA-256、感知哈希、分辨率、模式、质量指标、最终split、纳入/排除原因、重复组、泄漏组和创建时间。冻结版本同时输出`manifest.json`、`manifest.csv`和`dataset_summary.json`，公开manifest不保存外部绝对路径。

## 6. 图像质量

构建器直接调用`backend.app.services.image_quality_service`，不建立第二套算法。记录width、height、brightness、dark/bright pixel ratio、contrast、sharpness、status和issues：

- `reject`永远排除；
- `warning`默认排除，只有显式`--allow-warnings`才保留，并在摘要单独统计；
- 质量异常不等于真实缺陷；
- `asset_role`必须是`original_image`，结果叠加、mask、可视化热图和异常热图均排除。

## 7. 重复与泄漏控制

工具使用SHA-256识别完全重复，使用平均感知哈希识别配置距离内的近重复，并将相同batch、连续采集序列、case或derivation group合并为泄漏组。一个组只允许一个split。显式split发生冲突时整组排除，不自动选择对用户更有利的划分。完全重复内容只保留一个样本。

文件名只作为结果产物污染的辅助提示，不能替代内容哈希、`asset_role`和来源审核。

## 8. 划分策略

未指定split时，以泄漏组ID和固定随机种子进行确定性哈希划分。默认比例集中在`configs/patchcore_dataset.yaml`。异常样本不会进入train；同一卷材/板材应通过batch或派生组字段保持隔离。缺少batch或序列元数据会记为限制，采集阶段应优先补齐。

## 9. 许可证

公共样本必须记录数据集名称、原始来源、许可名称、比赛展示、再分发和商业使用权限。无法确认时使用`license_unknown`，不得写成自由使用。`reference`模式只保存安全引用；`copy`和`hardlink`模式会拒绝复制许可证未知的公共样本。本轮不对外分发任何公共数据。

## 10. 版本冻结

版本格式为`patchcore-v1-YYYYMMDD-<manifest digest>`。发布使用临时目录原子完成，最后写入`FROZEN`。已冻结版本不能原地覆盖，即使传入`--overwrite`；新增、删除、修改标签或审核信息必须创建新版本。

```powershell
python scripts/build_patchcore_dataset.py `
  --source-manifest path/to/reviewed_samples.json `
  --output-root storage/datasets/patchcore `
  --link-mode reference `
  --dry-run
```

dry-run不会写正式目录，输出候选、标签、排除原因、重复/泄漏统计及三类就绪状态。

## 11. 三类独立就绪状态

- `ready_for_training`：`train/good`达到集中配置下限，且全部是整图人工确认正常，无严重泄漏。
- `ready_for_threshold_calibration`：具有独立、标签可靠且数量达标的`validation/good`与`validation/anomaly`。
- `ready_for_independent_test`：具有未参与训练和阈值选择、来源隔离且数量达标的test good/anomaly。

三个状态互不替代。当前三个状态均为`false`。数据集就绪也不证明模型准确；训练集本身不得用于准确率证明或阈值选择。

## 12. 当前补采建议

按材料牌号、表面工艺、产线、相机、照明、速度和batch分层采集原始图。先建立独立整图正常审核表单和双人抽检机制，再冻结正常训练、正常验证、异常验证和独立测试来源组。应保留相邻连续帧和派生关系，避免随机按单图切分造成泄漏。达到训练最低量只表示可启动实验，不表示覆盖工业分布。

