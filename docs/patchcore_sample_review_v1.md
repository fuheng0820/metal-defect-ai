# PatchCore正常样本采集与整图审核规范 V1

## 1. 为什么必须单独进行整图审核

PatchCore以确认正常图像建立memory bank。检测模型没有输出，只能说明该模型没有发现其已知目标；某个检测框被判为false positive，也只否定该实例。两者都不能证明图像其他区域正常。因此，本流程使用独立`patchcore_samples`实体，不复用面向检测记录的`review_tasks`，也不修改ReviewConclusionV1、案例候选或正式案例。

上传、审核和用途分配不会启动YOLO、分割或PatchCore，不会训练、标定、注册或激活模型。

## 2. `whole_image good`的严格含义

`good`表示：在当前定义的检测范围和成像条件下，审核人逐区域观察整张原图，没有观察到目标异常。它：

- 不是产品质量合格证明；
- 不证明所有可能缺陷均不存在；
- 不能由YOLO无框、PatchCore分数或实例false positive推导；
- 只适用于记录的材料、工艺、批次和成像条件。

提交good必须满足：质量不是reject、资源为未污染原图、来源不是synthetic_test、审核说明明确范围，并显式确认结论不是来自模型无检测或实例误检。label_scope固定为`whole_image`。

## 3. 标签语义

- `good`：当前范围内整图人工确认未观察到目标异常。
- `anomaly`：整图包含异常区域或偏离正常表面分布的现象；可以没有已知类别、bbox或mask，不等于产品判废。
- `uncertain`：证据不足，不能确认整图正常性；不得进入正式训练、阈值或测试用途。
- `unreviewed`：仅上传并完成质量检查，尚无任何人工标签。

已审核标签不能静默修改。需要变更时必须填写原因并发起显式重新审核：当前结论以`REREVIEW_REQUESTED`事件保留，样本回到`pending_review/unreviewed`后重新提交完整整图结论。许可证、来源和质量阻断不得因重新审核自动解除。

## 4. 采集元数据

上传至少填写`source_type`、`material_type`和`process_type`。建议同时记录material grade、batch、产线、采集设备、相机位置、照明、倍率、采集时间及来源组。缺失建议字段可以保存，但会计入`metadata_missing_count`并阻断数据就绪。

来源类型包括production capture、laboratory capture、formal case、public dataset、legacy upload和synthetic test。公共数据必须记录许可证；`license_unknown`允许进行整图人工审核并保存标签，但`PUBLIC_DATASET_LICENSE_UNKNOWN`不得自动移除，`inclusion_status`必须保持`excluded`，不能成为正式候选。许可证阻断只能由后续独立、显式且带审计的核验流程解除。legacy upload必须重新整图审核。formal case只保留来源引用，不继承框级结论为整图标签。

当前无身份认证。`actor_id`允许为空，页面和事件明确显示“未记录”，不得填充虚假审核身份。

## 5. 上传与质量门控

单次支持1至20张图像，每张不超过现有20 MB限制。后端保存上传原始字节，计算SHA-256和感知哈希，并直接调用现有`image_quality_service`：

- `pass`进入待审核；
- `warning`进入待审核，但在列表和详情中持续显示；
- `reject`保存审计记录后进入excluded，不能标为good；
- overlay、mask、可视化热图和异常热图进入excluded；
- 质量异常只表示成像证据风险，不自动生成anomaly标签。

## 6. 状态机与事件

合法状态转换：

```text
uploaded → quality_checked → pending_review → reviewed → archived
                         └→ excluded ───────────────→ archived
```

每次状态变化与业务写入处于同一SQLite事务，使用`row_version`乐观锁。非法转换或过期版本返回409。事件包括SAMPLE_UPLOADED、QUALITY_CHECKED、REVIEW_STARTED、三个LABELED事件、REREVIEW_REQUESTED、SAMPLE_EXCLUDED、SAMPLE_ARCHIVED和一次性路由修复使用的SAMPLE_RESTORED_AFTER_ROUTING_FIX。事件只保存必要摘要，不保存原图、完整质量对象或敏感路径。

候选池中的“移出候选池”是单条软删除：待审核、已审核或已排除样本均可显式归档，默认候选池不再显示，但数据库记录、原始图像、哈希、质量结果和SAMPLE_ARCHIVED审计事件必须保留；已归档筛选仍可用于追溯。本版本不提供物理删除。

## 7. Intended usage不是最终split

- good可建议`training_good`、`validation_good`、`test_good`、`holdout`或`unassigned`；
- anomaly可建议`validation_anomaly`、`test_anomaly`、`holdout`或`unassigned`；
- uncertain只能`unassigned`、`holdout`或`excluded`。

用途建议不改变人工标签，也不是最终划分。后续仍由7D-1冻结工具按batch、来源组、重复组和近重复泄漏规则确定split。

## 8. 重复和标签冲突

上传时检查SHA-256完全重复和感知哈希近重复，不自动删除。重复样本共享duplicate group，避免重复审核并保证冻结时同组不跨split。若重复原图已有不同整图标签，服务端返回409，待审核样本保持冲突提示，不能进入正式版本。来源或标签冲突不由系统自动选择结论。

## 9. 三类数据就绪状态

summary由后端读取`configs/patchcore_dataset.yaml`计算：

- `ready_for_training`检查training good数量、来源组、元数据比例和冲突；
- `ready_for_threshold_calibration`独立检查validation good与anomaly；
- `ready_for_independent_test`独立检查test good与anomaly。

达到最低数量只表示可以开始实验，不表示数据具有充分代表性，更不表示模型达到工业要求。训练集自身不得用来证明准确率。

## 10. 当前状态与后续

上线本功能时真实整图good和人工确认anomaly仍均为0，三个就绪状态均为false。下一步应按材料、工艺、批次、产线、相机与照明分层采集和审核；清除重复冲突、补齐许可证和采集元数据后，使用7D-1构建器dry-run，确认组级隔离，再冻结新数据版本。只有独立validation数据到位后才能进入7D-2阈值标定。
