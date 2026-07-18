# 图片质量有限技术阻断 V1（任务 10C-2）

## 结论与默认值

当前默认配置为：

```yaml
image_quality_gate_mode: enforce
enforcement_scope: technical_only
```

这不是经验质量阈值的全面启用。只有技术上无法安全解码、处理或形成有效图像的输入会阻断；亮度、对比度、模糊等尚未完成数据域校准的指标继续作为 provisional 证据，不作为产品结论，也不直接阻断。

`all_configured` 仅保留为未来显式模式，不是默认值。本轮没有修改任何亮度、对比度、清晰度或裁切阈值。

## 实施前审计

1. 模式配置位于 `configs/image_quality.yaml`；10C-1 原默认值为 `shadow`。
2. V1 blocking 来源是 evaluator 解码/安全拒绝以及 policy 中 `reject_blocking=true` 的极端阈值 issue；旧质量服务另有文件大小、尺寸、像素、格式和通道硬检查。
3. 推理 API 原来通过共享 `error_response` 返回 422；通用上传和 PatchCore 上传也返回共享 JSON 4xx。
4. 推理链在旧质量检查和 V1 检查后才创建上传/输出目录；10C-1 通用上传原来先保存文件再运行 V1，本任务已改为先判定再保存。
5. 正常 inference record 在模型、规范化与报告准备完成后才写入；质量检查阶段没有数据库写入。
6. 正式 HTML 报告在模型完成后、inference record 写入前生成；技术阻断现在发生在模型和报告之前。
7. 旧质量逻辑仍会拦截解码失败、严重尺寸/像素/格式/通道问题；不会因普通亮度、对比度或清晰度 warning 阻断。
8. PatchCore 原来将旧质量 reject 保存为 excluded 样本；现在 technical_only 命中时拒绝创建样本，warning 仍进入人工审核，且绝不自动标为 good。
9. 前端通用请求层会保留 HTTP status 并显示后端 `message`，因此 413/422 不会被当作成功；当前页面不会完整展开 `blocking_issues`，留作 10D 展示增强。
10. 技术判定已前移到上传目录、模型、报告、记录、复核和案例候选之前；受控验收确认这些对象在阻断请求前后均零增量。

## 集中阻断策略

`technical_hard_block` 只允许以下代码，并且必须是 evaluator 明确标记的 blocking issue：

- `IMAGE_DECODE_FAILED`
- `IMAGE_EMPTY`
- `IMAGE_TOO_SMALL`
- `IMAGE_TOO_LARGE`
- `IMAGE_UNSUPPORTED_CHANNELS`
- `IMAGE_FILE_TOO_LARGE`
- `IMAGE_NEAR_UNIFORM`：必须同时存在独立的极端 `IMAGE_LOW_INFORMATION` blocking 证据，避免把普通模糊纹理误判为技术不可用
- `IMAGE_LOW_INFORMATION`：仅 evaluator 已达到 reject/blocking 极端阈值时
- `IMAGE_QUALITY_EVALUATION_FAILED`：仅没有安全可复用的已解码图像时

以下始终属于 `provisional_non_blocking`：

- `IMAGE_LOW_BRIGHTNESS`
- `IMAGE_HIGH_BRIGHTNESS`
- `IMAGE_LOW_CONTRAST`
- `IMAGE_BLURRED`
- `IMAGE_DARK_CLIPPING`
- `IMAGE_BRIGHT_CLIPPING`
- `IMAGE_ASPECT_RATIO_OUT_OF_RANGE`
- `IMAGE_METADATA_INCOMPLETE`
- `IMAGE_ALPHA_EXCESSIVE`（完全透明或无法形成有效图像会通过其他技术 issue 表达）
- 未达到极端 blocking 条件的 near-uniform / low-information

策略集中在配置的 `enforcement_policy` 和 `image_quality_runtime` 中。前端不能决定 blocking，也不能只看 `status=reject` 阻断。

在 `technical_only` 下，如果 V1 为 reject 但没有技术 issue，推理继续，并写入：

```text
block_recommended=true
enforcement_applied=false
inference_blocked=false
reason=PROVISIONAL_QUALITY_THRESHOLD_NOT_ENFORCED
```

## HTTP 与错误契约

推理、通用上传和 PatchCore 上传共用 `ImageQualityBlockedResponse`：

- `success=false`
- `error_code=IMAGE_QUALITY_BLOCKED`
- `message`
- `quality`（完整 V1 评估）
- `blocking_issues`
- `recommended_actions`
- `request_id`
- `provisional`
- `enforcement_scope`
- 兼容共享客户端的 `data` 回执

文件过大或像素/尺寸安全超限返回 413；空文件、解码失败、不支持通道和其他技术阻断返回 422。响应不包含绝对路径、堆栈、defects、risk、confidence、成功 model run 或 report URL。

独立 `POST /api/image-quality/assess/v1` 始终只评估：即使 assessment 为 reject 也返回 200 和完整契约，不执行 enforcement，不产生业务记录。

## 事务、文件与下游隔离

技术阻断位于以下动作之前：

1. 创建推理上传/输出目录；
2. 执行检测、分割或 PatchCore runtime；
3. 生成正式 HTML 检测报告；
4. 写入 `images` / `inference_records` / `reports`；
5. 创建人工复核任务或案例候选；
6. 构建 AgentContext 或触发 AI 分析。

通用上传同样先评估再创建 `UPLOAD_*` 目录。PatchCore 批量 API 会先对全部文件执行无副作用 technical preflight，避免后面的技术非法文件导致前面的样本已被写入。

技术阻断只返回轻量错误回执，不保留原图。正常推理仍按原有原子双写保存 legacy 和 V1 JSON。

## PatchCore 差异

- 技术非法输入：拒绝上传，不创建样本行或样本事件。
- provisional warning/reject：仍可进入 `pending_review`，保持 `unreviewed`，不会自动变成 whole-image good。
- profile 固定为 `patchcore_samples`。
- 许可证、来源、去重、人工审核和用途规则不变。
- 既有 KSDD2 warning、已审核样本和历史 quality JSON 不修改、不回填。

## 报告、Agent 与健康状态

只有未被阻断的推理才有正式报告和 Agent 记录证据。报告与 Agent 明确显示：

- `enforce + technical_only`；
- 本记录没有触发技术性阻断；
- 经验阈值仍为 provisional；
- pass 不代表检测可靠或产品合格，reject 也不代表产品不合格。

健康状态增加：`gate_mode`、`enforcement_scope`、`technical_block_count`、`provisional_not_enforced_count`、`evaluator_failed_count`。计数只覆盖当前进程生命周期，重启后归零；health 请求不会扫描图片或泄露路径。

## 受控验收结果

`scripts/test_image_quality_technical_enforcement_v1.py` 使用隔离数据库完成：

- 正常纹理：pass，推理成功；
- 模糊纹理：V1 reject 但无技术 issue，推理成功，记录 provisional not enforced；
- 低对比度纹理：warning，推理成功；
- 全黑图：422，技术阻断；
- 空文件：422，技术阻断；
- 非图片：422，技术阻断；
- 两通道图片：422，技术阻断；
- 超过 20 MB：413，技术阻断；
- 通用上传黑图：保存前阻断；
- PatchCore 黑图：不创建样本；暗纹理 warning：进入人工审核；
- 独立质量 API 黑图：200 assessment-only。

隔离库统计为：基线 0 条 inference/报告，最终只有 3 条成功推理和 3 份报告；全部被阻断请求业务表增量为 0。测试结束删除隔离数据库、输出、上传和报告。正式库的全部 PatchCore/KSDD2 相关字段摘要在测试前后完全一致。

## 启用 all_configured 前提

切换前至少需要：生产域分层样本、相机/产线/材质覆盖、人工可用性标签、阈值敏感性和误阻断率分析、独立验证集、回滚演练、版本化审批、持续监控和明确业务责任人。当前 KSDD2 40 张全部 warning 的审计结果表明经验阈值仍不具备全面 enforce 条件。

## 10D 建议

前端可在不改变门控权威的前提下增加 413/422 专用质量回执卡片，展开 issue code、观测值、阈值和建议动作，并明确“输入技术阻断，不是产品不合格”。同时区分网络错误、字段校验错误和 `IMAGE_QUALITY_BLOCKED`，但不得在前端复制或重写 enforcement policy。
