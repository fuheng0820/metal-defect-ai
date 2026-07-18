# 图片质量门控前端 V1

## 用户操作

在“缺陷检测”页选择图片后，页面会立即使用同一个浏览器 `File` 对象调用后端预检接口。预检与正式推理是两个 HTTP 请求；前端不读取服务器路径，不把原图写入 `localStorage`，也不缓存密钥或敏感元数据。正式提交时后端仍会再次执行质量门控，因此以正式推理响应为最终执行结果。

预检为 `pass`、`warning` 或“provisional reject 但未阻断”时可以开始检测。技术性阻断、评估不可用或评估失败时不能提交；用户更换文件会取消旧预检，重复点击提交也不会创建并行请求。

## 状态文案

| 状态 | 页面文案 | 是否允许检测 |
| --- | --- | --- |
| pass | 图像满足当前技术输入要求 | 是 |
| warning | 图像存在质量风险，但当前允许继续检测 | 是 |
| technical blocked | 图像不满足模型安全输入要求，检测未执行 | 否 |
| provisional reject 未阻断 | 经验阈值建议复核，但当前technical-only策略未阻断检测 | 是 |
| unavailable | 图像质量评估暂不可用，不能视为通过 | 否 |
| failed | 图像质量评估失败，不能视为通过 | 否 |

这些状态和执行决定均来自后端。前端只做字段兼容和展示，不重新聚合 `status`，不根据指标推导 blocking，也不把质量状态解释为材料或产品合格性结论。

## 阻断与 warning

前端识别 HTTP 413/422、`IMAGE_QUALITY_BLOCKED` 和 `ImageQualityBlockedResponse`。技术性阻断回执展示 blocking issue、观测值、阈值、建议动作、`enforcement_scope`、`provisional`、折叠的 `request_id`，并明确模型推理没有执行。正式推理发生二次阻断时，也使用同一种回执而非普通网络错误。

当前默认策略是 `enforce + technical_only`。解码失败、空文件、严重尺寸问题、超限文件或像素、不支持通道、极端低信息等技术性问题可以阻断；亮度、对比度、模糊、裁切等尚未完成生产数据域校准的经验问题只提示复核，不阻断检测。

## 质量卡与指标

上传预检、检测详情和 PatchCore 样本详情复用统一 V1 质量卡。卡片默认展示尺寸、宽高比、文件大小、亮度、对比度、Laplacian variance、动态范围、clipping、entropy、near-uniform 和 edge density；完整 20 项指标、版本号和评估时间可折叠查看。Laplacian variance 是边缘响应方差，不按百分制解释。

## 只读策略页

“系统管理 → 图像质量策略”对应 `#/ImageQualityPolicy`。页面展示生效的 gate mode、enforcement scope、版本、profiles、技术硬阻断清单、经验型非阻断清单、warning/reject 阈值、provisional 说明及当前进程统计。

接口只返回脱敏快照，不返回配置路径；页面没有阈值编辑、保存配置、启用 `all_configured`、自动校准或 YAML 上传能力。统计来自 health 的当前进程计数，不会发起全库或图片扫描。

## 历史兼容

新记录优先展示 `quality_assessment_v1`/`quality_v1`。旧记录没有 V1 时保留旧版质量区，并显示：“该记录生成于图像质量门控V1接入前，仅提供旧版质量信息。”前端不会为历史记录伪造 profile、版本、指标或执行状态。未知 issue code 按原值安全展示。

## PatchCore 差异

PatchCore 上传使用服务端 `patchcore_samples` profile。warning 样本仍进入人工审核；quality pass 不会自动生成 `good` 标签；license 状态与质量状态分别展示。技术性阻断会阻止样本创建并显示统一回执，既有已审核样本不受影响。

## 当前限制

- 预检和正式推理仍是两次上传请求，但复用同一浏览器文件对象。
- 经验阈值仍为 provisional，尚未启用 `all_configured` 阻断。
- 健康统计仅覆盖当前后端进程，重启后可能归零。
- 本页面不提供策略修改或数据校准功能。
