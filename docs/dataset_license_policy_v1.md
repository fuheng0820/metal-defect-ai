# 数据集许可证与质量策略 V1

## 许可证

production candidate 只接受 `license_verified`、`internal_authorized`（兼容英式拼写）。`license_unknown`、unverified、restricted、rejected 均不能成为正式 eligible 项，也不能创建在 Dataset 层已知不合规的生产候选。

experiment 可显式包含 `license_unknown` 的 conditionally eligible 项，但版本必须 `provisional=true`，manifest 保存 purpose、provisional 和逐项 license。该版本之后不能被自动发布；12G 必须把 provisional/许可证汇总作为候选阻断条件。

现有 KSDD2 许可证字段不被迁移或改写。验收通过受控 manifest 引用其 40 个实验文件，仍记录 `license_unknown` 和实验用途。

## 质量

冻结统计 pass、warning、reject、unavailable、failed、legacy_only 等原始质量状态，不在本流程重算历史质量。reject、failed、technical blocked、blocked 不得进入有效 split。warning 可进入 provisional experiment；production candidate 默认拒绝 warning，只有显式策略才可改变，且必须保留在 validation result。

质量 pass 仅说明技术可读取性，不等于 whole-image normal/good。检测模型未发现缺陷也不是 normal 证据。PatchCore train good 必须来自明确人工审核结果。

