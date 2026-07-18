# ConfidenceAssessmentV1

## 4A-2 snapshot integration

`InspectionResultV1.confidence` is optional so historical V1 JSON remains valid. New inference results calculate confidence once after V1 normalization and before report generation/persistence. The stored snapshot records `assessment_version`, `assessed_at`, `assessment_source=persisted`, `config_version`, and a path-free SHA-256 `config_digest` of the effective canonical configuration.

Historical reads use a valid stored snapshot unchanged. Missing confidence is derived with current rules and marked `runtime_derived`. An invalid confidence object may be removed while preserving the remaining valid V1 fields, then safely derived. Runtime-derived results are not written back to SQLite and include `CONFIDENCE_RUNTIME_DERIVED_CURRENT_RULES`. Assessment failure leaves `confidence=null` and adds a stable warning rather than inventing an allow decision or score.

The review mapping updates only the V1 summary. `review` and `block` merge stable reason codes and the highest priority with existing risk signals. It does not create a review task or populate reviewer/completion fields. `block` means the result cannot continue as an automatic conclusion; it does not mean the product is nonconforming. Detector confidence, system score, and thresholds remain provisional, uncalibrated engineering indicators.

`ConfidenceAssessmentV1` 是确定性的工程规则结果，用于回答“当前检测结论是否适合自动展示，或是否建议人工复核”。它不是统计学置信区间、概率校准结果、模型正确概率或产品合格概率，始终标记 `provisional=true`。

## Detection confidence 与 system confidence

Detection confidence 是 YOLO 对每个已检测框输出的类别置信度。当前项目尚未做概率校准，因此 `0.9` 不能解释为 90% 的真实正确率。

System confidence 综合检测框置信度摘要、输入质量、核心模型执行完整性、分割辅助证据和风险复核信号。规则分数为 0–100 的可复现辅助分数，不是概率，也不是唯一 decision 依据。

## 输入证据与组件

- `detection_confidence`：有效 confidence 的数量、最小值、最大值、均值、低/严重低置信度数量及缺失数量。
- `image_quality`：复用质量模块的 pass、warning、reject 和 gate decision。
- `segmentation_evidence`：记录分割是否执行、失败或不可用；跨数据集 U-Net 仅作为 provisional 辅助证据，不能证明检测类别正确。
- `model_availability`：核心检测模型是否成功执行及版本信息是否存在。
- `risk_signal`：只读取 `risk.review_required` 和风险等级，不重算或覆盖风险分数。
- `anomaly_evidence`：当前 PatchCore 未执行时为 unavailable，不生成异常分数，不声称样本属于已知分布，也不强制全部复核。

## Decision

- `allow / reliable`：没有触发当前规则中的关键异常。只表示当前规则未要求复核，不保证检测正确。
- `allow_with_warning / caution`：可以展示，但存在输入质量、低置信度、分割或元数据警告。
- `review / review_required`：建议人工复核。
- `block / blocked`：无法形成有效自动检测结论。本阶段只输出领域结果，不接入 API 阻断。

硬条件优先于总分。质量 reject、检测失败、检测不可用、检测未执行或结果结构失败会 block，并令 system score 为 null，避免其他组件平均出虚假的高分。

## 无缺陷语义

检测成功但 `defects=[]` 会输出 `NO_DETECTIONS`，表示“模型已执行但没有检测框”。它不等于低置信度、不等于模型未执行，也不等于正常产品。检测未执行、失败和不可用分别使用独立 reason code。

## 默认阈值与配置

配置位于 `configs/confidence_config.yaml`：

- 低置信度阈值：0.50；
- 严重低置信度阈值：0.30；
- 容许缺失 confidence：最多 1 个且比例不超过 0.25；
- quality warning component score：70；
- 跨数据集 segmentation component score：70；
- segmentation 未执行 component score：50。

这些阈值是保守的暂定工程阈值，未使用真实产线统计或国家/行业标准标定。

## 评分

先执行 hard/review/caution 规则，再对具有非空 score 且权重大于 0 的组件计算：

```text
system_score = Σ(component_score × component_weight) / Σ(used_weight)
```

默认权重：检测置信度 0.45、图像质量 0.20、分割证据 0.10、模型可用性 0.20、风险信号 0.05、异常证据 0。缺失组件不进入分母。Detection 核心失败时 score 直接为 null。Decision 由最高优先级规则决定，不由 score 单独决定。

## Reason codes

- `QUALITY_WARNING`、`QUALITY_REJECTED`、`QUALITY_UNKNOWN`
- `DETECTION_NOT_EXECUTED`、`DETECTION_FAILED`、`DETECTION_UNAVAILABLE`
- `NO_DETECTIONS`
- `LOW_DETECTION_CONFIDENCE`、`SEVERE_LOW_CONFIDENCE`
- `CONFIDENCE_MISSING`、`CONFIDENCE_MISSING_EXCESSIVE`
- `SEGMENTATION_NOT_EXECUTED`、`SEGMENTATION_FAILED`、`SEGMENTATION_UNAVAILABLE`、`SEGMENTATION_PROVISIONAL`
- `MODEL_VERSION_MISSING`
- `RISK_REVIEW_REQUIRED`、`HIGH_RISK_RESULT`
- `ANOMALY_EVIDENCE_UNAVAILABLE`
- `RESULT_STRUCTURE_INVALID`

Reason code 是稳定机器标识，用户文案单独存放于 `ConfidenceReason.message`。

## Review priority

- block：urgent；
- 严重低置信度：high；
- risk 已要求复核：high；
- high risk 只在已有 review decision 时提高优先级；
- 其他 review：medium。

高风险表示启发式严重程度，不等于低模型可信度。当前结果不能替代人工判断、企业质量标准或最终产品结论。
