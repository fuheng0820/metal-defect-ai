# ImageQualityEvaluatorV1 影子接入说明（任务 10C-1）

## 当前运行语义

本文件记录任务 10C-1 的 shadow 阶段。任务 10C-2 已将当前默认值升级为 `enforce + technical_only`；现行规则见 `image_quality_technical_enforcement_v1.md`。旧版图片质量检查在本阶段仍是上传/推理主链唯一的实际门控来源；ImageQualityEvaluatorV1 只产生结构化证据、告警和运行统计。

- `disabled`：主链跳过 V1，不生成 V1 结果。
- `shadow`：执行 V1、双写结果；`reject` 也继续推理，并记录 `IMAGE_QUALITY_SHADOW_BLOCK_RECOMMENDED`。
- `enforce`：仅保留为未来模式。本任务中配置为 `enforce` 会安全降级为 `shadow`，记录 `IMAGE_QUALITY_ENFORCE_RESERVED`，绝不应用阻断。
- V1 执行、配置或序列化失败：旧链继续，V1 以 `failed/unavailable` 证据落地，并记录 `IMAGE_QUALITY_EVALUATION_UNAVAILABLE`；不会伪装成 `pass`。

环境变量 `MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE` 可覆盖 YAML，仅接受上述三个值。无效值会 fail-open 到 `shadow`。

## 接入点和数据落点

推理主链复用旧质量检查已经解码的 PIL 图像，避免为 V1 重复解码。旧版 `result_json.quality` 保持兼容；新增内容为：

- `result_json.quality_v1`：完整 `ImageQualityAssessmentV1`；
- `result_json.quality_shadow`：配置模式、实际执行模式、告警码，以及固定为 `false` 的 `enforcement_applied` / `inference_blocked`；
- `result_v1_json.quality.quality_assessment_v1`：同一 V1 评估的规范化持久化版本；
- `result_v1_json.warnings`：影子告警码。

两个 JSON 字段沿用 `inference_records` 的同一条 `INSERT` 原子写入，不新增数据库 schema。历史记录不回填、不重写，缺少 V1 时继续走现有兼容读取。

其他接入点：

- 通用图片上传返回 `quality_v1` 和 `quality_shadow`，保存行为不受 V1 决策影响；
- 新增 PatchCore 样本在 `quality_json` 中追加 V1，固定使用 `patchcore_samples` profile；旧样本不迁移；样本纳入/排除仍由旧质量逻辑决定；
- HTML 报告和 AgentContext/规则 Agent 可读取 V1，明确写出 shadow、provisional、profile，以及“pass 不代表可靠、reject 不代表产品不合格”；
- `POST /api/image-quality/assess/v1` 提供固定 `inference` profile 的独立评估，不运行推理、不持久化记录，V1 reject 也返回完整 200 契约；旧 `/api/image-quality/assess` 保持不变；
- `/api/system/health` 的 `image_quality_v1` 只暴露模式、版本和当前进程生命周期计数，不含图片名、路径或业务数据。

## 受控验收与清理

`scripts/test_image_quality_shadow_integration_v1.py` 使用三个受控图像完成完整推理编排：

1. 高信息纹理：V1 `pass`；
2. 暗纹理：V1 `warning`；
3. 均匀灰图：旧门控允许、V1 `reject`，仍完成推理、报告和双写。

测试使用隔离数据库和受控检测器，只验证平台编排，不将测试结果当作模型性能结论。每次运行都在 `finally` 中删除临时数据库、三条报告、上传目录和输出目录，不污染正式记录。

运行：

```powershell
python scripts/test_image_quality_shadow_integration_v1.py
python scripts/test_patchcore_sample_review_v1.py
python scripts/test_image_quality_v1.py
python scripts/test_image_quality_evaluator_v1.py
```

## 快速回滚

无需回滚数据库：将 `image_quality_gate_mode` 设为 `disabled`，或设置环境变量 `MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE=disabled` 后重启进程，即可让上传/推理/PatchCore 主链停止生成新的 V1 影子证据。旧字段、旧 API、已有记录和旧版实际质量门控不受影响。

若代码级回滚，应成组移除 runtime wrapper、三个主链接入点、V1 API/健康字段、报告与 Agent 的可选读取；不要修改或清理历史 `result_json` / `result_v1_json`。
