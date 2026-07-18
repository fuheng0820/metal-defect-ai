# 模型晋级资格 V1

`promotion_eligibility` 是多条件门禁，不由单一高分决定。评估至少检查数据许可、样本量、类别覆盖、独立 test/holdout、hard leakage、训练产物完整性、evaluator 兼容性、threshold 来源、关键指标/类别回归、failure cases、limitations、provisional、engineering smoke 以及已知原生进程稳定性。

硬阻断包括：license_unknown 的 production purpose；test/holdout 不独立；清单或产物 SHA 失败；小样本；provisional threshold；engineering fixture；缺失兼容基线或出现关键回归。YOLO/PatchCore 的 Windows 原生退出历史作为显式稳定性 warning；失败 attempt 保留在训练历史，候选只能引用最终 succeeded 且产物完整的 run。

系统不会自动批准。人工 approve 也只批准进入以后发布评审，不绕过阻断、不创建 release、不写模型注册表。12G-2 应重新复核资格并增加 staging 验证、发布审批、active assignment 原子切换与可审计回滚；这些能力不属于 V1。
