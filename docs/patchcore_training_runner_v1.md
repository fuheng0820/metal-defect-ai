# PatchCore Training Runner V1

Runner 复用现有 ResNet18 layer2/layer3、patch embedding、greedy k-center coreset 和安全 NumPy 序列化。train 只接受人工确认 good；validation 用于 provisional threshold 校准，独立 test 仅用于报告。异常分数始终表述为原始欧氏距离，不是概率。

隔离 KSDD2 验收使用 GPU lease，保存 memory bank、数值 backbone checkpoint、threshold、metrics、evaluation report 和 heatmap sample。license_unknown 数据仅用于 experiment，产物不会写入 models 或激活。
