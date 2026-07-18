# Training Smoke Acceptance V1

验收使用隔离 SQLite、冻结小数据版本、临时 run root 与独立 Worker 子进程。12D-3 最终复验中 YOLO 使用 GPU lease 完成 1 epoch，artifact manifest SHA 为 `545a71888c9709182e9b56ca9656913fad665f40c2a4f51140eadf53c4465f7f`；PatchCore GPU manifest SHA 为 `45d6371bbbadc7a1e2673a011fadc634c3d9fcd8cf8f3a4e2cf97513c12bae15`。真实 DeepLabV3+ 使用混合 PNG/RLE 工程 fixture 完成 CPU 1 epoch、checkpoint 重载及 9 个产物，manifest SHA 为 `3b9c06be22bb9a262b23c99c31b1019cb647858bc6f0a076a18801c3f5f65943`。这些临时产物均已清理，哈希仅作验收记录。

验收前后生产 SQLite SHA 与 models、active 模型、inference、review、candidate 和 cases 业务快照完全一致。未创建候选、未发布或激活模型。取消验证未生成成功清单；受控 OOM 得到 `GPU_OUT_OF_MEMORY` 且没有自动 retry。GPU YOLO 原生崩溃被记录为失败且 lease 释放；正式 CUDA 兼容修复留待后续。12E 需补充实时日志流、checkpoint/resume、重试策略和更细粒度进度，但不得自动 resume 或静默重试 OOM。
