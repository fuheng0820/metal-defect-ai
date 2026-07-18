# DeepLabV3+ Training Runner V1

`deeplabv3plus-v1` 现使用真实 DeepLabV3+：ResNet50 output-stride 16 backbone、高层 ASPP、layer1 低层特征投影、decoder 融合及输入尺寸上采样。它与已有 U-Net 完全分离，`runner_available=true`。

材料化支持 PNG 与 Severstal 1-indexed column-major RLE；空 RLE 是合法空 mask，非法/越界 RLE失败，多类重叠固定采用较小 class_id 优先。训练支持 CrossEntropy、AdamW、StepLR、同步水平翻转、梯度裁剪、AMP 开关与每 epoch 指标。checkpoint 包含模型、optimizer、scheduler、scaler、epoch/global step、配置、DatasetVersion、manifest SHA、taxonomy、环境摘要和随机种子。隔离 fixture 的 1 epoch、best/last、重载一致性与输出 shape/有限值验收通过，指标仅为 engineering smoke。
