# Immutable Model Registry V1

受控模型写入 `storage/models/registry/<task>/<model>/<version>`。服务先在同级临时目录复制经训练清单验证的产物与证据，生成 canonical `model_manifest.json` 和逐文件 SHA-256，再以同卷 rename 发布。版本目录不可覆盖，路径必须位于 registry 根目录，符号链接和路径逃逸会被拒绝。

`models` 只作为兼容索引：注册时 `is_active=0`，记录 Release、Candidate、Run、Evaluation 和 manifest SHA。legacy 行继续显示为“历史注册模型/未经过 V1 发布流程”。
