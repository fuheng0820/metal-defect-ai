# YOLO Training Runner V1

Runner 从冻结 manifest 校验每张图像 SHA、类别和归一化 `cx cy w h`，在 `run/input/view` 复制受控视图并生成 dataset YAML 与 label map。训练仅调用固定 Ultralytics Python API，输出固定到 `run/work/yolo`，best、last、results 和指标复制到 artifacts 后逐文件计算 SHA。test split 不参与 best checkpoint 选择。

Windows CUDA 诊断证明 tensor、卷积反向、单进程 DataLoader 和 Ultralytics 训练均可工作；deterministic、96 像素、batch=2 及原组合也分别通过。旧 `0xC0000409` 无法在修复后的执行器复现，证据指向旧父进程 pipe/日志排空边界，而不是 CUDA 初始化、AMP、DataLoader 多进程或驱动不兼容。Runner 现将 stdout/stderr 持续写入受控文件后脱敏，固定 `workers=0`、`cache=false`、`shell=False`。完整 Worker + GPU lease 的 1 epoch 验收成功；结果只证明链路，不代表 GC10 性能。
