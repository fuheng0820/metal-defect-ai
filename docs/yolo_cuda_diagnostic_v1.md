# YOLO Windows CUDA Diagnostic V1

环境为 Python 3.11.15、PyTorch 2.5.1+cu121、torchvision 0.20.1+cu121、Ultralytics 8.4.82、CUDA 12.1、RTX 2060。独立进程矩阵验证了 CUDA tensor、Conv2d backward、`num_workers=0/pin_memory=false` DataLoader、Ultralytics 1 epoch；随后仅改变 deterministic、imgsz=96、batch=2 和原组合，全部成功。完整 Worker、冻结 GC10、GPU lease、1 epoch 与 best 权重收集也成功。

因此旧 `0xC0000409` 不能归因于 CUDA 初始化、DataLoader 多进程、AMP 或稳定的驱动/运行时不兼容。最小证据化结论是：旧执行器将 stdout/stderr 置于未持续排空的 PIPE，训练输出可造成父子进程阻塞并破坏 Windows 终止/句柄边界；改为持续文件流、结束后脱敏后，原生退出无法复现。若未来再次出现 `0xC0000409`，Worker 映射为 `YOLO_NATIVE_PROCESS_CRASH`，不会伪造成功或静默切换 CPU。
