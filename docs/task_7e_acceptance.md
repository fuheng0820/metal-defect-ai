# 任务7E验收记录

验收日期：2026-07-16（Asia/Shanghai）

## 实际审计结论

- Python 3.11.15；Torch 2.5.1+cu121；CUDA可用（RTX 2060）。
- FastAPI、Uvicorn、Ultralytics、Pillow、PyYAML均可导入。
- SQLite `quick_check=ok`，必要业务表已完成初始化与迁移，可读写。
- active检测模型唯一且为`gc10_yolov8n_baseline`，权重存在并可真实推理。
- U-Net fallback权重与实现可用；其GC10跨数据集量化边界保持不变。
- 正式PatchCore模型未配置/未激活。
- KSDD2实验模型为`experimental / validated=false / active=false`，激活阻断有效。
- 前端使用Hash路由；复核详情和PatchCore实验详情均已验证可直接打开、刷新、后退和前进。
- 默认端口为后端8000、前端5173；另在8010/5180验证了自定义端口与动态API地址。
- 发现旧启动脚本按端口强杀进程的风险，已替换为状态文件、PID、创建时间和入口联合校验。

## 真实端到端结果

在隔离演示会话中完成：系统健康 → 正式图片检测 → 版本化结果 → HTML报告 → 自动复核路由 → PatchCore实验室隔离推理。

验收证据位于`runtime/acceptance/last_e2e_acceptance.json`。本次正式检测明确`is_mock=false`；PatchCore实验使用provisional阈值且未改变任何模型激活状态。

人工复核结论、候选审批和正式案例创建未由验收脚本代填，以免伪造人工业务结论。相关页面与API契约已通过现有自动测试，现场演示时由人员按真实判断操作。
