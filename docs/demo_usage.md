# MaterialInspect AI 比赛演示与验收

## 一键入口

在项目根目录运行：

```powershell
.\scripts\start_local_platform.ps1 -Demo
```

脚本会依次检查Python与依赖、SQLite初始化/迁移、目录可写性、模型文件、模型激活状态和端口；后端健康后才启动前端并打开“比赛演示”页。

常用参数：

```powershell
.\scripts\start_local_platform.ps1 -Status
.\scripts\start_local_platform.ps1 -Restart -Demo
.\scripts\start_local_platform.ps1 -Stop
.\scripts\start_local_platform.ps1 -Demo -NoBrowser
.\scripts\start_local_platform.ps1 -Demo -BackendPort 8010 -FrontendPort 5180
```

`-Stop` 只结束状态文件中记录且通过“PID + 创建时间 + 项目入口”校验的进程。演示会话存在时，它还会删除会话开始后新增的精确数据库ID与对应产物，不会清空历史数据，也不会结束其他Python进程。

## 推荐演示顺序

1. 打开“比赛演示”，确认系统健康、YOLO active、分割可用、正式PatchCore未激活。
2. 在“检测中心”上传真实样图，完成正式检测；禁止mock fallback。
3. 在“识别记录”打开结果与HTML报告。
4. 在“人工复核”查看自动路由任务。逐缺陷结论必须由现场人员判断，演示脚本不会自动填写。
5. 完成人工复核后查看“案例候选池”和“案例库”的真实链路。
6. 在“PatchCore实验室”选择KSDD2 experimental模型运行隔离实验。该模型始终保持`active=false`、`validated=false`，实验记录不会进入正式检测、复核或案例链。
7. 演示结束运行`-Stop`，随后可用`-Status`确认服务已停止。

## 自动端到端验收

先用`-Demo`启动，再运行：

```powershell
python scripts/e2e_acceptance.py
```

该脚本真实执行健康检查、模型隔离检查、正式YOLO/分割检测、版本化结果、HTML报告、自动复核路由和PatchCore隔离实验，并将证据写入`runtime/acceptance/last_e2e_acceptance.json`。它不会自动完成人工复核、审批候选或创建案例，因为这些动作需要真实人工结论。

只读契约检查：

```powershell
python scripts/e2e_acceptance.py --read-only
```

## 当前边界

- 不训练或修改任何模型。
- 不修改风险、可信度或复核路由规则。
- 正式检测不运行PatchCore。
- KSDD2实验模型不是冷轧钢生产模型，阈值为provisional。
- 演示结果来自真实模型执行，不伪造检测结果或业务记录。

## 数据集中心 V1 演示

启动平台后打开 `#/Datasets`。推荐按“创建 draft 数据集 → Import Preview → 显式确认 Apply → 创建 building 版本 → Split → Validate → 双重确认 Freeze → 查看并校验 Manifest”的顺序演示。

演示时需要明确说明：building 不是可训练版本，只有 frozen 版本才可供后续训练中心选择；quality pass 不等于 PatchCore good；许可证未知不等于已授权；冻结不会创建训练任务、运行训练、注册模型或修改 active 状态。完整说明见 `docs/dataset_center_frontend_v1.md`。
