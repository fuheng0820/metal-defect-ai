# MaterialInspect AI Railway 单服务部署

本方案把静态前端和 FastAPI 放在同一个 Railway Service、同一个公网域名下。`scripts.public_preview:app` 继续提供 Basic Auth；只有不含用户数据的 `/api/system/health` 为 Railway 启动健康检查免认证。Railway 仅用于产品展示和真实模型推理，不用于训练大模型或训练本项目视觉模型。

## 1. 从 GitHub PR 分支部署

1. 在 Railway 新建 Project，选择 **Deploy from GitHub repo**。
2. 授权 Railway GitHub App 访问 `fuheng0820/metal-defect-ai`，创建一个 Service。
3. 打开该 Service 的 **Settings → Source**（GitHub Repo/Branch 区域），把触发分支精确设置为 `agent/current-materialinspect-version`。
4. 保持 **Root Directory** 为空（仓库根目录）。Railway 会读取根目录的 `Dockerfile` 和 `railway.toml`。
5. 开启 **Autodeploy**，或按 `Ctrl/Cmd + K` 选择 **Deploy Latest Commit**。

这会直接部署 PR 所在分支，不需要、也不得合并 PR #1。分支切换必须在 Service Settings 完成；“Deploy Latest Commit”部署的是当前已连接分支。

## 2. 设置 Railway Variables

进入 Service 的 **Variables**，逐项新增；敏感值只填写在 Railway 控制台，不写入仓库：

| 变量 | 必需 | 建议值/说明 |
| --- | --- | --- |
| `MATERIALINSPECT_PREVIEW_USER` | 是 | 自定义预览用户名 |
| `MATERIALINSPECT_PREVIEW_PASSWORD` | 是 | 使用密码管理器生成的强随机密码 |
| `MATERIALINSPECT_STORAGE_ROOT` | 是 | `/data` |
| `MATERIALINSPECT_ALLOW_MOCK_FALLBACK` | 是 | `false` |
| `DEEPSEEK_API_KEY` | 否 | 仅在启用 DeepSeek 辅助功能时设置 |
| `DEEPSEEK_BASE_URL` | 否 | 例如供应商要求的 OpenAI-compatible API 地址；不设则使用项目配置 |
| `DEEPSEEK_MODEL` | 否 | 已获授权且实际可用的模型名 |

不要手动设置 `PORT`；Railway 会注入该变量。不要在变量说明、部署日志或 issue 中粘贴密码/API Key。

## 3. 配置持久化 Volume

1. 在 Project Canvas 右键，或使用 Command Palette，选择 **Create/Attach Volume**。
2. 选择 MaterialInspect Service。
3. 将 **Mount Path** 精确设置为 `/data`。
4. 确认 `MATERIALINSPECT_STORAGE_ROOT=/data`，应用 staged changes 并重新部署。

Volume 在容器启动阶段挂载，因此初始化放在 start command 内而不是 pre-deploy command。`/data` 下会创建 `models`、`datasets`、`uploads`、`outputs`、`reports`、`materialinspect.sqlite3` 和 `runtime`。附加 Volume 的服务重新部署时可能有短暂停机。

## 4. 生成公网 Domain

部署健康后进入 **Service → Settings → Networking → Public Networking**，点击 **Generate Domain**。Railway 会生成 HTTPS `*.up.railway.app` 域名。打开根路径时浏览器应弹出 Basic Auth；API 与前端同域，不需要额外 API Service 或 CORS 域名。

## 5. 健康检查与日志

- `railway.toml` 已设置 `healthcheckPath=/api/system/health` 和 300 秒超时。
- 浏览器访问 `https://<domain>/api/system/health`，应返回 HTTP 200。没有权重时 `status` 为 `degraded`，并明确返回 `model_weights_status: 模型权重未配置`；这不代表可执行真实推理。
- 在 **Service → Deployments** 点击当前 Deployment，查看 **Build Logs** 和 **Deploy Logs**。启动日志会列出目录、SQLite、检测权重、分割权重状态，但不会打印密码或 API Key。
- 如果根页面没有 Basic Auth，立即撤销 Public Domain 并检查两个 `MATERIALINSPECT_PREVIEW_*` 变量。

## 6. 上传或初始化模型权重

部署镜像不包含模型权重，也不会下载或伪造权重。上传步骤：安装 Railway CLI 后运行 `railway login`，在仓库目录运行 `railway link` 并选择对应 Project/Environment/Service，然后运行 `railway service files browse`；在交互式文件浏览器中进入 `/data/models` 并使用 Upload 上传已授权权重。Railway Volume 本身没有网页文件浏览器，因此必须通过已连接 Service 的文件管理功能访问挂载点。

目标路径：

- 目标检测：`/data/models/gc10_yolov8n_best.pt`
- 分割模型：`/data/models/severstal_unet_best_model.pt`
- DeepLabV3+（仅供当前状态检查，现有实现未启用其推理）：`/data/models/deeplabv3plus_resnet50_defect.pth`
- PatchCore：使用平台既有的模型注册/验证流程写入 `/data/models`，不要只复制不完整目录。

上传前核对来源、许可证、文件哈希和模型版本；完成后从 **Deployments** 对当前版本执行 **Redeploy** 或重启，让启动诊断重新检查。权重缺失时管理页面可启动，但检测接口必须返回 503 明确错误，不会启用 mock 推理。

## 7. 回滚

进入 **Service → Deployments**，找到此前成功的 Deployment，点击右侧 **⋯ → Rollback** 并确认。Railway 会恢复该部署的镜像和当时的自定义变量；Volume 数据不会随代码回滚，涉及数据库结构时应先备份 Volume。超过套餐保留期的部署不会显示 Rollback。

## 8. 部署前本地检查

```powershell
python -m compileall backend ai_engine scripts src
python scripts/health_check.py
python scripts/deployment_preflight.py
```

本地未设置预览账号或缺少 Railway Volume 权重时，preflight 会给出警告；在 Railway 运行环境中缺少 Basic Auth 变量会被视为失败。任何情况下 `MATERIALINSPECT_ALLOW_MOCK_FALLBACK` 为真都会失败。

## Railway 官方参考

- [GitHub Autodeploys](https://docs.railway.com/deployments/github-autodeploys)
- [Config as Code](https://docs.railway.com/config-as-code/reference)
- [Healthchecks](https://docs.railway.com/deployments/healthchecks)
- [Volumes](https://docs.railway.com/volumes)
- [Service file management](https://docs.railway.com/services#manage-service-files)
- [Public Networking](https://docs.railway.com/networking/public-networking)
- [Deployment Actions / Rollback](https://docs.railway.com/deployments/deployment-actions)
