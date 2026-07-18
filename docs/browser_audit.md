# MaterialInspect 浏览器逐页审查

该工作流从 `frontend/src/components/Layout.js` 动态读取全部导航路由，使用 Chromium 和 HTTP Basic Auth 访问 Railway 同域应用。审查只进行 GET 页面、API 和静态资源请求，不点击或调用删除、训练、模型激活、模型发布、数据冻结等有副作用的操作。

## GitHub Actions Secrets

在仓库的 **Settings → Secrets and variables → Actions → New repository secret** 中配置：

- `MATERIALINSPECT_PREVIEW_URL`
- `MATERIALINSPECT_PREVIEW_USER`
- `MATERIALINSPECT_PREVIEW_PASSWORD`

工作流不会输出这些值。Basic Auth 凭据由 Playwright 浏览器上下文发送，生成的 trace 在上传前还会再次清理密码及其 Basic token。

## 运行方式

推送到 `agent/current-materialinspect-version` 会自动运行。也可以打开 **Actions → MaterialInspect browser audit → Run workflow**，选择 `agent/current-materialinspect-version` 后运行。

工作流始终上传名为 `materialinspect-browser-audit` 的 Artifact，其中包括：

- `playwright-report/`
- `test-results/`（包含每页 fullPage 截图）
- `audit-summary.json`
- `audit-summary.md`
- `trace.zip`

审查发现 JavaScript 异常、console error、API 4xx/5xx、失败请求、静态资源 404、页面加载失败或横向溢出时，测试步骤会失败，但报告与 trace 仍会上传。页面路由切换期间由浏览器主动取消的 GET 请求会单独计数，不作为网络故障误报。
