# 只读 AI 分析助手前端 V1

## 页面入口

- 侧边栏“AI分析助手”：`#/Assistant`
- 检测结果与识别记录：`#/Assistant?record_id=...`
- PatchCore 实验运行：`#/Assistant?experiment_run_id=...`
- 系统健康：`#/Assistant?include_system_status=true`
- 页面也允许手工填写实际的 `record_id`、`review_id`、`case_id` 或 `experiment_run_id`。

详情页入口只负责选择上下文并跳转，不自动发起分析。当前业务库没有真实 review 和 formal case 时，页面保持真实空状态，不生成示例数据。

## 支持的问题

助手支持检测结果总结、风险和可信度解释、人工复核原因说明、PatchCore 实验解释、证据完整性检查、报告与系统状态说明，以及下一步人工检查建议。页面按所选上下文提供快捷问题，也允许输入不超过 2000 字的自由问题。

不支持产品自动判废、材料性能数值预测、标准符合性认证、开放式联网或论文检索、知识图谱、图片多模态理解、训练、模型激活及任何业务数据修改。

## 上下文与请求边界

所有请求通过 `frontend/src/api/client.js` 集中发送。`POST /api/agent/analyze` 的客户端白名单仅包含：

- `query`
- `record_id`
- `review_id`
- `case_id`
- `experiment_run_id`
- `include_system_status`

浏览器不装配或提交 `AgentContextV1`，也不接受原始 JSON、数据库内容、文件路径、API key、自定义 system prompt 或任意数据库查询。后端仍会再次执行严格 Schema 校验和只读上下文装配。

## 回答与证据展示

页面展示 `AgentAnswerV1` 的 summary、status、provider、model、fallback、延迟、生成时间、证据覆盖率、claims、recommended actions、warnings 和 limitations。

Claim 类型使用文字与样式共同表达：事实、推导、建议、证据不足、证据冲突。每条 claim 与建议均可通过 `evidence_id` 打开证据折叠区，查看来源实体、短来源 ID、字段路径、值摘要、来源可信强度、局限性、可用状态和后端提供的安全产物链接。confidence 是证据来源强度，不是概率。悬空引用显示“证据不可用”，不会回退显示原始响应或数据库内容。

Recommended action 仅作只读说明，不提供“立即执行”或其他写操作按钮。

## Provider 与 fallback

页面读取 `GET /api/agent/status` 并区分外部 provider 已配置、未获显式允许、配置缺失、最近调用成功、调用失败、安全校验拒绝、fallback 可用与服务完全不可用。当前 DeepSeek 联调配置为 `mode=optional`、`allow_external_provider=true`；只有启动进程具备环境变量 API Key 时才会外发脱敏上下文，无 Key 时安全 fallback。

当 `fallback_used=true` 时固定显示：

> 当前为规则化只读分析，未调用外部大语言模型。

Fallback 不会伪装成外部 LLM 分析。

## 交互、竞争与错误

- 分析期间禁用重复提交并显示 loading。
- 每次新分析或上下文变化使用 `AbortController` 取消旧请求。
- 请求序号校验阻止旧响应覆盖新上下文。
- 问题文本在成功、失败和上下文切换后均保留。
- 422 显示参数或证据链问题；404 显示实体不存在；503 显示分析服务完全不可用，均不回显内部查询细节。
- 页面可显示当前页面最近五次“分析记录”，刷新后消失，且不会自动作为下一次分析上下文。

## 数据保留与安全边界

前端不使用 localStorage、sessionStorage 或业务 API 保存问题、回答和会话。本功能不会创建或修改 inference record、review task、candidate、case、model、training job、风险、confidence 或报告。

固定安全说明强调：风险评分不是产品合格性结论；PatchCore 分数不是异常概率，也不能确认未知缺陷；案例仅供参考；最终判断仍由材料、质量或工艺人员完成。

## 比赛演示流程

1. 启动平台并在系统页确认健康状态。
2. 完成一条真实正式检测，在结果中点击“AI分析（只读）”。
3. 选择快捷问题“总结这条检测记录”，展示结构化结论、证据与 fallback 状态。
4. 打开一条真实 PatchCore 实验运行，点击“AI分析（只读）”，询问异常分数含义或能否用于生产。
5. 从系统健康页进入 system-only 分析，询问当前是否适合比赛演示。
6. 强调页面没有执行按钮、长期记忆、多模态、知识图谱或工具调用，结束后无需清理助手会话数据。

## 验收命令

```powershell
node scripts/test_frontend_agent_v1.mjs
node --check frontend/src/pages/Assistant/index.js
git diff --check
```

还应运行原 Detection、PatchCore、Reviews、Cases 前端回归测试，并在 1280px 浏览器窗口完成真实 record、experiment 和 system-only 交互检查。
