import { api } from "../../api/client.js";
import { table } from "../../components/Table.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderSystem(root) {
  const [health, users, logs, settings] = await Promise.all([
    api.get("/api/system/health"),
    api.get("/api/system/users"),
    api.get("/api/system/logs"),
    api.get("/api/system/settings"),
  ]);
  const quality = health.image_quality_v1 || {};
  const weightsStatus = health.model_weights_status || "模型权重未配置";
  root.innerHTML = `
    ${health.model_weights_configured === false ? `<section class="panel notice-frozen"><strong>${escapeHtml(weightsStatus)}</strong><p class="muted">管理页面仍可使用；真实检测接口将在权重配置完成前返回明确错误，不会生成 mock 结果。</p></section>` : ""}
    <section class="panel assistant-system-entry"><div class="section-heading"><div><h2>系统健康只读分析</h2><p class="muted">仅跳转并选择当前系统状态，不会自动提交问题。</p></div><a class="button secondary assistant-entry-link" href="#/Assistant?include_system_status=true">AI分析（只读）</a></div></section>
    <section class="grid cols-3">
      <div class="metric"><div class="label">系统状态</div><div class="value">${escapeHtml(health.status)}</div></div>
      <div class="metric"><div class="label">认证</div><div class="value">${settings.auth_enabled ? "enabled" : "planned"}</div></div>
      <div class="metric"><div class="label">PDF 导出</div><div class="value">${settings.pdf_export_enabled ? "enabled" : "planned"}</div></div>
    </section>
    <section class="panel system-quality-health" style="margin-top:14px;">
      <div class="section-heading"><div><h2>图像质量门控运行状态</h2><p class="muted">仅展示后端当前进程统计，不扫描图片或历史记录。</p></div><a class="button secondary" href="#/ImageQualityPolicy">查看只读策略</a></div>
      <div class="grid cols-4">
        <div class="metric"><div class="label">Gate mode</div><div class="value compact-value">${escapeHtml(quality.gate_mode || quality.image_quality_gate_mode || "未提供")}</div></div>
        <div class="metric"><div class="label">Scope</div><div class="value compact-value">${escapeHtml(quality.enforcement_scope || "未提供")}</div></div>
        <div class="metric"><div class="label">Evaluator / Config</div><div class="value compact-value">${escapeHtml(quality.evaluator_version || "未提供")} / ${escapeHtml(quality.config_version || "未提供")}</div></div>
        <div class="metric"><div class="label">统计范围</div><div class="value compact-value">${escapeHtml(quality.statistics_scope || "未提供")}</div></div>
      </div>
      <div class="grid cols-3 quality-health-counts">
        <div><strong>${Number(quality.technical_block_count || 0)}</strong><span>技术阻断</span></div>
        <div><strong>${Number(quality.provisional_not_enforced_count || 0)}</strong><span>暂定阈值未执行</span></div>
        <div><strong>${Number(quality.evaluator_failed_count || 0)}</strong><span>Evaluator 异常</span></div>
      </div>
    </section>
    <section class="grid cols-2" style="margin-top:14px;">
      <div class="panel">
        <h2>用户管理</h2>
        ${table(
          ["用户", "角色", "状态", "创建时间"],
          users.map((user) => `<tr><td>${escapeHtml(user.username)}</td><td>${escapeHtml(user.role)}</td><td>${escapeHtml(user.status)}</td><td>${escapeHtml(user.created_at)}</td></tr>`),
        )}
      </div>
      <div class="panel">
        <h2>操作日志</h2>
        ${table(
          ["动作", "操作人", "详情", "时间"],
          logs.map((log) => `<tr><td>${escapeHtml(log.action)}</td><td>${escapeHtml(log.operator)}</td><td>${escapeHtml(log.detail)}</td><td>${escapeHtml(log.created_at)}</td></tr>`),
        )}
      </div>
    </section>
  `;
}
