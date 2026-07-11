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
  root.innerHTML = `
    <section class="grid cols-3">
      <div class="metric"><div class="label">系统状态</div><div class="value">${escapeHtml(health.status)}</div></div>
      <div class="metric"><div class="label">认证</div><div class="value">${settings.auth_enabled ? "enabled" : "planned"}</div></div>
      <div class="metric"><div class="label">PDF 导出</div><div class="value">${settings.pdf_export_enabled ? "enabled" : "planned"}</div></div>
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
