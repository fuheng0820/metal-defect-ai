import { api } from "../../api/client.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderImageQualityPolicy(root) {
  const policy = await api.getImageQualityPolicy();
  root.innerHTML = `
    <section class="panel policy-hero">
      <div class="section-heading"><div><h2>图像质量策略（只读）</h2><p>当前策略由后端统一执行。本页面不能编辑阈值、切换 all_configured、自动校准或上传配置。</p></div><span class="badge">只读</span></div>
      <div class="grid cols-4">
        ${metric("Gate mode", policy.gate_mode)}
        ${metric("Enforcement scope", policy.enforcement_scope)}
        ${metric("Evaluator", policy.evaluator_version)}
        ${metric("Config", policy.config_version)}
      </div>
      <p class="warning">${escapeHtml(policy.data_domain_note || "经验阈值仍处于 provisional 阶段。")}</p>
      <p class="muted">质量门控描述模型输入条件，不是材料或产品合格性判定。</p>
    </section>
    <section class="grid cols-2 policy-groups">
      ${issueGroup("技术性硬阻断", policy.technical_hard_block, "blocking")}
      ${issueGroup("经验型非阻断问题", policy.provisional_non_blocking, "warning")}
    </section>
    <section class="panel"><div class="section-heading"><div><h2>Profiles 与阈值</h2><p class="muted">以下为服务器返回的只读快照；前端不使用这些值重新计算 status 或 blocking。</p></div><span class="badge">provisional=${policy.provisional === true ? "true" : "false"}</span></div>${renderProfiles(policy.profiles)}</section>
    <section class="panel"><h2>当前进程统计</h2>${renderStatistics(policy.statistics)}<p class="muted">统计仅来自 health 的当前进程计数，不会触发全库或图片扫描；进程重启后可能归零。</p></section>
  `;
}

function issueGroup(title, items, kind) {
  const list = Array.isArray(items) ? items : [];
  return `<article class="panel policy-issue-group ${kind}"><h2>${escapeHtml(title)}</h2>${list.length ? `<ul>${list.map((item) => `<li><code>${escapeHtml(item)}</code></li>`).join("")}</ul>` : '<p class="muted">后端未提供列表。</p>'}</article>`;
}

function renderProfiles(profiles = {}) {
  const entries = Object.entries(profiles || {});
  if (!entries.length) return '<p class="muted">后端未提供 profile。</p>';
  return `<div class="policy-profile-list">${entries.map(([name, profile]) => {
    const metrics = Object.entries(profile?.metrics || {});
    return `<details class="policy-profile"><summary>${escapeHtml(name)}</summary>
      <div class="grid cols-2">
        ${configBlock("尺寸", profile?.dimensions)}
        ${configBlock("宽高比 / 文件 / 通道", { aspect_ratio: profile?.aspect_ratio, file_size: profile?.file_size, channels: profile?.channels })}
      </div>
      <h3>Warning / reject 阈值</h3>
      <div class="policy-threshold-cards">${metrics.map(([metricName, rule]) => `<article><h4>${escapeHtml(metricName)}</h4><p>direction：${escapeHtml(rule?.direction || "未提供")}</p><p>warning：${escapeHtml(format(rule?.warning))}</p><p>reject：${escapeHtml(format(rule?.reject))}</p><p>reject_blocking：${rule?.reject_blocking === true ? "true" : "false"}</p></article>`).join("")}</div>
    </details>`;
  }).join("")}</div>`;
}

function renderStatistics(value = {}) {
  return `<div class="grid cols-4">
    ${metric("技术阻断", value.technical_block_count ?? 0)}
    ${metric("暂定阈值未执行", value.provisional_not_enforced_count ?? 0)}
    ${metric("Evaluator 异常", value.evaluator_failed_count ?? 0)}
    ${metric("评估总数", value.evaluation_count ?? 0)}
  </div><p>统计范围：<code>${escapeHtml(value.statistics_scope || "未提供")}</code></p>`;
}
function configBlock(title, value) { return `<article class="policy-config-block"><h3>${escapeHtml(title)}</h3><code>${escapeHtml(format(value))}</code></article>`; }
function metric(label, value) { return `<div class="metric"><div class="label">${escapeHtml(label)}</div><div class="value compact-value">${escapeHtml(value ?? "未提供")}</div></div>`; }
function format(value) { try { return JSON.stringify(value ?? null); } catch { return "无法展示"; } }
