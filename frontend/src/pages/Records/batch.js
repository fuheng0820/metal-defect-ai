import { api, assetUrl } from "../../api/client.js";
import { riskBadge } from "../../utils/format.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderBatchDetail(root, context = {}) {
  const batchId = decodeURIComponent(context.segments?.[0] || "");
  const includeLegacy = context.query?.get("include_legacy") === "true";
  if (!batchId) {
    root.innerHTML = `<section class="panel"><h2>批次详情</h2><p class="error">缺少批次编号。</p></section>`;
    return;
  }

  const params = new URLSearchParams({ include_legacy: String(includeLegacy) });
  const batch = await api.get(`/api/records/batches/${encodeURIComponent(batchId)}?${params.toString()}`);
  const items = batch.items || [];
  root.innerHTML = `
    <section class="panel">
      <div class="section-heading">
        <div>
          <h2>${escapeHtml(batch.batch_id)}</h2>
          <p class="muted">保存成功 ${batch.success_count} 张，高风险/需复检 ${batch.high_risk_count} 张。</p>
        </div>
        <div class="toolbar">
          <button id="export-batch" type="button">生成汇总</button>
          <a class="button secondary" href="#/Records${includeLegacy ? "?include_legacy=true" : ""}">返回记录</a>
          <a class="button" href="#/Detection">继续检测</a>
        </div>
      </div>
      <div id="batch-export-feedback"></div>
    </section>
    <section class="grid cols-4" style="margin-top:14px;">
      <div class="metric"><div class="label">批次图片</div><div class="value">${batch.total}</div></div>
      <div class="metric"><div class="label">成功保存</div><div class="value">${batch.success_count}</div></div>
      <div class="metric"><div class="label">高风险/需复检</div><div class="value">${batch.high_risk_count}</div></div>
      <div class="metric"><div class="label">时间范围</div><div class="value small-value">${escapeHtml(batch.created_from || "N/A")}</div></div>
    </section>
    <section class="grid cols-2" style="margin-top:14px;">
      <div class="panel"><h2>风险分布</h2>${bars(batch.risk_level_stats, "暂无风险分布")}</div>
      <div class="panel"><h2>缺陷分布</h2>${bars(batch.defect_type_stats, "暂无缺陷分布")}</div>
    </section>
    <section class="panel" style="margin-top:14px;">
      <h2>批次记录</h2>
      <div class="table-wrap"><table>
        <thead><tr><th>记录编号</th><th>图片</th><th>缺陷</th><th>风险</th><th>模型</th><th>状态</th><th>报告</th></tr></thead>
        <tbody>${items.map(row).join("") || `<tr><td colspan="7" class="muted">暂无记录。</td></tr>`}</tbody>
      </table></div>
    </section>
  `;
  root.querySelector("#export-batch").addEventListener("click", async () => {
    const button = root.querySelector("#export-batch");
    const feedback = root.querySelector("#batch-export-feedback");
    button.disabled = true;
    button.textContent = "生成中...";
    try {
      const result = await api.post(`/api/records/batches/${encodeURIComponent(batch.batch_id)}/export`, {
        include_legacy: includeLegacy,
      });
      feedback.innerHTML = `<p class="success-message">批次汇总已生成：
        <a class="text-link" href="${escapeHtml(assetUrl(result.html_report_url))}" target="_blank" rel="noreferrer">HTML</a>
        <a class="text-link" href="${escapeHtml(assetUrl(result.csv_url))}" target="_blank" rel="noreferrer">CSV</a>
      </p>`;
    } catch (error) {
      feedback.innerHTML = `<p class="error">${escapeHtml(error.message)}</p>`;
    } finally {
      button.disabled = false;
      button.textContent = "生成汇总";
    }
  });
}

function row(record) {
  return `<tr>
    <td>${escapeHtml(record.record_id)}</td>
    <td>${escapeHtml(record.image_name)}</td>
    <td>${escapeHtml(record.defect_type || "none")}</td>
    <td>${riskBadge(record.risk_level)}</td>
    <td>${escapeHtml(record.model_name)}</td>
    <td>${statusBadge(record.record_status)}</td>
    <td><a class="text-link" href="${escapeHtml(assetUrl(record.report_url))}" target="_blank" rel="noreferrer">打开</a></td>
  </tr>`;
}

function statusBadge(status) {
  const normalized = String(status || "active");
  return `<span class="badge ${normalized === "legacy" ? "legacy" : "active"}">${escapeHtml(normalized)}</span>`;
}

function bars(items, emptyText) {
  const list = items || [];
  if (!list.length) return `<p class="muted">${emptyText}</p>`;
  const max = Math.max(...list.map((item) => Number(item.value) || 0), 1);
  return `<div class="placeholder-chart">${list
    .map((item) => {
      const value = Number(item.value) || 0;
      return `<div class="bar"><span style="width:${Math.max((value / max) * 100, 4)}%"></span><label>${escapeHtml(item.name || "unknown")} ${value}</label></div>`;
    })
    .join("")}</div>`;
}
