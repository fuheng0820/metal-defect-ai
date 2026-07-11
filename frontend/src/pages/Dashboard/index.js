import { api } from "../../api/client.js";
import { table } from "../../components/Table.js";
import { mockBadge, riskBadge } from "../../utils/format.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderDashboard(root) {
  const data = await api.get("/api/system/dashboard");
  root.innerHTML = `
    <section class="grid cols-4">
      <div class="metric"><div class="label">今日检测数</div><div class="value">${data.today_detection_count}</div></div>
      <div class="metric"><div class="label">高风险/需复检数量</div><div class="value">${data.high_risk_count}</div></div>
      <div class="metric"><div class="label">当前部署模型</div><div class="value">${escapeHtml(data.active_model?.name || "N/A")}</div></div>
      <div class="metric"><div class="label">模型状态</div><div class="value">${escapeHtml(data.active_model?.status || "N/A")}</div></div>
    </section>
    <section class="panel quick-actions" style="margin-top:14px;">
      <div><h2>快速操作</h2><p class="muted">进入检测中心处理新样本，或直接检查需要优先复检的记录。</p></div>
      <div class="toolbar"><a class="button" href="#/Detection">开始检测</a><a class="button secondary" href="#/Records">查看识别记录</a></div>
    </section>
    <section class="grid cols-2" style="margin-top:14px;">
      <div class="panel">
        <h2>最近识别记录</h2>
        ${table(
          ["记录编号", "图片名称", "缺陷类型", "风险等级", "检测时间"],
          (data.recent_records || []).map(
            (record) => `<tr>
              <td>${escapeHtml(record.record_id)} ${mockBadge(record.is_mock)}</td>
              <td>${escapeHtml(record.image_name)}</td>
              <td>${escapeHtml(record.defect_type)}</td>
              <td>${riskBadge(record.risk_level)}</td>
              <td>${escapeHtml(record.created_at)}</td>
            </tr>`,
          ),
        )}
      </div>
      <div class="panel">
        <h2>缺陷类型统计</h2>
        ${bars(data.defect_type_stats, "暂无识别记录")}
      </div>
      <div class="panel">
        <h2>风险等级分布</h2>
        ${bars(data.risk_level_stats, "暂无风险分布")}
      </div>
      <div class="panel">
        <h2>当前能力边界</h2>
        <p>检测中心仅展示已接入的快速检测。精细分割、异常检测和自然语言定位仍保留为后续模型扩展，不会在日常操作中生成 mock 结果。</p>
      </div>
    </section>
  `;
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
