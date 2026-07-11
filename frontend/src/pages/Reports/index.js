import { api, assetUrl } from "../../api/client.js";
import { table } from "../../components/Table.js";
import { riskBadge } from "../../utils/format.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderReports(root) {
  const reports = await api.get("/api/reports");
  root.innerHTML = `
    <section class="panel">
      ${table(
        ["报告编号", "记录编号", "图片名称", "风险等级", "生成时间", "HTML 报告", "PDF"],
        reports.map(
          (report) => `<tr>
            <td>${escapeHtml(report.report_id)}</td>
            <td>${escapeHtml(report.record_id)}</td>
            <td>${escapeHtml(report.image_name)}</td>
            <td>${riskBadge(report.risk_level)}</td>
            <td>${escapeHtml(report.created_at)}</td>
            <td><a href="${escapeHtml(assetUrl(report.report_url))}" target="_blank" rel="noreferrer">打开</a></td>
            <td><button class="secondary" type="button" disabled title="当前环境未启用 PDF 渲染">未启用</button></td>
          </tr>`,
        ),
      )}
    </section>
  `;
}
