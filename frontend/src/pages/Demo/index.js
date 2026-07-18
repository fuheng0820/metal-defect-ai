import { api } from "../../api/client.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderDemo(root) {
  const [health, demo] = await Promise.all([api.getSystemHealth(), api.getDemoStatus()]);
  const active = demo.status === "active";
  const createdCounts = demo.created_counts || {};
  root.innerHTML = `
    <section class="panel demo-hero">
      <div class="section-heading"><div><h2>比赛演示控制台</h2><p class="muted">真实检测、可追溯记录与PatchCore实验隔离的统一演示入口。</p></div><span class="badge ${active ? "status-success" : "status-muted"}">${active ? "演示会话进行中" : "未进入演示模式"}</span></div>
      ${active ? `<p><strong>会话：</strong><code>${escapeHtml(demo.session_id)}</code>　<strong>开始：</strong>${escapeHtml(demo.started_at)}</p>` : '<p class="warning">请使用 <code>.\\scripts\\start_local_platform.ps1 -Demo</code> 建立可清理的演示会话。</p>'}
      <p>${escapeHtml(demo.boundary || "演示模式不会训练、激活或伪造模型结果。")}</p>
    </section>
    <div class="grid cols-2">
      <section class="panel"><h2>系统健康</h2>${healthRows(health)}</section>
      <section class="panel"><h2>本会话临时数据</h2>${countRows(createdCounts)}<p class="muted">仅清理会话开始后新增的精确ID及对应产物，不按进程名或目录整体删除。</p></section>
    </div>
    <section class="panel demo-flow"><h2>推荐演示顺序</h2><ol>
      <li><strong>正式检测：</strong><a href="#/Detection">上传提供的真实演示图片</a>，完成质量检查、YOLO、分割量化、风险与可信度评估。</li>
      <li><strong>结果与报告：</strong><a href="#/Records">打开识别记录</a>，进入详情并查看HTML报告。</li>
      <li><strong>人工复核与案例：</strong><a href="#/Reviews">查看自动路由任务</a>，按现场人工判断填写逐缺陷结论；再查看<a href="#/CaseCandidates">案例候选</a>和<a href="#/Cases">正式案例库</a>。</li>
      <li><strong>隔离实验：</strong><a href="#/PatchCoreExperiments">进入PatchCore实验室</a>，选择experimental模型运行真实实验；结果不会进入正式记录、复核或案例链。</li>
      <li><strong>安全结束：</strong>关闭演示后在项目目录运行 <code>.\\scripts\\start_local_platform.ps1 -Stop</code>，停止本项目PID并清理本会话数据。</li>
    </ol></section>
    <section class="panel"><h2>安全边界</h2><ul><li>YOLO正式检测不得返回mock结果。</li><li>分割结果维持当前跨数据集辅助量化边界。</li><li>PatchCore KSDD2小样本模型保持experimental、validated=false、active=false。</li><li>演示模式不会自动填写人工复核结论，也不会伪造案例或业务记录。</li></ul></section>`;
}

function healthRows(health) {
  const detector = health.active_detector || {};
  const segmenter = health.fallback_segmenter || {};
  const patchcore = health.patchcore || {};
  return `<table><tbody><tr><th>总体</th><td>${escapeHtml(health.status)}</td></tr><tr><th>SQLite</th><td>${escapeHtml(health.database)}</td></tr><tr><th>YOLO</th><td>${detector.available ? "可用" : "不可用"} · ${escapeHtml(detector.id || "未配置")}</td></tr><tr><th>分割</th><td>${segmenter.available ? "可用" : "不可用"} · ${escapeHtml(segmenter.name || "未配置")}</td></tr><tr><th>正式PatchCore</th><td>${patchcore.active_model_id ? escapeHtml(patchcore.active_model_id) : "未激活（符合当前边界）"}</td></tr></tbody></table>`;
}

function countRows(counts) {
  const labels = { inference_records: "正式检测记录", review_tasks: "人工复核任务", case_candidates: "案例候选", cases: "正式案例", patchcore_samples: "PatchCore样本", patchcore_experiment_runs: "PatchCore实验运行" };
  const rows = Object.entries(labels).map(([key, label]) => `<tr><th>${label}</th><td>${Number(counts[key] || 0)}</td></tr>`).join("");
  return `<table><tbody>${rows}</tbody></table>`;
}
