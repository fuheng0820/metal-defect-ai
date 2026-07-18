import { qualityPresentationState, qualityStateText } from "../adapters/imageQuality.js";
import { escapeHtml } from "../utils/html.js";

const METRICS = {
  width_px: ["宽度", "px", "解码后的图像宽度"],
  height_px: ["高度", "px", "解码后的图像高度"],
  aspect_ratio: ["宽高比", "", "宽度与高度的比值"],
  file_size_bytes: ["文件大小", "bytes", "本次请求中的文件字节数"],
  mean_brightness: ["平均亮度", "0–255", "8-bit 灰度尺度的平均值"],
  brightness_percentile_low: ["亮度低分位", "0–255", "亮度分布低端分位值"],
  brightness_percentile_high: ["亮度高分位", "0–255", "亮度分布高端分位值"],
  contrast_std: ["对比度标准差", "灰度级", "灰度标准差代理值"],
  dynamic_range: ["动态范围", "灰度级", "高低亮度分位之差"],
  sharpness_laplacian_variance: ["Laplacian variance", "variance", "边缘响应方差，不能按百分制解释"],
  entropy: ["灰度熵", "bit/pixel", "灰度信息分布复杂度"],
  clipped_dark_ratio: ["暗端裁切", "%", "低于暗端界限的像素比例"],
  clipped_bright_ratio: ["亮端裁切", "%", "高于亮端界限的像素比例"],
  near_uniform_ratio: ["近似均匀比例", "%", "局部梯度极低的像素比例"],
  edge_density: ["边缘密度", "%", "达到边缘梯度条件的像素比例"],
  grayscale_fraction: ["灰度像素比例", "%", "RGB 通道近似相等的像素比例"],
  alpha_fraction: ["透明像素比例", "%", "存在透明度的像素比例"],
  decode_success: ["解码成功", "", "后端是否成功解码图像"],
  channel_count: ["通道数", "", "解码后的有效通道数"],
  bit_depth: ["位深", "bit", "源图像的通道位深"],
};

const CORE = [
  "width_px", "height_px", "aspect_ratio", "file_size_bytes", "mean_brightness", "contrast_std",
  "sharpness_laplacian_variance", "dynamic_range", "clipped_dark_ratio", "clipped_bright_ratio",
  "entropy", "near_uniform_ratio", "edge_density",
];

export function renderImageQualityCard(quality, options = {}) {
  const title = options.title || "图像质量门控 V1";
  if (!quality?.available) {
    return `<section class="panel image-quality-v1 legacy-quality"><h2>${escapeHtml(title)}</h2><p class="muted">该记录生成于图像质量门控 V1 接入前，仅提供旧版质量信息。</p></section>`;
  }
  const state = qualityPresentationState(quality);
  const issueHtml = quality.issues.length ? quality.issues.map(renderIssue).join("") : '<p class="muted">后端未返回质量 issue。</p>';
  const actions = quality.recommendedActions.length ? `<ul>${quality.recommendedActions.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>` : '<p class="muted">后端未提供额外建议动作。</p>';
  return `<section class="panel image-quality-v1 quality-state-${escapeHtml(state)}">
    <div class="section-heading"><div><h2>${escapeHtml(title)}</h2><p class="quality-state-copy">${escapeHtml(qualityStateText(quality))}</p></div><span class="badge quality-v1-${escapeHtml(state)}">${escapeHtml(state)}</span></div>
    <p class="muted">状态和执行决策均来自后端；前端不计算门控结论，也不提供阈值修改。</p>
    <div class="quality-policy-strip">
      <span><strong>status</strong> ${escapeHtml(quality.status || "未提供")}</span>
      <span><strong>decision</strong> ${escapeHtml(quality.decision || "未提供")}</span>
      <span><strong>mode</strong> ${escapeHtml(quality.gateMode || "未提供")}</span>
      <span><strong>scope</strong> ${escapeHtml(quality.enforcementScope || "未提供")}</span>
      <span><strong>profile</strong> ${escapeHtml(quality.profile || "未提供")}</span>
    </div>
    <div class="grid cols-3 quality-gate-facts">
      ${fact("执行阻断", yesNo(quality.enforcementApplied))}
      ${fact("推理被阻断", yesNo(quality.inferenceBlocked))}
      ${fact("暂定规则", yesNo(quality.provisional))}
    </div>
    <h3>核心指标</h3>${renderMetricTable(quality, CORE)}
    <details class="quality-metric-details"><summary>查看完整指标（${Object.keys(quality.metrics).length}/20）</summary>${renderMetricTable(quality, Object.keys(METRICS))}</details>
    <div class="quality-issues"><h3>结构化问题</h3>${issueHtml}</div>
    <div class="quality-actions"><h3>建议动作</h3>${actions}</div>
    <details><summary>版本与评估信息</summary><dl class="definition-grid"><dt>Evaluator</dt><dd>${escapeHtml(quality.evaluatorVersion || "未提供")}</dd><dt>Config</dt><dd>${escapeHtml(quality.configVersion || "未提供")}</dd><dt>Schema</dt><dd>${escapeHtml(quality.schemaVersion || "未提供")}</dd><dt>evaluated_at</dt><dd>${escapeHtml(quality.evaluatedAt || "未提供")}</dd><dt>reason</dt><dd>${escapeHtml(quality.enforcementReason || "无")}</dd></dl></details>
    <p class="quality-product-boundary">图像质量状态只描述模型输入条件，不构成材料验收、放行或判废结论。</p>
  </section>`;
}

export function renderImageQualityBlocked(receipt) {
  if (!receipt?.blocked) return "";
  const issues = receipt.blockingIssues.length ? receipt.blockingIssues.map(renderIssue).join("") : '<p class="warning">后端未返回可展示的 blocking issue。</p>';
  return `<section class="panel quality-block-receipt" role="alert">
    <div class="section-heading"><div><h2>图像输入已被技术性阻断</h2><p>图像不满足模型安全输入要求，检测未执行。</p></div><span class="badge quality-v1-technical-blocked">HTTP ${escapeHtml(receipt.httpStatus || "4xx")}</span></div>
    <p>${escapeHtml(receipt.message)}</p>
    <div class="grid cols-3">${fact("执行过模型推理", "否")}${fact("策略范围", receipt.enforcementScope || "未提供")}${fact("暂定规则", yesNo(receipt.provisional))}</div>
    <h3>阻断原因</h3>${issues}
    ${receipt.recommendedActions.length ? `<h3>建议动作</h3><ul>${receipt.recommendedActions.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>` : ""}
    <details><summary>查看请求标识</summary><code class="quality-request-id">${escapeHtml(receipt.requestId || "未提供")}</code></details>
    <p class="quality-product-boundary">这是输入技术条件阻断，不构成材料验收、处置或模型缺陷结论。</p>
  </section>`;
}

function renderMetricTable(quality, keys) {
  const rows = keys.filter((key) => key in quality.metrics).map((key) => {
    const [label, unit, explanation] = METRICS[key] || [key, "", "后端返回的质量指标"];
    const related = quality.issues.filter((item) => item.metric === key);
    const threshold = related.length ? related.map((item) => formatValue(item.threshold)).join("；") : "当前未触发阈值 issue";
    const decision = related.length ? related.map((item) => `${item.code}${item.blocking ? "（blocking）" : ""}`).join("；") : "未触发 issue";
    return `<tr><th>${escapeHtml(label)}</th><td>${escapeHtml(formatMetric(key, quality.metrics[key], unit))}</td><td>${escapeHtml(threshold)}</td><td>${escapeHtml(decision)}</td><td>${escapeHtml(explanation)}</td></tr>`;
  }).join("");
  if (!rows) return '<p class="muted">后端未提供可展示的指标。</p>';
  return `<div class="table-wrap quality-metric-table"><table><thead><tr><th>指标</th><th>数值 / 单位</th><th>相关阈值</th><th>当前判定</th><th>解释</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function renderIssue(issue) {
  const className = issue.blocking ? "quality-issue blocking" : "quality-issue warning-issue";
  return `<article class="${className}"><div class="section-heading"><strong>${escapeHtml(issue.code)}</strong><span class="badge">${issue.blocking ? "technical blocking" : escapeHtml(issue.severity)}</span></div><p>${escapeHtml(issue.message || "后端未提供说明")}</p><dl class="definition-grid"><dt>metric</dt><dd>${escapeHtml(issue.metric || "未提供")}</dd><dt>observed</dt><dd>${escapeHtml(formatValue(issue.observedValue))}</dd><dt>threshold</dt><dd>${escapeHtml(formatValue(issue.threshold))}</dd><dt>operator</dt><dd>${escapeHtml(issue.operator || "未提供")}</dd></dl>${issue.recommendedAction ? `<p><strong>建议：</strong>${escapeHtml(issue.recommendedAction)}</p>` : ""}</article>`;
}

function formatMetric(key, value, unit) {
  if (value == null) return "未提供";
  if (["clipped_dark_ratio", "clipped_bright_ratio", "near_uniform_ratio", "edge_density", "grayscale_fraction", "alpha_fraction"].includes(key) && typeof value === "number") return `${(value * 100).toFixed(2)}%`;
  if (key === "file_size_bytes" && typeof value === "number") return `${value.toLocaleString()} bytes`;
  if (typeof value === "number") return `${Number(value.toFixed(4))}${unit ? ` ${unit}` : ""}`;
  return `${formatValue(value)}${unit ? ` ${unit}` : ""}`;
}
function formatValue(value) {
  if (value == null) return "未提供";
  if (typeof value === "object") {
    try { return JSON.stringify(value); } catch { return "无法展示"; }
  }
  return String(value);
}
function fact(label, value) { return `<div class="metric"><div class="label">${escapeHtml(label)}</div><div class="value compact-value">${escapeHtml(value)}</div></div>`; }
function yesNo(value) { return value === true ? "是" : value === false ? "否" : "未提供"; }
