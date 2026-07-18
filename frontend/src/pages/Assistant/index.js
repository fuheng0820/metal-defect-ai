import { api, assetUrl } from "../../api/client.js";
import { actionTypeText, adaptAgentAnswer, claimTypeText, safeArtifactUrl, severityText } from "../../adapters/agentAnswer.js";
import { escapeHtml } from "../../utils/html.js";

const ID_FIELDS = ["record_id", "review_id", "case_id", "experiment_run_id"];
const ID_LABELS = { record_id: "检测记录", review_id: "人工复核", case_id: "正式案例", experiment_run_id: "PatchCore实验运行" };
const STATUS_LABELS = { completed: "分析完成", partial: "部分完成", unavailable: "分析不可用", refused: "超出支持范围", failed: "请求失败" };
const PRIORITY_LABELS = { low: "低", medium: "中", high: "高", urgent: "紧急" };
const WARNING_LABELS = {
  provider_disabled: "外部 LLM 已禁用，本次使用规则化 fallback。",
  provider_external_not_allowed: "外部 provider 未获显式启用，本次使用规则化 fallback。",
  provider_not_configured: "外部 provider 未配置，本次使用规则化 fallback。",
  provider_configuration_invalid: "外部 provider 配置不可用，本次已安全降级。",
  provider_timeout: "外部 provider 超时，本次已安全降级。",
  provider_rate_limited: "外部 provider 触发限流，本次已安全降级。",
  provider_authentication_failed: "外部 provider 认证失败，本次已安全降级；密钥不会显示在页面中。",
  provider_service_error: "外部 provider 服务不可达或出错，本次已安全降级。",
  provider_request_safety_rejected: "发送前安全检查未通过，未调用外部 provider。",
  provider_response_safety_rejected: "外部 provider 响应被安全校验拒绝，本次已回退。",
  provider_invalid_response: "外部 provider 响应未通过结构与证据校验，本次已安全降级。",
  provider_response_filtered: "外部 provider 的部分越界结论已被删除。",
  evidence_coverage_below_minimum: "有效证据覆盖率低于配置阈值，回答仅部分完成。",
  context_truncated: "上下文已按语义裁剪，回答可能不覆盖全部次要证据。",
  query_scope_refused: "问题超出第一版只读分析范围。",
};
const QUESTION_TEMPLATES = {
  record: ["这张图检测到了什么？", "为什么建议人工复核？", "当前风险和可信度应如何理解？", "当前证据是否完整？", "下一步应该检查什么？", "总结这条检测记录。"],
  experiment: ["这个异常分数是什么意思？", "结果是否超过暂定阈值？", "这个实验结果能否用于生产？", "当前实验有哪些限制？"],
  system: ["当前系统有哪些不可用或降级模块？", "当前是否适合进行比赛演示？"],
  review: ["为什么该任务需要人工复核？", "总结当前复核结论和证据限制。"],
  case: ["这个正式案例与其来源证据链是什么？", "这个案例可用于哪些参考，存在哪些限制？"],
};

let activePage = null;

export function createAnalysisCoordinator() {
  let controller = null;
  let sequence = 0;
  return {
    begin() {
      if (controller) controller.abort();
      controller = new AbortController();
      sequence += 1;
      return { token: sequence, signal: controller.signal };
    },
    isCurrent(token) { return token === sequence && controller?.signal.aborted === false; },
    cancel() { if (controller) controller.abort(); sequence += 1; },
  };
}

export function parseAssistantSelection(query = new URLSearchParams()) {
  const selection = { include_system_status: query.get("include_system_status") === "true" };
  ID_FIELDS.forEach((field) => { selection[field] = query.get(field) || ""; });
  return selection;
}

export function validateAgentForm(query, selection) {
  const question = String(query || "").trim();
  if (!question) return "请输入要分析的问题。";
  if (question.length > 2000) return "问题不能超过 2000 个字符。";
  if (/(?:[A-Za-z]:[\\/]|\\\\|\/(?:home|tmp|var|Users|root|opt|srv|mnt)\/)/.test(question)) return "问题中不能包含本地或服务器文件路径。";
  if (/(?:sk-[A-Za-z0-9_-]{12,}|api[_ -]?key\s*[:=]|\b(?:result_json|result_v1_json|payload_json|snapshot_json|report_path)\b)/i.test(question)) return "问题中不能包含密钥或原始数据库字段。";
  for (const field of ID_FIELDS) {
    const value = String(selection[field] || "").trim();
    if (value && (!/^[A-Za-z0-9_.:-]+$/.test(value) || value.length > 160)) return `${ID_LABELS[field]} ID 格式不正确。`;
  }
  if (!selection.include_system_status && !ID_FIELDS.some((field) => String(selection[field] || "").trim())) return "请至少选择一个实体，或启用系统状态上下文。";
  return "";
}

export async function renderAssistant(root, context = {}) {
  activePage?.cancel();
  const pageCoordinator = createAnalysisCoordinator();
  const analysisCoordinator = createAnalysisCoordinator();
  const currentPage = { cancel() { pageCoordinator.cancel(); analysisCoordinator.cancel(); } };
  activePage = currentPage;
  window.addEventListener("hashchange", () => currentPage.cancel(), { once: true });
  const selection = parseAssistantSelection(context.query);
  const session = { analyses: [] };
  root.innerHTML = pageShell(selection);
  bindContextInputs(root, selection, analysisCoordinator);
  renderContextSummary(root, selection);
  renderTemplates(root, selection);
  bindAnalysis(root, selection, session, analysisCoordinator);
  const metadataRequest = pageCoordinator.begin();
  const [capabilitiesResult, statusResult] = await Promise.allSettled([
    api.getAgentCapabilities(metadataRequest.signal), api.getAgentStatus(metadataRequest.signal),
  ]);
  if (!pageCoordinator.isCurrent(metadataRequest.token)) return;
  renderCapabilities(root, capabilitiesResult.status === "fulfilled" ? capabilitiesResult.value : null);
  renderProviderStatus(root, statusResult.status === "fulfilled" ? statusResult.value : null, statusResult.reason);
}

function pageShell(selection) {
  return `
    <section class="assistant-readonly-banner" role="note"><strong>只读分析助手：</strong>不会修改检测、复核、案例、模型或训练状态。</section>
    <section class="assistant-layout">
      <div class="assistant-main">
        <section class="panel assistant-context-panel">
          <div class="section-heading"><div><h2>选择分析上下文</h2><p class="muted">只提交实体 ID，不接收原始 JSON、文件路径、数据库查询或 system prompt。</p></div><span class="badge">只读</span></div>
          <div class="assistant-context-grid">
            ${contextInput("record_id", "检测记录 ID", selection.record_id)}
            ${contextInput("review_id", "人工复核 ID", selection.review_id)}
            ${contextInput("case_id", "正式案例 ID", selection.case_id)}
            ${contextInput("experiment_run_id", "PatchCore 实验运行 ID", selection.experiment_run_id)}
          </div>
          <label class="assistant-system-toggle"><input id="assistant-include-system" type="checkbox" ${selection.include_system_status ? "checked" : ""}> 同时读取系统健康状态</label>
          <div id="assistant-context-summary" class="assistant-context-summary"></div>
        </section>
        <section class="panel assistant-question-panel">
          <h2>提出只读分析问题</h2>
          <div id="assistant-templates" class="assistant-templates"></div>
          <form id="assistant-form">
            <label for="assistant-query">问题</label>
            <textarea id="assistant-query" rows="5" maxlength="2000" placeholder="仅支持当前所选实体范围内的解释、总结和下一步人工检查建议。"></textarea>
            <div class="assistant-form-footer"><span id="assistant-count" class="muted">0 / 2000</span><button id="assistant-submit" type="submit">开始只读分析</button></div>
          </form>
          <div id="assistant-feedback" aria-live="polite"></div>
        </section>
        <div id="assistant-answer" class="assistant-answer-empty"><section class="panel"><p class="muted">选择上下文并提交问题后，结构化回答、证据与限制将在这里显示。</p></section></div>
        <section id="assistant-session" class="panel" hidden><h2>本次页面分析记录</h2><p class="muted">仅保存在当前页面内；刷新后消失，不会作为下一次分析的上下文。</p><ol></ol></section>
      </div>
      <aside class="assistant-side">
        <section class="panel"><h2>Provider 状态</h2><div id="assistant-provider"><p class="muted">正在读取状态……</p></div></section>
        <section class="panel"><h2>能力边界</h2><div id="assistant-capabilities"><p class="muted">正在读取能力……</p></div></section>
        ${safetyPanel()}
      </aside>
    </section>`;
}

function contextInput(field, label, value) {
  return `<label>${escapeHtml(label)}<input data-context-field="${field}" value="${escapeHtml(value)}" maxlength="160" autocomplete="off" placeholder="可从详情页自动带入"></label>`;
}

function bindContextInputs(root, selection, coordinator) {
  root.querySelectorAll("[data-context-field]").forEach((input) => input.addEventListener("input", () => {
    selection[input.dataset.contextField] = input.value.trim();
    coordinator.cancel();
    resetCancelledAnalysis(root);
    renderContextSummary(root, selection);
    renderTemplates(root, selection);
  }));
  root.querySelector("#assistant-include-system").addEventListener("change", (event) => {
    selection.include_system_status = event.target.checked;
    coordinator.cancel();
    resetCancelledAnalysis(root);
    renderContextSummary(root, selection);
    renderTemplates(root, selection);
  });
}

function renderContextSummary(root, selection) {
  const items = ID_FIELDS.filter((field) => selection[field]).map((field) => `<span><strong>${ID_LABELS[field]}</strong> <code>${escapeHtml(shortId(selection[field]))}</code></span>`);
  if (selection.include_system_status) items.push("<span><strong>系统状态</strong> 已选择</span>");
  root.querySelector("#assistant-context-summary").innerHTML = items.length ? items.join("") : '<span class="muted">尚未选择上下文。当前数据库没有真实复核与正式案例时，请使用实际 record 或 experiment run ID。</span>';
}

function renderTemplates(root, selection) {
  const kinds = [];
  if (selection.record_id) kinds.push("record");
  if (selection.review_id) kinds.push("review");
  if (selection.case_id) kinds.push("case");
  if (selection.experiment_run_id) kinds.push("experiment");
  if (selection.include_system_status) kinds.push("system");
  const questions = [...new Set(kinds.flatMap((kind) => QUESTION_TEMPLATES[kind]))];
  root.querySelector("#assistant-templates").innerHTML = questions.length
    ? questions.map((question) => `<button class="secondary compact" type="button" data-question-template="${escapeHtml(question)}">${escapeHtml(question)}</button>`).join("")
    : '<p class="muted">选择上下文后将显示对应的快捷问题。</p>';
  root.querySelectorAll("[data-question-template]").forEach((button) => button.addEventListener("click", () => {
    const query = root.querySelector("#assistant-query"); query.value = button.dataset.questionTemplate; query.dispatchEvent(new Event("input")); query.focus();
  }));
}

function bindAnalysis(root, selection, session, coordinator) {
  const form = root.querySelector("#assistant-form");
  const query = root.querySelector("#assistant-query");
  const submit = root.querySelector("#assistant-submit");
  query.addEventListener("input", () => { root.querySelector("#assistant-count").textContent = `${query.value.length} / 2000`; });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const payload = { query: query.value, ...selection };
    const validation = validateAgentForm(payload.query, selection);
    if (validation) return showFeedback(root, "error", validation);
    const request = coordinator.begin();
    submit.disabled = true;
    submit.textContent = "分析中……";
    showFeedback(root, "loading", "正在装配只读上下文并核验证据……");
    try {
      const raw = await api.analyzeAgent(payload, request.signal);
      if (!coordinator.isCurrent(request.token)) return;
      const answer = adaptAgentAnswer(raw);
      root.querySelector("#assistant-answer").innerHTML = renderAgentAnswer(answer);
      bindEvidenceLinks(root);
      showFeedback(root, answer.status === "partial" ? "warning" : "success", STATUS_LABELS[answer.status] || "分析已返回");
      session.analyses.unshift({ query: payload.query, status: answer.status, generatedAt: answer.generatedAt });
      session.analyses = session.analyses.slice(0, 5);
      renderSession(root, session);
    } catch (error) {
      if (error?.name === "AbortError" || !coordinator.isCurrent(request.token)) return;
      showFeedback(root, "error", requestErrorText(error));
    } finally {
      if (coordinator.isCurrent(request.token)) { submit.disabled = false; submit.textContent = "开始只读分析"; }
    }
  });
}

export function renderAgentAnswer(answer) {
  const allEvidence = [...answer.evidence];
  for (const item of [...answer.claims, ...answer.actions].flatMap((entry) => entry.evidence)) if (!allEvidence.some((existing) => existing.evidenceId === item.evidenceId)) allEvidence.push(item);
  return `<section class="panel assistant-answer-summary">
      <div class="section-heading"><div><h2>分析总结</h2><p>${escapeHtml(answer.summary)}</p></div><span class="assistant-status status-${escapeHtml(answer.status)}">${escapeHtml(STATUS_LABELS[answer.status] || answer.status)}</span></div>
      ${answer.fallbackUsed ? `<p class="assistant-fallback"><strong>当前为规则化只读分析，未调用外部大语言模型。</strong>${fallbackDetail(answer.warnings)}</p>` : `<p class="assistant-provider-state is-live"><strong>本次回答由已配置的真实外部 LLM 生成，并已通过结构和证据安全校验。</strong></p>`}
      ${answer.warnings.includes("provider_response_filtered") ? '<p class="warning"><strong>外部 provider 的部分越界内容已被安全过滤；仅展示通过校验的结论。</strong></p>' : ""}
      ${answer.requiresHumanReview ? '<p class="warning"><strong>回答标记：需要人工复核。</strong></p>' : ""}
      <dl class="assistant-meta"><div><dt>Provider</dt><dd>${escapeHtml(answer.provider)}</dd></div><div><dt>Model</dt><dd>${escapeHtml(answer.model)}</dd></div><div><dt>延迟</dt><dd>${answer.latencyMs == null ? "未提供" : `${answer.latencyMs.toFixed(1)} ms`}</dd></div><div><dt>生成时间</dt><dd>${displayTime(answer.generatedAt)}</dd></div><div><dt>证据覆盖率</dt><dd>${answer.evidenceCoverage == null ? "未提供" : `${(answer.evidenceCoverage * 100).toFixed(0)}%`}</dd></div></dl>
    </section>
    <section class="panel"><h2>结论 Claims</h2>${answer.claims.length ? `<div class="assistant-claims">${answer.claims.map(renderClaim).join("")}</div>` : '<p class="muted">当前没有可展示的结论。</p>'}</section>
    <section class="panel"><h2>下一步人工检查建议</h2><p class="muted">以下内容仅为只读说明；本页面不执行任何业务操作。</p>${answer.actions.length ? `<div class="assistant-actions">${answer.actions.map(renderAction).join("")}</div>` : '<p class="muted">当前没有建议。</p>'}</section>
    <section class="panel assistant-limitations"><h2>系统级与回答级限制</h2>${list([...new Set([...answer.limitations, ...answer.warnings.map(warningText)])], "未返回额外限制。")}</section>
    <section class="panel"><h2>证据面板</h2><p class="muted">证据 confidence 表示来源强度，不是概率。</p>${allEvidence.length ? `<div class="assistant-evidence-list">${allEvidence.map(renderEvidence).join("")}</div>` : '<p class="warning">证据不可用：回答未附带证据引用。</p>'}</section>`;
}

function renderClaim(claim) {
  return `<article class="assistant-claim claim-${escapeHtml(claim.type)}"><div class="assistant-card-heading"><span class="claim-type">${escapeHtml(claimTypeText(claim.type))}</span><span>主题：${escapeHtml(claim.topic || "未标注")}</span><span>严重性：${escapeHtml(severityText(claim.severity))}</span></div><p>${escapeHtml(claim.text)}</p>${claim.requiresHumanReview ? '<p class="warning">需要人工复核</p>' : ""}${evidenceLinks(claim.evidence)}${limitations(claim.limitations)}</article>`;
}

function renderAction(action) {
  return `<article class="assistant-action"><div class="assistant-card-heading"><span>优先级：${escapeHtml(PRIORITY_LABELS[action.priority] || action.priority || "未标注")}</span><span>类型：${escapeHtml(actionTypeText(action.type))}</span><span>人工确认：${action.requiresHumanConfirmation ? "需要" : "未标注"}</span></div><p>${escapeHtml(action.text)}</p>${evidenceLinks(action.evidence)}${limitations(action.limitations)}</article>`;
}

function evidenceLinks(items) {
  if (!items.length) return '<p class="muted">未引用证据。</p>';
  return `<div class="assistant-evidence-links"><span>证据：</span>${items.map((item) => `<button type="button" class="evidence-link" data-evidence-target="${escapeHtml(item.evidenceId)}">${escapeHtml(item.evidenceId)}${item.available ? "" : "（不可用）"}</button>`).join("")}</div>`;
}

function renderEvidence(item) {
  const safeUrl = safeArtifactUrl(item.artifactUrl);
  return `<details class="assistant-evidence ${item.available ? "" : "evidence-unavailable"}" data-evidence-id="${escapeHtml(item.evidenceId)}"><summary><code>${escapeHtml(item.evidenceId)}</code> · ${escapeHtml(item.displayLabel)} · ${item.available ? "可用" : "证据不可用"}</summary><div class="assistant-evidence-body">
    <dl><div><dt>来源</dt><dd>${escapeHtml(item.sourceEntity)}</dd></div><div><dt>来源 ID</dt><dd><code>${escapeHtml(shortId(item.sourceId))}</code></dd></div><div><dt>字段</dt><dd><code>${escapeHtml(item.fieldPath || "未提供")}</code></dd></div><div><dt>摘要</dt><dd>${escapeHtml(item.valueSummary)}</dd></div><div><dt>Confidence</dt><dd>${escapeHtml(item.confidenceLevel)} / ${escapeHtml(item.confidenceBasis)}（非概率）${item.confidenceNote ? `；${escapeHtml(item.confidenceNote)}` : ""}</dd></div><div><dt>时间</dt><dd>${displayTime(item.createdAt)}</dd></div></dl>
    ${safeUrl ? `<p><a href="${escapeHtml(assetUrl(safeUrl))}" target="_blank" rel="noopener noreferrer">打开安全证据产物</a></p>` : ""}${limitations(item.limitations)}</div></details>`;
}

function bindEvidenceLinks(root) {
  root.querySelectorAll("[data-evidence-target]").forEach((button) => button.addEventListener("click", () => {
    const target = [...root.querySelectorAll("[data-evidence-id]")].find((item) => item.dataset.evidenceId === button.dataset.evidenceTarget);
    if (!target) return;
    target.open = true; target.scrollIntoView({ behavior: "smooth", block: "center" });
  }));
}

function renderProviderStatus(root, status, error) {
  const container = root.querySelector("#assistant-provider");
  if (!status) { container.innerHTML = `<p class="error">${escapeHtml(error?.status === 503 ? "Provider 状态当前不可用。" : "无法读取 Provider 状态。")}</p>`; return; }
  const view = providerStatusView(status);
  container.innerHTML = `<p class="assistant-provider-state ${view.live ? "is-live" : "is-fallback"}">${escapeHtml(view.text)}</p><dl><div><dt>mode</dt><dd>${escapeHtml(view.mode)}</dd></div><div><dt>enabled</dt><dd>${yesNo(status.enabled)}</dd></div><div><dt>provider</dt><dd>${escapeHtml(view.providerName)}</dd></div><div><dt>model</dt><dd>${escapeHtml(status.model)}</dd></div><div><dt>configured</dt><dd>${yesNo(view.configured)}</dd></div><div><dt>reachable</dt><dd>${status.reachable == null ? "尚未观测" : yesNo(status.reachable)}</dd></div><div><dt>fallback</dt><dd>${yesNo(status.fallback_enabled)}</dd></div><div><dt>Prompt</dt><dd>${escapeHtml(status.prompt_version || status.system_prompt_version || "未提供")}</dd></div></dl>`;
}

export function providerStatusView(status = {}) {
  const configured = status.configured ?? status.provider_configured;
  const providerName = status.provider_name || status.provider || "unknown";
  const mode = status.mode || (status.enabled ? "optional" : "disabled");
  let text;
  let live = false;
  if (mode === "disabled") text = "外部 LLM 已禁用；系统使用 deterministic fallback。";
  else if (!status.external_provider_allowed) text = "外部 provider 尚未获显式允许；系统保持 fallback 可用。";
  else if (!configured) text = "Provider 配置缺失；系统将使用 deterministic fallback。";
  else if (status.last_error_code === "PROVIDER_RESPONSE_SAFETY_REJECTED") text = "最近一次 provider 响应被安全校验拒绝，已回退到 deterministic fallback。";
  else if (status.last_error_code) text = "最近一次 provider 调用失败，已安全回退；服务仍可用。";
  else if (status.reachable === true) { text = "真实 LLM 已配置，最近一次调用成功。"; live = true; }
  else { text = "真实 LLM 已配置；尚无本进程可达性观测。"; live = true; }
  return { configured: configured === true, live, mode, providerName, text };
}

function renderCapabilities(root, data) {
  const container = root.querySelector("#assistant-capabilities");
  if (!data) { container.innerHTML = '<p class="error">能力边界当前不可读取。</p>'; return; }
  const supported = { inspection_summary: "检测结果总结", review_reason: "复核原因说明", risk_and_confidence: "风险和可信度解释", patchcore_experiment: "PatchCore实验解释", evidence_completeness: "证据完整性检查", next_checks: "下一步人工检查建议", report_availability: "报告可用性", system_status: "系统状态" };
  container.innerHTML = `<p><strong>支持</strong></p>${list((data.supported_topics || []).map((item) => supported[item] || item))}<p><strong>不支持</strong></p>${list(["产品自动判废", "材料性能数值预测", "标准符合性认证", "开放式联网检索", "自动训练或修改业务数据", "知识图谱查询", "图片多模态理解"])}<p class="muted">工具调用：${data.tool_calls ? "已启用" : "未启用"}；数据库直连：${data.database_direct_access ? "已启用" : "未启用"}</p>`;
}

function safetyPanel() {
  return `<section class="panel assistant-safety"><h2>安全边界</h2><ol><li>本助手仅依据平台当前结构化数据提供只读解释。</li><li>回答不能替代材料工程师、质量工程师或工艺人员的最终判断。</li><li>风险评分不等于产品合格性结论。</li><li>PatchCore分数不是异常概率，也不能自动确认未知缺陷。</li><li>历史案例仅供参考，不是标准答案。</li><li>助手不会自动执行复核、审批、训练、激活或删除操作。</li></ol></section>`;
}

function renderSession(root, session) {
  const panel = root.querySelector("#assistant-session"); panel.hidden = false;
  panel.querySelector("ol").innerHTML = session.analyses.map((item) => `<li><span>${escapeHtml(item.query)}</span><small>${escapeHtml(STATUS_LABELS[item.status] || item.status)} · ${displayTime(item.generatedAt)}</small></li>`).join("");
}

function showFeedback(root, type, message) { root.querySelector("#assistant-feedback").innerHTML = `<p class="assistant-feedback ${escapeHtml(type)}">${escapeHtml(message)}</p>`; }
export function requestErrorText(error) { if (error?.status === 422) return "参数或所选证据链不合法，请检查 ID 和问题后重试。"; if (error?.status === 404) return "所选实体不存在，请核对 ID。"; if (error?.status === 503) return "只读分析服务当前完全不可用，请稍后重试。"; return "分析请求失败，未执行任何业务写操作。"; }
function resetCancelledAnalysis(root) { const submit = root.querySelector("#assistant-submit"); if (!submit) return; submit.disabled = false; submit.textContent = "开始只读分析"; showFeedback(root, "warning", "上下文已变化，旧分析请求已取消；当前问题仍保留。"); }
function limitations(items) { return items?.length ? `<div class="assistant-card-limits"><strong>局限性</strong>${list(items)}</div>` : ""; }
function list(items, empty = "暂无") { return items?.length ? `<ul>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>` : `<p class="muted">${escapeHtml(empty)}</p>`; }
function shortId(value) { const text = String(value || ""); return text.length > 24 ? `${text.slice(0, 15)}…${text.slice(-6)}` : text || "未提供"; }
function yesNo(value) { return value === true ? "是" : "否"; }
function warningText(value) { if (WARNING_LABELS[value]) return WARNING_LABELS[value]; if (/_removed$/.test(value)) return "一条未通过安全或证据校验的 provider 内容已被删除。"; return value; }
function fallbackDetail(warnings) { const reason = (warnings || []).map(warningText).find((item) => /provider|外部|发送前/.test(item)); return reason ? `<br><span>${escapeHtml(reason)}</span>` : ""; }
function displayTime(value) { if (!value) return "未提供"; const date = new Date(value); return Number.isNaN(date.getTime()) ? escapeHtml(value) : escapeHtml(date.toLocaleString("zh-CN", { hour12: false })); }
