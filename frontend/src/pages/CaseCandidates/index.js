import { api, assetUrl } from "../../api/client.js";
import {
  adaptCaseCandidate, adaptCaseCandidateEvent, adaptCaseCandidateList, candidateReasonText, candidateStatusText,
  candidateTypeText, classStatusText, defectDecisionText, eligibilityText, recordDecisionText, taskText,
} from "../../adapters/caseCandidate.js";
import { escapeHtml } from "../../utils/html.js";

const PAGE_SIZE = 20;
let activeController = null;
let renderToken = 0;

export async function renderCaseCandidates(root, context = {}) {
  activeController?.abort();
  const controller = new AbortController();
  activeController = controller;
  const token = ++renderToken;
  const candidateId = context.segments?.[0];
  if (candidateId) await renderCandidateDetail(root, decodeURIComponent(candidateId), controller, token);
  else await renderCandidateList(root, context.query || new URLSearchParams(), controller, token);
}

async function renderCandidateList(root, query, controller, token) {
  const state = {
    status: query.get("status") || "", candidateType: query.get("candidate_type") || "",
    trainingEligibility: query.get("training_eligibility") || "", recordId: query.get("record_id") || "",
    reviewId: query.get("review_id") || "", offset: Math.max(Number(query.get("offset")) || 0, 0), limit: PAGE_SIZE,
  };
  root.innerHTML = `${boundaryNotice()}<section class="panel"><div class="section-heading"><div><h2>案例候选列表</h2><p class="muted">查看由已完成复核任务生成的候选摘要，并按状态和训练适用性筛选。</p></div><button id="candidate-refresh" class="secondary" type="button">刷新</button></div>
    <form id="candidate-filters" class="filter-grid candidate-filter-grid">
      <select id="candidate-status"><option value="">全部状态</option>${options(["pending_review", "approved", "rejected", "archived"], state.status, candidateStatusText)}</select>
      <select id="candidate-type"><option value="">全部候选类型</option>${options(["confirmed_case", "corrected_case", "false_positive_case", "unresolved_case", "rejected_sample", "mixed_case"], state.candidateType, candidateTypeText)}</select>
      <select id="candidate-eligibility"><option value="">全部训练适用性</option>${options(["eligible", "conditionally_eligible", "not_eligible", "unknown"], state.trainingEligibility, eligibilityText)}</select>
      <input id="candidate-record-id" value="${escapeHtml(state.recordId)}" placeholder="record_id" />
      <input id="candidate-review-id" value="${escapeHtml(state.reviewId)}" placeholder="review_id" />
      <button type="submit">查询</button>
    </form><p class="muted">当前筛选：${filterSummary(state)}</p></section>
    <section id="candidate-list-content" class="panel candidate-section"><p class="muted">正在加载案例候选……</p></section>`;
  const navigate = (offset = 0) => {
    const params = new URLSearchParams();
    [["status", state.status], ["candidate_type", state.candidateType], ["training_eligibility", state.trainingEligibility], ["record_id", state.recordId], ["review_id", state.reviewId]].forEach(([key, value]) => { if (value) params.set(key, value); });
    if (offset) params.set("offset", String(offset));
    location.hash = `#/CaseCandidates${params.size ? `?${params}` : ""}`;
  };
  root.querySelector("#candidate-filters").addEventListener("submit", (event) => {
    event.preventDefault();
    state.status = root.querySelector("#candidate-status").value;
    state.candidateType = root.querySelector("#candidate-type").value;
    state.trainingEligibility = root.querySelector("#candidate-eligibility").value;
    state.recordId = root.querySelector("#candidate-record-id").value.trim();
    state.reviewId = root.querySelector("#candidate-review-id").value.trim();
    navigate(0);
  });
  root.querySelector("#candidate-refresh").addEventListener("click", () => loadCandidateList(root, state, controller, token, navigate));
  await loadCandidateList(root, state, controller, token, navigate);
}

async function loadCandidateList(root, state, controller, token, navigate) {
  const content = root.querySelector("#candidate-list-content");
  content.innerHTML = '<p class="muted">正在加载案例候选……</p>';
  try {
    const result = adaptCaseCandidateList(await api.listCaseCandidates({
      status: state.status, candidate_type: state.candidateType, training_eligibility: state.trainingEligibility,
      record_id: state.recordId, review_id: state.reviewId, limit: state.limit, offset: state.offset,
    }, controller.signal));
    if (token !== renderToken || controller.signal.aborted || !root.isConnected) return;
    content.innerHTML = renderCandidateListContent(result);
    content.querySelector("#candidate-prev")?.addEventListener("click", () => navigate(Math.max(state.offset - state.limit, 0)));
    content.querySelector("#candidate-next")?.addEventListener("click", () => navigate(state.offset + state.limit));
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    content.innerHTML = `<h2>案例候选加载失败</h2><p class="error">${escapeHtml(error.message)}</p>`;
  }
}

export function renderCandidateListContent(result) {
  const start = result.total ? result.offset + 1 : 0;
  const end = Math.min(result.offset + result.items.length, result.total);
  return `<div class="grid cols-3 candidate-stats"><div class="metric"><div class="label">筛选结果</div><div class="value">${result.total}</div></div><div class="metric"><div class="label">当前显示</div><div class="value">${result.items.length}</div></div><div class="metric"><div class="label">范围</div><div class="value small-value">${start}–${end}</div></div></div>
    ${result.items.length ? `<div class="table-wrap candidate-table"><table><thead><tr><th>候选 / 来源</th><th>状态</th><th>候选类型</th><th>训练适用性</th><th>类别校验</th><th>更新时间</th><th>操作</th></tr></thead><tbody>${result.items.map(renderCandidateRow).join("")}</tbody></table></div>` : '<div class="empty-state"><h3>暂无案例候选</h3><p class="muted">当前筛选条件下没有候选。</p></div>'}
    <div class="pagination"><button id="candidate-prev" class="secondary" type="button" ${result.offset <= 0 ? "disabled" : ""}>上一页</button><span>${start}–${end} / ${result.total}</span><button id="candidate-next" class="secondary" type="button" ${end >= result.total ? "disabled" : ""}>下一页</button></div>`;
}

function renderCandidateRow(item) {
  return `<tr><td><strong title="${escapeHtml(item.candidateId)}">${escapeHtml(shortId(item.candidateId))}</strong><br><span class="muted" title="${escapeHtml(item.recordId)}">记录 ${escapeHtml(shortId(item.recordId))}</span><br><span class="muted" title="${escapeHtml(item.reviewId)}">复核 ${escapeHtml(shortId(item.reviewId))}</span></td><td>${statusBadge(item.status)}</td><td>${escapeHtml(candidateTypeText(item.candidateType))}</td><td>${eligibilityBadge(item.trainingEligibility)}</td><td>${classStatusBadge(item.classValidationStatus)}</td><td>${displayTime(item.updatedAt)}</td><td><a class="button secondary" href="#/CaseCandidates/${encodeURIComponent(item.candidateId)}">查看详情</a></td></tr>`;
}

async function renderCandidateDetail(root, candidateId, controller, token) {
  root.innerHTML = `${boundaryNotice()}<section class="panel"><p class="muted">正在加载候选详情与审计事件……</p></section>`;
  try {
    const [detailResult, eventsResult] = await Promise.allSettled([api.getCaseCandidate(candidateId, controller.signal), api.getCaseCandidateEvents(candidateId, controller.signal)]);
    if (detailResult.status === "rejected") throw detailResult.reason;
    if (token !== renderToken || controller.signal.aborted || !root.isConnected) return;
    const candidate = adaptCaseCandidate(detailResult.value);
    const events = eventsResult.status === "fulfilled" ? sortCandidateEvents(eventsResult.value.map(adaptCaseCandidateEvent)) : [];
    root.innerHTML = renderCandidateDetailContent(candidate, events, eventsResult.status === "rejected");
    bindCandidateActions(root, candidate, controller, token);
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    const message = error.status === 404 ? "案例候选不存在或已不可访问。" : error.message;
    root.innerHTML = `${boundaryNotice()}<section class="panel"><h2>候选详情加载失败</h2><p class="error">${escapeHtml(message)}</p><a class="button secondary" href="#/CaseCandidates">返回候选列表</a></section>`;
  }
}

export function renderCandidateDetailContent(candidate, events, eventsUnavailable = false) {
  return `${boundaryNotice()}<div class="section-heading review-detail-heading"><div><a class="text-link" href="#/CaseCandidates">← 返回候选列表</a><h2>案例候选 ${escapeHtml(candidate.candidateId)}</h2></div>${statusBadge(candidate.status)}</div>
    ${renderCandidateOverview(candidate)}${renderCandidateActions(candidate)}
    <section class="panel candidate-section"><h2>训练适用性</h2><div class="eligibility-summary">${eligibilityBadge(candidate.trainingEligibility)}<span>总体评估</span></div><div class="grid cols-4 task-eligibility-grid">${["classification", "detection", "segmentation", "anomaly_detection"].map((key) => `<article><h3>${escapeHtml(taskText(key))}</h3>${eligibilityBadge(candidate.taskEligibility[key] || "unknown")}</article>`).join("")}</div><h3 class="candidate-subheading">评估原因</h3>${reasonList(candidate.eligibilityReasons)}<p class="muted">适用性是候选评估结果，不代表已经生成标签、数据集条目或训练任务。</p></section>
    <section class="panel candidate-section"><h2>类别信息</h2><div class="grid cols-2"><div><p><strong>校验状态：</strong>${classStatusBadge(candidate.classValidationStatus)}</p><p>${escapeHtml(candidate.classValidationMessage || "未提供说明")}</p><p><strong>统一规范类别：</strong>${escapeHtml(candidate.normalizedClass || "未形成单一规范类别")}</p></div><div><p><strong>原类别汇总：</strong>${classCounts(candidate.classSummary.originalClasses)}</p><p><strong>最终类别汇总：</strong>${classCounts(candidate.classSummary.finalClasses)}</p><p><strong>误检 / 未决：</strong>${candidate.classSummary.falsePositiveCount} / ${candidate.classSummary.unresolvedCount}</p></div></div>${renderClassEntries(candidate.classSummary.entries)}</section>
    <section class="panel candidate-section"><h2>原始检测摘要（只读）</h2>${renderOriginalPrediction(candidate)}</section>
    <section class="panel candidate-section"><h2>人工复核结论（只读）</h2>${renderReviewConclusion(candidate.reviewConclusion)}</section>
    <section class="panel candidate-section review-timeline"><h2>候选审计事件</h2>${eventsUnavailable ? '<p class="warning">候选详情已加载，但审计事件暂时读取失败，请稍后刷新。</p>' : ""}${renderCandidateEventTimeline(events)}</section>`;
}

function renderCandidateOverview(candidate) {
  const image = candidate.imageUrl ? `<img src="${escapeHtml(assetUrl(candidate.imageUrl))}" alt="案例候选原始图像" />` : '<div class="candidate-image-empty">原始图像不可用</div>';
  return `<section class="panel"><h2>候选信息</h2><div class="candidate-overview"><div class="candidate-image">${image}</div><div class="grid cols-2"><table><tbody><tr><th>candidate_id</th><td>${escapeHtml(candidate.candidateId)}</td></tr><tr><th>record_id</th><td>${escapeHtml(candidate.recordId)}</td></tr><tr><th>review_id</th><td>${escapeHtml(candidate.reviewId)}</td></tr><tr><th>候选类型</th><td>${escapeHtml(candidateTypeText(candidate.candidateType))}</td></tr><tr><th>材料 / 工艺</th><td>${escapeHtml(candidate.materialType || "未提供")} / ${escapeHtml(candidate.processType || "未提供")}</td></tr></tbody></table><table><tbody><tr><th>源模型</th><td>${escapeHtml(candidate.sourceModelId || "未提供")} @ ${escapeHtml(candidate.sourceModelVersion || "版本缺失")}</td></tr><tr><th>行版本</th><td>${candidate.rowVersion ?? "未知"}</td></tr><tr><th>创建时间</th><td>${displayTime(candidate.createdAt)}</td></tr><tr><th>更新时间</th><td>${displayTime(candidate.updatedAt)}</td></tr><tr><th>状态时间</th><td>${displayTime(candidate.approvedAt || candidate.rejectedAt || candidate.archivedAt)}</td></tr></tbody></table></div></div></section>`;
}

export function renderCandidateActions(candidate) {
  if (candidate.status === "pending_review") {
    const rawClasses = [...new Set(candidate.classSummary.entries.map((item) => item.rawFinalClass).filter(Boolean))];
    return `<section class="panel candidate-section candidate-actions"><h2>候选审批</h2><p class="warning">当前没有统一类别目录。规范类别必须由审批人明确填写，页面不会自动猜测或创建类别。</p><div class="grid cols-2"><form id="approve-candidate-form" class="candidate-action-form" novalidate><h3>审批进入后续数据准备流程</h3><label>审批说明（必填）<textarea id="approval-note" rows="3" maxlength="4000" required></textarea></label>${rawClasses.length ? `<fieldset><legend>修正类别映射（可选）</legend>${rawClasses.map((value) => `<label><span title="${escapeHtml(value)}">${escapeHtml(value)}</span><input class="normalized-class-input" data-raw-class="${escapeHtml(value)}" maxlength="256" placeholder="人工填写规范类别" /></label>`).join("")}<p class="muted">未填写的自由文本类别保持 unvalidated；审批本身不会使其自动通过类别校验。</p></fieldset>` : '<p class="muted">该候选没有待映射的自由文本修正类别。</p>'}<button id="approve-candidate" type="submit">审批候选</button></form><form id="reject-candidate-form" class="candidate-action-form" novalidate><h3>拒绝进入后续数据准备流程</h3><label>拒绝原因（必填）<textarea id="rejection-reason" rows="3" maxlength="4000" required></textarea></label><p class="muted">拒绝仅表示不适合进入后续数据准备流程，不代表产品不合格。</p><button id="reject-candidate" class="danger-outline" type="submit">拒绝候选</button></form></div><p id="candidate-action-message" aria-live="polite"></p></section>`;
  }
  if (["approved", "rejected"].includes(candidate.status)) {
    const history = candidate.status === "approved" ? `<p><strong>审批说明：</strong>${escapeHtml(candidate.approvalNote || "未提供")}</p>` : `<p><strong>拒绝原因：</strong>${escapeHtml(candidate.rejectionReason || "未提供")}</p>`;
    return `<section class="panel candidate-section candidate-actions"><h2>候选操作</h2>${history}<form id="archive-candidate-form" class="candidate-action-form" novalidate><label>归档说明（可选）<textarea id="archive-note" rows="2" maxlength="4000"></textarea></label><button id="archive-candidate" class="secondary" type="submit">归档候选</button></form><p id="candidate-action-message" aria-live="polite"></p></section>`;
  }
  return `<section class="panel candidate-section candidate-actions"><h2>候选操作</h2><p>该候选已归档，没有可用的状态操作。</p>${candidate.approvalNote ? `<p><strong>审批说明：</strong>${escapeHtml(candidate.approvalNote)}</p>` : ""}${candidate.rejectionReason ? `<p><strong>拒绝原因：</strong>${escapeHtml(candidate.rejectionReason)}</p>` : ""}${candidate.archiveNote ? `<p><strong>归档说明：</strong>${escapeHtml(candidate.archiveNote)}</p>` : ""}</section>`;
}

function bindCandidateActions(root, candidate, controller, token) {
  root.querySelector("#approve-candidate-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const note = root.querySelector("#approval-note").value.trim();
    if (!note) return showActionMessage(root, "error", "请填写审批说明。");
    const normalizedClasses = collectNormalizedClasses(root);
    if (!window.confirm("确认审批该候选进入后续数据准备流程？这不会创建正式训练数据。")) return;
    await runCandidateAction(root, event.submitter || root.querySelector("#approve-candidate"), () => api.approveCaseCandidate(candidate.candidateId, { approval_note: note, normalized_classes: Object.keys(normalizedClasses).length ? normalizedClasses : null, expected_row_version: candidate.rowVersion }, controller.signal), candidate.candidateId, controller, token);
  });
  root.querySelector("#reject-candidate-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const reason = root.querySelector("#rejection-reason").value.trim();
    if (!reason) return showActionMessage(root, "error", "请填写拒绝原因。");
    if (!window.confirm("确认拒绝该候选进入后续数据准备流程？")) return;
    await runCandidateAction(root, event.submitter || root.querySelector("#reject-candidate"), () => api.rejectCaseCandidate(candidate.candidateId, { rejection_reason: reason, expected_row_version: candidate.rowVersion }, controller.signal), candidate.candidateId, controller, token);
  });
  root.querySelector("#archive-candidate-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const note = root.querySelector("#archive-note").value.trim();
    if (!window.confirm("确认归档该候选？归档后不可重新启用。")) return;
    await runCandidateAction(root, event.submitter || root.querySelector("#archive-candidate"), () => api.archiveCaseCandidate(candidate.candidateId, { archive_note: note || null, expected_row_version: candidate.rowVersion }, controller.signal), candidate.candidateId, controller, token);
  });
}

async function runCandidateAction(root, button, operation, candidateId, controller, token) {
  if (button.disabled) return;
  button.disabled = true;
  showActionMessage(root, "muted", "正在提交……");
  try {
    await operation();
    if (token !== renderToken) return;
    showActionMessage(root, "success", "操作成功，正在读取服务器最新状态……");
    await renderCandidateDetail(root, candidateId, controller, token);
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    if (error.status === 409) {
      showActionMessage(root, "warning", "候选状态或版本已被其他操作更新，正在刷新最新状态。");
      await renderCandidateDetail(root, candidateId, controller, token);
      return;
    }
    const message = error.status === 404 ? "案例候选不存在或已不可访问。" : error.status === 422 ? validationMessage(error) : error.message;
    showActionMessage(root, "error", message);
    button.disabled = false;
  }
}

export function collectNormalizedClasses(root) {
  return Object.fromEntries([...root.querySelectorAll(".normalized-class-input")].map((input) => [input.dataset.rawClass, input.value.trim()]).filter(([, value]) => value));
}

export function renderCandidateEventTimeline(events) {
  if (!events.length) return '<p class="muted">暂无审计事件。</p>';
  return `<ol class="audit-timeline">${events.map((event) => `<li><div class="timeline-marker"></div><div><strong>${escapeHtml(eventTypeText(event.type))}</strong><span class="muted">${displayTime(event.createdAt)}</span><p>${event.fromStatus ? escapeHtml(candidateStatusText(event.fromStatus)) : "初始"} → ${event.toStatus ? escapeHtml(candidateStatusText(event.toStatus)) : "未指定"}</p><p>${escapeHtml(eventPayloadSummary(event.payload))}</p><p class="muted">操作人：${escapeHtml(event.actorId || "未记录（当前无身份认证）")}</p></div></li>`).join("")}</ol>`;
}

export function sortCandidateEvents(events) { return [...events].sort((a, b) => String(a.createdAt).localeCompare(String(b.createdAt))); }

function renderOriginalPrediction(candidate) {
  const prediction = candidate.originalPrediction;
  return `<div class="grid cols-3 candidate-evidence-summary"><div><strong>结果状态</strong><span>${escapeHtml(prediction.resultStatus || "未知")}</span></div><div><strong>风险 / 质量</strong><span>${escapeHtml(prediction.riskLevel || "未评估")} / ${escapeHtml(prediction.qualityStatus || "未评估")}</span></div><div><strong>可信度</strong><span>${escapeHtml(prediction.confidenceStatus || "未评估")} / ${escapeHtml(prediction.confidenceDecision || "未提供")}</span></div></div>${prediction.defects.length ? `<div class="table-wrap candidate-table"><table><thead><tr><th>缺陷</th><th>原始类别</th><th>置信度</th><th>bbox</th><th>mask 引用</th><th>几何摘要</th></tr></thead><tbody>${prediction.defects.map((item) => `<tr><td>${escapeHtml(item.defectId || "未提供")}</td><td>${escapeHtml(item.className || "未提供")}</td><td>${item.confidence == null ? "—" : escapeHtml(item.confidence)}</td><td>${escapeHtml(formatObject(item.bbox))}</td><td>${escapeHtml(item.maskReferenceStatus || "未知")}</td><td>${escapeHtml(formatObject(item.geometry))}</td></tr>`).join("")}</tbody></table></div>` : '<p class="muted">原始检测摘要中没有缺陷实例。</p>'}`;
}

function renderReviewConclusion(conclusion) {
  return `<p><strong>记录级结论：</strong>${escapeHtml(recordDecisionText(conclusion.recordDecision))}</p><p><strong>总体说明：</strong>${escapeHtml(conclusion.overallNote || "未提供")}</p><p><strong>复核时间：</strong>${displayTime(conclusion.reviewedAt)}</p>${conclusion.provisional ? '<p class="warning">该结论被标记为 provisional，不应作为确定标签。</p>' : ""}${conclusion.defectReviews.length ? `<div class="table-wrap candidate-table"><table><thead><tr><th>缺陷</th><th>原类别</th><th>人工判定</th><th>最终类别</th><th>说明</th></tr></thead><tbody>${conclusion.defectReviews.map((item) => `<tr><td>${escapeHtml(item.defectId || "未提供")}</td><td>${escapeHtml(item.originalClass || "未提供")}</td><td>${escapeHtml(defectDecisionText(item.decision))}</td><td>${escapeHtml(item.finalClass || "—")}</td><td>${escapeHtml(item.note || "—")}</td></tr>`).join("")}</tbody></table></div>` : '<p class="muted">该复核结论没有逐缺陷条目。</p>'}`;
}

function renderClassEntries(entries) {
  if (!entries.length) return '<p class="muted">暂无逐缺陷类别信息。</p>';
  return `<div class="table-wrap candidate-table"><table><thead><tr><th>缺陷</th><th>原类别</th><th>人工修正原文</th><th>规范类别</th><th>状态</th></tr></thead><tbody>${entries.map((item) => `<tr><td>${escapeHtml(item.defectId || "—")}</td><td>${escapeHtml(item.originalClass || "—")}</td><td>${escapeHtml(item.rawFinalClass || "—")}</td><td>${escapeHtml(item.normalizedClass || "—")}</td><td>${classStatusBadge(item.validationStatus)}</td></tr>`).join("")}</tbody></table></div>`;
}

function boundaryNotice() { return '<div class="candidate-boundary" role="note"><strong>案例候选不是正式训练数据。</strong>审批仅表示允许进入后续数据准备流程。</div>'; }
function reasonList(reasons) { return reasons.length ? `<ul>${reasons.map((item) => `<li>${escapeHtml(candidateReasonText(item))}<span class="muted">（${escapeHtml(item)}）</span></li>`).join("")}</ul>` : '<p class="muted">无额外评估原因。</p>'; }
function classCounts(value) { const entries = Object.entries(value); return entries.length ? entries.map(([key, count]) => `${escapeHtml(key)} × ${escapeHtml(count)}`).join("；") : "无"; }
function statusBadge(value) { return `<span class="badge candidate-status-${escapeHtml(value)}">${escapeHtml(candidateStatusText(value))}</span>`; }
function eligibilityBadge(value) { return `<span class="badge eligibility-${escapeHtml(value)}">${escapeHtml(eligibilityText(value))}</span>`; }
function classStatusBadge(value) { return `<span class="badge class-status-${escapeHtml(value)}">${escapeHtml(classStatusText(value))}</span>`; }
function displayTime(value) { return escapeHtml(value ? String(value).replace("T", " ") : "—"); }
function shortId(value) { const text = String(value || "—"); return text.length > 18 ? `${text.slice(0, 10)}…${text.slice(-5)}` : text; }
function options(values, selected, formatter) { return values.map((value) => `<option value="${value}" ${value === selected ? "selected" : ""}>${escapeHtml(formatter(value))}</option>`).join(""); }
function filterSummary(state) { const parts = [state.status && `状态=${candidateStatusText(state.status)}`, state.candidateType && `类型=${candidateTypeText(state.candidateType)}`, state.trainingEligibility && `适用性=${eligibilityText(state.trainingEligibility)}`, state.recordId && `记录=${state.recordId}`, state.reviewId && `复核=${state.reviewId}`].filter(Boolean); return escapeHtml(parts.length ? parts.join("；") : "全部候选"); }
function formatObject(value) { if (value == null) return "—"; if (Array.isArray(value)) return value.join(", "); if (typeof value === "object") { const entries = Object.entries(value); return entries.length ? entries.map(([key, item]) => `${key}: ${item}`).join("；") : "—"; } return String(value); }
function eventTypeText(value) { return ({ CREATED: "创建候选", APPROVED: "审批候选", REJECTED: "拒绝候选", ARCHIVED: "归档候选" })[value] || value || "未知事件"; }
function eventPayloadSummary(payload) { const parts = []; if (payload.automatic === true) parts.push("由已完成复核自动生成"); if (payload.candidate_type) parts.push(`候选类型：${candidateTypeText(payload.candidate_type)}`); if (payload.training_eligibility) parts.push(`训练适用性：${eligibilityText(payload.training_eligibility)}`); if (payload.approval_note) parts.push(`审批说明：${payload.approval_note}`); if (Number.isInteger(payload.normalized_class_count)) parts.push(`类别映射：${payload.normalized_class_count} 项`); if (payload.rejection_reason) parts.push(`拒绝原因：${payload.rejection_reason}`); if (payload.archive_note) parts.push(`归档说明：${payload.archive_note}`); return parts.length ? parts.join("；") : "无附加摘要"; }
function validationMessage(error) { const details = Array.isArray(error.data?.details) ? error.data.details.map((item) => item.msg).filter(Boolean) : []; return details.length ? `请求参数不合法：${details.join("；")}` : error.message || "请求参数不合法。"; }
function showActionMessage(root, className, message) { const target = root.querySelector("#candidate-action-message"); if (target) { target.className = className; target.textContent = message; } }
