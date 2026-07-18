import { api } from "../../api/client.js";
import { adaptInspectionResult } from "../../adapters/inspectionResult.js";
import {
  adaptReviewEvent, adaptReviewList, adaptReviewTask, defectDecisionText, eventPayloadSummary, outcomeText,
  priorityText, reasonText, sourceText, statusText,
} from "../../adapters/review.js";
import { renderInspectionResult } from "../Detection/index.js";
import { escapeHtml } from "../../utils/html.js";

const PAGE_SIZE = 20;
let activeController = null;
let renderToken = 0;

export async function renderReviews(root, context = {}) {
  activeController?.abort();
  const controller = new AbortController();
  activeController = controller;
  const token = ++renderToken;
  const reviewId = context.segments?.[0];
  if (reviewId) await renderReviewDetail(root, decodeURIComponent(reviewId), controller, token);
  else await renderReviewList(root, context.query || new URLSearchParams(), controller, token);
}

async function renderReviewList(root, query, controller, token) {
  const state = {
    status: query.get("status") || "", priority: query.get("priority") || "",
    recordId: query.get("record_id") || "", offset: Math.max(Number(query.get("offset")) || 0, 0), limit: PAGE_SIZE,
  };
  root.innerHTML = `<section class="panel"><div class="section-heading"><div><h2>人工复核队列</h2><p class="muted">正式复核任务与原始模型结果分离保存。</p></div><button id="review-refresh" class="secondary" type="button">刷新</button></div>
    <form id="review-filters" class="filter-grid review-filter-grid">
      <select id="review-status"><option value="">全部状态</option>${options(["pending", "in_review", "completed", "cancelled"], state.status, statusText)}</select>
      <select id="review-priority"><option value="">全部优先级</option>${options(["low", "medium", "high", "urgent"], state.priority, priorityText)}</select>
      <input id="review-record-id" value="${escapeHtml(state.recordId)}" placeholder="record_id" />
      <button type="submit">查询</button>
    </form>
    <p id="review-filter-summary" class="muted">当前筛选：${filterSummary(state)}</p></section>
    <section id="review-list-content" class="panel" style="margin-top:14px;"><p class="muted">正在加载复核任务……</p></section>`;
  const navigate = (offset = 0) => {
    const params = new URLSearchParams();
    if (state.status) params.set("status", state.status);
    if (state.priority) params.set("priority", state.priority);
    if (state.recordId) params.set("record_id", state.recordId);
    if (offset) params.set("offset", String(offset));
    location.hash = `#/Reviews${params.size ? `?${params}` : ""}`;
  };
  root.querySelector("#review-filters").addEventListener("submit", (event) => {
    event.preventDefault();
    state.status = root.querySelector("#review-status").value;
    state.priority = root.querySelector("#review-priority").value;
    state.recordId = root.querySelector("#review-record-id").value.trim();
    navigate(0);
  });
  root.querySelector("#review-refresh").addEventListener("click", () => loadReviewList(root, state, controller, token, navigate));
  await loadReviewList(root, state, controller, token, navigate);
}

async function loadReviewList(root, state, controller, token, navigate) {
  const content = root.querySelector("#review-list-content");
  if (!content) return;
  content.innerHTML = '<p class="muted">正在加载复核任务……</p>';
  try {
    const result = adaptReviewList(await api.listReviewTasks({ status: state.status, priority: state.priority, record_id: state.recordId, limit: state.limit, offset: state.offset }, controller.signal));
    if (token !== renderToken || controller.signal.aborted || !root.isConnected) return;
    content.innerHTML = renderReviewListContent(result);
    content.querySelector("#review-prev")?.addEventListener("click", () => navigate(Math.max(state.offset - state.limit, 0)));
    content.querySelector("#review-next")?.addEventListener("click", () => navigate(state.offset + state.limit));
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    content.innerHTML = `<h2>复核任务加载失败</h2><p class="error">${escapeHtml(error.message)}</p>`;
  }
}

export function renderReviewListContent(result) {
  const start = result.total ? result.offset + 1 : 0;
  const end = Math.min(result.offset + result.items.length, result.total);
  return `<div class="grid cols-3 review-stats"><div class="metric"><div class="label">筛选结果</div><div class="value">${result.total}</div></div><div class="metric"><div class="label">当前显示</div><div class="value">${result.items.length}</div></div><div class="metric"><div class="label">范围</div><div class="value small-value">${start}–${end}</div></div></div>
    ${result.items.length ? `<div class="table-wrap" style="margin-top:14px;"><table><thead><tr><th>任务 / 记录</th><th>状态</th><th>优先级</th><th>来源与原因</th><th>负责人</th><th>时间</th><th>操作</th></tr></thead><tbody>${result.items.map(renderReviewRow).join("")}</tbody></table></div>` : '<div class="empty-state"><h3>暂无复核任务</h3><p class="muted">当前筛选条件下没有任务。</p></div>'}
    <div class="pagination"><button id="review-prev" class="secondary" type="button" ${result.offset <= 0 ? "disabled" : ""}>上一页</button><span>${start}–${end} / ${result.total}</span><button id="review-next" class="secondary" type="button" ${end >= result.total ? "disabled" : ""}>下一页</button></div>`;
}

function renderReviewRow(task) {
  return `<tr><td><strong title="${escapeHtml(task.reviewId)}">${escapeHtml(shortId(task.reviewId))}</strong><br><span class="muted" title="${escapeHtml(task.recordId)}">${escapeHtml(shortId(task.recordId))}</span></td><td>${statusBadge(task.status)}</td><td>${priorityBadge(task.priority)}</td><td>${escapeHtml(sourceText(task.source))}<br><span class="muted">${escapeHtml(reasonSummary(task.reasons))}</span></td><td>${escapeHtml(task.assignedTo || "未分配")}</td><td>创建：${displayTime(task.createdAt)}<br>更新：${displayTime(task.updatedAt)}<br>开始：${displayTime(task.startedAt)}<br>完成：${displayTime(task.completedAt)}</td><td><a class="button secondary" href="#/Reviews/${encodeURIComponent(task.reviewId)}">查看详情</a></td></tr>`;
}

async function renderReviewDetail(root, reviewId, controller, token) {
  root.innerHTML = '<section class="panel"><p class="muted">正在加载复核任务详情与审计事件……</p></section>';
  try {
    const [detailResult, eventsResult] = await Promise.allSettled([api.getReviewTask(reviewId, controller.signal), api.getReviewEvents(reviewId, controller.signal)]);
    if (detailResult.status === "rejected") throw detailResult.reason;
    const detail = detailResult.value;
    const rawEvents = eventsResult.status === "fulfilled" ? eventsResult.value : [];
    if (token !== renderToken || controller.signal.aborted || !root.isConnected) return;
    const task = adaptReviewTask(detail.task);
    const inspectionResult = adaptInspectionResult(detail.inspection_result || {});
    const events = sortReviewEvents((Array.isArray(rawEvents) ? rawEvents : []).map(adaptReviewEvent));
    root.innerHTML = renderReviewDetailContent(task, inspectionResult, events, eventsResult.status === "rejected");
    bindDetailActions(root, task, reviewId, controller, token);
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    const message = error.status === 404 ? "复核任务不存在或已不可访问。" : error.message;
    root.innerHTML = `<section class="panel"><h2>复核详情加载失败</h2><p class="error">${escapeHtml(message)}</p><a class="button secondary" href="#/Reviews">返回复核队列</a></section>`;
  }
}

export function renderReviewDetailContent(task, inspectionResult, events, eventsUnavailable = false) {
  return `<div class="section-heading review-detail-heading"><div><a class="text-link" href="#/Reviews">← 返回复核队列</a><h2>复核任务 ${escapeHtml(task.reviewId)}</h2></div>${statusBadge(task.status)}</div>
    <section class="panel"><h2>任务信息</h2><div class="grid cols-2"><table><tbody><tr><th>review_id</th><td>${escapeHtml(task.reviewId)}</td></tr><tr><th>record_id</th><td>${escapeHtml(task.recordId)}</td></tr><tr><th>状态</th><td>${statusBadge(task.status)}</td></tr><tr><th>优先级</th><td>${priorityBadge(task.priority)}</td></tr><tr><th>来源</th><td>${escapeHtml(sourceText(task.source))}</td></tr><tr><th>负责人</th><td>${escapeHtml(task.assignedTo || "未分配")}</td></tr></tbody></table><table><tbody><tr><th>版本</th><td>${task.rowVersion ?? "未知"}</td></tr><tr><th>创建时间</th><td>${displayTime(task.createdAt)}</td></tr><tr><th>开始时间</th><td>${displayTime(task.startedAt)}</td></tr><tr><th>更新时间</th><td>${displayTime(task.updatedAt)}</td></tr><tr><th>完成时间</th><td>${displayTime(task.completedAt)}</td></tr>${task.outcome ? `<tr><th>历史复核结论</th><td>${escapeHtml(outcomeText(task.outcome))}</td></tr>` : ""}${task.cancelReason ? `<tr><th>取消原因</th><td>${escapeHtml(task.cancelReason)}</td></tr>` : ""}</tbody></table></div><h3>任务原因</h3>${reasonList(task.reasons)}</section>
    ${renderActionArea(task, inspectionResult)}
    ${renderWhyReview(task, inspectionResult)}
    <section class="review-inspection"><div class="section-heading"><h2>原始检测结果（只读）</h2><span class="badge legacy">不可修改</span></div>${renderInspectionResult(inspectionResult, { formalTaskExists: true })}</section>
    <section class="panel review-timeline"><h2>审计事件</h2>${eventsUnavailable ? '<p class="warning">任务状态已更新，但审计事件暂时读取失败，请稍后刷新。</p>' : ""}${renderEventTimeline(events)}</section>`;
}

export function renderActionArea(task, inspectionResult = { defects: [], modelRuns: { detection: { status: "unknown" } } }) {
  const canStart = task.status === "pending";
  const canCancel = ["pending", "in_review"].includes(task.status);
  const form = task.status === "in_review" ? renderConclusionForm(inspectionResult) : "";
  const completed = task.status === "completed" ? renderCompletedConclusion(task) : "";
  return `<section class="panel review-actions-panel"><h2>任务操作</h2><p class="warning">当前版本尚未接入身份认证与权限系统，操作人信息仅作为开发阶段记录，不能作为正式身份审计依据。</p>${canStart ? '<button id="start-review" type="button">开始复核</button>' : ""}${form}${completed}${canCancel ? '<div class="cancel-review-box"><label for="cancel-review-reason"><strong>取消原因</strong></label><textarea id="cancel-review-reason" rows="2" maxlength="1000" placeholder="请输入简短取消原因"></textarea><button id="cancel-review" class="danger-outline" type="button">取消任务</button><p class="muted">取消不是删除；原因、任务和审计事件将由后端保留。</p></div>' : ""}${!canStart && !canCancel && !form && !completed ? '<p class="muted">当前状态没有可用的修改操作。</p>' : ""}<p id="review-action-message" aria-live="polite"></p></section>`;
}

export function renderConclusionForm(result) {
  const defects = result.defects || [];
  const detectionStatus = result.modelRuns?.detection?.status || "unknown";
  return `<form id="review-conclusion-form" class="review-conclusion-form" data-detection-status="${escapeHtml(detectionStatus)}" novalidate>
    <h3>逐缺陷复核结论</h3>
    <p class="muted">必须主动选择每个缺陷的人工判断。原模型类别、confidence、bbox、mask 和几何信息均为只读。</p>
    ${defects.length ? defects.map((item, index) => renderDefectReviewCard(item, index, defects)).join("") : `<div class="panel no-defect-review"><strong>原结果没有缺陷实例。</strong><p>检测模型状态：${escapeHtml(detectionStatus)}</p><p class="muted">仅当模型运行成功时，才可人工确认“未观察到当前类别体系内的缺陷”。</p></div>`}
    <div class="record-conclusion-panel">
      <label for="record-decision"><strong>整条记录最终结论</strong></label>
      <select id="record-decision" required><option value="">请选择</option><option value="confirmed">确认原检测结论</option><option value="corrected">人工修正检测结论</option><option value="unresolved">当前证据不足，暂无法形成明确结论</option><option value="rejected">当前样本或证据不适合形成有效复核结论</option></select>
      <p id="record-decision-hint" class="muted"></p>
      <label for="overall-note"><strong>总体复核说明</strong></label>
      <textarea id="overall-note" rows="4" maxlength="4000" placeholder="请输入总体复核说明"></textarea>
      <div class="section-heading"><span id="overall-note-error" class="error"></span><span id="overall-note-count" class="muted">0 / 4000</span></div>
      <p class="muted">rejected 只表示当前样本或证据不适合形成有效结论，不表示产品不合格或判废。</p>
      <button id="complete-review" type="submit">完成复核</button>
    </div>
  </form>`;
}

function renderDefectReviewCard(item, index, allDefects) {
  const defectId = reviewDefectReference(item, index, allDefects);
  const geometry = item.geometry || {};
  return `<article class="defect-review-card" data-defect-index="${index}" data-defect-id="${escapeHtml(defectId)}" data-original-class="${escapeHtml(item.className)}">
    <div class="section-heading"><h3>缺陷 ${index + 1}</h3><code title="${escapeHtml(defectId)}">${escapeHtml(shortId(defectId))}</code></div>
    <div class="grid cols-2 defect-readonly-summary"><div><strong>原模型类别：</strong>${escapeHtml(item.className)}</div><div><strong>模型 confidence：</strong>${item.confidence == null ? "未提供" : escapeHtml(item.confidence)}</div><div><strong>bbox：</strong>${item.bboxXyxy ? escapeHtml(JSON.stringify(item.bboxXyxy)) : "未提供"}</div><div><strong>几何摘要：</strong>${geometrySummary(geometry)}</div></div>
    <fieldset><legend>人工判定</legend>${decisionRadio(index, "confirmed", "确认该缺陷实例及原模型类别")}${decisionRadio(index, "corrected", "确认存在缺陷，但修正类别")}${decisionRadio(index, "false_positive", "判定该检测实例为模型误检")}${decisionRadio(index, "unresolved", "当前证据不足，暂无法确认")}</fieldset>
    <label>最终类别（仅 corrected）<input class="defect-final-class" maxlength="256" disabled placeholder="请输入受控类别名称" /></label>
    <p class="muted final-class-debt">当前无统一类别 API，暂使用受控文本输入；不支持创建新类别。</p>
    <label>缺陷级说明<textarea class="defect-note" rows="2" maxlength="2000" placeholder="可填写判断依据"></textarea></label>
    <p class="decision-guidance muted"></p><p class="defect-validation error" aria-live="polite"></p>
  </article>`;
}

function decisionRadio(index, value, label) {
  return `<label class="decision-option"><input type="radio" name="defect-decision-${index}" value="${value}" /> ${escapeHtml(label)}</label>`;
}

function bindConclusionForm(root, task, reviewId, controller, token) {
  const form = root.querySelector("#review-conclusion-form");
  if (!form) return;
  form.querySelectorAll(".defect-review-card").forEach((card) => {
    card.querySelectorAll('input[type="radio"]').forEach((radio) => radio.addEventListener("change", () => applyDefectDecision(card, radio.value)));
  });
  const note = form.querySelector("#overall-note");
  note.addEventListener("input", () => { form.querySelector("#overall-note-count").textContent = `${note.value.length} / 4000`; });
  form.querySelector("#record-decision").addEventListener("change", (event) => {
    const hints = {
      confirmed: "要求所有缺陷均确认原类别。", corrected: "要求至少一个缺陷被修正或判为误检。",
      unresolved: "要求至少一个缺陷暂无法确认。", rejected: "必须说明为何当前样本或证据不适合形成结论。",
    };
    form.querySelector("#record-decision-hint").textContent = hints[event.target.value] || "";
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const draft = collectConclusionDraft(form, task.rowVersion);
    const validation = validateConclusionDraft(draft);
    showConclusionErrors(form, validation);
    if (!validation.valid) return;
    if (!window.confirm("确认提交结构化复核结论？任务完成后不能再次修改。")) return;
    const button = form.querySelector("#complete-review");
    await runAction(root, button, () => api.completeReviewTask(reviewId, validation.payload, controller.signal), reviewId, controller, token, { preserveOnError: true, conflictMessage: "任务已被其他操作更新，请刷新后重新确认。" });
  });
}

export function applyDefectDecision(card, decision) {
  const finalInput = card.querySelector(".defect-final-class");
  const guidance = card.querySelector(".decision-guidance");
  const needsFinal = decision === "corrected";
  finalInput.disabled = !needsFinal;
  if (!needsFinal) finalInput.value = "";
  guidance.textContent = decision === "false_positive"
    ? "该结论仅表示该检测实例为误检，不代表产品合格。"
    : decision === "unresolved"
      ? "该缺陷不会作为确定标签直接进入后续训练数据。"
      : decision === "corrected"
        ? "请输入与原模型类别不同的最终类别；建议补充判断依据。"
        : "";
}

export function collectConclusionDraft(form, rowVersion) {
  const defectReviews = [...form.querySelectorAll(".defect-review-card")].map((card) => ({
    defect_id: card.dataset.defectId,
    original_class: card.dataset.originalClass,
    decision: card.querySelector('input[type="radio"]:checked')?.value || "",
    final_class: card.querySelector(".defect-final-class").value.trim() || null,
    note: card.querySelector(".defect-note").value.trim() || null,
  }));
  return {
    recordDecision: form.querySelector("#record-decision").value,
    overallNote: form.querySelector("#overall-note").value.trim(),
    defectReviews,
    detectionStatus: form.dataset.detectionStatus || null,
    expectedRowVersion: rowVersion,
  };
}

export function validateConclusionDraft(draft) {
  const defectErrors = {};
  draft.defectReviews.forEach((item, index) => {
    const errors = [];
    if (!item.decision && draft.recordDecision !== "rejected") errors.push("请选择该缺陷的人工判定。");
    if (item.decision === "corrected") {
      if (!item.final_class) errors.push("修正类别时必须填写最终类别。");
      else if (item.final_class === item.original_class) errors.push("最终类别必须与原模型类别不同。");
    }
    if (["confirmed", "false_positive", "unresolved"].includes(item.decision) && item.final_class) errors.push("当前判定不得填写最终类别。");
    if (errors.length) defectErrors[index] = errors;
  });
  const globalErrors = [];
  const decisions = draft.defectReviews.map((item) => item.decision);
  if (!draft.recordDecision) globalErrors.push("请选择整条记录最终结论。");
  if (!draft.overallNote) globalErrors.push("请填写总体复核说明。");
  if (draft.recordDecision === "confirmed" && decisions.some((value) => value !== "confirmed")) globalErrors.push("确认原检测结论时，所有缺陷都必须确认原类别。");
  if (draft.recordDecision === "corrected" && !decisions.some((value) => ["corrected", "false_positive"].includes(value))) globalErrors.push("人工修正结论至少需要一个类别修正或误检判定。");
  if (draft.recordDecision === "unresolved" && !decisions.includes("unresolved")) globalErrors.push("无法形成明确结论时，至少一个缺陷必须标记为暂无法确认。");
  if (draft.recordDecision === "confirmed" && !draft.defectReviews.length && draft.detectionStatus && draft.detectionStatus !== "succeeded") globalErrors.push("检测模型未成功执行，不能确认无缺陷结论。");
  const valid = !Object.keys(defectErrors).length && !globalErrors.length;
  return {
    valid, defectErrors, globalErrors,
    payload: valid ? {
      conclusion: {
        schema_version: "1.0", record_decision: draft.recordDecision,
        defect_reviews: draft.recordDecision === "rejected" ? draft.defectReviews.filter((item) => item.decision) : draft.defectReviews,
        overall_note: draft.overallNote, provisional: false,
      },
      expected_row_version: draft.expectedRowVersion,
    } : null,
  };
}

function showConclusionErrors(form, validation) {
  form.querySelectorAll(".defect-validation").forEach((element, index) => { element.textContent = (validation.defectErrors[index] || []).join(" "); });
  form.querySelector("#overall-note-error").textContent = validation.globalErrors.join(" ");
}

export function mapApiValidationErrors(error) {
  const details = Array.isArray(error?.data?.details) ? error.data.details : [];
  const defectErrors = {};
  const globalErrors = [];
  details.forEach((item) => {
    const loc = Array.isArray(item.loc) ? item.loc : [];
    const defectPosition = loc.indexOf("defect_reviews");
    if (defectPosition >= 0 && Number.isInteger(loc[defectPosition + 1])) {
      const index = loc[defectPosition + 1];
      defectErrors[index] = [...(defectErrors[index] || []), item.msg || "缺陷结论不合法。"];
    } else globalErrors.push(item.msg || "复核结论不合法。");
  });
  if (!details.length) globalErrors.push(error?.message || "复核结论未通过服务器校验。");
  return { defectErrors, globalErrors };
}

export function renderCompletedConclusion(task) {
  if (!task.conclusion) {
    const warnings = task.warnings?.length ? `<p class="warning">${escapeHtml(task.warnings.join("；"))}</p>` : "";
    return `<div class="completed-conclusion"><h3>历史兼容记录</h3><p>记录级结论：${escapeHtml(outcomeText(task.outcome))}</p><p>兼容 final_label：${escapeHtml(task.legacyFinalLabel || "未提供")}</p><p class="muted">该历史任务没有结构化逐缺陷结论，页面不会根据旧字段伪造实例级判断。</p>${warnings}</div>`;
  }
  const conclusion = task.conclusion;
  return `<div class="completed-conclusion"><h3>结构化复核结论</h3><p><strong>记录级结论：</strong>${escapeHtml(outcomeText(conclusion.recordDecision))}</p><p><strong>总体说明：</strong>${escapeHtml(conclusion.overallNote || "未提供")}</p><p><strong>复核时间：</strong>${displayTime(conclusion.reviewedAt)}</p><p><strong>兼容 final_label：</strong>${escapeHtml(task.legacyFinalLabel || "未提供（结构化结论为准）")}</p>${conclusion.warnings?.length ? `<p class="warning">${escapeHtml(conclusion.warnings.join("；"))}</p>` : ""}<div class="completed-defect-list">${conclusion.defectReviews.map((item, index) => `<article><strong>缺陷 ${index + 1} · ${escapeHtml(item.defectId)}</strong><p>原类别：${escapeHtml(item.originalClass)}；人工结论：${escapeHtml(defectDecisionText(item.decision, item.finalClass))}</p>${item.note ? `<p>说明：${escapeHtml(item.note)}</p>` : ""}</article>`).join("") || '<p class="muted">本结论没有逐缺陷条目。</p>'}</div></div>`;
}

export function reviewDefectReference(item, index, defects) {
  const candidate = String(item.id || "").trim();
  const occurrences = defects.filter((entry) => String(entry.id || "").trim() === candidate).length;
  return candidate && candidate !== "unknown" && occurrences === 1 ? candidate : `legacy_index:${index}`;
}

function geometrySummary(geometry) {
  const parts = [];
  if (geometry.areaRatio != null) parts.push(`面积占比 ${geometry.areaRatio}`);
  if (geometry.lengthPx != null) parts.push(`长度 ${geometry.lengthPx}px`);
  if (geometry.largestComponentAreaPx != null) parts.push(`最大区域 ${geometry.largestComponentAreaPx}px²`);
  return escapeHtml(parts.join("；") || "未提供");
}

function bindDetailActions(root, task, reviewId, controller, token) {
  root.querySelector("#start-review")?.addEventListener("click", async (event) => {
    if (!window.confirm("确认开始复核该任务？")) return;
    await runAction(root, event.currentTarget, () => api.startReviewTask(reviewId, task.rowVersion, controller.signal), reviewId, controller, token);
  });
  root.querySelector("#cancel-review")?.addEventListener("click", async (event) => {
    const reason = root.querySelector("#cancel-review-reason")?.value.trim();
    const message = root.querySelector("#review-action-message");
    if (!isValidCancelReason(reason)) { message.className = "error"; message.textContent = "请输入取消原因。"; return; }
    if (!window.confirm("确认取消该复核任务？取消后不可重新开始。")) return;
    await runAction(root, event.currentTarget, () => api.cancelReviewTask(reviewId, { cancel_reason: reason, expected_row_version: task.rowVersion }, controller.signal), reviewId, controller, token);
  });
  bindConclusionForm(root, task, reviewId, controller, token);
}

async function runAction(root, button, operation, reviewId, controller, token, options = {}) {
  if (button.disabled) return;
  button.disabled = true;
  const message = root.querySelector("#review-action-message");
  message.className = "muted"; message.textContent = "正在提交……";
  try {
    await operation();
    if (token !== renderToken) return;
    message.className = "success"; message.textContent = "操作成功，正在读取服务器最新状态……";
    await renderReviewDetail(root, reviewId, controller, token);
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    if (error.status === 409) {
      message.className = "warning"; message.textContent = options.conflictMessage || "任务状态已被其他操作更新，请刷新后重试。";
      await renderReviewDetail(root, reviewId, controller, token);
      return;
    }
    if (error.status === 422 && options.preserveOnError) {
      const form = root.querySelector("#review-conclusion-form");
      if (form) showConclusionErrors(form, { ...mapApiValidationErrors(error), valid: false });
      message.className = "error"; message.textContent = "复核结论未通过服务器校验，请检查表单后重试。";
      button.disabled = false;
      return;
    }
    message.className = "error"; message.textContent = error.status === 404 ? "复核任务不存在或已不可访问。" : error.message;
    button.disabled = false;
  }
}

function renderWhyReview(task, result) {
  const v1Reasons = result.review?.reasons || [];
  const confidenceReasons = result.confidence?.reasons || [];
  const taskCodes = new Set(task.reasons);
  const v1Only = v1Reasons.filter((code) => !taskCodes.has(code));
  const confidenceOnly = confidenceReasons.filter((item) => !taskCodes.has(item.code) && !v1Reasons.includes(item.code));
  return `<section class="panel"><h2>为什么需要复核</h2><div class="grid cols-2"><div><h3>正式任务原因</h3>${reasonList(task.reasons)}</div><div><h3>V1 复核摘要补充</h3>${reasonList(v1Only)}</div><div><h3>系统可信度补充</h3>${confidenceOnly.length ? `<ul>${confidenceOnly.map((item) => `<li>${escapeHtml(reasonText(item))}</li>`).join("")}</ul>` : '<p class="muted">无额外原因。</p>'}</div><div><h3>风险与输入质量</h3><p>风险等级：${escapeHtml(result.risk?.level || "未评估")}</p>${result.quality?.issues?.length ? `<p class="warning">${escapeHtml(result.quality.issues.join("；"))}</p>` : '<p class="muted">无额外质量问题说明。</p>'}</div></div></section>`;
}

export function renderEventTimeline(events) {
  if (!events.length) return '<p class="muted">暂无审计事件。</p>';
  return `<ol class="audit-timeline">${events.map((event) => `<li><div class="timeline-marker"></div><div><strong>${escapeHtml(event.type)}</strong><span class="muted">${displayTime(event.createdAt)}</span><p>${event.fromStatus ? escapeHtml(statusText(event.fromStatus)) : "初始"} → ${event.toStatus ? escapeHtml(statusText(event.toStatus)) : "未指定"}</p><p>${escapeHtml(eventPayloadSummary(event.payload))}</p><p class="muted">操作人：${escapeHtml(event.actorId || "未记录（无身份认证）")}</p></div></li>`).join("")}</ol>`;
}

export function isValidCancelReason(value) { return typeof value === "string" && value.trim().length > 0 && value.trim().length <= 1000; }
export function sortReviewEvents(events) { return [...events].sort((a, b) => String(a.createdAt).localeCompare(String(b.createdAt))); }

function reasonList(reasons) { return reasons?.length ? `<ul>${reasons.map((item) => `<li>${escapeHtml(reasonText(item))}</li>`).join("")}</ul>` : '<p class="muted">无额外原因。</p>'; }
function reasonSummary(reasons) { return reasons.length ? reasons.slice(0, 2).map(reasonText).join("；") + (reasons.length > 2 ? ` 等 ${reasons.length} 项` : "") : "无额外原因"; }
function statusBadge(value) { return `<span class="badge review-status-${escapeHtml(value)}">${escapeHtml(statusText(value))}</span>`; }
function priorityBadge(value) { return `<span class="badge review-priority-${escapeHtml(value)}">${escapeHtml(priorityText(value))}</span>`; }
function shortId(value) { const text = String(value || "—"); return text.length > 18 ? `${text.slice(0, 10)}…${text.slice(-5)}` : text; }
function displayTime(value) { return escapeHtml(value ? String(value).replace("T", " ") : "—"); }
function options(values, selected, formatter) { return values.map((value) => `<option value="${value}" ${value === selected ? "selected" : ""}>${escapeHtml(formatter(value))}</option>`).join(""); }
function filterSummary(state) { const parts = [state.status && `状态=${statusText(state.status)}`, state.priority && `优先级=${priorityText(state.priority)}`, state.recordId && `记录=${state.recordId}`].filter(Boolean); return escapeHtml(parts.length ? parts.join("；") : "全部任务"); }
