import { api, assetUrl } from "../../api/client.js";
import {
  adaptFormalCase, adaptFormalCaseEvent, adaptFormalCaseList, caseStatusText, evidenceStatusText,
  finalClassSummaryText, formalCaseEventText, formalCaseTypeText, trainingRelevanceText,
} from "../../adapters/formalCase.js";
import { candidateReasonText, defectDecisionText, eligibilityText, recordDecisionText, taskText } from "../../adapters/caseCandidate.js";
import { escapeHtml } from "../../utils/html.js";

const PAGE_SIZE = 20;
let activeController = null;
let renderToken = 0;

export async function renderCases(root, context = {}) {
  activeController?.abort();
  const controller = new AbortController();
  activeController = controller;
  const token = ++renderToken;
  const caseId = context.segments?.[0];
  if (caseId) await renderCaseDetail(root, decodeURIComponent(caseId), controller, token);
  else await renderCaseList(root, context.query || new URLSearchParams(), controller, token);
}

async function renderCaseList(root, query, controller, token) {
  const state = {
    status: query.get("status") || "", caseType: query.get("case_type") || "", materialType: query.get("material_type") || "",
    processType: query.get("process_type") || "", evidenceStatus: query.get("evidence_status") || "",
    trainingRelevance: query.get("training_relevance") || "", finalClass: query.get("final_class") || "",
    recordId: query.get("record_id") || "", candidateId: query.get("candidate_id") || "",
    offset: Math.max(Number(query.get("offset")) || 0, 0), limit: PAGE_SIZE,
  };
  root.innerHTML = `${boundaryNotice()}<section class="panel"><div class="section-heading"><div><h2>正式案例列表</h2><p class="muted">查询长期案例资产及其证据、版本和训练相关性。</p></div><button id="case-refresh" class="secondary" type="button">刷新</button></div>
    <form id="case-filters" class="filter-grid case-filter-grid">
      <select id="case-status"><option value="">全部状态</option>${options(["draft", "published", "archived"], state.status, caseStatusText)}</select>
      <select id="case-type"><option value="">全部案例类型</option>${options(["confirmed_case", "corrected_case", "false_positive_case", "unresolved_case", "rejected_sample", "mixed_case"], state.caseType, formalCaseTypeText)}</select>
      <select id="case-evidence"><option value="">全部证据状态</option>${options(["sufficient", "partial", "insufficient", "unknown"], state.evidenceStatus, evidenceStatusText)}</select>
      <select id="case-relevance"><option value="">全部训练相关性</option>${options(["recommended", "conditional", "not_recommended", "unknown"], state.trainingRelevance, trainingRelevanceText)}</select>
      <input id="case-material" value="${escapeHtml(state.materialType)}" placeholder="material_type" />
      <input id="case-process" value="${escapeHtml(state.processType)}" placeholder="process_type" />
      <input id="case-final-class" value="${escapeHtml(state.finalClass)}" placeholder="final_class" />
      <input id="case-record-id" value="${escapeHtml(state.recordId)}" placeholder="record_id" />
      <input id="case-candidate-id" value="${escapeHtml(state.candidateId)}" placeholder="candidate_id" />
      <button type="submit">查询</button>
    </form><p class="muted">当前筛选：${filterSummary(state)}</p></section>
    <section id="case-list-content" class="panel case-section"><p class="muted">正在加载正式案例……</p></section>`;
  const navigate = (offset = 0) => {
    const params = new URLSearchParams();
    [["status", state.status], ["case_type", state.caseType], ["material_type", state.materialType], ["process_type", state.processType], ["evidence_status", state.evidenceStatus], ["training_relevance", state.trainingRelevance], ["final_class", state.finalClass], ["record_id", state.recordId], ["candidate_id", state.candidateId]].forEach(([key, value]) => { if (value) params.set(key, value); });
    if (offset) params.set("offset", String(offset));
    location.hash = `#/Cases${params.size ? `?${params}` : ""}`;
  };
  root.querySelector("#case-filters").addEventListener("submit", (event) => {
    event.preventDefault();
    state.status = root.querySelector("#case-status").value;
    state.caseType = root.querySelector("#case-type").value;
    state.evidenceStatus = root.querySelector("#case-evidence").value;
    state.trainingRelevance = root.querySelector("#case-relevance").value;
    state.materialType = root.querySelector("#case-material").value.trim();
    state.processType = root.querySelector("#case-process").value.trim();
    state.finalClass = root.querySelector("#case-final-class").value.trim();
    state.recordId = root.querySelector("#case-record-id").value.trim();
    state.candidateId = root.querySelector("#case-candidate-id").value.trim();
    navigate(0);
  });
  root.querySelector("#case-refresh").addEventListener("click", () => loadCaseList(root, state, controller, token, navigate));
  await loadCaseList(root, state, controller, token, navigate);
}

async function loadCaseList(root, state, controller, token, navigate) {
  const content = root.querySelector("#case-list-content");
  content.innerHTML = '<p class="muted">正在加载正式案例……</p>';
  try {
    const result = adaptFormalCaseList(await api.listCases({
      status: state.status, case_type: state.caseType, material_type: state.materialType, process_type: state.processType,
      evidence_status: state.evidenceStatus, training_relevance: state.trainingRelevance, final_class: state.finalClass,
      record_id: state.recordId, candidate_id: state.candidateId, limit: state.limit, offset: state.offset,
    }, controller.signal));
    if (token !== renderToken || controller.signal.aborted || !root.isConnected) return;
    content.innerHTML = renderCaseListContent(result);
    content.querySelector("#case-prev")?.addEventListener("click", () => navigate(Math.max(state.offset - state.limit, 0)));
    content.querySelector("#case-next")?.addEventListener("click", () => navigate(state.offset + state.limit));
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    content.innerHTML = `<h2>正式案例加载失败</h2><p class="error">${escapeHtml(error.message)}</p>`;
  }
}

export function renderCaseListContent(result) {
  const start = result.total ? result.offset + 1 : 0;
  const end = Math.min(result.offset + result.items.length, result.total);
  return `<div class="grid cols-3 case-stats"><div class="metric"><div class="label">筛选结果</div><div class="value">${result.total}</div></div><div class="metric"><div class="label">当前显示</div><div class="value">${result.items.length}</div></div><div class="metric"><div class="label">范围</div><div class="value small-value">${start}–${end}</div></div></div>
    ${result.items.length ? `<div class="table-wrap case-table"><table><thead><tr><th>案例 / 标题</th><th>状态 / 版本</th><th>类型</th><th>材料与工艺</th><th>证据</th><th>训练相关性</th><th>最终类别摘要</th><th>时间</th><th>操作</th></tr></thead><tbody>${result.items.map(renderCaseRow).join("")}</tbody></table></div>` : '<div class="empty-state"><h3>暂无正式案例</h3><p class="muted">当前筛选条件下没有案例。</p></div>'}
    <div class="pagination"><button id="case-prev" class="secondary" type="button" ${result.offset <= 0 ? "disabled" : ""}>上一页</button><span>${start}–${end} / ${result.total}</span><button id="case-next" class="secondary" type="button" ${end >= result.total ? "disabled" : ""}>下一页</button></div>`;
}

function renderCaseRow(item) {
  return `<tr><td><strong title="${escapeHtml(item.caseId)}">${escapeHtml(shortId(item.caseId))}</strong><br>${escapeHtml(item.title || "未命名案例")}</td><td>${caseStatusBadge(item.status)}<br><span class="muted">内容版本 v${item.caseVersion ?? "?"}</span></td><td>${escapeHtml(formalCaseTypeText(item.caseType))}</td><td>${escapeHtml(item.materialType || "未提供")} / ${escapeHtml(item.materialGrade || "未提供")}<br><span class="muted">${escapeHtml(item.processType || "未提供")}</span></td><td>${evidenceBadge(item.evidenceStatus)}</td><td>${relevanceBadge(item.trainingRelevance)}</td><td>${escapeHtml(finalClassSummaryText(item.finalClassSummary))}</td><td>创建：${displayTime(item.createdAt)}<br>更新：${displayTime(item.updatedAt)}<br>发布：${displayTime(item.publishedAt)}</td><td><a class="button secondary" href="#/Cases/${encodeURIComponent(item.caseId)}">查看详情</a></td></tr>`;
}

async function renderCaseDetail(root, caseId, controller, token) {
  root.innerHTML = `${boundaryNotice()}<section class="panel"><p class="muted">正在加载案例详情与审计事件……</p></section>`;
  try {
    const [detailResult, eventsResult] = await Promise.allSettled([api.getCase(caseId, controller.signal), api.getCaseEvents(caseId, controller.signal)]);
    if (detailResult.status === "rejected") throw detailResult.reason;
    if (token !== renderToken || controller.signal.aborted || !root.isConnected) return;
    const formalCase = adaptFormalCase(detailResult.value);
    const events = eventsResult.status === "fulfilled" ? sortCaseEvents(eventsResult.value.map(adaptFormalCaseEvent)) : [];
    root.innerHTML = renderCaseDetailContent(formalCase, events, eventsResult.status === "rejected");
    bindCaseActions(root, formalCase, controller, token);
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    const message = error.status === 404 ? "正式案例不存在或已不可访问。" : error.message;
    root.innerHTML = `${boundaryNotice()}<section class="panel"><h2>案例详情加载失败</h2><p class="error">${escapeHtml(message)}</p><a class="button secondary" href="#/Cases">返回案例列表</a></section>`;
  }
}

export function renderCaseDetailContent(formalCase, events, eventsUnavailable = false) {
  return `${boundaryNotice()}<div class="section-heading review-detail-heading"><div><a class="text-link" href="#/Cases">← 返回案例列表</a><h2>${escapeHtml(formalCase.title || formalCase.caseId)}</h2><p class="muted">${escapeHtml(formalCase.caseId)}</p></div>${caseStatusBadge(formalCase.status)}</div>
    ${renderCaseOverview(formalCase)}${renderCaseActions(formalCase)}
    <section class="panel case-section"><h2>来源追溯</h2>${renderSourceChain(formalCase)}</section>
    <section class="panel case-section"><h2>证据状态与训练相关性</h2><div class="grid cols-2"><article class="case-summary-card"><h3>证据状态</h3>${evidenceBadge(formalCase.evidenceStatus)}<p>${escapeHtml(evidenceGuidance(formalCase.evidenceStatus))}</p></article><article class="case-summary-card"><h3>训练相关性</h3>${relevanceBadge(formalCase.trainingRelevance)}<p>该字段仅用于后续数据准备判断，发布不会把案例转化为训练样本。</p></article></div><div class="grid cols-4 task-eligibility-grid case-task-grid">${["classification", "detection", "segmentation", "anomaly_detection"].map((key) => `<article><h3>${escapeHtml(taskText(key))}</h3><span class="badge eligibility-${escapeHtml(formalCase.taskEligibility[key] || "unknown")}">${escapeHtml(eligibilityText(formalCase.taskEligibility[key] || "unknown"))}</span></article>`).join("")}</div></section>
    <section class="panel case-section"><h2>多缺陷最终类别摘要</h2>${renderFinalClassSummary(formalCase.finalClassSummary)}</section>
    <section class="panel case-section"><h2>原始检测证据摘要（只读）</h2>${renderDefectEvidence(formalCase)}</section>
    <section class="panel case-section"><h2>人工复核结论（只读）</h2>${renderReviewConclusion(formalCase.reviewConclusion)}</section>
    <section class="panel case-section"><h2>质量、风险、可信度与模型摘要</h2>${renderSystemEvidence(formalCase)}</section>
    <section class="panel case-section"><h2>版本与案例审计事件</h2><p><strong>当前内容版本：</strong>v${formalCase.caseVersion ?? "未知"}；<strong>并发行版本：</strong>${formalCase.rowVersion ?? "未知"}</p><p class="muted">当前后端未提供 case_versions 历史快照查询接口；以下事件中的内容版本用于追踪已公开的版本变化。</p>${eventsUnavailable ? '<p class="warning">案例详情已加载，但审计事件暂时读取失败，请稍后刷新。</p>' : ""}${renderCaseEventTimeline(events)}</section>`;
}

function renderCaseOverview(formalCase) {
  const image = formalCase.sourceImageRef ? `<img src="${escapeHtml(assetUrl(formalCase.sourceImageRef))}" alt="正式案例原始图像" />` : '<div class="candidate-image-empty">原始图像不可用</div>';
  return `<section class="panel"><h2>案例信息</h2><div class="candidate-overview"><div class="candidate-image">${image}</div><div class="grid cols-2"><table><tbody><tr><th>案例类型</th><td>${escapeHtml(formalCaseTypeText(formalCase.caseType))}</td></tr><tr><th>内容版本</th><td>v${formalCase.caseVersion ?? "未知"}</td></tr><tr><th>材料类型</th><td>${escapeHtml(formalCase.materialType || "未提供")}</td></tr><tr><th>材料牌号</th><td>${escapeHtml(formalCase.materialGrade || "未提供")}</td></tr><tr><th>工艺类型</th><td>${escapeHtml(formalCase.processType || "未提供")}</td></tr></tbody></table><table><tbody><tr><th>批次</th><td>${escapeHtml(formalCase.batchId || "未提供")}</td></tr><tr><th>设备信息</th><td>${escapeHtml(formalCase.equipmentInfo || "未提供")}</td></tr><tr><th>创建时间</th><td>${displayTime(formalCase.createdAt)}</td></tr><tr><th>更新时间</th><td>${displayTime(formalCase.updatedAt)}</td></tr><tr><th>发布 / 归档</th><td>${displayTime(formalCase.publishedAt)} / ${displayTime(formalCase.archivedAt)}</td></tr></tbody></table></div></div>${renderArtifacts(formalCase.artifactRefs)}</section>`;
}

export function renderCaseActions(formalCase) {
  if (formalCase.status === "draft") {
    const blockers = publishBlockers(formalCase);
    return `<section class="panel case-section case-actions"><h2>案例操作</h2><div class="grid cols-2"><form id="case-metadata-form" class="candidate-action-form case-metadata-form" novalidate><h3>编辑草稿元数据</h3>${metadataInput("case-title", "标题", formalCase.title, 500)}${metadataInput("case-material-type", "材料类型", formalCase.materialType, 256)}${metadataInput("case-material-grade", "材料牌号", formalCase.materialGrade, 256)}${metadataInput("case-process-type", "工艺类型", formalCase.processType, 256)}${metadataInput("case-batch-id", "批次", formalCase.batchId, 256)}<label>设备信息<textarea id="case-equipment-info" rows="3" maxlength="2000">${escapeHtml(formalCase.equipmentInfo || "")}</textarea></label><label>变更说明（必填）<textarea id="case-change-note" rows="2" maxlength="4000" required></textarea></label><button id="update-case" type="submit">保存并生成新内容版本</button></form><div class="case-state-actions"><form id="publish-case-form" class="candidate-action-form" novalidate><h3>发布案例</h3>${blockers.length ? `<p class="warning">发布前需完成：${escapeHtml(blockers.join("；"))}</p>` : '<p class="success-message">当前案例满足前端可见的发布前置条件。</p>'}<label>发布说明（必填）<textarea id="publish-note" rows="3" maxlength="4000" required></textarea></label><button id="publish-case" type="submit" ${blockers.length ? "disabled" : ""}>发布案例</button></form>${archiveForm("归档草稿")}</div></div><p id="case-action-message" aria-live="polite"></p></section>`;
  }
  if (formalCase.status === "published") {
    return `<section class="panel case-section case-actions"><h2>案例操作</h2><p>已发布案例不可直接编辑或退回草稿；本轮只允许归档。</p>${archiveForm("归档已发布案例")}<p id="case-action-message" aria-live="polite"></p></section>`;
  }
  return '<section class="panel case-section case-actions"><h2>案例操作</h2><p>该案例已归档，不可编辑、重新发布或恢复。</p></section>';
}

function bindCaseActions(root, formalCase, controller, token) {
  root.querySelector("#case-metadata-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const changeNote = root.querySelector("#case-change-note").value.trim();
    if (!changeNote) return showActionMessage(root, "error", "请填写变更说明。");
    const changes = collectMetadataChanges(root, formalCase);
    if (!Object.keys(changes).length) return showActionMessage(root, "error", "元数据没有发生变化，不会创建空版本。");
    if (!window.confirm("确认保存元数据并生成新的案例内容版本？")) return;
    await runCaseAction(root, event.submitter || root.querySelector("#update-case"), () => api.updateCase(formalCase.caseId, { ...changes, change_note: changeNote, expected_row_version: formalCase.rowVersion }, controller.signal), formalCase.caseId, controller, token);
  });
  root.querySelector("#publish-case-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const note = root.querySelector("#publish-note").value.trim();
    if (!note) return showActionMessage(root, "error", "请填写发布说明。");
    if (!window.confirm("确认发布该正式案例？发布不代表进入正式训练数据。")) return;
    await runCaseAction(root, event.submitter || root.querySelector("#publish-case"), () => api.publishCase(formalCase.caseId, { publish_note: note, expected_row_version: formalCase.rowVersion }, controller.signal), formalCase.caseId, controller, token);
  });
  root.querySelector("#archive-case-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const reason = root.querySelector("#archive-reason").value.trim();
    if (!reason) return showActionMessage(root, "error", "请填写归档原因。");
    if (!window.confirm("确认归档该正式案例？归档后不可恢复。")) return;
    await runCaseAction(root, event.submitter || root.querySelector("#archive-case"), () => api.archiveCase(formalCase.caseId, { archive_reason: reason, expected_row_version: formalCase.rowVersion }, controller.signal), formalCase.caseId, controller, token);
  });
}

async function runCaseAction(root, button, operation, caseId, controller, token) {
  if (button.disabled) return;
  button.disabled = true;
  showActionMessage(root, "muted", "正在提交……");
  try {
    await operation();
    if (token !== renderToken) return;
    showActionMessage(root, "success", "操作成功，正在读取服务器最新状态……");
    await renderCaseDetail(root, caseId, controller, token);
  } catch (error) {
    if (error.name === "AbortError" || token !== renderToken) return;
    if (error.status === 409) {
      showActionMessage(root, "warning", "案例状态或版本已被其他操作更新，正在刷新最新状态。");
      await renderCaseDetail(root, caseId, controller, token);
      return;
    }
    const message = error.status === 404 ? "正式案例不存在或已不可访问。" : error.status === 422 ? validationMessage(error) : error.message;
    showActionMessage(root, "error", message);
    button.disabled = false;
  }
}

export function collectMetadataChanges(root, formalCase) {
  const fields = [
    ["title", "#case-title", formalCase.title], ["material_type", "#case-material-type", formalCase.materialType],
    ["material_grade", "#case-material-grade", formalCase.materialGrade], ["process_type", "#case-process-type", formalCase.processType],
    ["batch_id", "#case-batch-id", formalCase.batchId], ["equipment_info", "#case-equipment-info", formalCase.equipmentInfo],
  ];
  return Object.fromEntries(fields.map(([key, selector, original]) => [key, root.querySelector(selector).value.trim() || null, original || null]).filter(([, value, original]) => value !== original).map(([key, value]) => [key, value]));
}

export function publishBlockers(formalCase) {
  const blockers = [];
  if (!formalCase.title) blockers.push("填写标题");
  if (!formalCase.materialType) blockers.push("填写材料类型，未知时明确填写 unknown");
  if (formalCase.evidenceStatus === "unknown") blockers.push("证据状态不能为 unknown");
  if (!formalCase.caseType || formalCase.caseType === "unknown") blockers.push("案例类型必须有效");
  return blockers;
}

function renderSourceChain(formalCase) {
  const reasons = Array.isArray(formalCase.candidateSummary.eligibility_reasons) ? formalCase.candidateSummary.eligibility_reasons : [];
  return `<div class="case-source-chain" aria-label="案例来源链"><article><span>1</span><strong>检测记录</strong><code>${escapeHtml(formalCase.recordId)}</code><a href="#/Records">前往识别记录</a></article><div class="source-arrow">→</div><article><span>2</span><strong>人工复核</strong><code>${escapeHtml(formalCase.reviewId)}</code><a href="#/Reviews/${encodeURIComponent(formalCase.reviewId)}">查看复核详情</a></article><div class="source-arrow">→</div><article><span>3</span><strong>案例候选</strong><code>${escapeHtml(formalCase.candidateId)}</code><a href="#/CaseCandidates/${encodeURIComponent(formalCase.candidateId)}">查看候选详情</a></article><div class="source-arrow">→</div><article><span>4</span><strong>正式案例</strong><code>${escapeHtml(formalCase.caseId)}</code><em>当前资产</em></article></div><div class="grid cols-2 case-source-summary"><div><h3>候选审核摘要</h3><p>候选类型：${escapeHtml(formalCaseTypeText(formalCase.candidateSummary.candidate_type))}</p><p>创建时状态：${escapeHtml(formalCase.candidateSummary.candidate_status_at_creation || "未知")}</p><p>候选训练适用性：${escapeHtml(eligibilityText(formalCase.candidateSummary.training_eligibility || "unknown"))}</p><p>类别校验：${escapeHtml(formalCase.candidateSummary.class_validation_status || "未知")}</p><p>审批说明：${escapeHtml(formalCase.candidateSummary.approval_note || "未提供")}</p>${reasons.length ? `<ul>${reasons.map((reason) => `<li>${escapeHtml(candidateReasonText(reason))}<span class="muted">（${escapeHtml(reason)}）</span></li>`).join("")}</ul>` : '<p class="muted">候选未记录额外适用性原因。</p>'}</div><div><h3>来源不可变说明</h3><p>案例编辑不会修改 record、review、candidate，也不会覆盖原始检测证据或人工结论。</p></div></div>`;
}

function renderFinalClassSummary(summary) {
  const instances = Array.isArray(summary.instances) ? summary.instances : [];
  return `<div class="grid cols-4 case-count-grid"><div class="metric"><div class="label">确认类别</div><div class="value small-value">${classCounts(summary.confirmed_classes)}</div></div><div class="metric"><div class="label">修正类别</div><div class="value small-value">${classCounts(summary.corrected_classes)}</div></div><div class="metric"><div class="label">误检数量</div><div class="value">${Number(summary.false_positive_count) || 0}</div></div><div class="metric"><div class="label">未决数量</div><div class="value">${Number(summary.unresolved_count) || 0}</div></div></div><p><strong>类别校验状态：</strong>${escapeHtml(summary.class_validation_status || "未知")}</p><p><strong>规范化修正类别：</strong>${classCounts(summary.normalized_corrected_classes)}</p>${instances.length ? `<div class="table-wrap case-table"><table><thead><tr><th>缺陷</th><th>原类别</th><th>人工决定</th><th>修正原文</th><th>规范类别</th><th>有效最终类别</th><th>说明</th></tr></thead><tbody>${instances.map((item) => `<tr><td>${escapeHtml(item.defect_id || "—")}</td><td>${escapeHtml(item.original_class || "—")}</td><td>${escapeHtml(defectDecisionText(item.decision))}</td><td>${escapeHtml(item.raw_final_class || "—")}</td><td>${escapeHtml(item.normalized_class || "—")}</td><td>${escapeHtml(item.effective_final_class || "—")}</td><td>${escapeHtml(item.note || "—")}</td></tr>`).join("")}</tbody></table></div>` : '<p class="muted">没有逐缺陷最终类别条目。</p>'}`;
}

function renderDefectEvidence(formalCase) {
  const defects = Array.isArray(formalCase.defectSummary.instances) ? formalCase.defectSummary.instances : [];
  const geometries = new Map((Array.isArray(formalCase.geometrySummary.instances) ? formalCase.geometrySummary.instances : []).map((item) => [item.defect_id, item]));
  if (!defects.length) return '<p class="muted">原始检测摘要中没有缺陷实例。</p>';
  return `<div class="table-wrap case-table"><table><thead><tr><th>缺陷</th><th>原类别</th><th>置信度</th><th>bbox</th><th>mask</th><th>几何摘要</th></tr></thead><tbody>${defects.map((item) => `<tr><td>${escapeHtml(item.defect_id || "—")}</td><td>${escapeHtml(item.original_class || "—")}</td><td>${item.confidence == null ? "—" : escapeHtml(item.confidence)}</td><td>${escapeHtml(formatObject(item.bbox_xyxy))}</td><td>${item.mask_reference ? "可追溯" : "不可用"}</td><td>${escapeHtml(formatObject(geometries.get(item.defect_id)))}</td></tr>`).join("")}</tbody></table></div><p class="muted">几何结果按 ${escapeHtml(formalCase.geometrySummary.measurement_basis || "unknown")} 尺度表达，不推导未经支持的物理尺寸。</p>`;
}

function renderReviewConclusion(value) {
  const reviews = Array.isArray(value.defect_reviews) ? value.defect_reviews : [];
  return `<p><strong>记录级结论：</strong>${escapeHtml(recordDecisionText(value.record_decision))}</p><p><strong>总体说明：</strong>${escapeHtml(value.overall_note || "未提供")}</p><p><strong>复核时间：</strong>${displayTime(value.reviewed_at)}</p>${reviews.length ? `<div class="table-wrap case-table"><table><thead><tr><th>缺陷</th><th>原类别</th><th>人工决定</th><th>最终类别</th><th>说明</th></tr></thead><tbody>${reviews.map((item) => `<tr><td>${escapeHtml(item.defect_id || "—")}</td><td>${escapeHtml(item.original_class || "—")}</td><td>${escapeHtml(defectDecisionText(item.decision))}</td><td>${escapeHtml(item.final_class || "—")}</td><td>${escapeHtml(item.note || "—")}</td></tr>`).join("")}</tbody></table></div>` : '<p class="muted">该复核结论没有逐缺陷条目。</p>'}`;
}

function renderSystemEvidence(formalCase) {
  const detection = formalCase.modelSummary.detection || {};
  return `<div class="grid cols-2 case-system-grid"><article><h3>质量</h3><p>状态：${escapeHtml(formalCase.qualitySummary.status || "未知")}</p><p>评分：${escapeHtml(formalCase.qualitySummary.score ?? "未提供")}</p><p>建议：${escapeHtml(formalCase.qualitySummary.recommendation || "未提供")}</p></article><article><h3>风险</h3><p>等级：${escapeHtml(formalCase.riskSummary.level || "未评估")}</p><p>分数：${escapeHtml(formalCase.riskSummary.score ?? "未提供")}</p><p>该摘要不作为企业最终接收或拒收依据。</p></article><article><h3>可信度</h3><p>状态：${escapeHtml(formalCase.confidenceSummary.status || "未知")}</p><p>决策：${escapeHtml(formalCase.confidenceSummary.decision || "未提供")}</p><p>评分：${escapeHtml(formalCase.confidenceSummary.system_score ?? "未提供")}</p></article><article><h3>检测模型</h3><p>${escapeHtml(detection.model_name || detection.model_id || "未提供")}</p><p>版本：${escapeHtml(detection.model_version || "缺失")}</p><p>执行状态：${escapeHtml(detection.status || "未知")}</p></article></div>`;
}

export function renderCaseEventTimeline(events) {
  if (!events.length) return '<p class="muted">暂无案例审计事件。</p>';
  return `<ol class="audit-timeline">${events.map((event) => `<li><div class="timeline-marker"></div><div><strong>${escapeHtml(formalCaseEventText(event.type))}</strong><span class="muted">${displayTime(event.createdAt)}</span><p>${event.fromStatus ? escapeHtml(caseStatusText(event.fromStatus)) : "初始"} → ${event.toStatus ? escapeHtml(caseStatusText(event.toStatus)) : "未指定"}；内容版本 v${event.caseVersion ?? "未知"}</p><p>${escapeHtml(caseEventPayloadSummary(event.payload))}</p><p class="muted">操作人：${escapeHtml(event.actorId || "未记录（当前无身份认证）")}</p></div></li>`).join("")}</ol>`;
}

export function sortCaseEvents(events) { return [...events].sort((a, b) => String(a.createdAt).localeCompare(String(b.createdAt))); }

function renderArtifacts(artifacts) { const entries = Object.entries(artifacts); return entries.length ? `<div class="toolbar case-artifacts"><strong>公开附件：</strong>${entries.map(([key, url]) => `<a class="text-link" href="${escapeHtml(assetUrl(url))}" target="_blank" rel="noreferrer">${escapeHtml(artifactText(key))}</a>`).join("")}</div>` : '<p class="muted">没有可公开访问的附件引用。</p>'; }
function archiveForm(title) { return `<form id="archive-case-form" class="candidate-action-form" novalidate><h3>${escapeHtml(title)}</h3><label>归档原因（必填）<textarea id="archive-reason" rows="3" maxlength="4000" required></textarea></label><button id="archive-case" class="danger-outline" type="submit">归档案例</button></form>`; }
function metadataInput(id, label, value, maxLength) { return `<label>${escapeHtml(label)}<input id="${id}" value="${escapeHtml(value || "")}" maxlength="${maxLength}" /></label>`; }
function boundaryNotice() { return '<div class="case-boundary" role="note"><strong>正式案例是经过人工复核和候选审核后形成的长期知识资产，但不等同于正式训练数据。</strong></div>'; }
function caseStatusBadge(value) { return `<span class="badge case-status-${escapeHtml(value)}">${escapeHtml(caseStatusText(value))}</span>`; }
function evidenceBadge(value) { return `<span class="badge evidence-${escapeHtml(value)}">${escapeHtml(evidenceStatusText(value))}</span>`; }
function relevanceBadge(value) { return `<span class="badge relevance-${escapeHtml(value)}">${escapeHtml(trainingRelevanceText(value))}</span>`; }
function evidenceGuidance(value) { return ({ sufficient: "当前来源证据完整，可作为长期案例知识资产。", partial: "部分证据仍有限制，使用时应结合具体缺口。", insufficient: "证据不足，应避免把该案例作为确定训练依据。", unknown: "证据状态尚无法可靠评估。" })[value] || "证据状态尚无法可靠评估。"; }
function classCounts(value) { const entries = Object.entries(value || {}); return entries.length ? entries.map(([key, count]) => `${escapeHtml(key)} × ${escapeHtml(count)}`).join("；") : "无"; }
function formatObject(value) { if (value == null) return "—"; if (Array.isArray(value)) return value.join(", "); if (typeof value === "object") return Object.entries(value).filter(([key]) => key !== "defect_id").map(([key, item]) => `${key}: ${Array.isArray(item) ? item.join(", ") : item}`).join("；") || "—"; return String(value); }
function caseEventPayloadSummary(payload) { const parts = []; if (payload.changed_fields?.length) parts.push(`更新字段：${payload.changed_fields.join("、")}`); if (payload.change_note) parts.push(`变更说明：${payload.change_note}`); if (payload.publish_note) parts.push(`发布说明：${payload.publish_note}`); if (payload.archive_reason) parts.push(`归档原因：${payload.archive_reason}`); if (payload.evidence_status) parts.push(`证据状态：${evidenceStatusText(payload.evidence_status)}`); if (payload.training_relevance) parts.push(`训练相关性：${trainingRelevanceText(payload.training_relevance)}`); return parts.length ? parts.join("；") : "无附加摘要"; }
function artifactText(key) { return ({ original_image: "原始图像", result_overlay: "检测叠加图", segmentation_mask: "分割掩码", visualization_heatmap: "可视化热图", anomaly_heatmap: "异常热图", html_report: "HTML报告", pdf_report: "PDF报告" })[key] || key; }
function displayTime(value) { return escapeHtml(value ? String(value).replace("T", " ") : "—"); }
function shortId(value) { const text = String(value || "—"); return text.length > 18 ? `${text.slice(0, 10)}…${text.slice(-5)}` : text; }
function options(values, selected, formatter) { return values.map((value) => `<option value="${value}" ${value === selected ? "selected" : ""}>${escapeHtml(formatter(value))}</option>`).join(""); }
function filterSummary(state) { const parts = [state.status && `状态=${caseStatusText(state.status)}`, state.caseType && `类型=${formalCaseTypeText(state.caseType)}`, state.materialType && `材料=${state.materialType}`, state.processType && `工艺=${state.processType}`, state.evidenceStatus && `证据=${evidenceStatusText(state.evidenceStatus)}`, state.trainingRelevance && `训练相关性=${trainingRelevanceText(state.trainingRelevance)}`, state.finalClass && `类别=${state.finalClass}`, state.recordId && `记录=${state.recordId}`, state.candidateId && `候选=${state.candidateId}`].filter(Boolean); return escapeHtml(parts.length ? parts.join("；") : "全部案例"); }
function validationMessage(error) { const details = Array.isArray(error.data?.details) ? error.data.details.map((item) => item.msg).filter(Boolean) : []; return details.length ? `请求参数不合法：${details.join("；")}` : error.message || "请求参数不合法。"; }
function showActionMessage(root, className, message) { const target = root.querySelector("#case-action-message"); if (target) { target.className = className; target.textContent = message; } }
