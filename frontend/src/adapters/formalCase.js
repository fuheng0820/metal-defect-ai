const STATUS_TEXT = { draft: "案例草稿", published: "已发布案例", archived: "已归档案例" };
const TYPE_TEXT = {
  confirmed_case: "确认案例", corrected_case: "修正案例", false_positive_case: "误检案例",
  unresolved_case: "未决案例", rejected_sample: "不适用样本", mixed_case: "混合案例",
};
const EVIDENCE_TEXT = { sufficient: "证据充分", partial: "证据部分完整", insufficient: "证据不足", unknown: "证据状态未知" };
const RELEVANCE_TEXT = { recommended: "建议用于后续数据准备", conditional: "有条件用于后续数据准备", not_recommended: "不建议用于训练准备", unknown: "训练相关性未知" };
const EVENT_TEXT = { CASE_CREATED: "创建正式案例", CASE_UPDATED: "更新案例内容", CASE_PUBLISHED: "发布案例", CASE_ARCHIVED: "归档案例" };

export function adaptFormalCase(value = {}) {
  return {
    caseId: text(value.case_id), candidateId: text(value.candidate_id), recordId: text(value.record_id), reviewId: text(value.review_id),
    caseVersion: positiveInteger(value.case_version), rowVersion: positiveInteger(value.row_version), status: text(value.status) || "unknown",
    caseType: text(value.case_type) || "unknown", title: text(value.title), materialType: text(value.material_type),
    materialGrade: text(value.material_grade), processType: text(value.process_type), batchId: text(value.batch_id), equipmentInfo: text(value.equipment_info),
    finalClassSummary: object(value.final_class_summary), defectSummary: object(value.defect_summary), geometrySummary: object(value.geometry_summary),
    qualitySummary: object(value.quality_summary), riskSummary: object(value.risk_summary), confidenceSummary: object(value.confidence_summary),
    modelSummary: object(value.model_summary), sourceImageRef: safeUrl(value.source_image_ref), artifactRefs: safeUrlObject(value.artifact_refs),
    reviewConclusion: object(value.review_conclusion), candidateSummary: object(value.candidate_summary), taskEligibility: object(value.task_eligibility),
    evidenceStatus: text(value.evidence_status) || "unknown", trainingRelevance: text(value.training_relevance) || "unknown",
    createdAt: text(value.created_at), updatedAt: text(value.updated_at), publishedAt: text(value.published_at), archivedAt: text(value.archived_at),
  };
}

export function adaptFormalCaseList(value = {}) {
  return { items: Array.isArray(value.items) ? value.items.map(adaptFormalCase) : [], total: nonNegativeInteger(value.total), limit: positiveInteger(value.limit) || 20, offset: nonNegativeInteger(value.offset) };
}

export function adaptFormalCaseEvent(value = {}) {
  return {
    eventId: text(value.event_id), caseId: text(value.case_id), type: text(value.event_type) || "UNKNOWN",
    fromStatus: text(value.from_status), toStatus: text(value.to_status), caseVersion: positiveInteger(value.case_version),
    actorId: text(value.actor_id), payload: object(value.payload), createdAt: text(value.created_at),
  };
}

export const caseStatusText = (value) => STATUS_TEXT[value] || "未知状态";
export const formalCaseTypeText = (value) => TYPE_TEXT[value] || "未知类型";
export const evidenceStatusText = (value) => EVIDENCE_TEXT[value] || "证据状态未知";
export const trainingRelevanceText = (value) => RELEVANCE_TEXT[value] || "训练相关性未知";
export const formalCaseEventText = (value) => EVENT_TEXT[value] || value || "未知事件";

export function finalClassSummaryText(summary = {}) {
  const preferred = object(summary.normalized_corrected_classes);
  const corrected = Object.keys(preferred).length ? preferred : object(summary.corrected_classes);
  const confirmed = object(summary.confirmed_classes);
  const parts = [...counts(confirmed), ...counts(corrected)];
  const falsePositive = nonNegativeInteger(summary.false_positive_count);
  const unresolved = nonNegativeInteger(summary.unresolved_count);
  if (falsePositive) parts.push(`误检 × ${falsePositive}`);
  if (unresolved) parts.push(`未决 × ${unresolved}`);
  return parts.join("；") || "无确定类别";
}

function counts(value) { return Object.entries(value).map(([key, count]) => `${key} × ${count}`); }
function text(value) { return typeof value === "string" && value.trim() ? value.trim() : null; }
function object(value) { return value && typeof value === "object" && !Array.isArray(value) ? value : {}; }
function nonNegativeInteger(value) { const number = Number(value); return Number.isInteger(number) && number >= 0 ? number : 0; }
function positiveInteger(value) { const number = Number(value); return Number.isInteger(number) && number > 0 ? number : null; }
function safeUrl(value) { const result = text(value); return result && (/^https?:\/\//.test(result) || result.startsWith("/storage/")) ? result : null; }
function safeUrlObject(value) { return Object.fromEntries(Object.entries(object(value)).map(([key, item]) => [key, safeUrl(item)]).filter(([, item]) => item)); }
