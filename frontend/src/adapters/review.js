const STATUS_TEXT = { pending: "待复核", in_review: "复核中", completed: "已完成", cancelled: "已取消" };
const PRIORITY_TEXT = { low: "低", medium: "中", high: "高", urgent: "紧急" };
const SOURCE_TEXT = { confidence: "可信度规则", risk: "风险规则", manual: "人工创建", combined: "多信号联合触发" };
const OUTCOME_TEXT = {
  confirmed: "确认原模型结论",
  corrected: "人工修正结论",
  unresolved: "暂无法确认",
  rejected: "当前样本或证据不适合形成明确结论",
};
const REASON_TEXT = {
  QUALITY_WARNING: "输入图像存在质量警告",
  QUALITY_REJECTED: "输入图像未满足最低分析要求",
  LOW_DETECTION_CONFIDENCE: "部分缺陷框的模型输出置信度较低",
  SEVERE_LOW_CONFIDENCE: "存在严重低置信度检测结果",
  CONFIDENCE_MISSING: "部分检测结果缺少模型置信度",
  DETECTION_NOT_EXECUTED: "检测模型本次未执行",
  DETECTION_FAILED: "检测模型执行失败",
  SEGMENTATION_PROVISIONAL: "分割结果属于跨数据集辅助证据",
  SEGMENTATION_UNAVAILABLE: "分割证据不可用",
  RISK_REVIEW_REQUIRED: "风险规则建议人工复核",
  HIGH_RISK_RESULT: "当前风险等级较高",
  ANOMALY_EVIDENCE_UNAVAILABLE: "异常检测证据当前不可用",
  CONFIDENCE_AUTOMATION_BLOCKED: "当前证据不足，无法继续自动处理",
  REVIEW_PRIORITY_DEFAULTED: "原结果未提供复核优先级，系统使用默认优先级",
  REVIEW_TRIGGER_SOURCE_INCOMPLETE: "复核来源证据不完整，已按联合触发处理",
};

export function adaptReviewTask(value = {}) {
  return {
    reviewId: text(value.review_id), recordId: text(value.record_id), status: text(value.status) || "unknown",
    priority: text(value.priority) || "unknown", source: text(value.source) || "unknown",
    reasons: stringList(value.reasons), assignedTo: text(value.assigned_to), createdAt: text(value.created_at),
    updatedAt: text(value.updated_at), startedAt: text(value.started_at), completedAt: text(value.completed_at),
    outcome: text(value.outcome), finalLabel: text(value.final_label), legacyFinalLabel: text(value.legacy_final_label ?? value.final_label), reviewNote: text(value.review_note),
    conclusion: adaptReviewConclusion(value.conclusion), cancelReason: text(value.cancel_reason), warnings: stringList(value.warnings),
    rowVersion: positiveInteger(value.row_version),
  };
}

export function adaptReviewList(value = {}) {
  return {
    items: Array.isArray(value.items) ? value.items.map(adaptReviewTask) : [],
    total: nonNegativeInteger(value.total), limit: positiveInteger(value.limit) || 20, offset: nonNegativeInteger(value.offset),
  };
}

export function adaptReviewEvent(value = {}) {
  return {
    eventId: text(value.event_id), type: text(value.event_type) || "UNKNOWN", fromStatus: text(value.from_status),
    toStatus: text(value.to_status), actorId: text(value.actor_id), createdAt: text(value.created_at),
    payload: value.payload && typeof value.payload === "object" && !Array.isArray(value.payload) ? value.payload : {},
  };
}

export function statusText(value) { return STATUS_TEXT[value] || "未知状态"; }
export function priorityText(value) { return PRIORITY_TEXT[value] || "未指定"; }
export function sourceText(value) { return SOURCE_TEXT[value] || "来源未知"; }
export function outcomeText(value) { return OUTCOME_TEXT[value] || "未提供"; }
export function reasonCodeText(code) { return REASON_TEXT[code] || `未识别的评估原因（${code || "UNKNOWN"}）`; }
export function reasonText(value) {
  if (value && typeof value === "object") return text(value.message) || reasonCodeText(text(value.code));
  return reasonCodeText(text(value));
}

export function eventPayloadSummary(payload = {}) {
  const parts = [];
  if (payload.automatic === true) parts.push("自动路由创建");
  if (payload.trigger_source) parts.push(`来源：${sourceText(payload.trigger_source)}`);
  if (Array.isArray(payload.trigger_reasons) && payload.trigger_reasons.length) parts.push(`原因：${payload.trigger_reasons.map(reasonCodeText).join("；")}`);
  if (payload.priority) parts.push(`优先级：${priorityText(payload.priority)}`);
  if (payload.record_decision || payload.outcome) parts.push(`结论：${outcomeText(payload.record_decision || payload.outcome)}`);
  if (Number.isInteger(payload.defect_review_count)) parts.push(`逐缺陷结论：${payload.defect_review_count} 条`);
  if (payload.final_label) parts.push("包含人工修正标签");
  if (payload.overall_note || payload.review_note) parts.push("包含复核说明");
  if (payload.cancel_reason) parts.push(`取消原因：${payload.cancel_reason}`);
  return parts.length ? parts.join("；") : "无附加摘要";
}

export function adaptReviewConclusion(value) {
  if (!value || typeof value !== "object") return null;
  return {
    schemaVersion: text(value.schema_version), recordDecision: text(value.record_decision),
    defectReviews: Array.isArray(value.defect_reviews) ? value.defect_reviews.map((item) => ({
      defectId: text(item.defect_id), decision: text(item.decision), originalClass: text(item.original_class),
      finalClass: text(item.final_class), note: text(item.note),
    })) : [],
    overallNote: text(value.overall_note), reviewedAt: text(value.reviewed_at), provisional: value.provisional === true,
    warnings: stringList(value.warnings),
  };
}

export function defectDecisionText(value, finalClass = null) {
  return ({
    confirmed: "确认原类别",
    corrected: finalClass ? `修正为：${finalClass}` : "人工修正类别",
    false_positive: "人工判定为误检",
    unresolved: "暂无法确认",
  })[value] || "未提供";
}

function text(value) { return typeof value === "string" && value.trim() ? value.trim() : null; }
function stringList(value) { return Array.isArray(value) ? value.filter((item) => typeof item === "string" && item.trim()) : []; }
function nonNegativeInteger(value) { const number = Number(value); return Number.isInteger(number) && number >= 0 ? number : 0; }
function positiveInteger(value) { const number = Number(value); return Number.isInteger(number) && number > 0 ? number : null; }
