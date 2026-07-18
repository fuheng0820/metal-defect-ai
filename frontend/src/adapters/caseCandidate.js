const STATUS_TEXT = { pending_review: "待审批", approved: "已审批", rejected: "已拒绝", archived: "已归档" };
const TYPE_TEXT = {
  confirmed_case: "确认案例", corrected_case: "修正案例", false_positive_case: "误检案例",
  unresolved_case: "未决案例", rejected_sample: "不适用样本", mixed_case: "混合案例",
};
const ELIGIBILITY_TEXT = {
  eligible: "可用", conditionally_eligible: "有条件可用", conditional: "有条件可用",
  not_eligible: "不可用", unknown: "未知",
};
const TASK_TEXT = { classification: "分类", detection: "检测", segmentation: "分割", anomaly_detection: "异常检测" };
const CLASS_STATUS_TEXT = { validated: "已校验", unvalidated: "未校验", unknown: "未知", invalid: "无效" };
const DECISION_TEXT = { confirmed: "确认原类别", corrected: "人工修正", false_positive: "人工判定为误检", unresolved: "暂无法确认" };
const RECORD_DECISION_TEXT = { confirmed: "确认原模型结论", corrected: "人工修正结论", unresolved: "暂无法确认", rejected: "当前样本或证据不适合形成明确结论" };
const REASON_TEXT = {
  REVIEW_REJECTED_SAMPLE: "复核认定当前样本不适合形成明确结论",
  UNRESOLVED_REVIEW_CONCLUSION: "人工复核结论仍有未决项",
  ORIGINAL_IMAGE_MISSING: "原始图像不可用",
  DEFECT_REFERENCE_UNTRACEABLE: "人工结论与原始缺陷无法可靠对应",
  FINAL_CLASS_INCOMPLETE: "最终类别信息不完整",
  SOURCE_DATA_SEVERE_QUALITY_OR_PROCESSING_ERROR: "源数据存在严重质量或处理错误",
  CLASS_UNVALIDATED: "自由文本修正类别尚未校验",
  DETECTION_ANNOTATION_NOT_REVIEWED: "检测框标注尚未人工复核",
  LEGACY_DEFECT_REFERENCE: "使用历史兼容缺陷引用",
  SOURCE_MODEL_VERSION_MISSING: "源模型版本缺失",
  FALSE_POSITIVE_REQUIRES_NEGATIVE_SAMPLE_REVIEW: "误检案例仍需负样本专项审核",
  DETECTION_BBOX_MISSING: "检测框信息不完整",
  SEGMENTATION_MASK_UNAVAILABLE: "分割掩码不可用",
};

export function adaptCaseCandidate(value = {}) {
  const prediction = object(value.original_prediction);
  const conclusion = object(value.review_conclusion);
  const classSummary = object(value.class_summary);
  return {
    candidateId: text(value.candidate_id), recordId: text(value.record_id), reviewId: text(value.review_id),
    status: text(value.status) || "unknown", candidateType: text(value.candidate_type) || "unknown",
    materialType: text(value.material_type), processType: text(value.process_type), sourceModelId: text(value.source_model_id),
    sourceModelVersion: text(value.source_model_version), imageId: text(value.image_id), imageUrl: safeUrl(value.image_url),
    originalPrediction: {
      schemaVersion: text(prediction.schema_version), resultStatus: text(prediction.result_status), riskLevel: text(prediction.risk_level),
      confidenceStatus: text(prediction.confidence_status), confidenceDecision: text(prediction.confidence_decision), qualityStatus: text(prediction.quality_status),
      model: object(prediction.model), defects: Array.isArray(prediction.defects) ? prediction.defects.map((item) => ({
        defectId: text(item.defect_id), className: text(item.class_name), confidence: finiteNumber(item.confidence),
        bbox: item.bbox_xyxy ?? null, maskReferenceStatus: text(item.mask_reference_status), geometry: object(item.geometry),
      })) : [],
    },
    reviewConclusion: {
      schemaVersion: text(conclusion.schema_version), recordDecision: text(conclusion.record_decision), overallNote: text(conclusion.overall_note),
      reviewedAt: text(conclusion.reviewed_at), provisional: conclusion.provisional === true,
      defectReviews: Array.isArray(conclusion.defect_reviews) ? conclusion.defect_reviews.map((item) => ({
        defectId: text(item.defect_id), originalClass: text(item.original_class), decision: text(item.decision),
        finalClass: text(item.final_class), note: text(item.note),
      })) : [],
    },
    trainingEligibility: text(value.training_eligibility) || "unknown", taskEligibility: object(value.task_eligibility),
    eligibilityReasons: stringList(value.eligibility_reasons),
    classSummary: {
      originalClasses: object(classSummary.original_classes), finalClasses: object(classSummary.final_classes),
      falsePositiveCount: nonNegativeInteger(classSummary.false_positive_count), unresolvedCount: nonNegativeInteger(classSummary.unresolved_count),
      entries: Array.isArray(classSummary.entries) ? classSummary.entries.map((item) => ({
        defectId: text(item.defect_id), originalClass: text(item.original_class), rawFinalClass: text(item.raw_final_class),
        normalizedClass: text(item.normalized_class), validationStatus: text(item.class_validation_status) || "unknown",
      })) : [],
    },
    normalizedClass: text(value.normalized_class), normalizedClasses: value.normalized_classes == null ? null : object(value.normalized_classes),
    classValidationStatus: text(value.class_validation_status) || "unknown", classValidationMessage: text(value.class_validation_message),
    approvalNote: text(value.approval_note), rejectionReason: text(value.rejection_reason), archiveNote: text(value.archive_note),
    createdAt: text(value.created_at), updatedAt: text(value.updated_at), approvedAt: text(value.approved_at),
    rejectedAt: text(value.rejected_at), archivedAt: text(value.archived_at), rowVersion: positiveInteger(value.row_version),
  };
}

export function adaptCaseCandidateList(value = {}) {
  return { items: Array.isArray(value.items) ? value.items.map(adaptCaseCandidate) : [], total: nonNegativeInteger(value.total), limit: positiveInteger(value.limit) || 20, offset: nonNegativeInteger(value.offset) };
}

export function adaptCaseCandidateEvent(value = {}) {
  return { eventId: text(value.event_id), type: text(value.event_type) || "UNKNOWN", fromStatus: text(value.from_status), toStatus: text(value.to_status), actorId: text(value.actor_id), payload: object(value.payload), createdAt: text(value.created_at) };
}

export const candidateStatusText = (value) => STATUS_TEXT[value] || "未知状态";
export const candidateTypeText = (value) => TYPE_TEXT[value] || "未知类型";
export const eligibilityText = (value) => ELIGIBILITY_TEXT[value] || "未知";
export const taskText = (value) => TASK_TEXT[value] || value || "未知任务";
export const classStatusText = (value) => CLASS_STATUS_TEXT[value] || "未知";
export const candidateReasonText = (value) => REASON_TEXT[value] || `未识别的评估原因（${value || "UNKNOWN"}）`;
export const defectDecisionText = (value) => DECISION_TEXT[value] || "未提供";
export const recordDecisionText = (value) => RECORD_DECISION_TEXT[value] || "未提供";

function text(value) { return typeof value === "string" && value.trim() ? value.trim() : null; }
function object(value) { return value && typeof value === "object" && !Array.isArray(value) ? value : {}; }
function stringList(value) { return Array.isArray(value) ? value.filter((item) => typeof item === "string" && item.trim()) : []; }
function nonNegativeInteger(value) { const number = Number(value); return Number.isInteger(number) && number >= 0 ? number : 0; }
function positiveInteger(value) { const number = Number(value); return Number.isInteger(number) && number > 0 ? number : null; }
function finiteNumber(value) { const number = Number(value); return Number.isFinite(number) ? number : null; }
function safeUrl(value) { const result = text(value); return result && (/^https?:\/\//.test(result) || result.startsWith("/storage/")) ? result : null; }
