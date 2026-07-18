const KNOWN_STATUSES = new Set(["pass", "warning", "reject", "unavailable", "failed"]);

export function adaptImageQualityAssessment(value) {
  if (!value || typeof value !== "object") return unavailableAssessment();
  const metrics = object(value.metrics);
  const extensions = object(value.extensions);
  const thresholds = object(value.thresholds);
  const issues = Array.isArray(value.issues) ? value.issues.map(adaptIssue) : [];
  const status = text(value.status) || "unknown";
  return {
    available: true,
    schemaVersion: text(value.schema_version),
    status: KNOWN_STATUSES.has(status) ? status : "unknown",
    decision: text(value.decision) || "unknown",
    provisional: value.provisional !== false,
    profile: text(extensions.threshold_profile || thresholds.profile),
    evaluatorVersion: text(value.evaluator_version),
    configVersion: text(thresholds.config_version),
    evaluatedAt: text(value.evaluated_at),
    metrics: Object.fromEntries(Object.entries(metrics).map(([key, item]) => [key, finiteOrValue(item)])),
    thresholds,
    issues,
    recommendedActions: stringList(value.recommended_actions),
    acquisitionWarnings: stringList(value.acquisition_warnings),
    gateMode: text(extensions.enforcement_mode || extensions.configured_gate_mode),
    enforcementScope: text(extensions.enforcement_scope),
    enforcementApplied: extensions.enforcement_applied === true,
    inferenceBlocked: extensions.inference_blocked === true,
    blockRecommended: extensions.block_recommended === true,
    enforcementReason: text(extensions.enforcement_reason),
    warningCodes: stringList(extensions.shadow_warning_codes),
  };
}

export function adaptImageQualityBlockedResponse(value, httpStatus = null) {
  const payload = object(value);
  const data = object(payload.data);
  const quality = adaptImageQualityAssessment(payload.quality || data.quality);
  const rawIssues = payload.blocking_issues || data.blocking_issues;
  return {
    blocked: payload.error_code === "IMAGE_QUALITY_BLOCKED" || data.error_code === "IMAGE_QUALITY_BLOCKED",
    errorCode: text(payload.error_code || data.error_code),
    message: text(payload.message) || "图像不满足模型安全输入要求，检测未执行。",
    quality,
    blockingIssues: Array.isArray(rawIssues) ? rawIssues.map(adaptIssue) : [],
    recommendedActions: stringList(payload.recommended_actions || data.recommended_actions),
    requestId: text(payload.request_id || data.request_id),
    provisional: (payload.provisional ?? data.provisional) !== false,
    enforcementScope: text(payload.enforcement_scope || data.enforcement_scope),
    httpStatus: Number.isFinite(Number(httpStatus)) ? Number(httpStatus) : null,
    modelExecuted: false,
  };
}

export function qualityPresentationState(quality) {
  if (!quality?.available) return "legacy-only";
  if (quality.inferenceBlocked) return "technical-blocked";
  if (quality.status === "failed") return "failed";
  if (quality.status === "unavailable") return "unavailable";
  if (quality.status === "reject" && quality.enforcementReason === "PROVISIONAL_QUALITY_THRESHOLD_NOT_ENFORCED") return "provisional-reject";
  return KNOWN_STATUSES.has(quality.status) ? quality.status : "unknown";
}

export function qualityStateText(quality) {
  return ({
    pass: "图像满足当前技术输入要求",
    warning: "图像存在质量风险，但当前允许继续检测",
    "technical-blocked": "图像不满足模型安全输入要求，检测未执行",
    "provisional-reject": "经验阈值建议复核，但当前 technical-only 策略未阻断检测",
    unavailable: "图像质量评估暂不可用，不能视为通过",
    failed: "图像质量评估失败，不能视为通过",
    reject: "后端返回质量拒绝建议；当前执行信息未完整提供",
    "legacy-only": "该记录生成于图像质量门控 V1 接入前，仅提供旧版质量信息。",
    unknown: "图像质量状态未知，不能视为通过",
  })[qualityPresentationState(quality)];
}

function adaptIssue(item) {
  const value = object(item);
  return {
    code: text(value.code) || "UNKNOWN_ISSUE",
    severity: text(value.severity) || "unknown",
    metric: text(value.metric),
    observedValue: value.observed_value ?? null,
    threshold: value.threshold ?? null,
    operator: text(value.operator),
    message: text(value.message),
    blocking: value.blocking === true,
    recommendedAction: text(value.recommended_action),
  };
}

function unavailableAssessment() {
  return {
    available: false, schemaVersion: null, status: null, decision: null, provisional: null,
    profile: null, evaluatorVersion: null, configVersion: null, evaluatedAt: null,
    metrics: {}, thresholds: {}, issues: [], recommendedActions: [], acquisitionWarnings: [],
    gateMode: null, enforcementScope: null, enforcementApplied: false, inferenceBlocked: false,
    blockRecommended: false, enforcementReason: null, warningCodes: [],
  };
}

function finiteOrValue(value) {
  if (typeof value !== "number") return value ?? null;
  return Number.isFinite(value) ? value : null;
}
function object(value) { return value && typeof value === "object" && !Array.isArray(value) ? value : {}; }
function text(value) { return typeof value === "string" && value.trim() ? value.trim() : null; }
function stringList(value) { return Array.isArray(value) ? value.filter((item) => typeof item === "string" && item.trim()) : []; }
