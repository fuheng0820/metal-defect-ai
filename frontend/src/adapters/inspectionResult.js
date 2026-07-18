import { adaptImageQualityAssessment } from "./imageQuality.js";

const MODEL_STATUSES = new Set(["succeeded", "failed", "unavailable", "not_executed", "unknown"]);

export function adaptInspectionResult(input) {
  if (input?.schema_version === "1.0") return adaptV1InspectionResult(input);
  return adaptLegacyInspectionResult(input || {});
}

export function adaptV1InspectionResult(input) {
  if (!input || input.schema_version !== "1.0" || !Array.isArray(input.defects)) {
    throw new Error("V1 检测结果格式无效。");
  }
  const defects = input.defects.map(adaptV1Defect);
  return {
    schemaVersion: "1.0",
    recordId: text(input.record_id),
    batchId: text(input.batch_id),
    status: text(input.status) || "unknown",
    processingMode: text(input.processing_mode),
    image: {
      filename: text(input.image?.filename),
      width: numberOrNull(input.image?.width),
      height: numberOrNull(input.image?.height),
      url: safePublicUrl(input.artifacts?.original_image?.url || input.image?.source_url),
    },
    quality: adaptQualityAssessment(input.quality),
    modelRuns: {
      detection: adaptModelRun(input.model_runs?.detection),
      segmentation: adaptModelRun(input.model_runs?.segmentation),
      anomaly: adaptModelRun(input.model_runs?.anomaly),
    },
    defects,
    quantification: {
      defectCount: integerOrNull(input.quantification?.defect_count),
      totalDefectAreaPx: numberOrNull(input.quantification?.total_defect_area_px),
      defectAreaRatio: ratioOrNull(input.quantification?.defect_area_ratio),
      largestDefectAreaPx: numberOrNull(input.quantification?.largest_defect_area_px),
      maxLengthPx: numberOrNull(input.quantification?.max_length_px),
      measurementBasis: basis(input.quantification?.measurement_basis),
    },
    anomaly: adaptAnomaly(input.anomaly),
    risk: adaptRisk(input.risk),
    confidence: adaptConfidenceAssessment(input.confidence),
    review: {
      required: input.review?.required === true,
      priority: text(input.review?.priority),
      reasons: stringList(input.review?.reasons),
      status: text(input.review?.status) || "unknown",
    },
    artifacts: {
      originalImage: safePublicUrl(input.artifacts?.original_image?.url),
      resultOverlay: safePublicUrl(input.artifacts?.result_overlay?.url),
      segmentationMask: safePublicUrl(input.artifacts?.segmentation_mask?.url),
      visualizationHeatmap: safePublicUrl(input.artifacts?.visualization_heatmap?.url),
      anomalyHeatmap: input.anomaly?.executed === true ? safePublicUrl(input.artifacts?.anomaly_heatmap?.url) : null,
      htmlReport: safePublicUrl(input.artifacts?.html_report?.url),
    },
    warnings: stringList(input.warnings),
    errors: stringList(input.errors),
    source: "v1",
  };
}

export function adaptLegacyInspectionResult(input) {
  const defects = Array.isArray(input.defects) ? input.defects.map(adaptLegacyDefect) : [];
  const detectionExecuted = input.yolo_available === true || Boolean(input.detector_used || input.model_info?.detector);
  const segmentationExecuted = Boolean(input.mask_image_url) && !["", "Unavailable"].includes(String(input.segmenter_used || ""));
  const anomalyRaw = input.anomaly && typeof input.anomaly === "object" ? input.anomaly : {};
  const anomalyExecuted = input.anomaly_used === true || anomalyRaw.executed === true;
  const anomalyEnabled = input.patchcore_available === true || anomalyRaw.enabled === true;
  const quality = adaptLegacyQuality(input.quality);
  if (input.quality_v1) quality.v1 = adaptImageQualityAssessment(input.quality_v1);
  return {
    schemaVersion: null,
    recordId: text(input.record_id),
    batchId: text(input.batch_id),
    status: detectionExecuted ? "succeeded" : "unknown",
    processingMode: text(input.mode),
    image: { filename: null, width: numberOrNull(input.quality?.width), height: numberOrNull(input.quality?.height), url: safePublicUrl(input.image_url) },
    quality,
    modelRuns: {
      detection: legacyModelRun(input.detector_used || input.model_info?.detector || input.model?.name, detectionExecuted, input.yolo_available),
      segmentation: legacyModelRun(input.segmenter_used || input.model_info?.segmenter, segmentationExecuted, input.segmenter_used !== "Unavailable"),
      anomaly: legacyModelRun(input.anomaly_detector_used, input.anomaly_used === true, input.patchcore_available),
      anomaly: adaptLegacyAnomalyModelRun(input, anomalyRaw, anomalyExecuted, anomalyEnabled),
    },
    defects,
    quantification: {
      defectCount: detectionExecuted ? defects.length : null,
      totalDefectAreaPx: null, defectAreaRatio: null,
      largestDefectAreaPx: maxNullable(defects.map((item) => item.geometry.largestComponentAreaPx)),
      maxLengthPx: maxNullable(defects.map((item) => item.geometry.lengthPx)),
      measurementBasis: defects.some((item) => item.geometry.measurementBasis === "pixel") ? "pixel" : "unknown",
    },
    anomaly: {
      enabled: input.patchcore_available === true, executed: input.anomaly_used === true,
      status: input.anomaly_used === true ? "succeeded" : (input.patchcore_available === false ? "unavailable" : "not_executed"),
      score: input.anomaly_used === true ? ratioOrNull(input.anomaly_score) : null,
      isAnomalous: null, message: input.anomaly_used === true ? null : "异常检测未运行",
    },
    anomaly: adaptLegacyAnomaly(input, anomalyRaw, anomalyExecuted, anomalyEnabled),
    risk: aggregateLegacyRisk(defects),
    confidence: adaptConfidenceAssessment(null),
    review: { required: defects.some((item) => item.risk.reviewRequired), priority: null, reasons: [], status: "unknown" },
    artifacts: {
      originalImage: safePublicUrl(input.image_url), resultOverlay: safePublicUrl(input.result_image_url),
      segmentationMask: safePublicUrl(input.mask_image_url), visualizationHeatmap: safePublicUrl(input.heatmap_image_url),
      anomalyHeatmap: null, htmlReport: safePublicUrl(input.report_url),
    },
    artifacts: {
      originalImage: safePublicUrl(input.image_url), resultOverlay: safePublicUrl(input.result_image_url),
      segmentationMask: safePublicUrl(input.mask_image_url), visualizationHeatmap: safePublicUrl(input.heatmap_image_url),
      anomalyHeatmap: anomalyExecuted ? safePublicUrl(anomalyRaw.anomaly_heatmap_url || input.anomaly_heatmap_url) : null,
      htmlReport: safePublicUrl(input.report_url),
    },
    warnings: [], errors: [], source: "legacy",
  };
}

export function withFallbackWarning(result, message) {
  return { ...result, warnings: [...result.warnings, message || "V1结果读取失败，已显示兼容结果。"] };
}

function adaptV1Defect(item) {
  return {
    id: text(item.defect_id) || "unknown", classId: integerOrNull(item.class_id), className: text(item.class_name) || "unknown",
    confidence: ratioOrNull(item.confidence), bboxXyxy: validBbox(item.bbox_xyxy?.coordinates),
    sourceModel: text(item.source_model), segmentationEvidence: item.segmentation?.evidence === true,
    geometry: {
      areaPx: numberOrNull(item.geometry?.area_px), areaRatio: ratioOrNull(item.geometry?.area_ratio),
      lengthPx: numberOrNull(item.geometry?.length_px), widthPx: numberOrNull(item.geometry?.width_px),
      aspectRatio: numberOrNull(item.geometry?.aspect_ratio),
      connectedComponentCount: integerOrNull(item.geometry?.connected_component_count),
      largestComponentAreaPx: numberOrNull(item.geometry?.largest_component_area_px),
      measurementBasis: basis(item.geometry?.measurement_basis),
    },
    risk: adaptRisk(item.risk),
  };
}

function adaptLegacyDefect(item) {
  return {
    id: text(item.defect_id) || "unknown", classId: integerOrNull(item.class_id),
    className: text(item.defect_class || item.class_name) || "unknown", confidence: ratioOrNull(item.confidence),
    bboxXyxy: validBbox(item.bbox), sourceModel: text(item.source), segmentationEvidence: item.mask_evidence === true,
    geometry: {
      areaPx: numberOrNull(item.area_px), areaRatio: ratioOrNull(item.area_ratio), lengthPx: numberOrNull(item.length_px),
      widthPx: numberOrNull(item.width_px), aspectRatio: numberOrNull(item.aspect_ratio),
      connectedComponentCount: integerOrNull(item.defect_count), largestComponentAreaPx: numberOrNull(item.max_area_px),
      measurementBasis: [item.length_px, item.max_area_px, item.area_px].some((value) => value != null) ? "pixel" : (item.area_ratio != null ? "normalized" : "unknown"),
    },
    risk: { score: ratioOrNull(item.risk_score), level: text(item.risk_level), factors: item.risk_factors || {}, suggestion: text(item.suggestion), provisional: true, reviewRequired: item.risk_level === "review_required" || item.risk_score == null },
  };
}

function adaptModelRun(run = {}) {
  const status = MODEL_STATUSES.has(run?.status) ? run.status : "unknown";
  return { enabled: run?.enabled ?? null, executed: run?.executed === true, modelId: text(run?.model_id), modelName: text(run?.model_name), modelVersion: text(run?.model_version), status, durationMs: numberOrNull(run?.duration_ms), device: text(run?.device), warnings: stringList(run?.warnings) };
}

function legacyModelRun(name, executed, available) {
  return { enabled: available ?? null, executed, modelId: null, modelName: text(name), modelVersion: null, status: executed ? "succeeded" : (available === false ? "unavailable" : "not_executed"), durationMs: null, device: null, warnings: [] };
}

function adaptAnomaly(value = {}) {
  const executed = value?.executed === true;
  return {
    enabled: value?.enabled ?? null, executed, status: MODEL_STATUSES.has(value?.status) ? value.status : "unknown",
    score: executed ? numberOrNull(value?.anomaly_score) : null,
    threshold: executed ? numberOrNull(value?.threshold) : null,
    isAnomalous: executed ? (value?.is_anomalous ?? null) : null,
    provisional: value?.provisional !== false,
    thresholdValidated: value?.threshold_validated === true || value?.calibration_status === "validated",
    scoreNormalization: text(value?.score_normalization), message: text(value?.message), device: text(value?.device),
    durationMs: numberOrNull(value?.duration_ms), warnings: stringList(value?.warnings),
  };
}

function adaptLegacyAnomaly(input, value, executed, enabled) {
  return {
    enabled, executed, status: normalizeModelStatus(value.status || input.anomaly_status, executed, enabled),
    score: executed ? numberOrNull(value.anomaly_score ?? input.anomaly_score) : null,
    threshold: executed ? numberOrNull(value.threshold ?? input.anomaly_threshold) : null,
    isAnomalous: executed ? (value.is_anomalous ?? input.is_anomalous ?? null) : null,
    provisional: value.provisional ?? input.anomaly_provisional ?? true,
    thresholdValidated: value.threshold_validated === true || value.calibration_status === "validated",
    scoreNormalization: text(value.score_normalization), message: text(value.message || input.anomaly_message) || (executed ? null : "PatchCore本次未执行。"),
    device: text(value.device), durationMs: numberOrNull(value.duration_ms), warnings: stringList(value.warnings),
  };
}

function adaptLegacyAnomalyModelRun(input, value, executed, enabled) {
  return {
    ...legacyModelRun(value.model_name || input.anomaly_detector_used, executed, enabled),
    modelId: text(value.model_id), modelVersion: text(value.model_version),
    status: normalizeModelStatus(value.status || input.anomaly_status, executed, enabled),
    durationMs: numberOrNull(value.duration_ms), device: text(value.device), warnings: stringList(value.warnings),
  };
}

function normalizeModelStatus(value, executed, enabled) {
  if (MODEL_STATUSES.has(value)) return value;
  return executed ? "succeeded" : (enabled === false ? "unavailable" : "not_executed");
}

function adaptRisk(value = {}) {
  return { score: ratioOrNull(value?.score), level: text(value?.level), factors: value?.factors || {}, suggestion: text(value?.suggestion), provisional: value?.provisional !== false, reviewRequired: value?.review_required === true };
}

export function adaptQualityAssessment(value = {}) {
  const metrics = value?.metrics || {};
  return {
    evaluated: value?.evaluated === true,
    assessmentVersion: text(value?.assessment_version),
    status: text(value?.status) || "not_evaluated",
    score: numberOrNull(value?.score),
    gateDecision: text(value?.gate_decision) || "unknown",
    width: numberOrNull(metrics.width), height: numberOrNull(metrics.height),
    pixelCount: numberOrNull(metrics.pixel_count), imageMode: text(metrics.image_mode),
    channelCount: integerOrNull(metrics.channel_count),
    brightness: numberOrNull(metrics.brightness_mean ?? metrics.brightness),
    darkPixelRatio: ratioOrNull(metrics.dark_pixel_ratio), brightPixelRatio: ratioOrNull(metrics.bright_pixel_ratio),
    contrast: numberOrNull(metrics.contrast), sharpness: numberOrNull(metrics.sharpness),
    checks: Array.isArray(value?.checks) ? value.checks.map(adaptQualityCheck) : [],
    issues: stringList(value?.issues), recommendation: text(value?.recommendation),
    provisional: value?.provisional !== false,
    v1: adaptImageQualityAssessment(value?.quality_assessment_v1),
  };
}

export function adaptConfidenceAssessment(value) {
  if (!value || typeof value !== "object") return unavailableConfidence();
  const components = value.components && typeof value.components === "object" ? value.components : {};
  return {
    available: true,
    evaluated: value.evaluated === true,
    status: text(value.status) || "unknown",
    decision: text(value.decision) || "unknown",
    score: scoreOrNull(value.score),
    assessmentVersion: text(value.assessment_version),
    assessedAt: text(value.assessed_at),
    assessmentSource: ["persisted", "runtime_derived", "unknown"].includes(value.assessment_source) ? value.assessment_source : "unknown",
    configVersion: text(value.config_version),
    configDigest: text(value.config_digest),
    provisional: value.provisional !== false,
    reviewPriority: text(value.review_priority),
    reasons: Array.isArray(value.reasons) ? value.reasons.map(adaptConfidenceReason) : [],
    warnings: stringList(value.warnings),
    components: Object.fromEntries(Object.entries(components).map(([name, component]) => [name, adaptConfidenceComponent(component)])),
  };
}

function unavailableConfidence() {
  return { available: false, evaluated: false, status: null, decision: null, score: null, assessmentVersion: null, assessedAt: null, assessmentSource: null, configVersion: null, configDigest: null, provisional: null, reviewPriority: null, reasons: [], warnings: [], components: {} };
}

function adaptConfidenceReason(item = {}) {
  return { code: text(item?.code) || "UNKNOWN", message: text(item?.message), severity: text(item?.severity) || "info" };
}

function adaptConfidenceComponent(item = {}) {
  const component = item && typeof item === "object" ? item : {};
  return {
    available: component.available === true,
    status: text(component.status) || "unknown",
    score: scoreOrNull(component.score),
    value: component.value ?? null,
    message: text(component.message),
    reasons: stringList(component.reason_codes),
    count: integerOrNull(component.count),
    minConfidence: ratioOrNull(component.min_confidence),
    maxConfidence: ratioOrNull(component.max_confidence),
    meanConfidence: ratioOrNull(component.mean_confidence),
    lowConfidenceCount: integerOrNull(component.low_confidence_count),
    severeLowConfidenceCount: integerOrNull(component.severe_low_confidence_count),
    missingConfidenceCount: integerOrNull(component.missing_confidence_count),
  };
}

function adaptLegacyQuality(value = {}) {
  if (value?.metrics || value?.assessment_version) return adaptQualityAssessment(value);
  const status = value?.quality_level === "good" ? "pass" : value?.quality_level === "review" ? "warning" : "not_evaluated";
  return {
    evaluated: Boolean(Object.keys(value || {}).length), assessmentVersion: null, status, score: null,
    gateDecision: status === "pass" ? "allow" : status === "warning" ? "allow_with_warning" : "unknown",
    width: numberOrNull(value?.width), height: numberOrNull(value?.height), pixelCount: null, imageMode: null, channelCount: null,
    brightness: numberOrNull(value?.brightness), darkPixelRatio: null, brightPixelRatio: null,
    contrast: numberOrNull(value?.contrast), sharpness: numberOrNull(value?.sharpness),
    checks: [], issues: [], recommendation: null, provisional: true, v1: adaptImageQualityAssessment(null),
  };
}

function adaptQualityCheck(item = {}) {
  return { name: text(item.name) || "unknown", status: text(item.status) || "unavailable", value: item.value ?? null, threshold: item.threshold ?? null, message: text(item.message) };
}

function aggregateLegacyRisk(defects) {
  if (!defects.length) return { score: null, level: null, factors: {}, suggestion: null, provisional: true, reviewRequired: false };
  const rank = { low: 0, medium: 1, high: 2, review_required: 3 };
  return defects.reduce((best, item) => (rank[item.risk.level] ?? -1) > (rank[best.risk.level] ?? -1) ? item : best).risk;
}

function safePublicUrl(value) {
  if (typeof value !== "string" || !value.trim()) return null;
  const url = value.trim();
  if (/^[A-Za-z]:[\\/]/.test(url) || url.startsWith("\\\\") || /^\/(home|tmp|var|Users)\//.test(url)) return null;
  return url.startsWith("/") || /^https?:\/\//.test(url) ? url : null;
}

function validBbox(value) {
  if (!Array.isArray(value) || value.length !== 4 || value.some((item) => !Number.isFinite(Number(item)))) return null;
  const box = value.map(Number); return box.some((item) => item < 0) || box[2] < box[0] || box[3] < box[1] ? null : box;
}

function maxNullable(values) { const valid = values.filter((value) => value != null); return valid.length ? Math.max(...valid) : null; }
function numberOrNull(value) { const number = Number(value); return value == null || !Number.isFinite(number) || number < 0 ? null : number; }
function integerOrNull(value) { const number = numberOrNull(value); return number == null ? null : Math.trunc(number); }
function ratioOrNull(value) { const number = numberOrNull(value); return number != null && number <= 1 ? number : null; }
function scoreOrNull(value) { const number = numberOrNull(value); return number != null && number <= 100 ? number : null; }
function text(value) { return typeof value === "string" && value.trim() ? value.trim() : null; }
function stringList(value) { return Array.isArray(value) ? value.filter((item) => typeof item === "string" && item.trim()) : []; }
function basis(value) { return ["pixel", "normalized"].includes(value) ? value : "unknown"; }
