import assert from "node:assert/strict";
import {
  adaptInspectionResult,
  adaptConfidenceAssessment,
  adaptLegacyInspectionResult,
  adaptV1InspectionResult,
  withFallbackWarning,
} from "../frontend/src/adapters/inspectionResult.js";
globalThis.localStorage = { getItem: () => null };
const { renderConfidence } = await import("../frontend/src/pages/Detection/index.js");

const v1 = {
  schema_version: "1.0",
  record_id: "REC_TEST",
  batch_id: null,
  status: "succeeded",
  processing_mode: "fast",
  image: { filename: "sample.png", width: 512, height: 256, source_url: "/storage/uploads/REC_TEST/original.png" },
  quality: {
    evaluated: true, status: "good", score: null,
    metrics: { brightness: 100, contrast: 30, sharpness: 50 }, issues: [],
    quality_assessment_v1: {
      schema_version: "1.0", status: "warning", decision: "allow_with_review",
      metrics: { width_px: 512, height_px: 256 }, issues: [], recommended_actions: ["review"],
      thresholds: { profile: "inference", config_version: "1.0.0-provisional" },
      extensions: {
        threshold_profile: "inference", enforcement_mode: "enforce",
        enforcement_scope: "technical_only", enforcement_applied: false,
        inference_blocked: false,
      },
      provisional: true, evaluator_version: "image-quality-evaluator-v1.0.0",
    },
  },
  model_runs: {
    detection: { enabled: true, executed: true, model_id: "detector", model_name: "Detector", status: "succeeded", warnings: [] },
    segmentation: { enabled: true, executed: true, model_id: "unet", model_name: "U-Net", status: "succeeded", warnings: [] },
    anomaly: { enabled: false, executed: false, model_id: null, model_name: null, status: "unavailable", warnings: [] },
  },
  defects: [{
    defect_id: "D001", class_id: null, class_name: "crease", confidence: 0.8,
    bbox_xyxy: { coordinates: [1, 2, 30, 40], coordinate_space: "pixel" }, source_model: "Detector",
    segmentation: { evidence: true },
    geometry: { area_px: null, area_ratio: 0.02, length_px: 39, width_px: null, aspect_ratio: 2, connected_component_count: 3, largest_component_area_px: 120, measurement_basis: "pixel" },
    risk: { score: 0.5, level: "medium", factors: {}, suggestion: "review", provisional: true, review_required: false },
  }],
  quantification: { defect_count: 1, total_defect_area_px: null, defect_area_ratio: null, largest_defect_area_px: 120, max_length_px: 39, measurement_basis: "pixel" },
  anomaly: { enabled: false, executed: false, anomaly_score: null, is_anomalous: null, status: "unavailable", message: "not run" },
  risk: { score: 0.5, level: "medium", factors: {}, suggestion: "review", provisional: true, review_required: false },
  review: { required: false, priority: null, reasons: [], status: "not_required" },
  confidence: {
    assessment_version: "1.0", assessed_at: "2026-07-12T10:00:00Z", assessment_source: "persisted",
    config_version: "1.0", config_digest: "1234567890abcdef", evaluated: true, status: "reliable", score: 88,
    decision: "allow", provisional: true, review_priority: null,
    reasons: [{ code: "QUALITY_WARNING", message: "后端消息", severity: "warning" }], warnings: [],
    components: {
      detection_confidence: { available: true, status: "available", score: 80, value: null, message: "检测框摘要", reason_codes: [], count: 1, min_confidence: 0.8, max_confidence: 0.8, mean_confidence: 0.8, low_confidence_count: 0, severe_low_confidence_count: 0, missing_confidence_count: 0 },
      anomaly_evidence: { available: false, status: "unavailable", score: null, value: null, message: "未运行", reason_codes: ["ANOMALY_EVIDENCE_UNAVAILABLE"] },
      segmentation_evidence: { available: true, status: "provisional_cross_dataset", score: 70, value: null, message: "辅助证据", reason_codes: ["SEGMENTATION_PROVISIONAL"] },
    },
  },
  artifacts: {
    original_image: { url: "/storage/uploads/REC_TEST/original.png" },
    result_overlay: { url: "/storage/outputs/REC_TEST/result.png" },
    segmentation_mask: { url: "/storage/outputs/REC_TEST/mask.png" },
    visualization_heatmap: { url: "/storage/outputs/REC_TEST/heatmap.png" },
    anomaly_heatmap: null,
    html_report: { url: "/storage/reports/REC_TEST/report.html" },
  },
  warnings: [], errors: [],
};

const legacy = {
  record_id: "REC_TEST", mode: "fast", yolo_available: true, patchcore_available: false, anomaly_used: false,
  detector_used: "Detector", segmenter_used: "U-Net", image_url: "/storage/uploads/REC_TEST/original.png",
  result_image_url: "/storage/outputs/REC_TEST/result.png", mask_image_url: "/storage/outputs/REC_TEST/mask.png",
  heatmap_image_url: "/storage/outputs/REC_TEST/heatmap.png", report_url: "/storage/reports/REC_TEST/report.html",
  quality: { width: 512, height: 256, brightness: 100, contrast: 30, sharpness: 50, quality_level: "good" },
  defects: [{ defect_id: "D001", defect_class: "crease", confidence: 0.8, bbox: [1, 2, 30, 40], defect_count: 3, max_area_px: 120, area_ratio: 0.02, length_px: 39, aspect_ratio: 2, risk_score: 0.5, risk_level: "medium", suggestion: "review", source: "Detector" }],
};

const v1Display = adaptV1InspectionResult(v1);
const legacyDisplay = adaptLegacyInspectionResult(legacy);
assert.equal(adaptInspectionResult(v1).source, "v1");
assert.equal(adaptInspectionResult(legacy).source, "legacy");
assert.equal(v1Display.recordId, legacyDisplay.recordId);
assert.equal(v1Display.defects[0].className, legacyDisplay.defects[0].className);
assert.equal(v1Display.quantification.defectCount, 1);
assert.equal(legacyDisplay.quantification.defectCount, 1);
assert.equal(legacyDisplay.defects[0].geometry.connectedComponentCount, 3);
assert.notEqual(legacyDisplay.quantification.defectCount, legacyDisplay.defects[0].geometry.connectedComponentCount);
assert.equal(v1Display.quantification.totalDefectAreaPx, null);
assert.equal(legacyDisplay.quantification.totalDefectAreaPx, null);
assert.equal(v1Display.anomaly.executed, false);
assert.equal(v1Display.anomaly.score, null);
assert.equal(v1Display.anomaly.isAnomalous, null);
assert.equal(v1Display.artifacts.visualizationHeatmap, "/storage/outputs/REC_TEST/heatmap.png");
assert.equal(v1Display.artifacts.anomalyHeatmap, null);
assert.equal(legacyDisplay.artifacts.anomalyHeatmap, null);
assert.equal(v1Display.risk.provisional, true);
assert.equal(v1Display.quality.v1.available, true);
assert.equal(v1Display.quality.v1.status, "warning");
assert.equal(v1Display.quality.v1.enforcementScope, "technical_only");
assert.equal(legacyDisplay.quality.v1.available, false);
assert.equal(v1Display.confidence.available, true);
assert.equal(v1Display.confidence.assessmentSource, "persisted");
assert.equal(v1Display.confidence.score, 88);
assert.equal(v1Display.confidence.components.detection_confidence.meanConfidence, 0.8);
assert.equal(adaptConfidenceAssessment(null).available, false);
assert.equal(adaptLegacyInspectionResult({}).confidence.available, false);
assert.equal(adaptConfidenceAssessment({ score: null }).score, null);
assert.equal(adaptConfidenceAssessment({ score: 0 }).score, 0);
const reliableHtml = renderConfidence(v1Display.confidence, v1Display.review);
assert.match(reliableHtml, /当前规则下未发现关键可信度警告/);
assert.doesNotMatch(reliableHtml, /结果一定正确|产品不合格/);
assert.match(reliableHtml, /1234567890ab…/);
assert.match(reliableHtml, /异常检测证据不可用/);
assert.match(reliableHtml, /跨数据集辅助证据限制/);
const runtimeHtml = renderConfidence({ ...v1Display.confidence, assessmentSource: "runtime_derived" }, {});
assert.match(runtimeHtml, /规则或阈值更新后可能发生变化/);
const blockHtml = renderConfidence({ ...v1Display.confidence, status: "blocked", decision: "block", score: null }, {});
assert.match(blockHtml, /当前证据不足，无法自动处理/);
assert.match(blockHtml, /不表示产品不合格/);
const reviewHtml = renderConfidence({ ...v1Display.confidence, status: "review_required", decision: "review", reviewPriority: "high" }, {});
assert.match(reviewHtml, /建议人工复核/);
assert.match(reviewHtml, /系统尚未创建正式人工复核任务/);
const unknownReasonHtml = renderConfidence({ ...v1Display.confidence, reasons: [{ code: "NEW_CODE", message: null, severity: "warning" }] }, {});
assert.match(unknownReasonHtml, /未识别的评估原因（NEW_CODE）/);
assert.match(renderConfidence(adaptConfidenceAssessment(null), {}), /尚无系统可信度评估/);
assert.equal(adaptInspectionResult({}).defects.length, 0);
assert.equal(adaptLegacyInspectionResult({ image_url: "C:\\Users\\private\\image.png" }).image.url, null);
assert.equal(adaptLegacyInspectionResult({ image_url: "/home/user/private.png" }).image.url, null);
assert.equal(withFallbackWarning(legacyDisplay, "fallback").warnings.at(-1), "fallback");

console.log("FRONTEND INSPECTION RESULT ADAPTER CHECK PASSED");
