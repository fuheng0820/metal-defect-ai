import assert from "node:assert/strict";
import fs from "node:fs";

import {
  adaptImageQualityAssessment,
  adaptImageQualityBlockedResponse,
  qualityPresentationState,
  qualityStateText,
} from "../frontend/src/adapters/imageQuality.js";
import { renderImageQualityBlocked, renderImageQualityCard } from "../frontend/src/components/ImageQuality.js";

const assessment = (status, extensions = {}, issues = []) => ({
  schema_version: "1.0", status,
  decision: status === "pass" ? "allow_inference" : status === "warning" ? "allow_with_review" : status === "reject" ? "block_inference" : "unavailable",
  metrics: {
    width_px: 128, height_px: 128, aspect_ratio: 1, file_size_bytes: 1024,
    mean_brightness: 120, brightness_percentile_low: 10, brightness_percentile_high: 220,
    contrast_std: 30, dynamic_range: 210, sharpness_laplacian_variance: 45,
    entropy: 6.2, clipped_dark_ratio: 0.01, clipped_bright_ratio: 0.02,
    near_uniform_ratio: 0.2, edge_density: 0.3, grayscale_fraction: 0.1,
    alpha_fraction: 0, decode_success: true, channel_count: 3, bit_depth: 8,
  },
  issues, thresholds: { profile: "inference", config_version: "1.0.0-provisional" },
  image_metadata: {}, acquisition_warnings: [], recommended_actions: ["review acquisition"],
  evaluated_at: "2026-07-17T00:00:00Z", evaluator_version: "image-quality-evaluator-v1.0.0",
  provisional: true,
  extensions: { enforcement_mode: "enforce", enforcement_scope: "technical_only", threshold_profile: "inference", enforcement_applied: false, inference_blocked: false, ...extensions },
});
const unknownIssue = { code: "FUTURE_UNKNOWN_CODE", severity: "warning", metric: "entropy", observed_value: 1, threshold: { min: 2 }, operator: "<", message: "future", blocking: false, recommended_action: "review" };

const expectedText = {
  pass: "图像满足当前技术输入要求",
  warning: "图像存在质量风险，但当前允许继续检测",
  unavailable: "图像质量评估暂不可用，不能视为通过",
  failed: "图像质量评估失败，不能视为通过",
};
for (const status of ["pass", "warning", "unavailable", "failed"]) {
  const adapted = adaptImageQualityAssessment(assessment(status));
  assert.equal(adapted.status, status);
  assert.equal(qualityStateText(adapted), expectedText[status]);
}
const provisional = adaptImageQualityAssessment(assessment("reject", { block_recommended: true, enforcement_reason: "PROVISIONAL_QUALITY_THRESHOLD_NOT_ENFORCED" }, [unknownIssue]));
assert.equal(qualityPresentationState(provisional), "provisional-reject");
assert.match(qualityStateText(provisional), /technical-only 策略未阻断/);
assert.equal(provisional.issues[0].code, "FUTURE_UNKNOWN_CODE");
const card = renderImageQualityCard(provisional);
assert.match(card, /图像质量门控 V1/);
assert.match(card, /Laplacian variance/);
assert.match(card, /完整指标（20\/20）/);
assert.match(card, /FUTURE_UNKNOWN_CODE/);
assert.match(card, /不构成材料验收、放行或判废结论/);
assert.doesNotMatch(card, /清晰度百分比|产品不合格/);

const blockedPayload = {
  success: false, error_code: "IMAGE_QUALITY_BLOCKED", message: "blocked",
  quality: assessment("reject", { enforcement_applied: true, inference_blocked: true }, [{ ...unknownIssue, code: "IMAGE_EMPTY", blocking: true, severity: "error" }]),
  blocking_issues: [{ ...unknownIssue, code: "IMAGE_EMPTY", blocking: true, severity: "error" }],
  recommended_actions: ["upload image"], request_id: "QREQ_TEST", provisional: true,
  enforcement_scope: "technical_only", data: {},
};
const receipt = adaptImageQualityBlockedResponse(blockedPayload, 422);
assert.equal(receipt.blocked, true);
assert.equal(receipt.modelExecuted, false);
const blockedHtml = renderImageQualityBlocked(receipt);
assert.match(blockedHtml, /检测未执行/);
assert.match(blockedHtml, /observed/);
assert.match(blockedHtml, /QREQ_TEST/);
assert.match(blockedHtml, /输入技术条件阻断/);
assert.doesNotMatch(blockedHtml, /自动判废|产品不合格/);

assert.equal(adaptImageQualityAssessment(null).available, false);
assert.match(renderImageQualityCard(adaptImageQualityAssessment(null)), /V1 接入前/);

const detection = fs.readFileSync(new URL("../frontend/src/pages/Detection/index.js", import.meta.url), "utf8");
const patchcore = fs.readFileSync(new URL("../frontend/src/pages/PatchCoreSamples/index.js", import.meta.url), "utf8");
const policy = fs.readFileSync(new URL("../frontend/src/pages/ImageQualityPolicy/index.js", import.meta.url), "utf8");
const system = fs.readFileSync(new URL("../frontend/src/pages/System/index.js", import.meta.url), "utf8");
const styles = fs.readFileSync(new URL("../frontend/src/styles.css", import.meta.url), "utf8");
assert.match(detection, /adaptImageQualityBlockedResponse/);
assert.match(detection, /provisional_reject/);
assert.match(detection, /pending\.blockedReceipt/);
assert.match(detection, /state\.running = true/);
assert.match(patchcore, /renderImageQualityBlocked/);
assert.match(patchcore, /quality pass 也不会自动生成 good/);
assert.match(policy, /图像质量策略（只读）/);
assert.doesNotMatch(policy, /保存配置|启用 all_configured|上传 YAML/);
assert.match(system, /technical_block_count/);
assert.match(styles, /max-width:100%; overflow-x:auto/);
assert.match(styles, /@media \(max-width: 760px\)/);

console.log("FRONTEND IMAGE QUALITY V1 CHECK PASSED");
