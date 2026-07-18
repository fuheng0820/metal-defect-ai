import assert from "node:assert/strict";
import { Blob } from "node:buffer";
import { adaptQualityAssessment } from "../frontend/src/adapters/inspectionResult.js";
import { adaptImageQualityAssessment } from "../frontend/src/adapters/imageQuality.js";
import {
  applyFinalQuality,
  createPendingFile,
  disposePendingFile,
  isDetectionEnabled,
  precheckItems,
  qualitySummary,
  submittableItems,
} from "../frontend/src/adapters/qualityPrecheck.js";

const rawQuality = (status, gate) => ({
  evaluated: true, assessment_version: "1.0", status, score: status === "pass" ? 90 : 60,
  gate_decision: gate, metrics: { width: 64, height: 64, brightness_mean: null, dark_pixel_ratio: null, bright_pixel_ratio: null, contrast: 20, sharpness: 10 },
  checks: [{ name: "sharpness", status: status === "pass" ? "pass" : status === "reject" ? "fail" : "warning", value: null, threshold: { min: 30 }, message: "check" }],
  issues: status === "pass" ? [] : ["sharpness"], recommendation: "recommend", provisional: true,
});
const rawV1 = (status, reason = null) => ({
  schema_version: "1.0", status, decision: status === "pass" ? "allow_inference" : status === "warning" ? "allow_with_review" : status === "reject" ? "block_inference" : "unavailable",
  metrics: { width_px: 64, height_px: 64, mean_brightness: 120, sharpness_laplacian_variance: 42 },
  issues: status === "pass" ? [] : [{ code: "IMAGE_BLURRED", severity: "warning", metric: "sharpness_laplacian_variance", observed_value: 10, threshold: { min: 30 }, operator: "<", message: "blur", blocking: false, recommended_action: "retake" }],
  thresholds: { profile: "inference", config_version: "1.0" }, recommended_actions: [], acquisition_warnings: [],
  evaluator_version: "v1", provisional: true, evaluated_at: "2026-07-17T00:00:00Z",
  extensions: { enforcement_mode: "enforce", enforcement_scope: "technical_only", enforcement_applied: false, inference_blocked: false, block_recommended: status === "reject", enforcement_reason: reason, threshold_profile: "inference" },
});

const urlEvents = { created: [], revoked: [] };
const urlApi = {
  createObjectURL(file) { const value = `blob:${file.name}:${urlEvents.created.length}`; urlEvents.created.push(value); return value; },
  revokeObjectURL(value) { urlEvents.revoked.push(value); },
};
const file = (name) => ({ name });
const item = (name, status) => ({ ...createPendingFile(file(name), urlApi), precheckStatus: status });

const pass = item("pass.png", "pass");
const warning = item("warning.png", "warning");
const reject = item("reject.png", "blocked");
const error = item("error.png", "error");
const provisional = item("provisional.png", "provisional_reject");
assert.equal(isDetectionEnabled([pass]), true);
assert.equal(isDetectionEnabled([warning]), true);
assert.equal(isDetectionEnabled([reject]), false);
assert.deepEqual(submittableItems([pass, warning, provisional, reject, error]).map((entry) => entry.precheckStatus), ["pass", "warning", "provisional_reject"]);
assert.equal(qualitySummary([reject]).submittable, 0);
assert.equal(isDetectionEnabled([reject]), false);

let active = 0;
let maxActive = 0;
const concurrent = Array.from({ length: 10 }, (_, index) => item(`f${index}.png`, "idle"));
await precheckItems(concurrent, async () => {
  active += 1; maxActive = Math.max(maxActive, active);
  await new Promise((resolve) => setTimeout(resolve, 5));
  active -= 1;
  return { precheckStatus: "pass", quality: rawV1("pass") };
}, { concurrency: 3 });
assert.ok(maxActive <= 3 && maxActive > 1);

const stale = item("stale.png", "idle");
let release;
const pending = precheckItems([stale], async () => new Promise((resolve) => { release = resolve; }), { concurrency: 1 });
await new Promise((resolve) => setTimeout(resolve, 0));
disposePendingFile(stale, urlApi);
release({ precheckStatus: "pass", quality: rawV1("pass") });
await pending;
assert.equal(stale.selected, false);
assert.equal(stale.quality, null);
assert.equal(stale.previewUrl, null);
assert.ok(urlEvents.revoked.length >= 1);

const finalItem = item("final.png", "warning");
finalItem.quality = adaptImageQualityAssessment(rawV1("warning"));
const displayQuality = adaptQualityAssessment(rawQuality("pass", "allow"));
displayQuality.v1 = adaptImageQualityAssessment(rawV1("pass"));
const display = { quality: displayQuality };
applyFinalQuality(finalItem, display);
assert.equal(finalItem.qualitySource, "backend_final");
assert.equal(finalItem.quality.status, "pass");
assert.equal(display.qualityStatusUpdated, true);
assert.equal(adaptQualityAssessment(rawQuality("warning", "allow_with_warning")).brightness, null);

globalThis.localStorage = { getItem: () => null };
const originalFetch = globalThis.fetch;
const apiModule = await import("../frontend/src/api/client.js");
const upload = new Blob(["image"], { type: "image/png" });
upload.name = "sample.png";
globalThis.fetch = async () => ({
  ok: false, status: 422,
  text: async () => JSON.stringify({ success: false, error_code: "IMAGE_QUALITY_BLOCKED", message: "blocked", quality: rawV1("reject"), blocking_issues: rawV1("reject").issues.map((item) => ({ ...item, blocking: true })), recommended_actions: ["retake"], request_id: "QREQ_1", provisional: true, enforcement_scope: "technical_only", data: {} }),
});
const rejectedResponse = await apiModule.api.assessImageQuality(upload);
assert.equal(rejectedResponse.precheckStatus, "blocked");
assert.equal(rejectedResponse.blockedResponse.error_code, "IMAGE_QUALITY_BLOCKED");

globalThis.fetch = async () => { throw new Error("network"); };
const networkResponse = await apiModule.api.assessImageQuality(upload);
assert.equal(networkResponse.precheckStatus, "unavailable");
assert.notEqual(networkResponse.precheckStatus, "pass");
globalThis.fetch = originalFetch;

console.log("FRONTEND QUALITY PRECHECK CHECK PASSED");
