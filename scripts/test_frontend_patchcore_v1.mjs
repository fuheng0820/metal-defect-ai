import assert from "node:assert/strict";
import fs from "node:fs";

globalThis.localStorage = { getItem: () => null };

const { adaptInspectionResult, adaptLegacyInspectionResult, adaptV1InspectionResult } = await import("../frontend/src/adapters/inspectionResult.js");
const { adaptPatchCoreHealth, adaptPatchCoreModels, canActivatePatchCoreModel, modelStatusText, operationErrorMessage } = await import("../frontend/src/adapters/patchcoreModel.js");
const { anomalyConclusionText, anomalyEvidenceStatus, renderAnomalyEvidence } = await import("../frontend/src/pages/Detection/index.js");
const { renderPatchCoreHealth, renderPatchCoreModelTable } = await import("../frontend/src/pages/PatchCoreModels/index.js");

function v1(anomaly = null, run = null, anomalyHeatmap = null) {
  return {
    schema_version: "1.0", status: "succeeded", image: {}, quality: {}, defects: [], quantification: {}, risk: {}, review: {},
    model_runs: {
      detection: { enabled: true, executed: true, model_name: "YOLO", status: "succeeded", warnings: [] },
      segmentation: { enabled: true, executed: true, model_name: "Segmenter", status: "succeeded", warnings: [] },
      anomaly: run || { enabled: false, executed: false, status: "unavailable", warnings: [] },
    },
    anomaly,
    artifacts: {
      segmentation_mask: { url: "/storage/outputs/REC/mask.png" },
      visualization_heatmap: { url: "/storage/outputs/REC/heatmap.png" },
      anomaly_heatmap: anomalyHeatmap ? { url: anomalyHeatmap } : null,
    },
    warnings: [], errors: [],
  };
}

const nullDisplay = adaptInspectionResult(v1(null));
assert.equal(nullDisplay.anomaly.executed, false, "anomaly=null remains safe and unexecuted");
assert.equal(nullDisplay.anomaly.score, null);
let html = renderAnomalyEvidence(nullDisplay);
assert.match(html, /当前未配置可用的PatchCore异常检测模型/);
assert.doesNotMatch(html, /产品正常|无异常|异常分数0/);

const failedDisplay = adaptV1InspectionResult(v1(
  { enabled: true, executed: false, status: "failed", anomaly_score: null, threshold: null, is_anomalous: null, provisional: true, message: "load failed" },
  { enabled: true, executed: false, model_id: "pc-failed", model_name: "PatchCore", status: "failed", duration_ms: 12.3, warnings: ["safe failure"] },
));
html = renderAnomalyEvidence(failedDisplay);
assert.match(html, /执行失败，其他检测结果仍然有效/);
assert.match(html, /YOLO用于已知缺陷检测与分类/);
assert.doesNotMatch(html, /超过当前模型阈值/);

const score = 7.891234;
const uncalibrated = adaptV1InspectionResult(v1(
  { enabled: true, executed: true, status: "succeeded", anomaly_score: score, threshold: null, is_anomalous: null, provisional: true, message: "uncalibrated" },
  { enabled: true, executed: true, model_id: "patchcore-long-model-id", model_name: "PatchCore", model_version: "1", status: "succeeded", duration_ms: 8.4, warnings: [] },
  "/storage/outputs/REC/anomaly_heatmap.png",
));
assert.equal(uncalibrated.anomaly.score, score, "raw score above one is preserved");
assert.equal(uncalibrated.anomaly.threshold, null);
assert.equal(uncalibrated.anomaly.isAnomalous, null, "null conclusion is never converted to false");
html = renderAnomalyEvidence(uncalibrated);
assert.match(html, /7\.891234/);
assert.doesNotMatch(html.match(/PatchCore原始异常距离分数：[\s\S]*?<\/p>/)?.[0] || "", /%/);
assert.match(html, /当前尚无可用阈值结论/);
assert.match(html, /该分数不是概率/);
assert.match(html, /PatchCore异常热图/);
assert.match(html, /不是分割mask/);
assert.equal(uncalibrated.artifacts.visualizationHeatmap, "/storage/outputs/REC/heatmap.png");
assert.equal(uncalibrated.artifacts.anomalyHeatmap, "/storage/outputs/REC/anomaly_heatmap.png");

assert.equal(anomalyConclusionText({ isAnomalous: true }), "超过当前模型阈值，检测到异常证据。");
assert.doesNotMatch(anomalyConclusionText({ isAnomalous: true }), /未知缺陷|产品不合格/);
assert.equal(anomalyConclusionText({ isAnomalous: false }), "未超过当前模型阈值。");
assert.doesNotMatch(anomalyConclusionText({ isAnomalous: false }), /产品正常|无缺陷|质量合格/);
assert.equal(anomalyConclusionText({ isAnomalous: null }), "当前尚无可用阈值结论。");
assert.equal(anomalyEvidenceStatus({ executed: true, threshold: null, isAnomalous: null }, { enabled: true, status: "succeeded" }).key, "uncalibrated");
assert.equal(anomalyEvidenceStatus({ executed: true, threshold: 2, provisional: true }, { enabled: true, status: "succeeded" }).key, "provisional");
assert.equal(anomalyEvidenceStatus({ executed: true, threshold: 2, provisional: false, thresholdValidated: true }, { enabled: true, status: "succeeded" }).key, "validated");

const legacy = adaptLegacyInspectionResult({
  patchcore_available: true, anomaly_used: true, anomaly_score: 9.25, anomaly_threshold: null, is_anomalous: null,
  anomaly_heatmap_url: "/storage/outputs/REC/anomaly_heatmap.png",
  anomaly: { enabled: true, executed: true, status: "succeeded", model_id: "legacy-pc", model_name: "PatchCore", anomaly_score: 9.25, provisional: true },
  heatmap_image_url: "/storage/outputs/REC/heatmap.png",
});
assert.equal(legacy.anomaly.score, 9.25, "legacy adapter also preserves raw distance");
assert.equal(legacy.anomaly.isAnomalous, null);
assert.notEqual(legacy.artifacts.anomalyHeatmap, legacy.artifacts.visualizationHeatmap);

const models = adaptPatchCoreModels([
  { id: "patchcore", algorithm_type: "PatchCore", task_type: "anomaly_detection", status: "planned", validated: false },
  { id: "pc-registered", name: "Registered", algorithm_type: "PatchCore", task_type: "anomaly_detection", status: "registered", validated: false, artifact_version: "v1" },
  { id: "pc-invalid", name: "Invalid", algorithm_type: "PatchCore", task_type: "anomaly_detection", status: "invalid", validated: false, artifact_version: "v1" },
  { id: "pc-valid", name: "Validated", algorithm_type: "PatchCore", task_type: "anomaly_detection", status: "validated", validated: true, artifact_version: "v1", config_digest: "a".repeat(64) },
  { id: "pc-active", name: "Active", algorithm_type: "PatchCore", task_type: "anomaly_detection", status: "active", validated: true, is_active: true, artifact_version: "v1" },
  { id: "pc-experimental", name: "Experimental", algorithm_type: "PatchCore", task_type: "anomaly_detection", status: "experimental", validated: false, artifact_version: "v1", metadata: { model_purpose: "experimental", threshold_status: "provisional", production_use_allowed: false, license_verified: false, dataset_version: "exp-v1" } },
  { id: "detector", algorithm_type: "YOLO", task_type: "object_detection", status: "active" },
]);
assert.deepEqual(models.map((item) => item.id), ["pc-registered", "pc-invalid", "pc-valid", "pc-active", "pc-experimental"], "planned placeholder and non-PatchCore models are excluded");
assert.equal(modelStatusText(models[0]), "已注册，待验证");
assert.equal(canActivatePatchCoreModel(models[1]), false, "invalid model cannot activate");
assert.equal(canActivatePatchCoreModel(models[2]), true, "validated inactive model can activate");
assert.equal(canActivatePatchCoreModel(models[3]), false, "active model cannot activate twice");
assert.equal(canActivatePatchCoreModel(models[4]), false, "experimental provisional model cannot activate");
const modelTable = renderPatchCoreModelTable(models);
assert.match(modelTable, /当前已激活/);
assert.match(modelTable, /验证产物/);
assert.match(modelTable, /实验模型（禁止生产激活）/);
assert.match(modelTable, /仅限本地实验/);
assert.match(renderPatchCoreModelTable([]), /当前没有已注册并激活的正式钢材PatchCore模型/);

const health = adaptPatchCoreHealth({ registered_model_count: 2, active_model_id: "pc-active", loaded: true, artifact_integrity: "validated", device: "cuda:0", threshold_status: "not_calibrated", last_load_error: "C:\\Users\\secret\\bank.npy failed" });
const healthHtml = renderPatchCoreHealth(health);
assert.match(healthHtml, /pc-active/);
assert.doesNotMatch(healthHtml, /C:\\Users|secret/);
assert.doesNotMatch(healthHtml, /memory_bank_shape/);
assert.equal(operationErrorMessage({ status: 409 }), "模型状态已发生变化，请刷新后重新操作。");
assert.match(operationErrorMessage({ status: 422, message: "invalid artifact" }), /invalid artifact/);

const pageSource = fs.readFileSync(new URL("../frontend/src/pages/PatchCoreModels/index.js", import.meta.url), "utf8");
const clientSource = fs.readFileSync(new URL("../frontend/src/api/client.js", import.meta.url), "utf8");
const mainSource = fs.readFileSync(new URL("../frontend/src/main.js", import.meta.url), "utf8");
assert.doesNotMatch(pageSource, /window\.confirm/);
assert.match(pageSource, /再次点击确认激活/);
assert.match(pageSource, /注册不会自动激活模型/);
assert.match(pageSource, /AbortController/);
assert.match(pageSource, /error\?\.status === 409/);
assert.match(pageSource, /preserveFormOn422/);
assert.match(clientSource, /registerPatchCoreModel/);
assert.match(clientSource, /validateModel/);
assert.match(clientSource, /activateModel/);
assert.match(clientSource, /getSystemHealth/);
assert.match(mainSource, /PatchCoreModels/);

console.log("FRONTEND PATCHCORE V1 CHECK PASSED");
