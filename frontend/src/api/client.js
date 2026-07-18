const browserLocation = typeof location === "undefined" ? null : location;
const requestedApiBase = browserLocation ? new URLSearchParams(browserLocation.search).get("api") : null;
if (requestedApiBase && browserLocation && /^http:\/\/(127\.0\.0\.1|localhost):\d+$/.test(requestedApiBase)) {
  localStorage.setItem("materialinspect_api_base", requestedApiBase);
  history.replaceState(null, "", `${browserLocation.pathname}${browserLocation.hash}`);
}
const defaultApiBase = browserLocation && !["127.0.0.1", "localhost"].includes(browserLocation.hostname)
  ? browserLocation.origin
  : "http://127.0.0.1:8000";
export const API_BASE = requestedApiBase || (typeof localStorage === "undefined" ? null : localStorage.getItem("materialinspect_api_base")) || defaultApiBase;

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const raw = await response.text();
  let payload;
  try {
    payload = JSON.parse(raw);
  } catch {
    throw new Error(`API returned a non-JSON response (${response.status}).`);
  }
  if (!response.ok || !payload.success) {
    const error = new Error(payload.message || `API request failed (${response.status})`);
    error.status = response.status;
    error.data = payload.data;
    error.code = payload.error_code || payload.data?.error_code || null;
    error.payload = payload;
    throw error;
  }
  return payload.data;
}

async function assessImageQuality(file, signal) {
  const formData = new FormData();
  formData.append("file", file);
  try {
    const response = await fetch(`${API_BASE}/api/image-quality/preflight`, { method: "POST", body: formData, signal });
    const raw = await response.text();
    let payload;
    try {
      payload = JSON.parse(raw);
    } catch {
      return { precheckStatus: "error", quality: null, error: `质量预检返回了无法解析的响应（${response.status}）。` };
    }
    if (response.ok && payload.success) {
      const quality = payload.data?.quality;
      const status = quality?.status;
      const reason = payload.data?.gate?.reason;
      const precheckStatus = status === "pass" ? "pass" : status === "warning" ? "warning" : status === "reject" && reason === "PROVISIONAL_QUALITY_THRESHOLD_NOT_ENFORCED" ? "provisional_reject" : status === "failed" ? "failed" : status === "unavailable" ? "unavailable" : "error";
      return { precheckStatus, quality, gate: payload.data?.gate || null, error: precheckStatus === "error" ? "质量预检返回了未知状态。" : null };
    }
    if ([413, 422].includes(response.status) && payload.error_code === "IMAGE_QUALITY_BLOCKED") {
      return { precheckStatus: "blocked", quality: payload.quality, blockedResponse: payload, httpStatus: response.status, error: payload.message || null };
    }
    return { precheckStatus: "error", quality: payload.data || null, error: payload.message || `质量预检请求失败（${response.status}）。` };
  } catch (error) {
    if (error?.name === "AbortError") return { precheckStatus: "unavailable", quality: null, error: "质量预检已取消。", aborted: true };
    return { precheckStatus: "unavailable", quality: null, error: "质量预检暂时不可用，不能视为通过。" };
  }
}

function patchCoreSampleQuery(params = {}) {
  return new URLSearchParams(Object.entries(params).filter(([, value]) => value !== "" && value != null));
}

function uploadPatchCoreSamples(files, metadata, signal) {
  const formData = new FormData();
  Array.from(files || []).forEach((file) => formData.append("files", file));
  Object.entries(metadata || {}).forEach(([key, value]) => {
    if (value != null) formData.append(key, typeof value === "object" ? JSON.stringify(value) : String(value));
  });
  return request("/api/patchcore-samples/upload", { method: "POST", body: formData, signal });
}

function runPatchCoreExperiment(modelId, file, signal) {
  const formData = new FormData();
  formData.append("model_id", modelId);
  formData.append("image", file);
  return request("/api/patchcore-experiments/infer", { method: "POST", body: formData, signal });
}

const AGENT_ID_FIELDS = ["record_id", "review_id", "case_id", "experiment_run_id"];

export function buildAgentAnalyzeRequest(input = {}) {
  const payload = { query: String(input.query || "").trim() };
  AGENT_ID_FIELDS.forEach((field) => {
    const value = input[field];
    if (value != null && String(value).trim()) payload[field] = String(value).trim();
  });
  payload.include_system_status = input.include_system_status === true;
  return payload;
}

export const api = {
  get: (path, options) => request(path, options),
  listModels: (params = {}, signal) => request(`/api/models?${new URLSearchParams(Object.entries(params).filter(([, value]) => value !== "" && value != null))}`, { signal }),
  registerPatchCoreModel: (payload, signal) => request("/api/models/patchcore/register", {
    method: "POST", headers: { "Content-Type": "application/json" }, signal, body: JSON.stringify(payload),
  }),
  validateModel: (modelId, payload = {}, signal) => request(`/api/models/${encodeURIComponent(modelId)}/validate`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal, body: JSON.stringify(payload),
  }),
  activateModel: (modelId, payload = {}, signal) => request(`/api/models/${encodeURIComponent(modelId)}/activate`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal, body: JSON.stringify(payload),
  }),
  getSystemHealth: (signal) => request("/api/system/health", { signal }),
  getImageQualityPolicy: (signal) => request("/api/image-quality/policy", { signal }),
  listDatasets: (params = {}, signal) => request(`/api/datasets/v1?${patchCoreSampleQuery({ ...params, paged: true })}`, { signal }),
  getDataset: (datasetId, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}`, { signal }),
  createDataset: (payload, signal) => request("/api/datasets/v1", { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  updateDataset: (datasetId, payload, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}`, { method:"PATCH", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  archiveDataset: (datasetId, payload, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}/archive`, { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  listDatasetItems: (datasetId, params = {}, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}/items?${patchCoreSampleQuery({ ...params, paged: true })}`, { signal }),
  previewDatasetImport: (datasetId, payload, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}/items/import-preview`, { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  applyDatasetImport: (datasetId, payload, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}/items/import-apply`, { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  createDatasetVersion: (datasetId, payload, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}/versions`, { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  listDatasetVersions: (datasetId, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}/versions`, { signal }),
  getDatasetVersion: (versionId, signal) => request(`/api/dataset-versions/${encodeURIComponent(versionId)}`, { signal }),
  getDatasetVersionSnapshot: (versionId, params = {}, signal) => request(`/api/dataset-versions/${encodeURIComponent(versionId)}/snapshot?${patchCoreSampleQuery(params)}`, { signal }),
  splitDatasetVersion: (versionId, payload, signal) => request(`/api/dataset-versions/${encodeURIComponent(versionId)}/split`, { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  validateDatasetVersion: (versionId, payload, signal) => request(`/api/dataset-versions/${encodeURIComponent(versionId)}/validate`, { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  freezeDatasetVersion: (versionId, payload, signal) => request(`/api/dataset-versions/${encodeURIComponent(versionId)}/freeze`, { method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(payload), signal }),
  getDatasetManifest: (versionId, params = {}, signal) => request(`/api/dataset-versions/${encodeURIComponent(versionId)}/manifest-summary?${patchCoreSampleQuery(params)}`, { signal }),
  verifyDatasetManifest: (versionId, signal) => request(`/api/dataset-versions/${encodeURIComponent(versionId)}/manifest/verify`, { method:"POST", signal }),
  getDatasetEvents: (datasetId, params = {}, signal) => request(`/api/datasets/${encodeURIComponent(datasetId)}/events?${patchCoreSampleQuery(params)}`, { signal }),
  getDatasetVersionEvents: (versionId, signal) => request(`/api/dataset-versions/${encodeURIComponent(versionId)}/events`, { signal }),
  listTrainingJobs: (params = {}, signal) => request(`/api/training/jobs?${patchCoreSampleQuery({ ...params, paged:true })}`, { signal }),
  getTrainingJob: (jobId, signal) => request(`/api/training/jobs/${encodeURIComponent(jobId)}`, { signal }),
  createTrainingJob: (payload, signal) => request("/api/training/jobs", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  updateTrainingJob: (jobId, payload, signal) => request(`/api/training/jobs/${encodeURIComponent(jobId)}`, { method:"PATCH", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  submitTrainingJob: (jobId, payload, signal) => request(`/api/training/jobs/${encodeURIComponent(jobId)}/submit`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  cancelTrainingJob: (jobId, payload, signal) => request(`/api/training/jobs/${encodeURIComponent(jobId)}/cancel`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  archiveTrainingJob: (jobId, payload, signal) => request(`/api/training/jobs/${encodeURIComponent(jobId)}/archive`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  listTrainingRuns: (params = {}, signal) => request(`/api/training/runs?${patchCoreSampleQuery({ ...params, paged:true })}`, { signal }),
  getTrainingRun: (runId, signal) => request(`/api/training/runs/${encodeURIComponent(runId)}`, { signal }),
  listJobRuns: (jobId, signal) => request(`/api/training/jobs/${encodeURIComponent(jobId)}/runs`, { signal }),
  getTrainingEvents: ({ runId, jobId, ...params }, signal) => request(runId ? `/api/training/runs/${encodeURIComponent(runId)}/events?${patchCoreSampleQuery(params)}` : `/api/training/jobs/${encodeURIComponent(jobId)}/events?${patchCoreSampleQuery(params)}`, { signal }),
  getTrainingLogsTail: (runId, params = {}, signal) => request(`/api/training/runs/${encodeURIComponent(runId)}/logs/tail?${patchCoreSampleQuery(params)}`, { signal }),
  getTrainingArtifacts: (runId, params = {}, signal) => request(`/api/training/runs/${encodeURIComponent(runId)}/artifacts?${patchCoreSampleQuery(params)}`, { signal }),
  getTrainingCheckpoints: (runId, params = {}, signal) => request(`/api/training/runs/${encodeURIComponent(runId)}/checkpoints?${patchCoreSampleQuery(params)}`, { signal }),
  verifyTrainingCheckpoint: (checkpointId, signal) => request(`/api/training/checkpoints/${encodeURIComponent(checkpointId)}/verify`, { method:"POST", signal }),
  retryTrainingRun: (runId, payload, signal) => request(`/api/training/runs/${encodeURIComponent(runId)}/retry`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  resumeTrainingRun: (runId, payload, signal) => request(`/api/training/runs/${encodeURIComponent(runId)}/resume`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  cancelTrainingRun: (runId, payload, signal) => request(`/api/training/runs/${encodeURIComponent(runId)}/cancel`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  getTrainingQueueSummary: (signal) => request("/api/training/queue/summary", { signal }),
  listTrainingWorkers: (signal) => request("/api/training/workers", { signal }),
  getTrainingWorker: (workerId, signal) => request(`/api/training/workers/${encodeURIComponent(workerId)}`, { signal }),
  getTrainingResourceSummary: (signal) => request("/api/training/resources/summary", { signal }),
  listTrainingAdapters: (signal) => request("/api/training/adapters", { signal }),
  listTrainableDatasetVersions: (params = {}, signal) => request(`/api/training/datasets/eligible?${patchCoreSampleQuery(params)}`, { signal }),
  listModelCandidates: (params = {}, signal) => request(`/api/model-candidates?${patchCoreSampleQuery(params)}`, { signal }),
  getModelCandidate: (candidateId, signal) => request(`/api/model-candidates/${encodeURIComponent(candidateId)}`, { signal }),
  getModelReleaseConfig: (signal) => request("/api/model-release/config", { signal }),
  listModelReleases: (params = {}, signal) => request(`/api/model-releases?${patchCoreSampleQuery(params)}`, { signal }),
  getModelRelease: (releaseId, signal) => request(`/api/model-releases/${encodeURIComponent(releaseId)}`, { signal }),
  createModelRelease: (payload, signal) => request("/api/model-releases", { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  modelReleaseAction: (releaseId, action, payload, signal) => request(`/api/model-releases/${encodeURIComponent(releaseId)}/${action}`, { method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload), signal }),
  getModelReleaseEvents: (releaseId, signal) => request(`/api/model-releases/${encodeURIComponent(releaseId)}/events`, { signal }),
  getModelReleaseAttempts: (releaseId, signal) => request(`/api/model-releases/${encodeURIComponent(releaseId)}/attempts`, { signal }),
  listModelAssignments: (signal) => request("/api/model-assignments", { signal }),
  listModelRegistry: (signal) => request("/api/model-registry", { signal }),
  verifyRegisteredModel: (modelId, version, signal) => request(`/api/model-registry/${encodeURIComponent(modelId)}/${encodeURIComponent(version)}/verify`, { method:"POST", signal }),
  getDemoStatus: (signal) => request("/api/system/demo-status", { signal }),
  getAgentCapabilities: (signal) => request("/api/agent/capabilities", { signal }),
  getAgentStatus: (signal) => request("/api/agent/status", { signal }),
  analyzeAgent: (payload, signal) => request("/api/agent/analyze", {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(buildAgentAnalyzeRequest(payload)),
  }),
  listPatchCoreExperimentalModels: (signal) => request("/api/patchcore-experiments/models", { signal }),
  getPatchCoreExperimentalModel: (modelId, signal) => request(`/api/patchcore-experiments/models/${encodeURIComponent(modelId)}`, { signal }),
  getPatchCoreExperimentEvaluation: (modelId, signal) => request(`/api/patchcore-experiments/models/${encodeURIComponent(modelId)}/evaluation`, { signal }),
  runPatchCoreExperiment,
  listPatchCoreExperimentRuns: (params = {}, signal) => request(`/api/patchcore-experiments/runs?${new URLSearchParams(Object.entries(params).filter(([, value]) => value !== "" && value != null))}`, { signal }),
  getPatchCoreExperimentRun: (runId, signal) => request(`/api/patchcore-experiments/runs/${encodeURIComponent(runId)}`, { signal }),
  uploadPatchCoreSamples,
  listPatchCoreSamples: (params = {}, signal) => request(`/api/patchcore-samples?${patchCoreSampleQuery(params)}`, { signal }),
  getPatchCoreSampleSummary: (signal) => request("/api/patchcore-samples/summary", { signal }),
  getPatchCoreSample: (sampleId, signal) => request(`/api/patchcore-samples/${encodeURIComponent(sampleId)}`, { signal }),
  getPatchCoreSampleEvents: (sampleId, signal) => request(`/api/patchcore-samples/${encodeURIComponent(sampleId)}/events`, { signal }),
  submitPatchCoreSampleReview: (sampleId, payload, signal) => request(`/api/patchcore-samples/${encodeURIComponent(sampleId)}/submit-review`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal, body: JSON.stringify(payload),
  }),
  excludePatchCoreSample: (sampleId, payload, signal) => request(`/api/patchcore-samples/${encodeURIComponent(sampleId)}/exclude`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal, body: JSON.stringify(payload),
  }),
  archivePatchCoreSample: (sampleId, payload, signal) => request(`/api/patchcore-samples/${encodeURIComponent(sampleId)}/archive`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal, body: JSON.stringify(payload),
  }),
  requestPatchCoreSampleRereview: (sampleId, payload, signal) => request(`/api/patchcore-samples/${encodeURIComponent(sampleId)}/request-rereview`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal, body: JSON.stringify(payload),
  }),
  getInspectionResult: (recordId) => request(`/api/records/${encodeURIComponent(recordId)}/inspection-result`),
  assessImageQuality,
  post: (path, body) =>
    request(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {}),
    }),
  delete: (path) => request(path, { method: "DELETE" }),
  upload: (path, formData) => request(path, { method: "POST", body: formData }),
  listReviewTasks: (params = {}, signal) => request(`/api/reviews?${new URLSearchParams(Object.entries(params).filter(([, value]) => value !== "" && value != null))}`, { signal }),
  getReviewTask: (reviewId, signal) => request(`/api/reviews/${encodeURIComponent(reviewId)}`, { signal }),
  getReviewEvents: (reviewId, signal) => request(`/api/reviews/${encodeURIComponent(reviewId)}/events`, { signal }),
  startReviewTask: (reviewId, rowVersion, signal) => request(`/api/reviews/${encodeURIComponent(reviewId)}/start`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify({ expected_row_version: rowVersion }),
  }),
  cancelReviewTask: (reviewId, payload, signal) => request(`/api/reviews/${encodeURIComponent(reviewId)}/cancel`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(payload),
  }),
  completeReviewTask: (reviewId, payload, signal) => request(`/api/reviews/${encodeURIComponent(reviewId)}/complete`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(payload),
  }),
  listCaseCandidates: (params = {}, signal) => request(`/api/case-candidates?${new URLSearchParams(Object.entries(params).filter(([, value]) => value !== "" && value != null))}`, { signal }),
  getCaseCandidate: (candidateId, signal) => request(`/api/case-candidates/${encodeURIComponent(candidateId)}`, { signal }),
  getCaseCandidateEvents: (candidateId, signal) => request(`/api/case-candidates/${encodeURIComponent(candidateId)}/events`, { signal }),
  approveCaseCandidate: (candidateId, payload, signal) => request(`/api/case-candidates/${encodeURIComponent(candidateId)}/approve`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(payload),
  }),
  rejectCaseCandidate: (candidateId, payload, signal) => request(`/api/case-candidates/${encodeURIComponent(candidateId)}/reject`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(payload),
  }),
  archiveCaseCandidate: (candidateId, payload, signal) => request(`/api/case-candidates/${encodeURIComponent(candidateId)}/archive`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(payload),
  }),
  listCases: (params = {}, signal) => request(`/api/cases?${new URLSearchParams(Object.entries(params).filter(([, value]) => value !== "" && value != null))}`, { signal }),
  getCase: (caseId, signal) => request(`/api/cases/${encodeURIComponent(caseId)}`, { signal }),
  getCaseEvents: (caseId, signal) => request(`/api/cases/${encodeURIComponent(caseId)}/events`, { signal }),
  updateCase: (caseId, payload, signal) => request(`/api/cases/${encodeURIComponent(caseId)}`, {
    method: "PATCH", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(payload),
  }),
  publishCase: (caseId, payload, signal) => request(`/api/cases/${encodeURIComponent(caseId)}/publish`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(payload),
  }),
  archiveCase: (caseId, payload, signal) => request(`/api/cases/${encodeURIComponent(caseId)}/archive`, {
    method: "POST", headers: { "Content-Type": "application/json" }, signal,
    body: JSON.stringify(payload),
  }),
};

export function assetUrl(url) {
  if (!url) return "";
  if (url.startsWith("http")) return url;
  return `${API_BASE}${url}`;
}
