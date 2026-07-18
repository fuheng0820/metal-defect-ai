import { adaptImageQualityAssessment, adaptImageQualityBlockedResponse } from "./imageQuality.js";

const SUBMITTABLE = new Set(["pass", "warning", "provisional_reject"]);

export function createPendingFile(file, urlApi = URL) {
  return {
    id: globalThis.crypto?.randomUUID?.() || `FILE_${Date.now()}_${Math.random().toString(36).slice(2)}`,
    file,
    filename: file.name,
    previewUrl: urlApi.createObjectURL(file),
    precheckStatus: "idle",
    quality: null,
    blockedReceipt: null,
    error: null,
    selected: true,
    inferenceStatus: "idle",
    requestToken: 0,
    controller: null,
    qualitySource: "precheck",
  };
}

export function disposePendingFile(item, urlApi = URL) {
  item.selected = false;
  item.requestToken += 1;
  item.controller?.abort();
  item.controller = null;
  if (item.previewUrl) urlApi.revokeObjectURL(item.previewUrl);
  item.previewUrl = null;
  item.quality = null;
  item.blockedReceipt = null;
  item.error = null;
}

export async function precheckItems(items, assess, options = {}) {
  const concurrency = Math.min(Math.max(Number(options.concurrency) || 3, 1), 4);
  const queue = items.filter((item) => item.selected);
  let cursor = 0;
  async function worker() {
    while (cursor < queue.length) {
      const item = queue[cursor++];
      if (!item.selected) continue;
      const token = ++item.requestToken;
      item.controller?.abort();
      item.controller = new AbortController();
      item.precheckStatus = "checking";
      item.quality = null;
      item.blockedReceipt = null;
      item.error = null;
      options.onUpdate?.(item);
      const outcome = await assess(item.file, item.controller.signal);
      if (!item.selected || token !== item.requestToken) continue;
      item.controller = null;
      item.precheckStatus = validStatus(outcome.precheckStatus);
      item.quality = outcome.quality ? adaptImageQualityAssessment(outcome.quality) : null;
      item.blockedReceipt = outcome.blockedResponse ? adaptImageQualityBlockedResponse(outcome.blockedResponse, outcome.httpStatus) : null;
      item.error = outcome.error || null;
      options.onUpdate?.(item);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, queue.length) }, () => worker()));
  return items;
}

export function qualitySummary(items) {
  const counts = { total: items.length, pass: 0, warning: 0, provisional_reject: 0, blocked: 0, unavailable: 0, failed: 0, error: 0, checking: 0, idle: 0, submittable: 0 };
  items.forEach((item) => {
    const status = validStatus(item.precheckStatus);
    counts[status] += 1;
    if (item.selected && SUBMITTABLE.has(status)) counts.submittable += 1;
  });
  return counts;
}

export function submittableItems(items) {
  return items.filter((item) => item.selected && SUBMITTABLE.has(item.precheckStatus));
}

export function applyFinalQuality(item, displayResult) {
  const previousStatus = item.quality?.status || null;
  const finalQuality = displayResult.quality?.v1?.available ? displayResult.quality.v1 : null;
  item.quality = finalQuality;
  item.qualitySource = "backend_final";
  item.qualityStatusUpdated = Boolean(previousStatus && finalQuality?.status && previousStatus !== finalQuality.status);
  displayResult.qualityStatusUpdated = item.qualityStatusUpdated;
  return displayResult;
}

export function isDetectionEnabled(items, running = false) {
  const summary = qualitySummary(items);
  return !running && summary.checking === 0 && summary.idle === 0 && summary.submittable > 0;
}

function validStatus(value) {
  return ["idle", "checking", "pass", "warning", "provisional_reject", "blocked", "unavailable", "failed", "error"].includes(value) ? value : "error";
}
