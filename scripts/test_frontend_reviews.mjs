import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null };
const calls = [];
globalThis.fetch = async (url, options = {}) => {
  calls.push({ url, options });
  return { ok: true, status: 200, text: async () => JSON.stringify({ success: true, message: "ok", data: {} }) };
};

const { api } = await import("../frontend/src/api/client.js");
const {
  adaptReviewEvent, adaptReviewList, adaptReviewTask, eventPayloadSummary, outcomeText, priorityText, reasonCodeText, sourceText, statusText,
} = await import("../frontend/src/adapters/review.js");
const {
  applyDefectDecision, isValidCancelReason, mapApiValidationErrors, renderActionArea, renderEventTimeline, renderReviewDetailContent,
  renderReviewListContent, reviewDefectReference, sortReviewEvents, validateConclusionDraft,
} = await import("../frontend/src/pages/Reviews/index.js");
const { adaptInspectionResult } = await import("../frontend/src/adapters/inspectionResult.js");

const rawTask = {
  review_id: "REV_TEST", record_id: "REC_TEST", status: "pending", priority: "urgent", source: "combined",
  reasons: ["REVIEW_PRIORITY_DEFAULTED", "UNKNOWN_CODE"], assigned_to: null, created_at: "2026-07-12T10:00:00",
  updated_at: "2026-07-12T10:00:00", started_at: null, completed_at: null, outcome: null, final_label: null,
  review_note: null, row_version: 3,
};
const task = adaptReviewTask(rawTask);
const list = adaptReviewList({ items: [rawTask], total: 1, limit: 20, offset: 0 });
assert.equal(list.items[0].reviewId, "REV_TEST");
assert.equal(statusText("pending"), "待复核");
assert.equal(statusText("in_review"), "复核中");
assert.equal(priorityText("urgent"), "紧急");
assert.equal(sourceText("combined"), "多信号联合触发");
assert.match(reasonCodeText("UNKNOWN_CODE"), /UNKNOWN_CODE/);
assert.equal(outcomeText("rejected"), "当前样本或证据不适合形成明确结论");
assert.doesNotMatch(outcomeText("rejected"), /产品不合格|判废/);
assert.match(renderReviewListContent(adaptReviewList({ items: [], total: 0, limit: 20, offset: 0 })), /暂无复核任务/);

const pendingActions = renderActionArea(task);
assert.match(pendingActions, /开始复核/);
assert.match(pendingActions, /取消任务/);
assert.doesNotMatch(pendingActions, /完成复核按钮|final_label/);
const reviewResult = {
  defects: [
    { id: "D1", className: "scratch", confidence: 0.61, bboxXyxy: [1, 2, 20, 30], geometry: { areaRatio: 0.12 } },
    { id: "D2", className: "pit", confidence: 0.78, bboxXyxy: [4, 5, 18, 22], geometry: {} },
  ],
  modelRuns: { detection: { status: "succeeded" } },
};
const inReviewActions = renderActionArea({ ...task, status: "in_review" }, reviewResult);
assert.doesNotMatch(inReviewActions, /id="start-review"/);
assert.match(inReviewActions, /id="review-conclusion-form"/);
assert.match(inReviewActions, /D1|scratch|0.61|bbox/);
assert.match(inReviewActions, /确认该缺陷实例及原模型类别|模型误检|暂无法确认/);
assert.doesNotMatch(inReviewActions, /type="radio"[^>]*checked/);
assert.match(inReviewActions, /当前无统一类别 API/);
assert.match(inReviewActions, /取消任务/);
assert.doesNotMatch(renderActionArea({ ...task, status: "completed" }), /id="start-review"|id="cancel-review"/);
assert.doesNotMatch(renderActionArea({ ...task, status: "cancelled" }), /id="start-review"|id="cancel-review"|id="complete-review"/);
assert.match(pendingActions, /尚未接入身份认证与权限系统/);
assert.doesNotMatch(pendingActions, /管理员|admin/);
assert.equal(isValidCancelReason(""), false);
assert.equal(isValidCancelReason("  "), false);
assert.equal(isValidCancelReason("重复任务"), true);
assert.equal(isValidCancelReason("x".repeat(1001)), false);

const finalInput = { disabled: false, value: "old-class" };
const guidance = { textContent: "" };
const fakeCard = { querySelector: (selector) => selector === ".defect-final-class" ? finalInput : guidance };
applyDefectDecision(fakeCard, "false_positive");
assert.equal(finalInput.disabled, true);
assert.equal(finalInput.value, "");
assert.match(guidance.textContent, /不代表产品合格/);
finalInput.value = "stale";
applyDefectDecision(fakeCard, "unresolved");
assert.equal(finalInput.value, "");
assert.match(guidance.textContent, /不会作为确定标签/);
applyDefectDecision(fakeCard, "corrected");
assert.equal(finalInput.disabled, false);

await api.startReviewTask("REV_TEST", 3);
await api.cancelReviewTask("REV_TEST", { cancel_reason: "重复任务", expected_row_version: 4 });
assert.deepEqual(JSON.parse(calls.at(-2).options.body), { expected_row_version: 3 });
assert.deepEqual(JSON.parse(calls.at(-1).options.body), { cancel_reason: "重复任务", expected_row_version: 4 });
assert.ok(!calls.at(-1).options.body.includes("actor_id"));

const validDraft = {
  recordDecision: "corrected", overallNote: "人工复核后修正一处并排除一处误检。", detectionStatus: "succeeded", expectedRowVersion: 3,
  defectReviews: [
    { defect_id: "D1", original_class: "scratch", decision: "corrected", final_class: "crack", note: "纹理连续" },
    { defect_id: "D2", original_class: "pit", decision: "false_positive", final_class: null, note: null },
  ],
};
const validConclusion = validateConclusionDraft(validDraft);
assert.equal(validConclusion.valid, true);
assert.deepEqual(validConclusion.payload, {
  conclusion: {
    schema_version: "1.0", record_decision: "corrected", defect_reviews: validDraft.defectReviews,
    overall_note: validDraft.overallNote, provisional: false,
  },
  expected_row_version: 3,
});
await api.completeReviewTask("REV_TEST", validConclusion.payload);
assert.match(calls.at(-1).url, /\/api\/reviews\/REV_TEST\/complete$/);
assert.deepEqual(JSON.parse(calls.at(-1).options.body), validConclusion.payload);
assert.ok(!calls.at(-1).options.body.includes("actor_id"));

assert.equal(validateConclusionDraft({ ...validDraft, defectReviews: [{ ...validDraft.defectReviews[0], decision: "", final_class: null }] }).valid, false);
assert.equal(validateConclusionDraft({ ...validDraft, defectReviews: [{ ...validDraft.defectReviews[0], final_class: null }] }).valid, false);
assert.equal(validateConclusionDraft({ ...validDraft, defectReviews: [{ ...validDraft.defectReviews[0], final_class: "scratch" }] }).valid, false);
assert.equal(validateConclusionDraft({ ...validDraft, recordDecision: "confirmed" }).valid, false);
assert.equal(validateConclusionDraft({ ...validDraft, recordDecision: "unresolved" }).valid, false);
const rejected = validateConclusionDraft({ ...validDraft, recordDecision: "rejected", defectReviews: validDraft.defectReviews.map((item) => ({ ...item, decision: "", final_class: null })) });
assert.equal(rejected.valid, true);
assert.deepEqual(rejected.payload.conclusion.defect_reviews, []);
assert.equal(validateConclusionDraft({ ...validDraft, recordDecision: "rejected", overallNote: "", defectReviews: [] }).valid, false);
assert.equal(validateConclusionDraft({ recordDecision: "confirmed", overallNote: "确认无缺陷", defectReviews: [], detectionStatus: "failed", expectedRowVersion: 2 }).valid, false);
assert.equal(reviewDefectReference({ id: "D1" }, 0, reviewResult.defects), "D1");
assert.equal(reviewDefectReference({ id: "DUP" }, 0, [{ id: "DUP" }, { id: "DUP" }]), "legacy_index:0");
assert.deepEqual(mapApiValidationErrors({ data: { details: [{ loc: ["body", "conclusion", "defect_reviews", 1, "decision"], msg: "invalid" }] } }), { defectErrors: { 1: ["invalid"] }, globalErrors: [] });

globalThis.fetch = async () => ({ ok: false, status: 409, text: async () => JSON.stringify({ success: false, message: "conflict", data: {} }) });
await assert.rejects(() => api.startReviewTask("REV_TEST", 3), (error) => error.status === 409);
globalThis.fetch = async () => ({ ok: false, status: 404, text: async () => JSON.stringify({ success: false, message: "missing", data: {} }) });
await assert.rejects(() => api.getReviewTask("REV_MISSING"), (error) => error.status === 404);

const events = sortReviewEvents([
  adaptReviewEvent({ event_id: "2", review_id: "REV_TEST", event_type: "STARTED", created_at: "2026-07-12T11:00:00", payload: {} }),
  adaptReviewEvent({ event_id: "1", review_id: "REV_TEST", event_type: "CREATED", created_at: "2026-07-12T10:00:00", payload: { automatic: true } }),
]);
const timeline = renderEventTimeline(events);
assert.ok(timeline.indexOf("CREATED") < timeline.indexOf("STARTED"));
assert.doesNotMatch(timeline, /\{.*automatic/);
assert.match(eventPayloadSummary({ record_decision: "corrected", defect_review_count: 2, overall_note: "done" }), /人工修正结论.*2 条.*复核说明/);

const legacyResult = adaptInspectionResult({ record_id: "REC_TEST", model: { weights_path: "C:\\private\\model.pt" } });
const detailHtml = renderReviewDetailContent({ ...task, status: "completed", outcome: "rejected" }, legacyResult, events);
assert.match(detailHtml, /原始检测结果（只读）/);
assert.match(detailHtml, /该检测结果已关联正式人工复核任务/);
assert.doesNotMatch(detailHtml, /weights_path|C:\\private|产品不合格/);

const completedTask = adaptReviewTask({ ...rawTask, status: "completed", outcome: "corrected", legacy_final_label: "legacy", conclusion: {
  schema_version: "1.0", record_decision: "corrected", overall_note: "已完成人工复核", reviewed_at: "2026-07-12T12:00:00",
  provisional: false, defect_reviews: [{ defect_id: "D1", decision: "corrected", original_class: "scratch", final_class: "crack", note: "确认" }],
} });
const completedHtml = renderActionArea(completedTask, reviewResult);
assert.match(completedHtml, /结构化复核结论|已完成人工复核|修正为：crack/);
assert.doesNotMatch(completedHtml, /id="complete-review"|id="cancel-review"/);
assert.match(renderActionArea({ ...task, status: "completed", outcome: "confirmed", warnings: ["LEGACY_CONCLUSION"] }), /历史兼容记录|不会根据旧字段伪造实例级判断/);

console.log("FRONTEND REVIEWS CHECK PASSED");
