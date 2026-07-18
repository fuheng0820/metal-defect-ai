import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null };
const calls = [];
globalThis.fetch = async (url, options = {}) => {
  calls.push({ url, options });
  return { ok: true, status: 200, text: async () => JSON.stringify({ success: true, message: "ok", data: {} }) };
};

const { api } = await import("../frontend/src/api/client.js");
const {
  adaptCaseCandidate, adaptCaseCandidateEvent, adaptCaseCandidateList, candidateReasonText, candidateStatusText,
  candidateTypeText, eligibilityText,
} = await import("../frontend/src/adapters/caseCandidate.js");
const {
  collectNormalizedClasses, renderCandidateActions, renderCandidateDetailContent, renderCandidateEventTimeline,
  renderCandidateListContent, sortCandidateEvents,
} = await import("../frontend/src/pages/CaseCandidates/index.js");

const raw = {
  candidate_id: "CAND_TEST", record_id: "REC_TEST", review_id: "REV_TEST", status: "pending_review",
  candidate_type: "corrected_case", image_url: "/storage/uploads/test.jpg", source_model_id: "detector",
  source_model_version: "1.0", original_prediction: {
    schema_version: "1.0", result_status: "completed", risk_level: "medium", quality_status: "pass",
    defects: [{ defect_id: "D1", class_name: "scratch", confidence: 0.82, bbox_xyxy: { x1: 1, y1: 2, x2: 3, y2: 4 }, mask_reference_status: "unavailable", geometry: { area_ratio: 0.1 } }],
  },
  review_conclusion: {
    schema_version: "1.0", record_decision: "corrected", overall_note: "人工修正", reviewed_at: "2026-07-13T10:00:00",
    defect_reviews: [{ defect_id: "D1", original_class: "scratch", decision: "corrected", final_class: "划伤自由文本", note: "连续纹理" }],
  },
  training_eligibility: "conditionally_eligible",
  task_eligibility: { classification: "conditional", detection: "conditional", segmentation: "not_eligible", anomaly_detection: "unknown" },
  eligibility_reasons: ["CLASS_UNVALIDATED", "SEGMENTATION_MASK_UNAVAILABLE"],
  class_summary: {
    original_classes: { scratch: 1 }, final_classes: { "划伤自由文本": 1 }, false_positive_count: 0, unresolved_count: 0,
    entries: [{ defect_id: "D1", original_class: "scratch", raw_final_class: "划伤自由文本", normalized_class: null, class_validation_status: "unvalidated" }],
  },
  normalized_class: null, normalized_classes: null, class_validation_status: "unvalidated",
  class_validation_message: "修正类别来自自由文本，尚未经过统一类别目录校验。",
  created_at: "2026-07-13T10:00:00", updated_at: "2026-07-13T10:00:00", row_version: 2,
};

const candidate = adaptCaseCandidate(raw);
assert.equal(candidate.candidateId, "CAND_TEST");
assert.equal(candidate.originalPrediction.defects[0].className, "scratch");
assert.equal(candidate.reviewConclusion.defectReviews[0].finalClass, "划伤自由文本");
assert.equal(candidate.taskEligibility.detection, "conditional");
assert.equal(adaptCaseCandidate({ image_url: "C:\\private\\image.jpg" }).imageUrl, null);
assert.equal(adaptCaseCandidateList({ items: [raw], total: 1, limit: 20, offset: 0 }).total, 1);
assert.equal(candidateStatusText("pending_review"), "待审批");
assert.equal(candidateTypeText("false_positive_case"), "误检案例");
assert.equal(eligibilityText("conditionally_eligible"), "有条件可用");
assert.match(candidateReasonText("UNKNOWN_REASON"), /UNKNOWN_REASON/);

const listHtml = renderCandidateListContent(adaptCaseCandidateList({ items: [raw], total: 1, limit: 20, offset: 0 }));
assert.match(listHtml, /CAND_TEST|修正案例|有条件可用|查看详情/);
assert.match(renderCandidateListContent(adaptCaseCandidateList({ items: [], total: 0, limit: 20, offset: 0 })), /暂无案例候选/);

const actionHtml = renderCandidateActions(candidate);
assert.match(actionHtml, /审批候选|拒绝候选|当前没有统一类别目录|划伤自由文本/);
assert.match(actionHtml, /审批本身不会使其自动通过类别校验/);
assert.doesNotMatch(actionHtml, /管理员|actor_id/);
assert.doesNotMatch(renderCandidateActions({ ...candidate, status: "approved", approvalNote: "通过" }), /审批候选|拒绝候选/);
assert.match(renderCandidateActions({ ...candidate, status: "approved", approvalNote: "通过" }), /归档候选/);
assert.doesNotMatch(renderCandidateActions({ ...candidate, status: "archived" }), /id="archive-candidate"|审批候选|拒绝候选/);

const normalizedInputs = [
  { dataset: { rawClass: "划伤自由文本" }, value: "scratch" },
  { dataset: { rawClass: "空值" }, value: "  " },
];
assert.deepEqual(collectNormalizedClasses({ querySelectorAll: () => normalizedInputs }), { "划伤自由文本": "scratch" });

await api.listCaseCandidates({ status: "pending_review", candidate_type: "corrected_case", limit: 20, offset: 0 });
assert.match(calls.at(-1).url, /\/api\/case-candidates\?status=pending_review&candidate_type=corrected_case&limit=20&offset=0$/);
await api.approveCaseCandidate("CAND_TEST", { approval_note: "允许后续准备", normalized_classes: { "划伤自由文本": "scratch" }, expected_row_version: 2 });
assert.match(calls.at(-1).url, /\/api\/case-candidates\/CAND_TEST\/approve$/);
assert.deepEqual(JSON.parse(calls.at(-1).options.body), { approval_note: "允许后续准备", normalized_classes: { "划伤自由文本": "scratch" }, expected_row_version: 2 });
await api.rejectCaseCandidate("CAND_TEST", { rejection_reason: "证据不足", expected_row_version: 2 });
assert.deepEqual(JSON.parse(calls.at(-1).options.body), { rejection_reason: "证据不足", expected_row_version: 2 });
await api.archiveCaseCandidate("CAND_TEST", { archive_note: null, expected_row_version: 3 });
assert.deepEqual(JSON.parse(calls.at(-1).options.body), { archive_note: null, expected_row_version: 3 });
assert.ok(!calls.slice(-3).some((call) => call.options.body.includes("actor_id")));

const events = sortCandidateEvents([
  adaptCaseCandidateEvent({ event_id: "2", event_type: "APPROVED", from_status: "pending_review", to_status: "approved", payload: { approval_note: "通过" }, created_at: "2026-07-13T11:00:00" }),
  adaptCaseCandidateEvent({ event_id: "1", event_type: "CREATED", from_status: null, to_status: "pending_review", payload: { automatic: true }, created_at: "2026-07-13T10:00:00" }),
]);
const timeline = renderCandidateEventTimeline(events);
assert.ok(timeline.indexOf("创建候选") < timeline.indexOf("审批候选"));
assert.match(timeline, /由已完成复核自动生成|审批说明：通过|当前无身份认证/);
assert.doesNotMatch(timeline, /\{.*automatic/);

const detailHtml = renderCandidateDetailContent(candidate, events);
assert.match(detailHtml, /案例候选不是正式训练数据。.*审批仅表示允许进入后续数据准备流程。/s);
assert.match(detailHtml, /原始检测摘要（只读）|人工复核结论（只读）|分类|检测|分割|异常检测|候选审计事件/);
assert.match(detailHtml, /scratch|划伤自由文本|连续纹理/);
assert.doesNotMatch(detailHtml, /weights_path|dataset item|YOLO|PatchCore/);

globalThis.fetch = async () => ({ ok: false, status: 409, text: async () => JSON.stringify({ success: false, message: "版本冲突", data: {} }) });
await assert.rejects(() => api.approveCaseCandidate("CAND_TEST", { approval_note: "x", expected_row_version: 1 }), (error) => error.status === 409);
globalThis.fetch = async () => ({ ok: false, status: 422, text: async () => JSON.stringify({ success: false, message: "请求参数不合法。", data: { details: [{ loc: ["body", "approval_note"], msg: "String should have at least 1 character" }] } }) });
await assert.rejects(() => api.approveCaseCandidate("CAND_TEST", { approval_note: "", expected_row_version: 2 }), (error) => error.status === 422 && error.data.details.length === 1);

console.log("FRONTEND CASE CANDIDATES CHECK PASSED");
