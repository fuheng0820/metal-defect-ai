import assert from "node:assert/strict";

globalThis.localStorage = { getItem: () => null };
const calls = [];
globalThis.fetch = async (url, options = {}) => {
  calls.push({ url, options });
  return { ok: true, status: 200, text: async () => JSON.stringify({ success: true, message: "ok", data: {} }) };
};

const { api } = await import("../frontend/src/api/client.js");
const {
  adaptFormalCase, adaptFormalCaseEvent, adaptFormalCaseList, caseStatusText, evidenceStatusText,
  finalClassSummaryText, formalCaseTypeText, trainingRelevanceText,
} = await import("../frontend/src/adapters/formalCase.js");
const {
  collectMetadataChanges, publishBlockers, renderCaseActions, renderCaseDetailContent, renderCaseEventTimeline,
  renderCaseListContent, sortCaseEvents,
} = await import("../frontend/src/pages/Cases/index.js");

const raw = {
  case_id: "CASE_TEST", candidate_id: "CAND_TEST", record_id: "REC_TEST", review_id: "REV_TEST",
  case_version: 2, row_version: 3, status: "draft", case_type: "corrected_case", title: "修正缺陷案例",
  material_type: "steel", material_grade: "Q235", process_type: "rolling", batch_id: "B1", equipment_info: "Line camera",
  final_class_summary: {
    confirmed_classes: { pit: 1 }, corrected_classes: { "自由裂纹": 1 }, normalized_corrected_classes: { crack: 1 },
    false_positive_count: 1, unresolved_count: 0, class_validation_status: "validated",
    instances: [{ defect_id: "D1", original_class: "scratch", decision: "corrected", raw_final_class: "自由裂纹", normalized_class: "crack", effective_final_class: "crack", note: "连续纹理" }],
  },
  defect_summary: { defect_count: 1, instances: [{ defect_id: "D1", original_class: "scratch", confidence: 0.82, bbox_xyxy: { coordinates: [1, 2, 3, 4], coordinate_space: "pixel" }, mask_reference: "/storage/outputs/mask.png" }] },
  geometry_summary: { measurement_basis: "pixel", instances: [{ defect_id: "D1", area_ratio: 0.1, length_px: 20 }] },
  quality_summary: { status: "pass", score: 91 }, risk_summary: { level: "medium", score: 0.5 },
  confidence_summary: { status: "caution", decision: "review", system_score: 0.7 },
  model_summary: { detection: { model_id: "detector", model_name: "Detector", model_version: "1.2.3", status: "succeeded" } },
  source_image_ref: "/storage/uploads/test.png", artifact_refs: { result_overlay: "/storage/outputs/result.png", private: "C:\\private\\x.png" },
  review_conclusion: { record_decision: "corrected", overall_note: "人工修正", reviewed_at: "2026-07-13T10:00:00", defect_reviews: [{ defect_id: "D1", original_class: "scratch", decision: "corrected", final_class: "自由裂纹", note: "连续纹理" }] },
  candidate_summary: { candidate_status_at_creation: "approved", candidate_type: "corrected_case", class_validation_status: "validated", approval_note: "允许形成案例" },
  task_eligibility: { classification: "eligible", detection: "conditional", segmentation: "not_eligible", anomaly_detection: "unknown" },
  evidence_status: "partial", training_relevance: "conditional",
  created_at: "2026-07-13T09:00:00", updated_at: "2026-07-13T11:00:00", published_at: null, archived_at: null,
};

const formalCase = adaptFormalCase(raw);
assert.equal(formalCase.caseId, "CASE_TEST");
assert.equal(formalCase.caseVersion, 2);
assert.equal(formalCase.artifactRefs.result_overlay, "/storage/outputs/result.png");
assert.equal(formalCase.artifactRefs.private, undefined);
assert.equal(adaptFormalCaseList({ items: [raw], total: 1, limit: 20, offset: 0 }).items[0].title, "修正缺陷案例");
assert.equal(caseStatusText("draft"), "案例草稿");
assert.equal(caseStatusText("published"), "已发布案例");
assert.equal(caseStatusText("archived"), "已归档案例");
assert.equal(formalCaseTypeText("corrected_case"), "修正案例");
assert.equal(evidenceStatusText("partial"), "证据部分完整");
assert.equal(trainingRelevanceText("conditional"), "有条件用于后续数据准备");
assert.match(finalClassSummaryText(raw.final_class_summary), /pit × 1.*crack × 1.*误检 × 1/);

const listHtml = renderCaseListContent(adaptFormalCaseList({ items: [raw], total: 1, limit: 20, offset: 0 }));
assert.match(listHtml, /CASE_TEST|修正缺陷案例|案例草稿|v2|steel|Q235|rolling|证据部分完整|有条件用于后续数据准备|查看详情/);
assert.match(renderCaseListContent(adaptFormalCaseList({ items: [], total: 0, limit: 20, offset: 0 })), /暂无正式案例/);

const draftActions = renderCaseActions(formalCase);
assert.match(draftActions, /编辑草稿元数据|保存并生成新内容版本|发布案例|归档草稿/);
assert.doesNotMatch(draftActions, /actor_id|管理员/);
assert.deepEqual(publishBlockers(formalCase), []);
assert.deepEqual(publishBlockers({ ...formalCase, title: null, materialType: null, evidenceStatus: "unknown" }), ["填写标题", "填写材料类型，未知时明确填写 unknown", "证据状态不能为 unknown"]);
assert.doesNotMatch(renderCaseActions({ ...formalCase, status: "published" }), /case-metadata-form|publish-case-form/);
assert.match(renderCaseActions({ ...formalCase, status: "published" }), /归档已发布案例/);
assert.doesNotMatch(renderCaseActions({ ...formalCase, status: "archived" }), /archive-case-form|case-metadata-form|publish-case-form/);

const fieldValues = {
  "#case-title": "修正缺陷案例 v2", "#case-material-type": "steel", "#case-material-grade": "Q235",
  "#case-process-type": "rolling", "#case-batch-id": "", "#case-equipment-info": "Line camera",
};
assert.deepEqual(collectMetadataChanges({ querySelector: (selector) => ({ value: fieldValues[selector] }) }, formalCase), { title: "修正缺陷案例 v2", batch_id: null });

await api.listCases({ status: "draft", case_type: "corrected_case", evidence_status: "partial", limit: 20, offset: 0 });
assert.match(calls.at(-1).url, /\/api\/cases\?status=draft&case_type=corrected_case&evidence_status=partial&limit=20&offset=0$/);
await api.updateCase("CASE_TEST", { title: "新标题", change_note: "更新标题", expected_row_version: 3 });
assert.equal(calls.at(-1).options.method, "PATCH");
assert.deepEqual(JSON.parse(calls.at(-1).options.body), { title: "新标题", change_note: "更新标题", expected_row_version: 3 });
await api.publishCase("CASE_TEST", { publish_note: "确认发布", expected_row_version: 4 });
assert.deepEqual(JSON.parse(calls.at(-1).options.body), { publish_note: "确认发布", expected_row_version: 4 });
await api.archiveCase("CASE_TEST", { archive_reason: "生命周期结束", expected_row_version: 5 });
assert.deepEqual(JSON.parse(calls.at(-1).options.body), { archive_reason: "生命周期结束", expected_row_version: 5 });
assert.ok(!calls.slice(-3).some((call) => call.options.body.includes("actor_id")));

const events = sortCaseEvents([
  adaptFormalCaseEvent({ event_id: "2", case_id: "CASE_TEST", event_type: "CASE_UPDATED", from_status: "draft", to_status: "draft", case_version: 2, payload: { changed_fields: ["title"], change_note: "更新标题" }, created_at: "2026-07-13T11:00:00" }),
  adaptFormalCaseEvent({ event_id: "1", case_id: "CASE_TEST", event_type: "CASE_CREATED", from_status: null, to_status: "draft", case_version: 1, payload: { evidence_status: "partial", training_relevance: "conditional" }, created_at: "2026-07-13T09:00:00" }),
]);
const timeline = renderCaseEventTimeline(events);
assert.ok(timeline.indexOf("创建正式案例") < timeline.indexOf("更新案例内容"));
assert.match(timeline, /内容版本 v1|内容版本 v2|更新字段：title|当前无身份认证/);
assert.doesNotMatch(timeline, /\{.*changed_fields/);

const detailHtml = renderCaseDetailContent(formalCase, events);
assert.match(detailHtml, /正式案例是经过人工复核和候选审核后形成的长期知识资产，但不等同于正式训练数据。/);
assert.match(detailHtml, /检测记录.*人工复核.*案例候选.*正式案例/s);
assert.match(detailHtml, /#\/Reviews\/REV_TEST|#\/CaseCandidates\/CAND_TEST/);
assert.match(detailHtml, /多缺陷最终类别摘要|原始检测证据摘要（只读）|人工复核结论（只读）|质量、风险、可信度与模型摘要|版本与案例审计事件/);
assert.match(detailHtml, /当前后端未提供 case_versions 历史快照查询接口/);
assert.match(detailHtml, /自由裂纹|crack|连续纹理|Detector|1.2.3/);
assert.doesNotMatch(detailHtml, /C:\\private|weights_path|dataset item|YOLO|PatchCore|知识图谱/);

globalThis.fetch = async () => ({ ok: false, status: 409, text: async () => JSON.stringify({ success: false, message: "版本冲突", data: {} }) });
await assert.rejects(() => api.updateCase("CASE_TEST", { title: "x", change_note: "x", expected_row_version: 1 }), (error) => error.status === 409);
globalThis.fetch = async () => ({ ok: false, status: 422, text: async () => JSON.stringify({ success: false, message: "请求参数不合法。", data: { details: [{ loc: ["body", "change_note"], msg: "Field required" }] } }) });
await assert.rejects(() => api.updateCase("CASE_TEST", { title: "x", expected_row_version: 3 }), (error) => error.status === 422 && error.data.details.length === 1);
globalThis.fetch = async () => ({ ok: false, status: 404, text: async () => JSON.stringify({ success: false, message: "missing", data: {} }) });
await assert.rejects(() => api.getCase("CASE_MISSING"), (error) => error.status === 404);

console.log("FRONTEND FORMAL CASES CHECK PASSED");
