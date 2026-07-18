import assert from "node:assert/strict";
import fs from "node:fs";

globalThis.localStorage = { getItem: () => null };

const { renderPatchCoreSampleSummary, renderSampleTable, reviewUsagesForLabel } = await import("../frontend/src/pages/PatchCoreSamples/index.js");

assert.deepEqual(reviewUsagesForLabel("good"), ["unassigned", "training_good", "validation_good", "test_good", "holdout", "excluded"]);
assert.deepEqual(reviewUsagesForLabel("anomaly"), ["unassigned", "validation_anomaly", "test_anomaly", "holdout", "excluded"]);
assert.deepEqual(reviewUsagesForLabel("uncertain"), ["unassigned", "holdout", "excluded"]);

const summary = renderPatchCoreSampleSummary({
  total_samples: 3, reviewed_good: 1, reviewed_anomaly: 1, reviewed_uncertain: 1,
  training_good_candidates: 1, validation_good_candidates: 0, validation_anomaly_candidates: 1,
  conflict_count: 1, ready_for_training: false, ready_for_threshold_calibration: false,
  ready_for_independent_test: false, blocking_reasons: ["UNRESOLVED_SAMPLE_CONFLICTS"],
  boundary_statement: "达到最低数量只表示可以开始实验，不表示数据具有充分代表性。",
});
assert.match(summary, /整图good/);
assert.match(summary, /整图anomaly/);
assert.match(summary, /未就绪/);
assert.match(summary, /存在未解决重复\/标签冲突/);
assert.match(summary, /不表示数据具有充分代表性/);

const table = renderSampleTable([{
  sample_id: "PCS_1234567890ABC", image_url: "/storage/uploads/patchcore_samples/x/original.png",
  status: "pending_review", source_type: "production_capture", material_type: "steel",
  process_type: "cold_rolling", batch_id: null, quality_status: "warning",
  whole_image_label: "unreviewed", intended_usage: "unassigned", duplicate_group: "PCD_123",
  conflict_status: "potential",
}]);
assert.match(table, /待整图审核/);
assert.match(table, /未审核/);
assert.match(table, /quality-warning/);
assert.match(table, /重复组/);
assert.match(table, /查看与审核/);
assert.match(table, /移出候选池/);
assert.doesNotMatch(table, /image_path|weights_path/);

const pageSource = fs.readFileSync(new URL("../frontend/src/pages/PatchCoreSamples/index.js", import.meta.url), "utf8");
const clientSource = fs.readFileSync(new URL("../frontend/src/api/client.js", import.meta.url), "utf8");
const mainSource = fs.readFileSync(new URL("../frontend/src/main.js", import.meta.url), "utf8");
const layoutSource = fs.readFileSync(new URL("../frontend/src/components/Layout.js", import.meta.url), "utf8");

assert.match(pageSource, /最多20张/);
assert.match(pageSource, /可多次从不同文件夹添加/);
assert.match(pageSource, /fileQueue\.push\(file\)/);
assert.match(pageSource, /新选择会追加到队列/);
assert.match(pageSource, /原图、哈希和审计记录会保留/);
assert.match(pageSource, /data-remove-sample/);
assert.match(pageSource, /data-remove-file/);
assert.match(pageSource, /清空已选图片/);
assert.match(pageSource, /不会自动标为good/);
assert.match(pageSource, /不运行任何模型/);
assert.match(pageSource, /不是产品质量合格证明/);
assert.match(pageSource, /不等于产品判废/);
assert.match(pageSource, /YOLO无检测/);
assert.match(pageSource, /false_positive/);
assert.match(pageSource, /confirmed_manual_whole_image_review/);
assert.match(pageSource, /good审核说明至少8个字符/);
assert.match(pageSource, /审核操作已保存，正在刷新最新状态/);
assert.match(pageSource, /暂时无法连接后端 API/);
assert.match(pageSource, /操作未完成：/);
assert.match(pageSource, /不要重复提交/);
assert.match(pageSource, /scrollIntoView/);
assert.match(pageSource, /anomalyLocalValue == null/);
assert.match(pageSource, /填入当前标签的推荐说明/);
assert.match(pageSource, /审核说明已有内容/);
assert.match(pageSource, /request-rereview/);
assert.match(pageSource, /request-rereview-form/);
assert.match(pageSource, /确认进入重新审核/);
assert.match(pageSource, /请输入重新审核原因/);
assert.match(pageSource, /旧结论会保留在审计事件中/);
assert.doesNotMatch(pageSource, /window\.(prompt|confirm|alert)/);
assert.match(mainSource, /PatchCoreSamples\/index\.js\?v=/);
assert.match(pageSource, /expected_row_version/);
assert.match(pageSource, /error\.status === 409/);
assert.match(pageSource, /AbortController/);
assert.match(pageSource, /未记录（当前无身份认证）/);
assert.doesNotMatch(pageSource, /activateModel|registerPatchCoreModel|runInference|anomaly_score.*whole_image_label/);

for (const method of [
  "uploadPatchCoreSamples", "listPatchCoreSamples", "getPatchCoreSampleSummary", "getPatchCoreSample",
  "getPatchCoreSampleEvents", "submitPatchCoreSampleReview", "excludePatchCoreSample", "archivePatchCoreSample",
  "requestPatchCoreSampleRereview",
]) assert.match(clientSource, new RegExp(method));
assert.match(mainSource, /PatchCoreSamples: renderPatchCoreSamples/);
assert.match(layoutSource, /PatchCoreSamples.*PatchCore样本/);

console.log("FRONTEND PATCHCORE SAMPLE REVIEW V1 CHECK PASSED");
