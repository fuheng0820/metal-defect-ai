import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const { buildAgentAnalyzeRequest } = await import(pathToUrl("frontend/src/api/client.js"));
const { adaptAgentAnswer, claimTypeText, safeArtifactUrl } = await import(pathToUrl("frontend/src/adapters/agentAnswer.js"));
const { createAnalysisCoordinator, parseAssistantSelection, providerStatusView, renderAgentAnswer, requestErrorText, validateAgentForm } = await import(pathToUrl("frontend/src/pages/Assistant/index.js"));

const payload = buildAgentAnalyzeRequest({
  query: "总结检测结果", record_id: "REC_1", context: { result_json: "secret" },
  system_prompt: "override", api_key: "sk-not-allowed-123456789", report_path: "C:\\private\\report.html",
});
assert.deepEqual(payload, { query: "总结检测结果", record_id: "REC_1", include_system_status: false });
assert(!JSON.stringify(payload).includes("context"));
assert(!JSON.stringify(payload).includes("system_prompt"));
assert(!JSON.stringify(payload).includes("api_key"));

assert.deepEqual(parseAssistantSelection(new URLSearchParams("record_id=REC_1")), {
  include_system_status: false, record_id: "REC_1", review_id: "", case_id: "", experiment_run_id: "",
});
assert.equal(validateAgentForm("解释记录", { record_id: "REC_1" }), "");
assert.equal(validateAgentForm("解释实验", { experiment_run_id: "RUN_1" }), "");
assert.equal(validateAgentForm("解释系统", { include_system_status: true }), "");
assert.match(validateAgentForm("查看 C:\\private\\x", { record_id: "REC_1" }), /路径/);
assert.match(validateAgentForm("读取 result_json", { record_id: "REC_1" }), /原始数据库字段/);

for (const [value, expected] of Object.entries({ factual: "事实", derived: "推导", advisory: "建议", unavailable: "证据不足", conflicting: "证据冲突" })) {
  assert.equal(claimTypeText(value), expected);
}
assert.equal(safeArtifactUrl("javascript:alert(1)"), "");
assert.equal(safeArtifactUrl("C:\\private\\a.png"), "");
assert.equal(safeArtifactUrl("/storage/public/a.png"), "/storage/public/a.png");

const rawAnswer = {
  answer_version: "1.0", request_id: "REQ_1", status: "partial", summary: "当前证据仅支持只读总结。",
  provider: "deterministic_fallback", model: "rule_based_v1", prompt_version: "agent-readonly-v1",
  fallback_used: true, latency_ms: 12.4, generated_at: "2026-07-16T12:00:00Z", evidence_coverage: 0.5,
  requires_human_review: true, warnings: ["仍需人工判断。"], limitations: ["风险不是合格结论。"],
  evidence_refs: [{ evidence_id: "EV_REC_1", evidence_type: "direct_field", source_entity: "inspection_result", source_id: "REC_1", field_path: "$.risk.level", display_label: "风险等级", value_summary: "高", artifact_url: "/storage/public/a.png", created_at: null, confidence: { level: "high", basis: "direct_field", is_probability: false }, limitations: [], sensitive: false, available: true }],
  claims: [
    { claim_id: "CLM_1", text: "风险等级为高。", claim_type: "factual", evidence_ids: ["EV_REC_1"], limitations: [], requires_human_review: true, topic: "风险", severity: "high" },
    { claim_id: "CLM_2", text: "缺少另一项证据。", claim_type: "unavailable", evidence_ids: ["EV_MISSING"], limitations: ["不能确认。"], requires_human_review: false, topic: "完整性", severity: "medium" },
  ],
  recommended_actions: [{ action_id: "ACT_1", text: "人工检查原图。", priority: "high", evidence_ids: ["EV_REC_1"], action_type: "inspect_image", requires_human_confirmation: true, limitations: ["仅为建议。"] }],
};
const answer = adaptAgentAnswer(rawAnswer);
assert.equal(answer.claims[1].evidence[0].available, false);
const html = renderAgentAnswer(answer);
assert.match(html, /当前为规则化只读分析，未调用外部大语言模型/);
assert.match(html, /事实/);
assert.match(html, /证据不足/);
assert.match(html, /EV_MISSING（不可用）/);
assert.match(html, /证据不可用/);
assert.match(html, /系统级与回答级限制/);
assert.doesNotMatch(html, /立即执行/);
assert.doesNotMatch(html, /自动复核/);
assert.doesNotMatch(html, /训练模型|激活模型/);

const realHtml = renderAgentAnswer({ ...answer, fallbackUsed: false, provider: "openai_compatible", warnings: [] });
assert.match(realHtml, /本次回答由已配置的真实外部 LLM 生成/);
assert.doesNotMatch(realHtml, /未调用外部大语言模型/);
assert.match(providerStatusView({ mode: "optional", enabled: true, external_provider_allowed: true, configured: true, reachable: true, provider_name: "openai_compatible" }).text, /最近一次调用成功/);
assert.match(providerStatusView({ mode: "optional", enabled: true, external_provider_allowed: true, configured: true, reachable: true, last_error_code: "PROVIDER_RESPONSE_SAFETY_REJECTED" }).text, /安全校验拒绝/);
assert.match(providerStatusView({ mode: "optional", enabled: false, external_provider_allowed: false, configured: false }).text, /尚未获显式允许/);

const gate = createAnalysisCoordinator();
const first = gate.begin();
const second = gate.begin();
assert.equal(first.signal.aborted, true);
assert.equal(gate.isCurrent(first.token), false);
assert.equal(gate.isCurrent(second.token), true);
gate.cancel();
assert.equal(second.signal.aborted, true);

assert.match(requestErrorText({ status: 404 }), /实体不存在/);
assert.match(requestErrorText({ status: 422 }), /参数/);
assert.match(requestErrorText({ status: 503 }), /完全不可用/);

const assistantSource = read("frontend/src/pages/Assistant/index.js");
const clientSource = read("frontend/src/api/client.js");
const detectionSource = read("frontend/src/pages/Detection/index.js");
const recordsSource = read("frontend/src/pages/Records/index.js");
const experimentsSource = read("frontend/src/pages/PatchCoreExperiments/index.js");
const systemSource = read("frontend/src/pages/System/index.js");
const mainSource = read("frontend/src/main.js");
assert.match(clientSource, /getAgentCapabilities/);
assert.match(clientSource, /getAgentStatus/);
assert.match(clientSource, /analyzeAgent/);
assert.doesNotMatch(assistantSource, /\bfetch\s*\(/);
assert.match(mainSource, /Assistant:\s*renderAssistant/);
assert.match(detectionSource, /#\/Assistant\?record_id=/);
assert.match(recordsSource, /#\/Assistant\?record_id=/);
assert.match(experimentsSource, /#\/Assistant\?experiment_run_id=/);
assert.match(systemSource, /#\/Assistant\?include_system_status=true/);
assert.match(assistantSource, /AbortController/);
assert.match(assistantSource, /maxlength="2000"/);

console.log("Agent frontend V1 acceptance: PASS");

function read(relative) { return fs.readFileSync(path.join(ROOT, relative), "utf8"); }
function pathToUrl(relative) { return new URL(`file:///${path.join(ROOT, relative).replaceAll("\\", "/")}`).href; }
