const CLAIM_LABELS = {
  factual: "事实",
  derived: "推导",
  advisory: "建议",
  unavailable: "证据不足",
  conflicting: "证据冲突",
};

const SEVERITY_LABELS = {
  info: "信息",
  low: "低",
  medium: "中",
  high: "高",
  critical: "严重",
};

const ACTION_LABELS = {
  inspect_image: "人工检查图像",
  verify_metadata: "核对元数据",
  repeat_acquisition: "重新采集",
  request_human_review: "申请人工复核",
  consult_process_engineer: "咨询工艺工程师",
  compare_case: "对比正式案例",
  no_action_available: "暂无可执行建议",
};

export function claimTypeText(value) { return CLAIM_LABELS[value] || "未知类型"; }
export function severityText(value) { return value ? (SEVERITY_LABELS[value] || "未知") : "未标注"; }
export function actionTypeText(value) { return ACTION_LABELS[value] || "其他人工检查"; }

export function safeArtifactUrl(value) {
  const url = String(value || "").trim();
  if (!url || /^(?:javascript|data|file):/i.test(url)) return "";
  if (/^https?:\/\//i.test(url) || url.startsWith("/api/") || url.startsWith("/storage/")) return url;
  return "";
}

export function adaptAgentAnswer(raw = {}) {
  const evidence = Array.isArray(raw.evidence_refs) ? raw.evidence_refs.map(adaptEvidence) : [];
  const byId = new Map(evidence.map((item) => [item.evidenceId, item]));
  const resolve = (ids) => (Array.isArray(ids) ? ids : []).map((id) => {
    const evidenceId = text(id);
    return byId.get(evidenceId) || missingEvidence(evidenceId);
  });
  return {
    answerVersion: text(raw.answer_version),
    requestId: text(raw.request_id),
    status: text(raw.status) || "unavailable",
    summary: text(raw.summary) || "分析服务未返回摘要。",
    provider: text(raw.provider) || "unknown",
    model: text(raw.model) || "unknown",
    promptVersion: text(raw.prompt_version),
    fallbackUsed: raw.fallback_used === true,
    latencyMs: finite(raw.latency_ms),
    generatedAt: text(raw.generated_at),
    evidenceCoverage: finite(raw.evidence_coverage),
    requiresHumanReview: raw.requires_human_review === true,
    warnings: strings(raw.warnings),
    limitations: strings(raw.limitations),
    evidence,
    claims: (Array.isArray(raw.claims) ? raw.claims : []).map((item) => ({
      claimId: text(item.claim_id), text: text(item.text), type: text(item.claim_type),
      topic: text(item.topic), severity: text(item.severity),
      requiresHumanReview: item.requires_human_review === true,
      limitations: strings(item.limitations), evidence: resolve(item.evidence_ids),
    })),
    actions: (Array.isArray(raw.recommended_actions) ? raw.recommended_actions : []).map((item) => ({
      actionId: text(item.action_id), text: text(item.text), priority: text(item.priority),
      type: text(item.action_type), requiresHumanConfirmation: item.requires_human_confirmation === true,
      limitations: strings(item.limitations), evidence: resolve(item.evidence_ids),
    })),
  };
}

function adaptEvidence(item = {}) {
  return {
    evidenceId: text(item.evidence_id), type: text(item.evidence_type),
    sourceEntity: text(item.source_entity), sourceId: text(item.source_id),
    fieldPath: text(item.field_path), displayLabel: text(item.display_label) || "未命名证据",
    valueSummary: text(item.value_summary) || "证据摘要不可用。",
    artifactUrl: safeArtifactUrl(item.artifact_url), createdAt: text(item.created_at),
    confidenceLevel: text(item.confidence?.level) || "unknown",
    confidenceBasis: text(item.confidence?.basis) || "unknown",
    confidenceNote: text(item.confidence?.note), limitations: strings(item.limitations),
    available: item.available !== false, missing: false,
  };
}

function missingEvidence(evidenceId) {
  return {
    evidenceId: evidenceId || "EV_UNKNOWN", type: "unknown", sourceEntity: "unknown",
    sourceId: "", fieldPath: "", displayLabel: "证据不可用", valueSummary: "回答引用了当前响应中不存在的证据。",
    artifactUrl: "", createdAt: "", confidenceLevel: "unknown", confidenceBasis: "unknown",
    confidenceNote: "", limitations: ["悬空证据引用，不能据此确认结论。"], available: false, missing: true,
  };
}

function text(value) { return value == null ? "" : String(value); }
function strings(value) { return Array.isArray(value) ? value.map(text).filter(Boolean) : []; }
function finite(value) { return Number.isFinite(Number(value)) ? Number(value) : null; }
