const SAFE_STATUSES = new Set(["registered", "validated", "experimental", "invalid", "active", "inactive", "planned"]);

export function adaptPatchCoreModels(input) {
  if (!Array.isArray(input)) return [];
  return input
    .filter((item) => item && item.task_type === "anomaly_detection" && String(item.algorithm_type || "").toLowerCase() === "patchcore")
    .filter(isRegisteredArtifact)
    .map((item) => ({
      id: text(item.id), name: text(item.name) || text(item.id) || "PatchCore", version: text(item.version),
      artifactVersion: text(item.artifact_version), status: normalizedStatus(item), validated: item.validated === true,
      active: item.is_active === true, createdAt: text(item.created_at), configDigest: safeDigest(item.config_digest),
      thresholdStatus: text(item.metadata?.threshold_status), validationError: safeMessage(item.validation_error),
      modelPurpose: text(item.metadata?.model_purpose), datasetVersion: text(item.metadata?.dataset_version),
      productionUseAllowed: item.metadata?.production_use_allowed !== false,
      licenseVerified: item.metadata?.license_verified !== false,
      evaluationReport: text(item.metadata?.evaluation_report),
    }));
}

export function adaptPatchCoreHealth(input) {
  const value = input && typeof input === "object" ? input : {};
  return {
    runtimeEnabled: value.runtime_enabled === true, registeredModelCount: nonnegativeInteger(value.registered_model_count),
    activeModelId: text(value.active_model_id), loaded: value.loaded === true,
    artifactIntegrity: text(value.artifact_integrity) || "unknown", device: safeShortValue(value.device),
    thresholdStatus: text(value.threshold_status), lastLoadError: safeMessage(value.last_load_error),
  };
}

export function canValidatePatchCoreModel(model) { return Boolean(model?.id) && !model?.active; }
export function canActivatePatchCoreModel(model) {
  return Boolean(
    model?.id && model.validated && !model.active && model.status !== "invalid"
    && model.status !== "experimental" && model.modelPurpose !== "experimental"
    && model.productionUseAllowed && model.licenseVerified && model.thresholdStatus !== "provisional"
  );
}

export function modelStatusText(model) {
  if (model?.active) return "当前已激活";
  return ({ registered: "已注册，待验证", validated: "产物验证通过", experimental: "实验模型（禁止生产激活）", invalid: "产物验证失败", active: "当前已激活", inactive: "未激活", planned: "尚未注册" })[model?.status]
    || (model?.validated ? "产物验证通过" : "未激活");
}

export function operationErrorMessage(error) {
  if (error?.status === 409) return "模型状态已发生变化，请刷新后重新操作。";
  if (error?.status === 422) return safeMessage(error.message) || "模型信息或产物校验未通过，请检查表单。";
  if (error?.status >= 500 || !error?.status) return "模型服务暂时不可用，请稍后重试；当前模型状态未被前端修改。";
  return safeMessage(error?.message) || "模型操作失败，请刷新后重试。";
}

export function shortIdentifier(value, size = 12) {
  const candidate = text(value);
  return candidate && candidate.length > size ? `${candidate.slice(0, size)}…` : (candidate || "未提供");
}

function isRegisteredArtifact(item) {
  return Boolean(item.validated || item.artifact_version || item.config_digest || item.validated_at || ["registered", "validated", "experimental", "invalid", "active"].includes(item.status));
}
function normalizedStatus(item) {
  if (item.is_active === true) return "active";
  if (item.validated === true) return "validated";
  return SAFE_STATUSES.has(item.status) ? item.status : "inactive";
}
function safeDigest(value) {
  const candidate = text(value);
  return candidate && /^[a-fA-F0-9]{16,128}$/.test(candidate) ? candidate : null;
}
function safeMessage(value) {
  const candidate = text(value);
  if (!candidate) return null;
  return candidate.replace(/[A-Za-z]:[\\/][^\s,;]+/g, "[服务器路径已隐藏]").replace(/\/(?:home|tmp|var|Users)\/[^\s,;]+/g, "[服务器路径已隐藏]").slice(0, 240);
}
function safeShortValue(value) {
  const candidate = text(value);
  return !candidate || /[\\/]/.test(candidate) || candidate.length > 40 ? null : candidate;
}
function nonnegativeInteger(value) { const number = Number(value); return Number.isInteger(number) && number >= 0 ? number : 0; }
function text(value) { return typeof value === "string" && value.trim() ? value.trim() : null; }
