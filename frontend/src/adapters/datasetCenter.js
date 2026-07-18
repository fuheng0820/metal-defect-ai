const text = (value) => value == null || value === "" ? null : String(value);
const number = (value) => Number.isFinite(Number(value)) ? Number(value) : null;
const list = (value) => Array.isArray(value) ? value : [];
const object = (value) => value && typeof value === "object" && !Array.isArray(value) ? value : {};

export function adaptDataset(value = {}) {
  return {
    id: text(value.dataset_id ?? value.id), name: text(value.name) || "未命名数据集", description: text(value.description),
    taskType: text(value.task_type), materialScope: list(value.material_scope), sourceType: text(value.source_type),
    licenseStatus: text(value.license_status), taxonomyVersion: text(value.defect_taxonomy_version), status: text(value.status),
    latestVersionId: text(value.latest_version_id), versionCount: number(value.version_count), itemCount: number(value.image_count),
    createdAt: text(value.created_at), updatedAt: text(value.updated_at), createdBy: text(value.created_by), rowVersion: number(value.row_version),
    versioningStatus: text(value.versioning_status) || (value.latest_version_id ? "versioned" : "legacy/unversioned"), extensions: object(value.extensions),
  };
}

export function adaptDatasetItem(value = {}) {
  const duplicateGroup = text(value.duplicate_group);
  return {
    id: text(value.item_id), sourceType: text(value.source_entity_type), sourceId: text(value.source_entity_id), originalAssetId: text(value.original_asset_id),
    labelType: text(value.label_type), labels: list(value.class_labels), bboxes: list(value.bbox_annotations), masks: list(value.mask_annotations), wholeImageLabel: text(value.whole_image_label),
    eligibility: text(value.eligibility) || "unknown", qualityStatus: text(value.quality_status) || "unknown", reviewStatus: text(value.review_status) || "unknown",
    licenseStatus: text(value.license_status) || "unknown", lineageGroup: text(value.lineage_group), duplicateGroup,
    duplicateType: duplicateGroup?.startsWith("DUP_SHA_") ? "exact_sha" : duplicateGroup?.startsWith("DUP_PHASH_") ? "perceptual" : duplicateGroup ? "grouped" : null,
    batchId: text(value.batch_id), caseId: text(value.case_id), exclusionReasons: list(value.exclusion_reasons), metadata: object(value.metadata), createdAt: text(value.created_at),
  };
}

export function adaptDatasetVersion(value = {}) {
  return {
    id: text(value.dataset_version_id), datasetId: text(value.dataset_id), version: text(value.version), taskType: text(value.task_type), purpose: text(value.purpose),
    status: text(value.status) || "unknown", parentVersionId: text(value.parent_version_id), taxonomyVersion: text(value.taxonomy_version),
    preprocessingConfig: object(value.preprocessing_config), augmentationPolicy: object(value.augmentation_policy), provisional: value.provisional === true,
    itemCount: number(value.item_count), classDistribution: object(value.class_distribution), splitSummary: object(value.split_summary), sourceSummary: object(value.source_summary),
    qualitySummary: object(value.quality_summary), licenseSummary: object(value.license_summary), splitSeed: number(value.split_seed), splitAlgorithmVersion: text(value.split_algorithm_version),
    validation: adaptDatasetValidation(value.validation_result), manifestRelativePath: text(value.manifest_relative_path), manifestSha256: text(value.manifest_sha256),
    frozenAt: text(value.frozen_at), frozenBy: text(value.frozen_by), createdAt: text(value.created_at), rowVersion: number(value.row_version), extensions: object(value.extensions),
    frozen: value.status === "frozen" || value.status === "archived",
  };
}

export function adaptDatasetValidation(value = {}) {
  return { valid: value.valid === true, hardConflicts: list(value.hard_conflicts), warnings: list(value.warnings), checkedAt: text(value.checked_at), itemCount: number(value.item_count) };
}

export function adaptDatasetManifest(value = {}) {
  return {
    schemaVersion: text(value.schema_version), versionId: text(value.dataset_version_id), manifestSha256: text(value.manifest_sha256), version: text(value.version),
    taskType: text(value.task_type), purpose: text(value.purpose), provisional: value.provisional === true, taxonomy: text(value.taxonomy), counts: object(value.counts),
    configSnapshot: object(value.config_snapshot), generatedAt: text(value.generated_at), items: list(value.items).map((item) => ({
      id: text(item.item_id), split: text(item.split), imageSha256: text(item.image_sha256), annotationSha256: text(item.annotation_sha256), label: object(item.label),
      source: object(item.source_reference), lineageGroup: text(item.lineage_group), duplicateGroup: text(item.duplicate_group), quality: text(item.quality), license: text(item.license), reviewStatus: text(item.review_status),
    })), total: number(value.total) || 0, limit: number(value.limit) || 100, offset: number(value.offset) || 0,
  };
}

export function adaptDatasetEvent(value = {}) {
  return { id: text(value.event_id), datasetId: text(value.dataset_id), versionId: text(value.dataset_version_id), type: text(value.event_type) || "UNKNOWN", actor: text(value.actor), payload: object(value.payload), createdAt: text(value.created_at) };
}

export function adaptSplit(value = {}) {
  return { id: text(value.split_id), name: text(value.name), itemCount: number(value.item_count) || 0, targetRatio: number(value.target_ratio), actualRatio: number(value.actual_ratio), deviation: number(value.deviation), policy: object(value.policy), warnings: list(value.warnings), createdAt: text(value.created_at) };
}

export function adaptPaged(value, adapter) {
  const payload = Array.isArray(value) ? { items: value, total: value.length, limit: value.length, offset: 0 } : object(value);
  const items = list(payload.items).map(adapter);
  return { items, total: number(payload.total) ?? items.length, limit: number(payload.limit) ?? items.length, offset: number(payload.offset) ?? 0 };
}

export const datasetStatusText = (value) => ({ draft:"草稿", active:"可维护", archived:"已归档" }[value] || "未知状态");
export const versionStatusText = (value) => ({ building:"构建中", validating:"验证通过，待冻结", frozen:"已冻结", invalid:"验证失败", archived:"已归档" }[value] || "未知状态");
export const taskTypeText = (value) => ({ classification:"分类", detection:"目标检测", segmentation:"语义分割", anomaly_detection:"异常检测（PatchCore）" }[value] || "未提供");
export const purposeText = (value) => ({ experiment:"隔离实验", benchmark:"固定基准", production_candidate:"生产候选数据" }[value] || "未提供");
export const eligibilityText = (value) => ({ eligible:"可纳入", conditionally_eligible:"有条件纳入", not_eligible:"已排除", unknown:"未知" }[value] || "未知");
export const licenseText = (value) => ({ license_verified:"许可证已核验", internal_authorized:"内部授权", internal_authorised:"内部授权", license_unknown:"许可证未知" }[value] || "未提供");
export const splitText = (value) => ({ train:"训练集", validation:"验证集", threshold_calibration:"阈值标定集", test:"独立测试集", holdout:"留出集", excluded:"排除" }[value] || value || "未提供");
export const shortId = (value, size = 12) => value ? String(value).length > size ? `${String(value).slice(0, size)}…` : String(value) : "未提供";

export function operationError(error) {
  if (error?.status === 409) return "数据已被其他操作更新，已重新读取服务器状态；你的输入没有被自动覆盖。";
  if (error?.status === 404) return "请求的数据不存在或已被移除。";
  if (error?.status === 422) return error?.message || error?.payload?.detail || "请求字段或当前数据状态不符合后端规则。";
  return error?.message || "服务暂时不可用，请稍后重试。";
}

export function safeEventSummary(payload = {}) {
  const safeKeys = ["version","purpose","source","valid","would_insert","inserted","duplicates","conflicts","counts","warnings","hard_conflicts","algorithm_version","item_count","manifest_sha256","error_type"];
  return safeKeys.filter((key) => payload[key] != null).map((key) => `${key}=${typeof payload[key] === "object" ? JSON.stringify(payload[key]) : payload[key]}`).join("；") || "无公开摘要";
}
