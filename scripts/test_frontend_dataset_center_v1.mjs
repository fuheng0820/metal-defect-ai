import assert from "node:assert/strict";
import fs from "node:fs";

const {
  adaptDataset, adaptDatasetItem, adaptDatasetVersion, adaptDatasetManifest,
  adaptDatasetEvent, adaptPaged, operationError, safeEventSummary,
} = await import("../frontend/src/adapters/datasetCenter.js");

let passed = 0;
const check = (condition, message) => { assert.ok(condition, message); passed += 1; };

const dataset = adaptDataset({ dataset_id:"DS_1", name:"steel", task_type:"detection", material_scope:null, version_count:"2", row_version:"3", extensions:{ future:true } });
check(dataset.id === "DS_1", "Dataset ID is adapted");
check(dataset.materialScope.length === 0, "Missing material scope is safe");
check(dataset.versionCount === 2 && dataset.rowVersion === 3, "Numeric counters are normalized");
check(dataset.extensions.future === true, "Unknown extension container is preserved");

const item = adaptDatasetItem({ item_id:"DI_1", class_labels:["crack"], exclusion_reasons:["LICENSE_UNKNOWN"], eligibility:"conditionally_eligible", metadata:{ batch:"b1" } });
check(item.labels[0] === "crack", "Item labels are preserved");
check(item.exclusionReasons[0] === "LICENSE_UNKNOWN", "Exclusion reasons are preserved");
check(item.eligibility === "conditionally_eligible", "Backend eligibility is not recalculated");
check(item.metadata.batch === "b1", "Item metadata is preserved");
check(adaptDatasetItem({ duplicate_group:"DUP_SHA_123" }).duplicateType === "exact_sha", "Exact SHA duplicate groups remain distinguishable");
check(adaptDatasetItem({ duplicate_group:"DUP_PHASH_123" }).duplicateType === "perceptual", "Perceptual duplicate groups remain distinguishable");

const version = adaptDatasetVersion({ dataset_version_id:"DV_1", dataset_id:"DS_1", status:"frozen", validation_result:{ valid:true }, split_summary:{ train:8 }, provisional:true, row_version:4 });
check(version.id === "DV_1" && version.datasetId === "DS_1", "Version IDs are adapted");
check(version.frozen === true, "Frozen status is explicit");
check(version.validation.valid === true, "Backend validation is preserved");
check(version.splitSummary.train === 8 && version.provisional, "Split and provisional semantics are preserved");

const manifest = adaptDatasetManifest({ dataset_version_id:"DV_1", manifest_sha256:"a".repeat(64), total:1, items:[{ item_id:"DI_1", split:"train", source_reference:{ source_entity_type:"case" }, label:{ whole_image_label:"good" } }] });
check(manifest.items.length === 1 && manifest.items[0].split === "train", "Manifest summary rows are adapted");
check(manifest.items[0].source.source_entity_type === "case", "Manifest source reference is preserved");
check(manifest.manifestSha256.length === 64, "Manifest SHA is preserved");

const event = adaptDatasetEvent({ event_id:"DE_1", event_type:"VERSION_FROZEN", payload:{ manifest_sha256:"a".repeat(64) } });
check(event.type === "VERSION_FROZEN", "Event type is preserved");
check(safeEventSummary(event.payload).includes("manifest_sha256="), "Event summary allowlists safe fields");
check(!safeEventSummary({ image_path:"C:/secret", token:"secret" }).includes("secret"), "Event summary omits paths and secrets");
check(adaptPaged({ items:[{ dataset_id:"DS_1" }], total:12, limit:1, offset:2 }, adaptDataset).total === 12, "Paging metadata is preserved");
check(operationError({ status:409 }).length > 0 && operationError({ status:422, message:"bad" }) === "bad", "HTTP conflicts and validation errors are explicit");

const page = fs.readFileSync(new URL("../frontend/src/pages/Datasets/index.js", import.meta.url), "utf8");
const client = fs.readFileSync(new URL("../frontend/src/api/client.js", import.meta.url), "utf8");
const main = fs.readFileSync(new URL("../frontend/src/main.js", import.meta.url), "utf8");
const layout = fs.readFileSync(new URL("../frontend/src/components/Layout.js", import.meta.url), "utf8");
const styles = fs.readFileSync(new URL("../frontend/src/styles.css", import.meta.url), "utf8");

for (const token of [
  "renderDatasetList", "renderDatasetDetail", "renderVersionPage", "dataset-create-form", "dataset-edit-form",
  "archive-dataset", "item-filter-form", "import-preview-form", "apply-import", "version-create-form",
  "split-form", "validate-version", "freeze-version-form", "verify-manifest", "copy-manifest-sha",
  "patchCoreNotice", "legacy/unversioned", "eventTimeline", "AbortController", "expected_row_version", "preview_digest",
]) check(page.includes(token), `Dataset Center page contains ${token}`);

for (const method of [
  "listDatasets", "getDataset", "createDataset", "updateDataset", "archiveDataset", "listDatasetItems",
  "previewDatasetImport", "applyDatasetImport", "createDatasetVersion", "listDatasetVersions", "getDatasetVersion",
  "getDatasetVersionSnapshot", "splitDatasetVersion", "validateDatasetVersion", "freezeDatasetVersion",
  "getDatasetManifest", "verifyDatasetManifest", "getDatasetEvents", "getDatasetVersionEvents",
]) check(client.includes(method), `API client contains ${method}`);

check(/Dataset:\s*renderDatasets/.test(main), "Legacy Dataset route resolves to the new page");
check(/Datasets:\s*renderDatasets/.test(main), "Datasets route is registered");
check(/DatasetVersions:\s*renderDatasets/.test(main), "DatasetVersions route is registered");
check(/\["Datasets",\s*"数据集中心"\]/.test(layout), "Navigation exposes Dataset Center");
check(layout.includes("数据集中心"), "Navigation uses the Dataset Center label");
check(styles.includes(".dataset-hero") && styles.includes(".dataset-items-wrap") && styles.includes("@media (max-width: 900px)"), "Dataset Center has bounded responsive styles");
check(!/window\.(prompt|confirm|alert)/.test(page), "Workflow avoids blocking browser dialogs");
check(!/TrainingJob|TrainingRun|createTraining|startTraining/.test(page), "Dataset Center does not create or start training");
check(!/activateModel|registerPatchCoreModel|createCandidate|createRelease/.test(page), "Dataset Center does not mutate model/candidate/release state");
check(!/mock|Math\.random|setInterval/.test(page), "Dataset Center contains no mock data or polling loop");
check(!/(image_path|annotation_path|manifest_relative_path).*innerHTML/.test(page), "Page does not directly render server paths");

console.log(`FRONTEND DATASET CENTER V1 CHECK PASSED (${passed} checks)`);
