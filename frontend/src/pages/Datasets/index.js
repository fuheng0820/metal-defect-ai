import { API_BASE, api } from "../../api/client.js";
import {
  adaptDataset, adaptDatasetEvent, adaptDatasetItem, adaptDatasetManifest, adaptDatasetVersion, adaptPaged, adaptSplit,
  datasetStatusText, eligibilityText, licenseText, operationError, purposeText, safeEventSummary, shortId, splitText, taskTypeText, versionStatusText,
} from "../../adapters/datasetCenter.js";
import { escapeHtml } from "../../utils/html.js";

let activeController = null;
let requestSequence = 0;
const PAGE_SIZE = 20;

export async function renderDatasets(root, context = {}) {
  if (activeController) activeController.abort();
  activeController = new AbortController();
  const sequence = ++requestSequence;
  const signal = activeController.signal;
  root.innerHTML = loadingPanel("正在读取数据集中心…");
  try {
    const route = context.route || "Datasets";
    if (["DatasetVersions", "dataset-versions"].includes(route)) await renderVersionPage(root, context.segments?.[0], context, signal, sequence);
    else if (context.segments?.[0]) await renderDatasetDetail(root, context.segments[0], context, signal, sequence);
    else await renderDatasetList(root, context, signal, sequence);
  } catch (error) {
    if (error?.name !== "AbortError" && sequence === requestSequence) root.innerHTML = errorPanel(error);
  }
}

async function renderDatasetList(root, context, signal, sequence) {
  const state = { offset:Number(context.query?.get("offset") || 0), filters:{ search:context.query?.get("search") || "", status:context.query?.get("status") || "", task_type:context.query?.get("task_type") || "", license_status:context.query?.get("license_status") || "", source_type:context.query?.get("source_type") || "" } };
  const load = async () => {
    const result = adaptPaged(await api.listDatasets({ ...state.filters, limit:PAGE_SIZE, offset:state.offset }, signal), adaptDataset);
    if (sequence !== requestSequence) return;
    root.innerHTML = `
      <section class="dataset-hero"><div><p class="eyebrow">Dataset Center V1</p><h2>数据集、版本与冻结证据</h2><p>真实数据来自后端。构建中版本不可训练，只有已冻结版本才能进入后续训练任务。</p></div><button id="show-create-dataset" type="button">创建数据集</button></section>
      <section id="dataset-create-panel" class="panel is-hidden">${datasetCreateForm()}</section>
      <section class="panel">
        <form id="dataset-filter-form" class="dataset-filter-grid">
          <label>名称或ID<input name="search" value="${escapeHtml(state.filters.search)}" placeholder="例如 GC10 或 DS_..."></label>
          ${selectField("status","状态",[["","全部"],["draft","草稿"],["active","可维护"],["archived","已归档"]],state.filters.status)}
          ${selectField("task_type","任务",[["","全部"],["classification","分类"],["detection","目标检测"],["segmentation","语义分割"],["anomaly_detection","异常检测"]],state.filters.task_type)}
          ${selectField("license_status","许可证",[["","全部"],["license_verified","已核验"],["internal_authorized","内部授权"],["license_unknown","未知"]],state.filters.license_status)}
          ${selectField("source_type","来源",[["","全部"],["external_dataset","外部数据集"],["manual_import","人工导入"],["formal_case","正式案例"],["patchcore_sample","PatchCore样本"]],state.filters.source_type)}
          <div class="filter-submit"><button type="submit">筛选</button><button id="refresh-datasets" class="secondary" type="button">刷新</button></div>
        </form>
        <div class="section-heading"><div><h2>数据集列表</h2><p class="muted">共 ${result.total} 个；当前 ${result.offset + 1}–${Math.min(result.offset + result.items.length, result.total)}</p></div></div>
        ${result.items.length ? datasetTable(result.items) : emptyState("没有符合筛选条件的数据集", "可调整筛选条件，或创建一个新的 draft 数据集。")}
        ${pagination(result, "dataset-page")}
      </section>`;
    bindDatasetList(root, state, result, context, load, signal);
  };
  await load();
}

function bindDatasetList(root, state, result, context, load, signal) {
  root.querySelector("#show-create-dataset")?.addEventListener("click", () => root.querySelector("#dataset-create-panel").classList.toggle("is-hidden"));
  root.querySelector("#dataset-filter-form")?.addEventListener("submit", async (event) => {
    event.preventDefault(); const form=new FormData(event.currentTarget); Object.keys(state.filters).forEach((key) => { state.filters[key]=String(form.get(key) || "").trim(); }); state.offset=0; await load();
  });
  root.querySelector("#refresh-datasets")?.addEventListener("click", load);
  root.querySelectorAll("[data-dataset-page]").forEach((button) => button.addEventListener("click", async () => { state.offset=Math.max(0,Number(button.dataset.datasetPage));await load(); }));
  root.querySelector("#dataset-create-form")?.addEventListener("change", (event) => { if (event.target.name === "task_type") root.querySelector("#task-help").textContent=taskHelp(event.target.value); });
  root.querySelector("#dataset-create-form")?.addEventListener("submit", async (event) => {
    event.preventDefault(); const form=event.currentTarget; const submit=form.querySelector("button[type=submit]"); clearFormError(form);
    await withSubmit(submit, "创建中…", async () => {
      try {
        const data=new FormData(form); const created=adaptDataset(await api.createDataset({ name:String(data.get("name")||"").trim(),description:String(data.get("description")||"").trim(),task_type:data.get("task_type"),material_scope:csvList(data.get("material_scope")),source_type:data.get("source_type"),license_status:data.get("license_status"),defect_taxonomy_version:String(data.get("defect_taxonomy_version")||"unversioned").trim() },signal));
        location.hash=`#/Datasets/${encodeURIComponent(created.id)}`;
      } catch (error) { showFormError(form,error); }
    });
  });
}

function datasetCreateForm() {
  return `<div class="section-heading"><div><h2>创建数据集</h2><p class="muted">创建后仍是 draft；不会自动导入、创建版本或冻结。</p></div></div>
    <form id="dataset-create-form" class="dataset-form-grid" novalidate>
      <label>名称<input name="name" maxlength="160" required></label>
      ${selectField("task_type","任务类型",[["classification","分类"],["detection","目标检测"],["segmentation","语义分割"],["anomaly_detection","异常检测（PatchCore）"]],"detection")}
      ${selectField("source_type","来源类型",[["external_dataset","外部数据集"],["manual_import","人工导入"],["formal_case","正式案例"],["patchcore_sample","PatchCore样本"]],"external_dataset")}
      ${selectField("license_status","许可证状态",[["license_unknown","许可证未知"],["license_verified","许可证已核验"],["internal_authorized","内部授权"]],"license_unknown")}
      <label>材料范围（逗号分隔）<input name="material_scope" placeholder="冷轧钢, 表面缺陷"></label>
      <label>缺陷分类体系版本<input name="defect_taxonomy_version" value="unversioned" maxlength="120" required></label>
      <label class="span-2">说明<textarea name="description" rows="3" maxlength="4000"></textarea></label>
      <p id="task-help" class="form-help span-2">${taskHelp("detection")}</p><div class="form-error span-2" hidden></div>
      <div class="form-actions span-2"><button type="submit">创建 draft 数据集</button></div>
    </form>`;
}

async function renderDatasetDetail(root, datasetId, context, signal, sequence) {
  if (!datasetId) throw new Error("缺少 dataset_id。");
  const itemState={ offset:0,filters:{eligibility:"",quality_status:"",review_status:"",license_status:"",source_entity_type:"",label:"",group:""} };
  const [datasetRaw,versionsRaw,eventsRaw]=await Promise.all([api.getDataset(datasetId,signal),api.listDatasetVersions(datasetId,signal),api.getDatasetEvents(datasetId,{limit:100},signal)]);
  if (sequence !== requestSequence) return;
  let dataset=adaptDataset(datasetRaw); const versions=(versionsRaw||[]).map(adaptDatasetVersion); const events=(eventsRaw||[]).map(adaptDatasetEvent);
  const items=adaptPaged(await api.listDatasetItems(datasetId,{limit:PAGE_SIZE,offset:0},signal),adaptDatasetItem);
  const render = (pagedItems=items) => {
    root.innerHTML=`
      <div class="breadcrumbs"><a href="#/Datasets">数据集中心</a><span>/</span><span>${escapeHtml(dataset.name)}</span></div>
      <section class="dataset-detail-head"><div><div class="title-line"><h2>${escapeHtml(dataset.name)}</h2>${statusBadge(dataset.status,"dataset")}${dataset.versioningStatus === "legacy/unversioned" ? '<span class="badge status-legacy">Legacy / 未版本化</span>' : ""}</div><p>${escapeHtml(dataset.description || "未提供说明")}</p></div><div class="id-block" title="${escapeHtml(dataset.id)}"><span>dataset_id</span><code>${escapeHtml(shortId(dataset.id,18))}</code></div></section>
      ${dataset.versioningStatus === "legacy/unversioned" ? notice("warning","旧记录没有 DatasetVersion，不能视为 frozen，也不能直接用于训练。请创建 V1 版本并完成 split、validate 和 freeze。") : ""}
      <section class="dataset-overview-grid">
        ${fact("任务类型",taskTypeText(dataset.taskType))}${fact("状态",datasetStatusText(dataset.status))}${fact("来源",dataset.sourceType || "未提供")}${fact("许可证",licenseText(dataset.licenseStatus))}
        ${fact("材料范围",dataset.materialScope.length ? dataset.materialScope.join("、") : "未提供")}${fact("分类体系",dataset.taxonomyVersion || "未提供")}${fact("最新版本",shortId(dataset.latestVersionId))}${fact("row_version",dataset.rowVersion ?? "未提供")}
        ${fact("创建时间",displayTime(dataset.createdAt))}${fact("更新时间",displayTime(dataset.updatedAt))}
      </section>
      <div id="dataset-operation-message"></div>
      ${dataset.status !== "archived" ? datasetEditPanel(dataset) : notice("neutral","该数据集已归档，当前页面只读。")}
      ${dataset.status !== "archived" ? importPanel() : ""}
      <section class="panel"><div class="section-heading"><div><h2>数据项</h2><p class="muted">只显示后端状态摘要；quality pass 不等于 good，许可证未知不会显示为已授权。</p></div><span>${pagedItems.total} 项</span></div>${itemFilters(itemState.filters)}<div id="dataset-items-region">${datasetItemsTable(pagedItems.items)}${pagination(pagedItems,"item-page")}</div></section>
      <section class="panel"><div class="section-heading"><div><h2>版本</h2><p class="muted">building 仅表示构建中；只有 frozen 才可被后续训练中心选择。</p></div></div>${versions.length ? versionCards(versions) : emptyState("尚无 V1 版本","创建版本不会自动 split、validate 或 freeze。")}${dataset.status !== "archived" ? versionCreateForm(versions) : ""}</section>
      <section class="panel"><h2>来源与许可证</h2><div class="grid cols-3">${fact("source_type",dataset.sourceType || "未提供")}${fact("license_status",licenseText(dataset.licenseStatus))}${fact("provisional边界",dataset.licenseStatus === "license_unknown" ? "只能创建隔离 experiment 版本" : "仍需后端逐项验证")}</div></section>
      <section class="panel"><h2>审计事件</h2>${eventTimeline(events)}</section>`;
    bindDatasetDetail(root,dataset,versions,itemState,pagedItems,signal,context,render,(next) => { dataset=next;render(pagedItems); });
  };
  render(items);
}

function datasetEditPanel(dataset) {
  return `<details class="panel"><summary>编辑允许字段</summary><form id="dataset-edit-form" class="dataset-form-grid details-form" novalidate>
    <label class="span-2">说明<textarea name="description" rows="3" maxlength="4000">${escapeHtml(dataset.description || "")}</textarea></label>
    <label>材料范围（逗号分隔）<input name="material_scope" value="${escapeHtml(dataset.materialScope.join(", "))}"></label>
    <label>分类体系版本<input name="defect_taxonomy_version" value="${escapeHtml(dataset.taxonomyVersion || "unversioned")}" required></label>
    <div class="form-error span-2" hidden></div><div class="form-actions span-2"><button type="submit">保存修改</button><button id="archive-dataset" type="button" class="danger secondary">归档数据集</button></div></form></details>`;
}

function importPanel() {
  return `<section class="panel"><div class="section-heading"><div><h2>导入候选</h2><p class="muted">安全两阶段：先 Preview，再以同一受控来源和 preview digest Apply。没有服务器路径、URL 或脚本输入。</p></div></div>
    <form id="import-preview-form" class="import-form" novalidate>
      ${selectField("source","受控来源",[["gc10","GC10"],["severstal","Severstal"],["ksdd2_reviewed","reviewed KSDD2"],["formal_cases","正式案例"],["review_conclusions","已完成人工复核样本"],["controlled_manifest","受控 manifest"]],"gc10")}
      <label>最大候选数<input name="limit" type="number" min="1" max="5000" value="100"></label><label id="manifest-name-field" class="is-hidden">已登记 manifest 名称<input name="manifest_name" pattern="[A-Za-z0-9_.-]+" placeholder="reviewed_samples.json"></label>
      <button type="submit">Import Preview</button><div class="form-error span-2" hidden></div>
    </form><div id="import-preview-result"></div></section>`;
}

function versionCreateForm(versions) {
  return `<details class="version-create"><summary>创建 building 版本</summary><form id="version-create-form" class="dataset-form-grid details-form" novalidate>
    <label>版本名称<input name="version" placeholder="v1.0" maxlength="80" required></label>${selectField("purpose","用途",[["experiment","隔离实验"],["benchmark","固定基准"],["production_candidate","生产候选数据"]],"experiment")}
    ${selectField("parent_version_id","父版本",[["","无"],...versions.map((v)=>[v.id,`${v.version} · ${versionStatusText(v.status)}`])],"")}
    <label class="checkbox-label"><input name="provisional" type="checkbox" checked> provisional（临时/实验）</label>
    ${selectField("preprocessing","预处理策略",[["none","无额外预处理"],["resize_normalize","缩放并标准化"],["center_crop_normalize","中心裁剪并标准化"]],"none")}
    ${selectField("augmentation","增强策略",[["none","不增强"],["conservative","保守几何增强"],["industrial_v1","工业表面增强 V1"]],"none")}
    <label>Split seed<input name="split_seed" type="number" value="20260717"></label>${selectField("split_algorithm_version","Split算法",[["group-stratified-v1","group-stratified-v1"]],"group-stratified-v1")}
    <p id="purpose-help" class="form-help span-2">experiment 允许明确标记的许可证未知数据，但只能用于隔离实验，不代表可发布模型。</p><div class="form-error span-2" hidden></div>
    <div class="form-actions span-2"><button type="submit">创建版本并进入 Split 设置</button></div></form></details>`;
}

function bindDatasetDetail(root,dataset,versions,itemState,currentItems,signal,context,render,setDataset) {
  root.querySelector("#dataset-edit-form")?.addEventListener("submit",async(event)=>{event.preventDefault();const form=event.currentTarget;const button=form.querySelector("button[type=submit]");clearFormError(form);await withSubmit(button,"保存中…",async()=>{try{const data=new FormData(form);const updated=adaptDataset(await api.updateDataset(dataset.id,{expected_row_version:dataset.rowVersion,description:String(data.get("description")||""),material_scope:csvList(data.get("material_scope")),defect_taxonomy_version:String(data.get("defect_taxonomy_version")||"")},signal));setDataset(updated);}catch(error){showFormError(form,error);if(error.status===409) await api.getDataset(dataset.id,signal);}});});
  root.querySelector("#archive-dataset")?.addEventListener("click",async(event)=>{const button=event.currentTarget;if(button.dataset.confirming!=="true"){button.dataset.confirming="true";button.textContent="再次点击确认归档";return;}await withSubmit(button,"归档中…",async()=>{try{setDataset(adaptDataset(await api.archiveDataset(dataset.id,{expected_row_version:dataset.rowVersion},signal)));}catch(error){showMessage(root,operationError(error),"error");}});});
  const importForm=root.querySelector("#import-preview-form");importForm?.addEventListener("change",(event)=>{if(event.target.name==="source")root.querySelector("#manifest-name-field").classList.toggle("is-hidden",event.target.value!=="controlled_manifest");});
  importForm?.addEventListener("submit",async(event)=>{event.preventDefault();const form=event.currentTarget;const button=form.querySelector("button[type=submit]");clearFormError(form);await withSubmit(button,"预览中…",async()=>{try{const data=new FormData(form);const payload=importPayload(data);const preview=await api.previewDatasetImport(dataset.id,payload,signal);root.querySelector("#import-preview-result").innerHTML=importPreviewResult(preview,payload);bindImportApply(root,dataset,preview,payload,signal,context);}catch(error){showFormError(form,error);}});});
  root.querySelector("#item-filter-form")?.addEventListener("submit",async(event)=>{event.preventDefault();const data=new FormData(event.currentTarget);Object.keys(itemState.filters).forEach((key)=>itemState.filters[key]=String(data.get(key)||"").trim());itemState.offset=0;await reloadItems(root,dataset,itemState,signal,render);});
  root.querySelectorAll("[data-item-page]").forEach((button)=>button.addEventListener("click",async()=>{itemState.offset=Number(button.dataset.itemPage);await reloadItems(root,dataset,itemState,signal,render);}));
  const versionForm=root.querySelector("#version-create-form");versionForm?.addEventListener("change",(event)=>{if(event.target.name==="purpose"){const help=root.querySelector("#purpose-help");help.textContent=purposeHelp(event.target.value);const provisional=versionForm.elements.provisional;if(event.target.value==="production_candidate"){provisional.checked=false;provisional.disabled=true;}else provisional.disabled=false;}});
  versionForm?.addEventListener("submit",async(event)=>{event.preventDefault();const form=event.currentTarget;const button=form.querySelector("button[type=submit]");clearFormError(form);await withSubmit(button,"创建中…",async()=>{try{const data=new FormData(form);const created=adaptDatasetVersion(await api.createDatasetVersion(dataset.id,{version:String(data.get("version")||"").trim(),purpose:data.get("purpose"),parent_version_id:data.get("parent_version_id")||null,preprocessing_config:policyConfig(data.get("preprocessing")),augmentation_policy:policyConfig(data.get("augmentation")),provisional:data.get("purpose")==="production_candidate"?false:data.get("provisional")==="on"},signal));location.hash=`#/DatasetVersions/${encodeURIComponent(created.id)}?seed=${encodeURIComponent(data.get("split_seed"))}&algorithm=${encodeURIComponent(data.get("split_algorithm_version"))}`;}catch(error){showFormError(form,error);}});});
}

function bindImportApply(root,dataset,preview,payload,signal,context){const checkbox=root.querySelector("#confirm-import-apply");const button=root.querySelector("#apply-import");checkbox?.addEventListener("change",()=>button.disabled=!checkbox.checked);button?.addEventListener("click",async()=>{await withSubmit(button,"导入中…",async()=>{try{const result=await api.applyDatasetImport(dataset.id,{...payload,preview_digest:preview.preview_digest},signal);await renderDatasets(root,context);showMessage(root,`导入完成：新增 ${result.inserted ?? 0}，重复来源 ${result.duplicate_sources ?? 0}，冲突 ${(result.conflicts||[]).length}。`,"success");}catch(error){root.querySelector("#import-preview-result").insertAdjacentHTML("afterbegin",notice("error",operationError(error)));}});});}

async function reloadItems(root,dataset,state,signal,render){const result=adaptPaged(await api.listDatasetItems(dataset.id,{...state.filters,limit:PAGE_SIZE,offset:state.offset},signal),adaptDatasetItem);render(result);}

async function renderVersionPage(root,versionId,context,signal,sequence){
  if(!versionId)throw new Error("缺少 dataset_version_id。");
  const manifestState={offset:0};
  const [versionRaw,snapshotRaw,eventsRaw]=await Promise.all([api.getDatasetVersion(versionId,signal),api.getDatasetVersionSnapshot(versionId,{limit:PAGE_SIZE,offset:0},signal),api.getDatasetVersionEvents(versionId,signal)]);
  if(sequence!==requestSequence)return;
  let version=adaptDatasetVersion(versionRaw);const dataset=adaptDataset(await api.getDataset(version.datasetId,signal));let snapshot=adaptSnapshot(snapshotRaw);let events=(eventsRaw||[]).map(adaptDatasetEvent);let manifest=null;
  if(version.frozen)manifest=adaptDatasetManifest(await api.getDatasetManifest(version.id,{limit:PAGE_SIZE,offset:0},signal));
  const render=()=>{
    root.innerHTML=`<div class="breadcrumbs"><a href="#/Datasets">数据集中心</a><span>/</span><a href="#/Datasets/${encodeURIComponent(dataset.id)}">${escapeHtml(dataset.name)}</a><span>/</span><span>${escapeHtml(version.version||version.id)}</span></div>
      ${version.frozen?notice("frozen","该版本已冻结。任何数据或标签变化必须创建新版本。") : ""}
      <section class="dataset-detail-head"><div><div class="title-line"><h2>${escapeHtml(version.version||"未命名版本")}</h2>${statusBadge(version.status,"version")}${version.provisional?'<span class="badge status-provisional">provisional</span>':""}</div><p>${purposeText(version.purpose)} · ${taskTypeText(version.taskType)}</p></div><div class="id-block" title="${escapeHtml(version.id)}"><span>version_id</span><code>${escapeHtml(shortId(version.id,18))}</code></div></section>
      <section class="dataset-overview-grid">${fact("状态",versionStatusText(version.status))}${fact("用途",purposeText(version.purpose))}${fact("任务",taskTypeText(version.taskType))}${fact("数据项",version.itemCount??snapshot.total)}${fact("分类体系",version.taxonomyVersion||"未提供")}${fact("类别分布",summaryPairs(version.classDistribution))}${fact("来源",summaryPairs(version.sourceSummary))}${fact("质量",summaryPairs(version.qualitySummary))}${fact("许可证",summaryPairs(version.licenseSummary))}${fact("provisional",version.provisional?"是":"否")}${fact("Split seed",version.splitSeed??"未设置")}${fact("Split算法",version.splitAlgorithmVersion||"未设置")}${fact("Manifest SHA",shortId(version.manifestSha256,16))}${fact("父版本",shortId(version.parentVersionId))}${fact("创建时间",displayTime(version.createdAt))}${fact("冻结时间",displayTime(version.frozenAt))}${fact("frozen_by",version.frozenBy||"未记录")}${fact("row_version",version.rowVersion??"未提供")}</section>
      <div id="version-operation-message"></div>
      ${version.taskType==="anomaly_detection"?patchCoreNotice(version):""}
      <section class="panel"><div class="section-heading"><div><h2>数据快照</h2><p class="muted">快照由后端返回，页面不重新计算 eligibility 或 split。</p></div><span>${snapshot.total} 项</span></div>${snapshotTable(snapshot.items)}${pagination(snapshot,"snapshot-page")}</section>
      <section class="panel"><div class="section-heading"><div><h2>Split</h2><p class="muted">目标比例不保证精确；duplicate、lineage、case及可选batch组保持整体分配。</p></div></div>${splitCards(snapshot.splits,version)}${version.status==="building"?splitForm(context,version):notice("neutral",`当前状态为${versionStatusText(version.status)}，Split不可编辑。`)}</section>
      <section class="panel"><div class="section-heading"><div><h2>验证结果</h2><p class="muted">检查文件、SHA、标签、任务、split、重复/lineage/case/batch泄漏、许可证、质量及PatchCore规则。</p></div>${version.status==="building"?'<button id="validate-version" type="button">验证版本</button>':""}</div>${validationResult(version.validation,version.status)}</section>
      ${version.status==="validating"&&version.validation.valid?freezePanel(dataset,version):""}
      ${version.frozen?manifestPanel(manifest,version):""}
      <section class="panel"><h2>审计事件</h2>${eventTimeline(events)}</section>`;
    bindVersionActions(root,dataset,version,snapshot,manifestState,signal,context,{setVersion:(value)=>{version=value;render();},setSnapshot:(value)=>{snapshot=value;render();},setManifest:(value)=>{manifest=value;render();}});
  };render();
}

function adaptSnapshot(value={}){return{items:(value.items||[]).map((item)=>({id:item.item_id,split:item.split,imageSha:item.frozen_image_sha256,annotationSha:item.frozen_annotation_sha256,label:item.label||{},metadata:item.metadata||{},source:item.source_reference||{},lineageGroup:item.lineage_group,duplicateGroup:item.duplicate_group})),splits:(value.splits||[]).map(adaptSplit),total:Number(value.total||0),limit:Number(value.limit||PAGE_SIZE),offset:Number(value.offset||0)};}

function splitForm(context,version){const seed=context.query?.get("seed")||version.splitSeed||20260717;const algorithm=context.query?.get("algorithm")||version.splitAlgorithmVersion||"group-stratified-v1";const anomaly=version.taskType==="anomaly_detection";return `<form id="split-form" class="split-form" novalidate><div class="ratio-grid">
  <label>train<input name="train" type="number" min="0" max="1" step="0.01" value="${anomaly?0.5:0.7}"></label><label>validation<input name="validation" type="number" min="0" max="1" step="0.01" value="${anomaly?0.2:0.15}"></label>
  ${anomaly?'<label>threshold_calibration<input name="threshold_calibration" type="number" min="0" max="1" step="0.01" value="0.15"></label>':""}<label>test<input name="test" type="number" min="0" max="1" step="0.01" value="0.15"></label><label>holdout<input name="holdout" type="number" min="0" max="1" step="0.01" value="0"></label></div>
  <div class="dataset-form-grid"><label>seed<input name="seed" type="number" value="${escapeHtml(seed)}"></label><label>算法版本<input name="algorithm_version" value="${escapeHtml(algorithm)}" readonly></label>${selectField("stratify_by","分层策略",[["primary_label","按主标签"],["none","不分层"]],"primary_label")}<label class="checkbox-label"><input name="isolate_batch" type="checkbox"> batch隔离</label></div>
  <p class="form-help">组策略固定优先级：duplicate → lineage → case → ${"batch（启用时） → "}source。test 与 threshold_calibration 独立。</p><div class="form-error" hidden></div><button type="submit">由后端创建 Split</button></form>`;}

function bindVersionActions(root,dataset,version,snapshot,manifestState,signal,context,actions){
  root.querySelector("#split-form")?.addEventListener("submit",async(event)=>{event.preventDefault();const form=event.currentTarget;const button=form.querySelector("button[type=submit]");clearFormError(form);await withSubmit(button,"划分中…",async()=>{try{const data=new FormData(form);const names=["train","validation","threshold_calibration","test","holdout"];const ratios={};names.forEach((name)=>{const value=Number(data.get(name)||0);if(value>0)ratios[name]=value;});if(Math.abs(Object.values(ratios).reduce((a,b)=>a+b,0)-1)>0.000001)throw new Error("Split比例之和必须为1。 ");await api.splitDatasetVersion(version.id,{expected_row_version:version.rowVersion,ratios,seed:Number(data.get("seed")),algorithm_version:data.get("algorithm_version"),isolate_batch:data.get("isolate_batch")==="on",stratify_by:data.get("stratify_by")},signal);await renderDatasets(root,context);}catch(error){showFormError(form,error);if(error.status===409)await renderDatasets(root,context);}});});
  root.querySelector("#validate-version")?.addEventListener("click",async(event)=>{const button=event.currentTarget;await withSubmit(button,"验证中…",async()=>{try{await api.validateDatasetVersion(version.id,{expected_row_version:version.rowVersion,production_warning_policy:"reject"},signal);await renderDatasets(root,context);}catch(error){showMessage(root,operationError(error),"error");if(error.status===409)await renderDatasets(root,context);}});});
  const freeze=root.querySelector("#freeze-version-form");freeze?.addEventListener("change",()=>{freeze.querySelector("button").disabled=!freeze.elements.confirm.checked;});freeze?.addEventListener("submit",async(event)=>{event.preventDefault();const button=freeze.querySelector("button");await withSubmit(button,"冻结中…",async()=>{try{await api.freezeDatasetVersion(version.id,{expected_row_version:version.rowVersion},signal);await renderDatasets(root,context);}catch(error){showMessage(root,operationError(error),"error");if(error.status===409)await renderDatasets(root,context);}});});
  root.querySelector("#verify-manifest")?.addEventListener("click",async(event)=>{await withSubmit(event.currentTarget,"校验中…",async()=>{try{const result=await api.verifyDatasetManifest(version.id,signal);root.querySelector("#manifest-verify-result").innerHTML=notice(result.valid?"success":"error",result.valid?"Manifest SHA与源文件校验通过。":`校验失败：${(result.source_mismatches||[]).length} 个源文件不匹配。`);}catch(error){root.querySelector("#manifest-verify-result").innerHTML=notice("error",operationError(error));}});});
  root.querySelector("#copy-manifest-sha")?.addEventListener("click",async()=>{try{await navigator.clipboard.writeText(version.manifestSha256||"");showMessage(root,"Manifest SHA 已复制。","success");}catch{showMessage(root,"浏览器未允许复制，请手动选择SHA。","warning");}});
  root.querySelectorAll("[data-manifest-page]").forEach((button)=>button.addEventListener("click",async()=>{manifestState.offset=Number(button.dataset.manifestPage);actions.setManifest(adaptDatasetManifest(await api.getDatasetManifest(version.id,{limit:PAGE_SIZE,offset:manifestState.offset},signal)));}));
  root.querySelectorAll("[data-snapshot-page]").forEach((button)=>button.addEventListener("click",async()=>actions.setSnapshot(adaptSnapshot(await api.getDatasetVersionSnapshot(version.id,{limit:PAGE_SIZE,offset:Number(button.dataset.snapshotPage)},signal)))));
}

function freezePanel(dataset,version){return `<section class="panel freeze-panel"><h2>冻结不可变版本</h2><div class="grid cols-3">${fact("数据集",dataset.name)}${fact("版本",version.version||version.id)}${fact("用途",purposeText(version.purpose))}${fact("数据项",version.itemCount??"未提供")}${fact("Split",summaryPairs(version.splitSummary))}${fact("许可证",summaryPairs(version.licenseSummary))}${fact("provisional",version.provisional?"是":"否")}${fact("验证",version.validation.valid?"通过":"未通过")}</div><form id="freeze-version-form"><label class="confirm-box"><input name="confirm" type="checkbox">我理解冻结后不可修改；后续变化必须创建新版本。</label><button type="submit" class="danger" disabled>确认冻结版本</button></form></section>`;}

function manifestPanel(manifest,version){if(!manifest)return loadingPanel("正在读取Manifest摘要…");return `<section class="panel"><div class="section-heading"><div><h2>Manifest</h2><p class="muted">只读分页摘要，不在浏览器渲染完整manifest。</p></div><div class="toolbar"><button id="copy-manifest-sha" class="secondary" type="button">复制SHA</button><button id="verify-manifest" type="button">验证Manifest</button><a class="button secondary" href="${escapeHtml(`${API_BASE}/api/dataset-versions/${encodeURIComponent(version.id)}/manifest`)}" download>受控下载</a></div></div><div class="grid cols-4">${fact("SHA",shortId(manifest.manifestSha256,18))}${fact("数据项",manifest.counts.items??manifest.total)}${fact("Split",summaryPairs(manifest.counts.splits))}${fact("taxonomy",manifest.taxonomy||"未提供")}${fact("purpose",purposeText(manifest.purpose))}${fact("provisional",manifest.provisional?"是":"否")}${fact("generated_at",displayTime(manifest.generatedAt))}${fact("config",configSummary(manifest.configSnapshot))}</div><div id="manifest-verify-result"></div>${manifestItemsTable(manifest.items)}${pagination(manifest,"manifest-page")}</section>`;}

function datasetTable(items){return `<div class="table-wrap dataset-table-wrap"><table><thead><tr><th>名称</th><th>任务/材料</th><th>状态</th><th>来源/许可证</th><th>最新版本</th><th>版本/数据项</th><th>更新时间</th><th></th></tr></thead><tbody>${items.map((item)=>`<tr><td><strong>${escapeHtml(item.name)}</strong><br><code title="${escapeHtml(item.id)}">${escapeHtml(shortId(item.id))}</code></td><td>${escapeHtml(taskTypeText(item.taskType))}<br><span class="muted">${escapeHtml(item.materialScope.join("、")||"材料未提供")}</span></td><td>${statusBadge(item.status,"dataset")}${item.versioningStatus==="legacy/unversioned"?'<br><span class="muted">Legacy / 未版本化</span>':""}</td><td>${escapeHtml(item.sourceType||"未提供")}<br><span class="${item.licenseStatus==="license_unknown"?"warning-text":"muted"}">${escapeHtml(licenseText(item.licenseStatus))}</span></td><td>${escapeHtml(shortId(item.latestVersionId))}</td><td>${item.versionCount??"未提供"} / ${item.itemCount??"未提供"}</td><td>${displayTime(item.updatedAt)}</td><td><a class="button secondary compact" href="#/Datasets/${encodeURIComponent(item.id)}">打开详情</a></td></tr>`).join("")}</tbody></table></div>`;}

function datasetItemsTable(items){if(!items.length)return emptyState("没有符合筛选条件的数据项","可调整筛选，或先执行安全导入Preview/Apply。");return `<div class="table-wrap dataset-items-wrap"><table><thead><tr><th>数据项/来源</th><th>标签摘要</th><th>适用性</th><th>质量/复核</th><th>许可证</th><th>分组</th><th>排除原因</th></tr></thead><tbody>${items.map((item)=>`<tr><td><code title="${escapeHtml(item.id)}">${escapeHtml(shortId(item.id))}</code><br>${escapeHtml(item.sourceType||"未提供")} · <span title="${escapeHtml(item.sourceId)}">${escapeHtml(shortId(item.sourceId))}</span></td><td>${escapeHtml(item.wholeImageLabel||item.labels.join("、")||"未提供")}<details><summary>标注详情</summary><p>类型：${escapeHtml(item.labelType||"未提供")}</p><p>bbox：${item.bboxes.length}；mask：${item.masks.length}</p></details></td><td>${eligibilityBadge(item.eligibility)}</td><td>${escapeHtml(item.qualityStatus||"unknown")}<br>${escapeHtml(item.reviewStatus||"unknown")}${item.wholeImageLabel==="good"?'<br><span class="success-text">人工标签：good</span>':""}</td><td>${licenseBadge(item.licenseStatus)}</td><td>lineage：${escapeHtml(shortId(item.lineageGroup))}<br>${item.duplicateGroup?`<span class="warning-text">${item.duplicateType==="exact_sha"?"exact SHA duplicate":item.duplicateType==="perceptual"?"perceptual duplicate":"duplicate group"}：${escapeHtml(shortId(item.duplicateGroup))}</span>`:"duplicate：无"}<br>batch/case：${escapeHtml(item.batchId||item.caseId||"未提供")}</td><td>${item.exclusionReasons.length?`<ul class="compact-list">${item.exclusionReasons.map((reason)=>`<li>${escapeHtml(reason)}</li>`).join("")}</ul>`:"无"}</td></tr>`).join("")}</tbody></table></div>`;}

function itemFilters(filters){return `<form id="item-filter-form" class="item-filter-grid">${selectField("eligibility","适用性",[["","全部"],["eligible","可纳入"],["conditionally_eligible","有条件"],["not_eligible","已排除"],["unknown","未知"]],filters.eligibility)}${selectField("quality_status","质量",[["","全部"],["pass","pass（不等于good）"],["warning","warning"],["reject","reject"],["unavailable","不可用"]],filters.quality_status)}${selectField("review_status","复核",[["","全部"],["human_confirmed","人工确认"],["source_annotation","来源标注"],["unknown","未知"]],filters.review_status)}${selectField("license_status","许可证",[["","全部"],["license_verified","已核验"],["internal_authorized","内部授权"],["license_unknown","未知"]],filters.license_status)}<label>来源类型<input name="source_entity_type" value="${escapeHtml(filters.source_entity_type)}"></label><label>标签<input name="label" value="${escapeHtml(filters.label)}"></label><label>lineage/duplicate<input name="group" value="${escapeHtml(filters.group)}"></label><button type="submit">筛选数据项</button></form>`;}

function versionCards(versions){return `<div class="version-list">${versions.map((version)=>`<article class="version-card"><div class="section-heading"><div><h3>${escapeHtml(version.version||"未命名")}</h3><code title="${escapeHtml(version.id)}">${escapeHtml(shortId(version.id))}</code></div>${statusBadge(version.status,"version")}</div><div class="version-card-grid"><span>用途/任务<strong>${escapeHtml(purposeText(version.purpose))} · ${escapeHtml(taskTypeText(version.taskType))}</strong></span><span>数据项<strong>${version.itemCount??"未提供"}</strong></span><span>Split<strong>${escapeHtml(summaryPairs(version.splitSummary))}</strong></span><span>许可证<strong>${escapeHtml(summaryPairs(version.licenseSummary))}</strong></span><span>质量<strong>${escapeHtml(summaryPairs(version.qualitySummary))}</strong></span><span>taxonomy<strong>${escapeHtml(version.taxonomyVersion||"未提供")}</strong></span><span>Manifest<strong>${escapeHtml(shortId(version.manifestSha256))}</strong></span><span>父版本<strong>${escapeHtml(shortId(version.parentVersionId))}</strong></span><span>创建/冻结<strong>${escapeHtml(displayTime(version.createdAt))}<br>${escapeHtml(displayTime(version.frozenAt))}</strong></span></div>${version.provisional?'<p class="warning-text">provisional：仅限相应用途边界。</p>':""}<a class="button secondary" href="#/DatasetVersions/${encodeURIComponent(version.id)}">查看版本</a></article>`).join("")}</div>`;}

function splitCards(splits,version){if(!splits.length)return emptyState("尚未创建Split","比例、分层与组隔离均由后端执行。");return `<div class="split-card-grid">${splits.map((split)=>`<article class="split-card"><div class="section-heading"><h3>${escapeHtml(splitText(split.name))}</h3><strong>${split.itemCount}</strong></div><p>目标 ${percent(split.targetRatio)} · 实际 ${percent(split.actualRatio)}</p><p class="${Math.abs(split.deviation||0)>0.05?"warning-text":"muted"}">偏差 ${signedPercent(split.deviation)}</p><p class="muted">组策略：${escapeHtml((split.policy.group_priority||[]).join(" → ")||"未提供")}</p>${split.warnings.length?`<ul class="warning-list">${split.warnings.map((warning)=>`<li>${escapeHtml(warning.code||"UNKNOWN_WARNING")}：${escapeHtml(warning.label||"")} ${warning.count??""}</li>`).join("")}</ul>`:""}</article>`).join("")}</div>`;}

function snapshotTable(items){if(!items.length)return emptyState("版本快照为空","building版本需要先创建Split。 ");return `<div class="table-wrap"><table><thead><tr><th>item</th><th>split</th><th>标签</th><th>SHA</th><th>来源</th><th>分组</th></tr></thead><tbody>${items.map((item)=>`<tr><td><code>${escapeHtml(shortId(item.id))}</code></td><td>${escapeHtml(splitText(item.split))}</td><td>${escapeHtml(labelSummary(item.label))}</td><td>image ${escapeHtml(shortId(item.imageSha,12))}<br>annotation ${escapeHtml(shortId(item.annotationSha,12))}</td><td>${escapeHtml(item.source.source_entity_type||"未提供")} · ${escapeHtml(shortId(item.source.source_entity_id))}</td><td>lineage ${escapeHtml(shortId(item.lineageGroup))}<br>duplicate ${escapeHtml(shortId(item.duplicateGroup))}</td></tr>`).join("")}</tbody></table></div>`;}

function validationResult(validation,status){if(!validation.checkedAt&&!validation.hardConflicts.length&&!validation.warnings.length)return emptyState("尚未验证","Split完成后才能由后端执行完整验证。 ");const precheck=status==="building"&&!validation.checkedAt;return `<div class="validation-summary ${precheck?"":""+(validation.valid?"is-valid":"is-invalid")}"><strong>${precheck?"尚未正式验证（Split预检查）":validation.valid?"验证通过":"验证存在阻断"}</strong><span>${precheck?"请点击验证版本":"检查 "+(validation.itemCount??"?")+" 项 · "+displayTime(validation.checkedAt)}</span></div><div class="grid cols-2"><div><h3>Hard errors (${validation.hardConflicts.length})</h3>${issueList(validation.hardConflicts,"error")}</div><div><h3>Warnings (${validation.warnings.length})</h3>${issueList(validation.warnings,"warning")}</div></div>${status==="invalid"?notice("error","Hard error 禁止冻结。请修复数据后创建或重新构建版本；前端不会绕过规则。 "):""}`;}

function issueList(items,level){if(!items.length)return '<p class="muted">无</p>';return `<ul class="issue-list">${items.map((issue)=>`<li class="issue-${level}"><strong>${escapeHtml(issue.code||"UNKNOWN_ISSUE")}</strong><span>item：${escapeHtml(shortId(issue.item_id))}；split：${escapeHtml((issue.splits||[]).map(splitText).join("、")||issue.split||"未提供")}</span><span>${escapeHtml(remediation(issue.code))}</span></li>`).join("")}</ul>`;}

function manifestItemsTable(items){return `<h3>Manifest items</h3>${items.length?`<div class="table-wrap"><table><thead><tr><th>item/split</th><th>SHA</th><th>标签/来源</th><th>分组</th><th>质量/许可证</th></tr></thead><tbody>${items.map((item)=>`<tr><td><code>${escapeHtml(shortId(item.id))}</code><br>${escapeHtml(splitText(item.split))}</td><td>image ${escapeHtml(shortId(item.imageSha256,12))}<br>annotation ${escapeHtml(shortId(item.annotationSha256,12))}</td><td>${escapeHtml(labelSummary(item.label))}<br>${escapeHtml(item.source.source_entity_type||"未提供")}</td><td>lineage ${escapeHtml(shortId(item.lineageGroup))}<br>duplicate ${escapeHtml(shortId(item.duplicateGroup))}</td><td>${escapeHtml(item.quality||"未知")}<br>${escapeHtml(licenseText(item.license))}</td></tr>`).join("")}</tbody></table></div>`:emptyState("Manifest没有数据项","后端返回的只读摘要为空。")}`;}

function importPreviewResult(preview,payload){return `<div class="import-preview-card"><h3>Preview 结果</h3><div class="grid cols-4">${fact("将新增",preview.would_insert??0)}${fact("来源重复",preview.duplicate_sources??0)}${fact("完全重复",preview.exact_duplicates??0)}${fact("感知重复",preview.perceptual_duplicates??0)}${fact("冲突",(preview.conflicts||[]).length)}${fact("排除",preview.excluded??0)}${fact("许可证问题",preview.license_issues??0)}${fact("标签问题",preview.label_issues??0)}</div>${(preview.representatives||[]).length?`<h3>代表性明细</h3><ul class="preview-list">${preview.representatives.map((item)=>`<li><strong>${escapeHtml(item.source_entity_type)} · ${escapeHtml(shortId(item.source_entity_id))}</strong><span>${escapeHtml((item.labels||[]).join("、")||"无标签")}；${escapeHtml(eligibilityText(item.eligibility))}；${escapeHtml(licenseText(item.license_status))}</span></li>`).join("")}</ul>`:""}${(preview.conflicts||[]).length?issueList(preview.conflicts.map((item)=>({code:"IMPORT_CONFLICT",item_id:String(item.index),message:item.reason})),"error"):""}<label class="confirm-box"><input id="confirm-import-apply" type="checkbox">确认按本次Preview的受控来源应用；重复项不会重复插入。</label><button id="apply-import" type="button" disabled>Import Apply</button><p class="muted">稳定引用：${escapeHtml(payload.source)} / limit=${payload.limit}${payload.manifest_name?` / ${escapeHtml(payload.manifest_name)}`:""} · digest ${escapeHtml(shortId(preview.preview_digest,16))}</p></div>`;}

function eventTimeline(events){if(!events.length)return emptyState("暂无审计事件","页面不会伪造事件。 ");return `<ol class="audit-timeline dataset-timeline">${events.map((event)=>`<li><div class="timeline-marker"></div><div><strong>${escapeHtml(event.type)}</strong><span class="muted">${displayTime(event.createdAt)}</span><p>${escapeHtml(safeEventSummary(event.payload))}</p><p class="muted">actor：${escapeHtml(event.actor||"未记录（无身份认证）")}${event.versionId?` · version ${escapeHtml(shortId(event.versionId))}`:""}</p></div></li>`).join("")}</ol>`;}

function patchCoreNotice(version){return `<section class="panel patchcore-boundary"><h2>PatchCore 数据边界</h2><ul><li>train只能使用人工确认的 good，anomaly不得进入train。</li><li>quality pass不等于good；未审核样本不能进入正式训练。</li><li>threshold_calibration与独立test必须隔离。</li><li>license_unknown版本只能是experiment；当前用途：${escapeHtml(purposeText(version.purpose))}。</li></ul></section>`;}

function pagination(result,attribute){if(!result.total||result.total<=result.limit)return"";const previous=Math.max(0,result.offset-result.limit);const next=result.offset+result.limit;return `<div class="pagination"><button class="secondary" type="button" data-${attribute}="${previous}" ${result.offset===0?"disabled":""}>上一页</button><span>${Math.floor(result.offset/result.limit)+1} / ${Math.ceil(result.total/result.limit)}</span><button class="secondary" type="button" data-${attribute}="${next}" ${next>=result.total?"disabled":""}>下一页</button></div>`;}
function selectField(name,label,values,current){return `<label>${escapeHtml(label)}<select name="${escapeHtml(name)}">${values.map(([value,text])=>`<option value="${escapeHtml(value)}" ${String(value)===String(current)?"selected":""}>${escapeHtml(text)}</option>`).join("")}</select></label>`;}
function statusBadge(value,type){return `<span class="badge ${type}-status-${escapeHtml(value||"unknown")}">${escapeHtml(type==="version"?versionStatusText(value):datasetStatusText(value))}</span>`;}
function eligibilityBadge(value){return `<span class="badge eligibility-${escapeHtml(value||"unknown")}">${escapeHtml(eligibilityText(value))}</span>`;}
function licenseBadge(value){return `<span class="badge license-${escapeHtml(value||"unknown")}">${escapeHtml(licenseText(value))}</span>`;}
function fact(label,value){return `<div class="dataset-fact"><span>${escapeHtml(label)}</span><strong title="${escapeHtml(value)}">${escapeHtml(value)}</strong></div>`;}
function notice(type,message){return `<div class="dataset-notice notice-${escapeHtml(type)}">${escapeHtml(message)}</div>`;}
function emptyState(title,message){return `<div class="dataset-empty"><strong>${escapeHtml(title)}</strong><p>${escapeHtml(message)}</p></div>`;}
function loadingPanel(message){return `<section class="panel dataset-loading"><span class="loading-dot"></span>${escapeHtml(message)}</section>`;}
function errorPanel(error){return `<section class="panel"><h2>数据集中心加载失败</h2>${notice("error",operationError(error))}<a class="button secondary" href="#/Datasets">返回数据集列表</a></section>`;}
function displayTime(value){if(!value)return"未提供";const date=new Date(value);return Number.isNaN(date.getTime())?String(value):date.toLocaleString("zh-CN",{hour12:false});}
function percent(value){return value==null?"未提供":`${(Number(value)*100).toFixed(1)}%`;}
function signedPercent(value){if(value==null)return"未提供";const numeric=Number(value)*100;return`${numeric>=0?"+":""}${numeric.toFixed(1)}%`;}
function summaryPairs(value){const entries=Object.entries(value||{});return entries.length?entries.map(([key,count])=>`${key}:${count}`).join(" · "):"未提供";}
function csvList(value){return String(value||"").split(/[,，]/).map((item)=>item.trim()).filter(Boolean);}
function importPayload(data){const source=String(data.get("source"));return{source,limit:Number(data.get("limit")||100),...(source==="controlled_manifest"?{manifest_name:String(data.get("manifest_name")||"").trim()}:{})};}
function policyConfig(value){return value&&value!=="none"?{policy:String(value)}:{};}
function configSummary(value){const preprocessing=Object.keys(value?.preprocessing||{}).join("、")||"无";const augmentation=Object.keys(value?.augmentation||{}).join("、")||"无";return`预处理:${preprocessing}；增强:${augmentation}`;}
function labelSummary(value){if(!value)return"未提供";const labels=value.class_labels||[];return value.whole_image_label||labels.join("、")||value.label_type||"未提供";}
function taskHelp(value){return({classification:"分类需要整图标签。",detection:"目标检测需要合法的bbox标注与类别体系。",segmentation:"语义分割需要尺寸一致、可追溯的mask或受控RLE。",anomaly_detection:"PatchCore train只允许人工确认good；anomaly必须进入非训练split。"}[value]||"以后端规则为准。");}
function purposeHelp(value){return({experiment:"experiment 可包含明确允许的许可证未知数据，但只能用于隔离实验，不能自动发布生产模型。",benchmark:"benchmark 用于固定基准，test/holdout需要保持独立。",production_candidate:"production_candidate 要求生产许可证和完整验证；创建版本不代表模型可发布。"}[value]||"");}
function remediation(code){return({SMALL_CLASS_IMPERFECT_SPLIT:"小类别无法精确分配，请检查实际比例。",SHA_CROSS_SPLIT:"移除跨split的完全重复文件。",PERCEPTUAL_DUPLICATE_CROSS_SPLIT:"合并或重新分配感知重复组。",LINEAGE_CROSS_SPLIT:"同一lineage必须保持在同一split。",CASE_CROSS_SPLIT:"同一case必须保持隔离。",BATCH_CROSS_SPLIT:"按batch重新划分。",LICENSE_NOT_PRODUCTION_VERIFIED:"补齐许可证核验，或改用隔离experiment。",PATCHCORE_ANOMALY_IN_TRAIN:"将anomaly移出train。",PATCHCORE_TRAIN_GOOD_NOT_HUMAN_REVIEWED:"完成good样本人工确认。"}[code]||"查看受影响项并依据后端issue code修复；未知代码不会被前端忽略。 ");}
function clearFormError(form){const target=form.querySelector(".form-error");if(target){target.hidden=true;target.innerHTML="";}}
function showFormError(form,error){const target=form.querySelector(".form-error");if(!target)return;target.hidden=false;target.innerHTML=`<strong>${escapeHtml(operationError(error))}</strong>${fieldErrors(error)}`;}
function fieldErrors(error){const details=error?.data?.errors||error?.payload?.detail;if(!Array.isArray(details))return"";return`<ul>${details.slice(0,8).map((item)=>`<li>${escapeHtml((item.loc||[]).slice(1).join("."))}：${escapeHtml(item.msg||item.message||"字段无效")}</li>`).join("")}</ul>`;}
function showMessage(root,message,type){const target=root.querySelector("#dataset-operation-message,#version-operation-message");if(target)target.innerHTML=notice(type,message);}
async function withSubmit(button,label,action){if(!button||button.disabled)return;const previous=button.textContent;button.disabled=true;button.textContent=label;try{await action();}finally{if(button.isConnected){button.disabled=false;button.textContent=previous;}}}
