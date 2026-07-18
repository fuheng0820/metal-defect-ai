import { api, assetUrl } from "../../api/client.js";
import { escapeHtml } from "../../utils/html.js";

const LAB_NOTICE = "本页面中的模型仅用于离线实验和比赛演示，不进入正式检测链路，不得作为生产质量判定依据。";

export async function renderPatchCoreExperiments(root, context = {}) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  window.addEventListener("hashchange", abort, { once: true });
  try {
    if (context.route === "PatchCoreExperimentRuns") {
      await renderRunDetail(root, context.segments?.[0], controller.signal);
    } else if (context.segments?.[0]) {
      await renderModelDetail(root, context.segments[0], controller.signal);
    } else {
      await renderLabHome(root, controller.signal);
    }
  } finally {
    if (controller.signal.aborted) window.removeEventListener("hashchange", abort);
  }
}

async function renderLabHome(root, signal) {
  root.innerHTML = `${boundary()}<section class="panel"><p class="muted">正在读取实验模型与独立运行历史……</p></section>`;
  const [modelData, runData] = await Promise.all([
    api.listPatchCoreExperimentalModels(signal),
    api.listPatchCoreExperimentRuns({ limit: 20 }, signal),
  ]);
  const models = modelData?.items || [];
  const runs = runData?.items || [];
  root.innerHTML = `${boundary()}
    <section class="panel experiment-panel"><div class="section-heading"><div><h2>实验模型</h2><p class="muted">只显示产物完整、明确标记为experimental且生产使用被阻断的PatchCore模型。</p></div><span class="badge patchcore-status-experimental">${models.length}个</span></div>
      ${models.length ? `<div class="table-wrap"><table><thead><tr><th>模型</th><th>数据集</th><th>状态</th><th>暂定阈值</th><th>创建时间</th><th>操作</th></tr></thead><tbody>${models.map(modelRow).join("")}</tbody></table></div>` : `<p class="muted">当前没有可运行的实验模型。</p>`}
    </section>
    ${runHistory(runs)}`;
}

function modelRow(model) {
  return `<tr><td><strong>${escapeHtml(model.name)}</strong><br><code>${escapeHtml(shortId(model.model_id))}</code></td>
    <td>${escapeHtml(model.dataset_version || "未提供")}<br><span class="muted">KSDD2 / 非冷轧钢目标域</span></td>
    <td><span class="badge patchcore-status-experimental">EXPERIMENTAL</span><br>validated：${yesNo(model.validated)} / active：${yesNo(model.active)}<br>生产激活：已阻断</td>
    <td><strong>${number(model.threshold)}</strong><br><span class="warning-text">provisional threshold</span></td>
    <td>${escapeHtml(model.created_at || "未提供")}</td>
    <td><a class="button-link" href="#/PatchCoreExperiments/${encodeURIComponent(model.model_id)}">查看实验详情</a></td></tr>`;
}

async function renderModelDetail(root, modelId, signal) {
  if (!modelId) throw new Error("缺少实验模型ID。");
  root.innerHTML = `${boundary()}<section class="panel"><p class="muted">正在读取模型与评估结果……</p></section>`;
  const [model, evaluation, runs] = await Promise.all([
    api.getPatchCoreExperimentalModel(modelId, signal),
    api.getPatchCoreExperimentEvaluation(modelId, signal),
    api.listPatchCoreExperimentRuns({ model_id: modelId, limit: 20 }, signal),
  ]);
  root.innerHTML = `${boundary()}
    <p><a href="#/PatchCoreExperiments">← 返回实验模型列表</a></p>
    ${modelInfo(model)}
    ${evaluationView(evaluation)}
    ${inferenceForm(model)}
    ${runHistory(runs?.items || [])}`;
  bindInference(root, model, signal);
}

function modelInfo(model) {
  const restrictions = [
    `license_verified：${yesNo(model.license_verified)}`,
    `production_use_allowed：${yesNo(model.production_use_allowed)}`,
    `commercial_use_allowed：${yesNo(model.commercial_use_allowed)}`,
  ];
  return `<section class="panel experiment-panel"><div class="section-heading"><div><h2>${escapeHtml(model.name)}</h2><p><code>${escapeHtml(model.model_id)}</code></p></div><span class="experiment-watermark">EXPERIMENTAL</span></div>
    <div class="grid cols-4 experiment-metrics">
      ${fact("版本", model.version)}${fact("backbone", model.backbone)}${fact("feature layers", (model.feature_layers || []).join(", "))}${fact("input size", model.input_size)}
      ${fact("memory bank", (model.memory_bank_shape || []).join(" × "))}${fact("coreset", model.coreset_size)}${fact("dataset", model.dataset_version)}${fact("threshold", number(model.threshold))}
      ${fact("provisional", yesNo(model.provisional))}${fact("validated", yesNo(model.validated))}${fact("active", yesNo(model.active))}${fact("activation blocked", yesNo(model.activation_blocked))}
    </div>
    <div class="experiment-restrictions"><strong>数据与使用限制</strong><p>数据源：KolektorSDD2；非冷轧钢目标域。</p><p>${restrictions.map(escapeHtml).join("　")}</p>${limitations(model.limitations)}</div>
  </section>`;
}

function evaluationView(evaluation) {
  if (!evaluation?.available) return `<section class="panel"><h2>评估结果</h2><p class="warning-text">${escapeHtml(evaluation?.message || "评估结果当前不可用；没有伪造替代指标。")}</p></section>`;
  const split = evaluation.split_counts || {};
  const validation = evaluation.validation_metrics || {};
  const test = evaluation.test_metrics || {};
  const pixel = evaluation.pixel_metrics || {};
  return `<section class="panel experiment-panel"><div class="section-heading"><div><h2>离线评估结果</h2><p class="muted">数据集 ${escapeHtml(evaluation.dataset_version || "未提供")}，共${escapeHtml(String(evaluation.sample_count ?? "?"))}张。</p></div>${evaluation.report_url ? `<a class="button-link secondary" href="${escapeHtml(assetUrl(evaluation.report_url))}" target="_blank" rel="noopener">打开完整报告</a>` : ""}</div>
    <div class="experiment-split">${Object.entries(split).map(([key, value]) => `<span><strong>${escapeHtml(key)}</strong> ${escapeHtml(String(value))}</span>`).join("")}</div>
    <h3>Validation指标</h3>${metricGrid(validation, ["auroc", "auprc", "f1", "accuracy", "precision", "recall", "specificity"])}${confusion(validation)}
    <h3>Test指标</h3><p class="experiment-critical-note">测试集仅10张，每个样本会显著影响指标，结果仅供小样本实验参考。</p>${metricGrid(test, ["auroc", "auprc", "accuracy", "precision", "recall", "specificity", "f1"])}${confusion(test)}
    <h3>像素级指标</h3>${metricGrid(pixel, ["pixel_auroc", "pixel_auprc", "region_overlap_at_image_threshold"])}<p class="muted">异常热图不能直接视为精确缺陷分割边界。</p>
    <h3>评估图</h3><div class="experiment-chart-grid">${chart(evaluation.score_distribution_url, "分数分布")}${chart(evaluation.roc_pr_curves_url, "ROC / PR曲线")}${chart(evaluation.confusion_matrices_url, "混淆矩阵")}</div>
    <h3>局限性</h3>${limitations(evaluation.limitations)}
  </section>`;
}

function inferenceForm(model) {
  return `<section class="panel experiment-panel"><h2>单图隔离实验</h2><p>模型固定为：<strong>${escapeHtml(model.name)}</strong>。上传图片不会进入PatchCore样本库、正式检测记录、人工复核或案例链路。</p>
    <form id="patchcore-experiment-form"><label>单张测试图片<input id="experiment-image" type="file" accept="image/*" required></label><div id="experiment-preview" class="experiment-preview muted">尚未选择图片</div><button id="run-experiment" type="submit">运行隔离实验推理</button></form>
    <p id="experiment-message" aria-live="assertive"></p></section>`;
}

function bindInference(root, model, navigationSignal) {
  const form = root.querySelector("#patchcore-experiment-form");
  const input = root.querySelector("#experiment-image");
  const preview = root.querySelector("#experiment-preview");
  const message = root.querySelector("#experiment-message");
  const button = root.querySelector("#run-experiment");
  let previewUrl = "";
  input.addEventListener("change", () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    const file = input.files?.[0];
    if (!file) { preview.innerHTML = "尚未选择图片"; return; }
    previewUrl = URL.createObjectURL(file);
    preview.innerHTML = `<img src="${escapeHtml(previewUrl)}" alt="待运行图片预览"><span>${escapeHtml(file.name)}</span>`;
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const file = input.files?.[0];
    if (!file) { message.innerHTML = `<span class="error">请选择一张图片。</span>`; return; }
    button.disabled = true;
    message.innerHTML = `<span class="muted">正在运行真实PatchCore实验推理，请稍候……</span>`;
    try {
      const run = await api.runPatchCoreExperiment(model.model_id, file, navigationSignal);
      location.hash = `#/PatchCoreExperimentRuns/${encodeURIComponent(run.run_id)}`;
    } catch (error) {
      const text = error.status === 409 ? "该实验模型当前无法运行，请检查模型产物完整性。模型状态已刷新。" : error.message;
      message.innerHTML = `<span class="error">${escapeHtml(text)}</span>`;
      if (error.status === 409) api.getPatchCoreExperimentalModel(model.model_id).catch(() => {});
      button.disabled = false;
    }
  });
}

async function renderRunDetail(root, runId, signal) {
  if (!runId) throw new Error("缺少实验运行ID。");
  root.innerHTML = `${boundary()}<section class="panel"><p class="muted">正在读取实验运行记录……</p></section>`;
  const run = await api.getPatchCoreExperimentRun(runId, signal);
  const conclusion = run.is_anomalous === true
    ? "该图像的异常分数超过本实验模型的暂定阈值。"
    : run.is_anomalous === false
      ? "该图像的异常分数未超过本实验模型的暂定阈值。"
      : "当前模型没有可用阈值结论。";
  root.innerHTML = `${boundary()}<p><a href="#/PatchCoreExperiments/${encodeURIComponent(run.model_id)}">← 返回模型实验页</a></p>
    <section class="panel experiment-result"><div class="experiment-result-watermark">实验结果：不可用于生产判定</div><div class="section-heading"><h2>实验运行 ${escapeHtml(run.run_id)}</h2><a class="button secondary assistant-entry-link" href="#/Assistant?experiment_run_id=${encodeURIComponent(run.run_id)}">AI分析（只读）</a></div>
      <div class="grid cols-4">${fact("状态", run.status)}${fact("模型", run.model_id)}${fact("图片", run.source_image_name)}${fact("设备", run.device || "未提供")}${fact("PatchCore原始异常距离分数", number(run.anomaly_score))}${fact("provisional threshold", number(run.threshold))}${fact("是否超过阈值", triState(run.is_anomalous))}${fact("耗时", run.duration_ms == null ? "未提供" : `${number(run.duration_ms, 3)} ms`)}</div>
      <p class="experiment-critical-note">${escapeHtml(conclusion)}</p><p class="muted">该数值不是异常概率，不同模型之间不能直接比较。</p>
      ${run.status === "failed" ? `<p class="error">${escapeHtml(run.error_message || "实验运行失败；未伪造结果。")}</p>` : ""}
      <div class="experiment-artifacts">${artifact(run.source_image_ref, "原图")}${artifact(run.heatmap_ref, "异常热图")}${artifact(run.overlay_ref, "叠加预览")}</div>
      ${(run.warnings || []).length ? `<h3>Warnings</h3><ul>${run.warnings.map(item => `<li>${escapeHtml(item)}</li>`).join("")}</ul>` : ""}
    </section>`;
}

function runHistory(runs) {
  return `<section class="panel experiment-panel"><h2>实验运行历史</h2><p class="muted">与正式识别记录完全分离；不提供转复核、加入案例或加入训练集操作。</p>${runs.length ? `<div class="table-wrap"><table><thead><tr><th>run_id</th><th>模型 / 图片</th><th>score / threshold</th><th>结论</th><th>状态 / 耗时</th><th>时间</th><th>操作</th></tr></thead><tbody>${runs.map(run => `<tr><td><code>${escapeHtml(shortId(run.run_id))}</code></td><td>${escapeHtml(shortId(run.model_id))}<br>${escapeHtml(run.source_image_name)}</td><td>${number(run.anomaly_score)} / ${number(run.threshold)}</td><td>${triState(run.is_anomalous)}</td><td>${escapeHtml(run.status)} / ${run.duration_ms == null ? "—" : `${number(run.duration_ms, 1)} ms`}</td><td>${escapeHtml(run.created_at)}</td><td><a href="#/PatchCoreExperimentRuns/${encodeURIComponent(run.run_id)}">查看详情</a></td></tr>`).join("")}</tbody></table></div>` : `<p class="muted">尚无实验运行记录。</p>`}</section>`;
}

function boundary() { return `<section class="experiment-boundary"><span class="experiment-watermark">EXPERIMENTAL</span><div><strong>PatchCore实验室 · 非生产用途</strong><p>${LAB_NOTICE}</p><p>provisional threshold · 数据源KSDD2 · 非冷轧钢目标域</p></div></section>`; }
function fact(label, value) { return `<div class="metric"><div class="label">${escapeHtml(String(label))}</div><div class="value experiment-value">${escapeHtml(String(value ?? "未提供"))}</div></div>`; }
function metricGrid(data, keys) { return `<div class="grid cols-4 experiment-metrics">${keys.map(key => fact(key, number(data?.[key]))).join("")}</div>`; }
function confusion(data) { return `<p class="muted">Confusion matrix：TN ${data?.tn ?? "—"} / FP ${data?.fp ?? "—"} / FN ${data?.fn ?? "—"} / TP ${data?.tp ?? "—"}</p>`; }
function limitations(items) { return `<ul class="experiment-limitations">${(items || []).map(item => `<li>${escapeHtml(item)}</li>`).join("") || "<li>未提供</li>"}</ul>`; }
function chart(url, label) { return url ? `<figure><a href="${escapeHtml(assetUrl(url))}" target="_blank" rel="noopener"><img src="${escapeHtml(assetUrl(url))}" alt="${escapeHtml(label)}"></a><figcaption>${escapeHtml(label)}</figcaption></figure>` : ""; }
function artifact(url, label) { return url ? `<figure><a href="${escapeHtml(assetUrl(url))}" target="_blank" rel="noopener"><img src="${escapeHtml(assetUrl(url))}" alt="${escapeHtml(label)}"></a><figcaption>${escapeHtml(label)}</figcaption></figure>` : `<figure class="experiment-artifact-missing"><div>不可用</div><figcaption>${escapeHtml(label)}</figcaption></figure>`; }
function number(value, digits = 4) { return value == null || Number.isNaN(Number(value)) ? "—" : Number(value).toFixed(digits).replace(/0+$/, "").replace(/\.$/, ""); }
function yesNo(value) { return value ? "是" : "否"; }
function triState(value) { return value === true ? "超过暂定阈值" : value === false ? "未超过暂定阈值" : "无阈值结论"; }
function shortId(value) { const text = String(value || ""); return text.length > 22 ? `${text.slice(0, 18)}…` : text; }
