import { api } from "../../api/client.js";
import { adaptPatchCoreHealth, adaptPatchCoreModels, canActivatePatchCoreModel, canValidatePatchCoreModel, modelStatusText, operationErrorMessage, shortIdentifier } from "../../adapters/patchcoreModel.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderPatchCoreModels(root) {
  const state = { controller: null, requestToken: 0, busy: null, models: [], health: adaptPatchCoreHealth(null) };
  root.innerHTML = `
    <section class="patchcore-boundary"><strong>PatchCore模型管理</strong><span>注册不会自动激活模型。这里只登记服务器已经存在的离线模型产物目录，不上传模型文件。</span></section>
    <section class="panel patchcore-register-panel">
      <div class="section-heading"><div><h2>注册已有PatchCore产物</h2><p class="muted">artifact_path必须是后端可访问且位于storage/models下的模型目录。</p></div><span class="badge legacy">不会自动激活</span></div>
      <form id="patchcore-register-form" class="patchcore-register-form">
        <label>model_id<input name="model_id" required minlength="3" maxlength="80" placeholder="steel-patchcore-v1" /></label>
        <label>模型名称<input name="name" required maxlength="120" placeholder="钢材PatchCore V1" /></label>
        <label>版本<input name="version" required maxlength="80" value="1.0" /></label>
        <label class="artifact-path-field">后端产物路径<input name="artifact_path" required maxlength="500" placeholder="storage/models/patchcore/steel-normal-v1" /><small>前端不会浏览服务器目录；请填写后端管理员确认的产物路径。</small></label>
        <button id="register-patchcore" type="submit">注册模型</button>
      </form>
      <div id="patchcore-operation-message" aria-live="polite"></div>
    </section>
    <section id="patchcore-health" style="margin-top:14px;"></section>
    <section id="patchcore-model-list" style="margin-top:14px;"></section>`;

  root.querySelector("#patchcore-register-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.busy) return;
    const form = event.currentTarget;
    const payload = Object.fromEntries(new FormData(form).entries());
    await runOperation(root, state, "register", async () => {
      await api.registerPatchCoreModel(payload);
      showMessage(root, "注册成功。模型不会自动激活；请确认验证状态后再显式激活。", "success-message");
      form.reset();
      form.elements.version.value = "1.0";
    }, { preserveFormOn422: true });
  });

  root.querySelector("#patchcore-model-list").addEventListener("click", async (event) => {
    const button = event.target.closest("button[data-model-action]");
    if (!button || state.busy) return;
    const model = state.models.find((item) => item.id === button.dataset.modelId);
    if (!model) return;
    if (button.dataset.modelAction === "validate") {
      await runOperation(root, state, `validate:${model.id}`, () => api.validateModel(model.id).then(() => showMessage(root, "模型产物验证完成，已刷新服务器状态。", "success-message")));
    }
    if (button.dataset.modelAction === "activate") {
      if (button.dataset.confirming !== "true") {
        button.dataset.confirming = "true";
        button.textContent = "再次点击确认激活";
        showMessage(root, "再次点击该按钮才会激活；实验模型和provisional阈值模型始终禁止激活。", "warning");
        return;
      }
      await runOperation(root, state, `activate:${model.id}`, () => api.activateModel(model.id).then(() => showMessage(root, "PatchCore模型已激活。YOLO当前模型未被修改。", "success-message")));
    }
  });
  window.addEventListener("hashchange", () => state.controller?.abort(), { once: true });
  await refreshPatchCoreState(root, state);
}

async function runOperation(root, state, key, operation, options = {}) {
  state.busy = key;
  renderCurrentState(root, state);
  try {
    await operation();
    await refreshPatchCoreState(root, state);
  } catch (error) {
    showMessage(root, operationErrorMessage(error), error?.status === 422 ? "warning" : "error");
    if (error?.status === 409) await refreshPatchCoreState(root, state);
    if (error?.status === 422 && options.preserveFormOn422) root.querySelector('[name="artifact_path"]')?.focus();
  } finally {
    state.busy = null;
    renderCurrentState(root, state);
  }
}

async function refreshPatchCoreState(root, state) {
  state.controller?.abort();
  const controller = new AbortController();
  state.controller = controller;
  const token = ++state.requestToken;
  const [modelsResult, healthResult] = await Promise.allSettled([api.listModels({}, controller.signal), api.getSystemHealth(controller.signal)]);
  if (controller.signal.aborted || token !== state.requestToken) return;
  if (modelsResult.status === "fulfilled") state.models = adaptPatchCoreModels(modelsResult.value);
  if (healthResult.status === "fulfilled") state.health = adaptPatchCoreHealth(healthResult.value?.patchcore);
  if (modelsResult.status === "rejected" || healthResult.status === "rejected") {
    const error = modelsResult.status === "rejected" ? modelsResult.reason : healthResult.reason;
    showMessage(root, operationErrorMessage(error), "error");
  }
  renderCurrentState(root, state);
}

function renderCurrentState(root, state) {
  const healthRoot = root.querySelector("#patchcore-health");
  const listRoot = root.querySelector("#patchcore-model-list");
  if (healthRoot) healthRoot.innerHTML = renderPatchCoreHealth(state.health);
  if (listRoot) listRoot.innerHTML = renderPatchCoreModelTable(state.models, state.busy);
  root.querySelectorAll("#patchcore-register-form input, #register-patchcore").forEach((element) => { element.disabled = state.busy != null; });
}

export function renderPatchCoreHealth(health = {}) {
  return `<section class="panel"><div class="section-heading"><h2>PatchCore运行健康状态</h2><span class="badge ${health.loaded ? "active" : "legacy"}">${health.loaded ? "已加载" : "未加载"}</span></div>
    <div class="grid cols-4 patchcore-health-grid">${healthMetric("已验证注册模型", health.registeredModelCount ?? 0)}${healthMetric("active model_id", shortIdentifier(health.activeModelId))}${healthMetric("产物完整性", health.artifactIntegrity || "unknown")}${healthMetric("运行设备", health.device || "未提供")}${healthMetric("阈值状态", health.thresholdStatus || "未标定")}${healthMetric("运行时启用", health.runtimeEnabled ? "是" : "否")}</div>
    ${health.lastLoadError ? `<p class="error"><strong>最近加载错误：</strong>${escapeHtml(health.lastLoadError)}</p>` : ""}<p class="muted">健康信息只展示必要摘要，不展示权重路径、memory bank内容或服务器用户目录。</p></section>`;
}

export function renderPatchCoreModelTable(models = [], busy = null) {
  const active = models.find((model) => model.active);
  const empty = !active ? `<div class="patchcore-empty-state"><strong>当前没有已注册并激活的正式钢材PatchCore模型。</strong><p>可先使用离线训练脚本生成经过检查的模型产物，再进行注册和验证。</p></div>` : "";
  if (!models.length) return `<section class="panel"><h2>已注册PatchCore模型</h2>${empty}</section>`;
  const rows = models.map((model) => `<tr class="${model.active ? "patchcore-active-row" : ""}">
    <td><strong>${escapeHtml(model.name)}</strong><br/><code title="${escapeHtml(model.id)}">${escapeHtml(shortIdentifier(model.id))}</code></td>
    <td>${escapeHtml(model.version || "未提供")}<br/><span class="muted">artifact ${escapeHtml(model.artifactVersion || "未提供")}</span></td>
    <td><span class="badge patchcore-status-${escapeHtml(model.status)}">${escapeHtml(modelStatusText(model))}</span><br/>validated：${model.validated ? "是" : "否"}${model.modelPurpose === "experimental" ? `<p class="warning-text">仅限本地实验，不可用于生产或商业用途。<br/>dataset：${escapeHtml(model.datasetVersion || "未提供")}</p>` : ""}</td>
    <td>${escapeHtml(model.thresholdStatus || "未标定")}${model.thresholdStatus === "provisional" ? '<br/><span class="warning-text">暂定阈值</span>' : ""}</td><td>${model.configDigest ? `<code title="${escapeHtml(model.configDigest)}">${escapeHtml(shortIdentifier(model.configDigest))}</code>` : "未提供"}</td><td>${escapeHtml(model.createdAt || "未提供")}</td>
    <td><div class="row-actions"><button class="secondary compact" data-model-action="validate" data-model-id="${escapeHtml(model.id)}" ${!canValidatePatchCoreModel(model) || busy ? "disabled" : ""}>${busy === `validate:${model.id}` ? "验证中…" : "验证产物"}</button><button class="compact" data-model-action="activate" data-model-id="${escapeHtml(model.id)}" ${!canActivatePatchCoreModel(model) || busy ? "disabled" : ""}>${busy === `activate:${model.id}` ? "激活中…" : (model.active ? "当前已激活" : "激活模型")}</button></div>${model.validationError ? `<p class="error">${escapeHtml(model.validationError)}</p>` : ""}</td></tr>`).join("");
  return `<section class="panel"><div class="section-heading"><h2>已注册PatchCore模型</h2><span>${models.length} 个</span></div>${empty}<div class="table-wrap"><table><thead><tr><th>模型</th><th>版本</th><th>状态</th><th>阈值状态</th><th>配置摘要</th><th>创建时间</th><th>模型操作</th></tr></thead><tbody>${rows}</tbody></table></div></section>`;
}

function healthMetric(label, value) { return `<div class="metric"><div class="label">${escapeHtml(label)}</div><div class="value small-value">${escapeHtml(value)}</div></div>`; }
function showMessage(root, message, className) { const target = root.querySelector("#patchcore-operation-message"); if (target) target.innerHTML = `<p class="${escapeHtml(className)}">${escapeHtml(message)}</p>`; }
