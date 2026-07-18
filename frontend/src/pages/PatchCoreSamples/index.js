import { API_BASE, api, assetUrl } from "../../api/client.js";
import { escapeHtml } from "../../utils/html.js";
import { adaptImageQualityAssessment, adaptImageQualityBlockedResponse } from "../../adapters/imageQuality.js";
import { renderImageQualityBlocked, renderImageQualityCard } from "../../components/ImageQuality.js";

let activeController = null;
let requestToken = 0;
const REVIEW_USAGE_BY_LABEL = {
  good: ["unassigned", "training_good", "validation_good", "test_good", "holdout", "excluded"],
  anomaly: ["unassigned", "validation_anomaly", "test_anomaly", "holdout", "excluded"],
  uncertain: ["unassigned", "holdout", "excluded"],
};

export async function renderPatchCoreSamples(root, context = {}) {
  activeController?.abort();
  activeController = new AbortController();
  const token = ++requestToken;
  const sampleId = context.segments?.[0];
  if (sampleId) return renderDetail(root, sampleId, activeController.signal, token);
  return renderPool(root, context.query || new URLSearchParams(), activeController.signal, token);
}

async function renderPool(root, query, signal, token) {
  root.innerHTML = '<section class="panel"><p class="muted">正在读取PatchCore样本候选池…</p></section>';
  const filters = Object.fromEntries(query.entries());
  const [summary, list] = await Promise.all([
    api.getPatchCoreSampleSummary(signal),
    api.listPatchCoreSamples({ ...filters, limit: 100 }, signal),
  ]);
  if (token !== requestToken) return;
  root.innerHTML = `
    ${renderSummary(summary)}
    ${renderUploadPanel()}
    <section class="panel patchcore-sample-list-panel">
      <div class="section-heading"><div><h2>数据候选池</h2><p class="muted">人工标签与用途建议彼此独立；最终split仍由冻结工具按来源组和泄漏规则确定。</p></div><span class="badge">${Number(list.total || 0)}个样本</span></div>
      ${renderFilters(filters)}
      <div id="patchcore-sample-message" aria-live="polite"></div>
      ${renderSampleTable(list.items || [])}
    </section>`;
  bindPool(root, filters);
}

function renderSummary(summary = {}) {
  const readiness = [
    ["训练实验", summary.ready_for_training],
    ["阈值标定", summary.ready_for_threshold_calibration],
    ["独立测试", summary.ready_for_independent_test],
  ];
  return `<section class="panel patchcore-sample-summary">
    <div class="section-heading"><div><h2>PatchCore数据就绪状态</h2><p class="muted">由后端复用7D-1集中配置计算，浏览器不重新计算。</p></div></div>
    <div class="grid cols-4">
      ${metric("样本总数", summary.total_samples)}${metric("整图good", summary.reviewed_good)}
      ${metric("整图anomaly", summary.reviewed_anomaly)}${metric("uncertain", summary.reviewed_uncertain)}
      ${metric("training good候选", summary.training_good_candidates)}${metric("validation good候选", summary.validation_good_candidates)}
      ${metric("validation anomaly候选", summary.validation_anomaly_candidates)}${metric("冲突样本", summary.conflict_count)}
    </div>
    <div class="patchcore-readiness-row">${readiness.map(([label, ready]) => `<span class="badge readiness-${ready ? "ready" : "blocked"}">${escapeHtml(label)}：${ready ? "已就绪" : "未就绪"}</span>`).join("")}</div>
    ${summary.blocking_reasons?.length ? `<div class="warning"><strong>阻断原因：</strong>${summary.blocking_reasons.map(reasonText).join("；")}</div>` : ""}
    <p class="muted">${escapeHtml(summary.boundary_statement || "达到最低数量只表示可以开始实验，不表示数据具有充分代表性。")}</p>
  </section>`;
}

function renderUploadPanel() {
  return `<section class="panel patchcore-upload-panel">
    <div class="section-heading"><div><h2>上传真实原图</h2><p class="muted">每次最多20张，共用本次采集元数据。上传只进行保存、哈希和质量检查，不运行任何模型。</p></div><span class="badge legacy">不会自动标为good</span></div>
    <form id="patchcore-upload-form" class="patchcore-sample-form">
      <div class="wide patchcore-file-picker">
        <label>原始图像（最多20张，可多次从不同文件夹添加）<input id="patchcore-file-input" name="files" type="file" accept="image/*" multiple></label>
        <div class="patchcore-file-actions"><button id="clear-patchcore-files" type="button" class="secondary">清空已选图片</button><span id="patchcore-file-count" class="muted">尚未选择图片</span></div>
        <div id="patchcore-file-queue" class="patchcore-file-queue"><p class="muted">每次点击上方文件框选择图片，新选择会追加到队列，不会覆盖之前从其他文件夹选择的图片。</p></div>
      </div>
      <label>来源类型<select name="source_type" required>${options(["production_capture","laboratory_capture","formal_case","public_dataset","legacy_upload","synthetic_test"], "production_capture")}</select></label>
      <label>材料类型<input name="material_type" required placeholder="例如 steel"></label>
      <label>工艺类型<input name="process_type" required placeholder="例如 cold_rolling"></label>
      <label>材料牌号<input name="material_grade"></label>
      <label>batch_id<input name="batch_id"></label>
      <label>产线<input name="production_line"></label>
      <label>采集设备<input name="acquisition_device"></label>
      <label>相机位置<input name="camera_position"></label>
      <label>照明条件<input name="illumination"></label>
      <label>放大倍率<input name="magnification"></label>
      <label>采集时间<input name="acquisition_time" type="datetime-local"></label>
      <label>来源数据集<input name="source_dataset"></label>
      <label>来源组/卷材<input name="source_group"></label>
      <label>资源角色<select name="asset_role">${options(["original_image","result_overlay","segmentation_mask","visualization_heatmap","anomaly_heatmap"], "original_image")}</select></label>
      <label>许可证状态<input name="license_status" value="license_unknown"></label>
      <label>操作人ID（无认证，可空）<input name="actor_id" autocomplete="off"></label>
      <div class="wide"><button type="submit">上传并执行质量检查</button></div>
    </form>
    <div id="patchcore-upload-message" aria-live="polite"></div>
  </section>`;
}

function renderFilters(filters) {
  return `<form id="patchcore-sample-filters" class="toolbar patchcore-filter-bar">
    <select name="status"><option value="">全部状态</option>${options(["pending_review","reviewed","excluded","archived"], filters.status)}</select>
    <select name="whole_image_label"><option value="">全部标签</option>${options(["unreviewed","good","anomaly","uncertain"], filters.whole_image_label)}</select>
    <select name="quality_status"><option value="">全部质量</option>${options(["pass","warning","reject"], filters.quality_status)}</select>
    <select name="intended_usage"><option value="">全部用途</option>${options(["training_good","validation_good","validation_anomaly","test_good","test_anomaly","holdout","excluded","unassigned"], filters.intended_usage)}</select>
    <input name="batch_id" value="${escapeHtml(filters.batch_id || "")}" placeholder="batch_id">
    <button type="submit">筛选</button><a class="button-link" href="#/PatchCoreSamples">清除</a>
  </form>`;
}

function renderSampleTable(items) {
  if (!items.length) return '<div class="empty-state"><strong>当前没有PatchCore样本候选。</strong><p>请上传真实原图并完成人工整图审核。</p></div>';
  return `<div class="table-scroll"><table><thead><tr><th>预览</th><th>样本</th><th>来源/材料</th><th>质量</th><th>整图标签</th><th>用途建议</th><th>重复/冲突</th><th>操作</th></tr></thead><tbody>${items.map((item) => `<tr>
    <td><img class="patchcore-sample-thumb" src="${escapeHtml(assetUrl(item.image_url))}" alt="样本预览"></td>
    <td><code>${escapeHtml(shortId(item.sample_id))}</code><br><span class="badge sample-status-${escapeHtml(item.status)}">${escapeHtml(statusText(item.status))}</span></td>
    <td>${escapeHtml(item.source_type)}<br>${escapeHtml(item.material_type)} / ${escapeHtml(item.process_type)}<br><span class="muted">${escapeHtml(item.batch_id || "batch未提供")}</span></td>
    <td><span class="badge quality-${escapeHtml(item.quality_status)}">${escapeHtml(item.quality_status)}</span></td>
    <td>${escapeHtml(labelText(item.whole_image_label))}</td><td>${escapeHtml(item.intended_usage)}</td>
    <td>${item.duplicate_group ? `<span class="warning-text">重复组 ${escapeHtml(shortId(item.duplicate_group))}</span>` : "无"}<br>${item.conflict_status !== "none" ? `<span class="error">${escapeHtml(item.conflict_status)}</span>` : ""}</td>
    <td><a class="text-link" href="#/PatchCoreSamples/${encodeURIComponent(item.sample_id)}">查看与审核</a>${item.status !== "archived" ? `<br><button type="button" class="text-link danger" data-remove-sample="${escapeHtml(item.sample_id)}" data-row-version="${Number(item.row_version)}">移出候选池</button>` : ""}</td>
  </tr>`).join("")}</tbody></table></div>`;
}

function bindPool(root, filters) {
  const filterForm = root.querySelector("#patchcore-sample-filters");
  filterForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const params = new URLSearchParams();
    new FormData(filterForm).forEach((value, key) => { if (String(value).trim()) params.set(key, String(value).trim()); });
    location.hash = `#/PatchCoreSamples${params.size ? `?${params}` : ""}`;
  });
  root.querySelector(".patchcore-sample-list-panel")?.addEventListener("click", async (event) => {
    const button = event.target.closest("[data-remove-sample]");
    if (!button) return;
    if (button.dataset.confirming !== "true") {
      button.dataset.confirming = "true";
      button.textContent = "再次点击确认移出";
      const message = root.querySelector("#patchcore-sample-message");
      message.className = "warning";
      message.textContent = "再次点击该按钮才会移出；原图、哈希和审计记录会保留。";
      return;
    }
    const message = root.querySelector("#patchcore-sample-message");
    button.disabled = true;
    message.className = "muted";
    message.textContent = "正在移出候选池…";
    try {
      await api.archivePatchCoreSample(button.dataset.removeSample, {
        note: "用户在数据候选池中显式移出单条样本。",
        actor_id: null,
        expected_row_version: Number(button.dataset.rowVersion),
      });
      message.className = "success";
      message.textContent = "样本已移出候选池；原图和审计记录仍保留。";
      setTimeout(() => renderPatchCoreSamples(root, { segments: [], query: new URLSearchParams(filters) }), 200);
    } catch (error) {
      message.className = "error";
      message.textContent = safeError(error);
      if (error.status === 409) setTimeout(() => renderPatchCoreSamples(root, { segments: [], query: new URLSearchParams(filters) }), 500);
    } finally {
      button.disabled = false;
    }
  });
  const uploadForm = root.querySelector("#patchcore-upload-form");
  const fileInput = root.querySelector("#patchcore-file-input");
  const fileQueue = [];
  fileInput.addEventListener("change", () => {
    const known = new Set(fileQueue.map(fileIdentity));
    Array.from(fileInput.files || []).forEach((file) => {
      if (fileQueue.length < 20 && !known.has(fileIdentity(file))) {
        fileQueue.push(file);
        known.add(fileIdentity(file));
      }
    });
    fileInput.value = "";
    renderFileQueue(root, fileQueue);
  });
  root.querySelector("#clear-patchcore-files").addEventListener("click", () => {
    fileQueue.splice(0);
    renderFileQueue(root, fileQueue);
  });
  root.querySelector("#patchcore-file-queue").addEventListener("click", (event) => {
    const remove = event.target.closest("[data-remove-file]");
    if (!remove) return;
    fileQueue.splice(Number(remove.dataset.removeFile), 1);
    renderFileQueue(root, fileQueue);
  });
  uploadForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    const files = [...fileQueue];
    const message = root.querySelector("#patchcore-upload-message");
    if (!files.length || files.length > 20) { message.className = "error"; message.textContent = "请选择1至20张图像。"; return; }
    const submit = uploadForm.querySelector("button[type=submit]");
    submit.disabled = true;
    message.className = "muted"; message.textContent = "正在保存原图并执行质量检查…";
    const data = Object.fromEntries(new FormData(uploadForm).entries());
    delete data.files;
    data.license_json = { status: data.license_status || "license_unknown" };
    delete data.license_status;
    try {
      const result = await api.uploadPatchCoreSamples(files, data);
      message.className = "success"; message.textContent = `已上传${result.count}张；没有运行模型，也没有自动生成good标签。`;
      fileQueue.splice(0);
      renderFileQueue(root, fileQueue);
      setTimeout(() => renderPatchCoreSamples(root, { segments: [], query: new URLSearchParams(filters) }), 300);
    } catch (error) {
      const receipt = adaptImageQualityBlockedResponse(error.payload, error.status);
      if (receipt.blocked) {
        message.className = "";
        message.innerHTML = renderImageQualityBlocked(receipt);
      } else {
        message.className = "error"; message.textContent = safeError(error);
      }
    } finally { submit.disabled = false; }
  });
}

function renderFileQueue(root, files) {
  const count = root.querySelector("#patchcore-file-count");
  const queue = root.querySelector("#patchcore-file-queue");
  count.textContent = files.length ? `已累计选择 ${files.length}/20 张` : "尚未选择图片";
  queue.innerHTML = files.length
    ? `<ul>${files.map((file, index) => `<li><span title="${escapeHtml(file.name)}">${escapeHtml(file.name)}</span><small>${formatFileSize(file.size)}</small><button type="button" class="text-link" data-remove-file="${index}">移除</button></li>`).join("")}</ul>`
    : '<p class="muted">每次点击上方文件框选择图片，新选择会追加到队列，不会覆盖之前从其他文件夹选择的图片。</p>';
}

function fileIdentity(file) {
  return `${file.name}:${file.size}:${file.lastModified}:${file.type}`;
}

function formatFileSize(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

async function renderDetail(root, sampleId, signal, token) {
  root.innerHTML = '<section class="panel"><p class="muted">正在读取样本与审核事件…</p></section>';
  const [sample, events] = await Promise.all([api.getPatchCoreSample(sampleId, signal), api.getPatchCoreSampleEvents(sampleId, signal)]);
  if (token !== requestToken) return;
  root.innerHTML = `<div class="section-heading"><div><a class="text-link" href="#/PatchCoreSamples">← 返回候选池</a><h2>整图审核 ${escapeHtml(sample.sample_id)}</h2></div><span class="badge sample-status-${escapeHtml(sample.status)}">${escapeHtml(statusText(sample.status))}</span></div>
    <div class="grid cols-2 patchcore-sample-detail-grid">
      <section class="panel"><h2>原图</h2><a href="${escapeHtml(assetUrl(sample.image_url))}" target="_blank" rel="noopener"><img class="patchcore-review-image" src="${escapeHtml(assetUrl(sample.image_url))}" alt="PatchCore候选原图"></a><p class="muted">显示的是上传保存的原始图像，不是检测叠加图。</p></section>
      <section class="panel"><h2>来源和采集元数据</h2>${metadataTable(sample)}</section>
      ${qualityView(sample)}
      <section class="panel"><h2>重复与冲突</h2>${conflictView(sample)}</section>
    </div>
    ${renderReviewPanel(sample)}
    ${renderEvents(events)}`;
  bindDetail(root, sample);
}

function renderReviewPanel(sample) {
  if (sample.status !== "pending_review") return `<section class="panel"><h2>整图审核结论</h2><p><strong>${escapeHtml(labelText(sample.whole_image_label))}</strong> · 用途建议 ${escapeHtml(sample.intended_usage)}</p><p>${escapeHtml(sample.review_note || "未提供审核说明")}</p><p class="muted">修改结论必须通过显式重新审核，旧结论会保留在审计事件中。</p><div class="review-action-row">${sample.status === "reviewed" ? '<button id="request-rereview" type="button" class="secondary">重新审核</button>' : ""}${sample.status === "reviewed" || sample.status === "excluded" ? '<button id="archive-sample" type="button" class="secondary">归档样本</button>' : ""}</div>
    ${sample.status === "reviewed" ? `<form id="request-rereview-form" class="patchcore-inline-action" hidden novalidate>
      <label>重新审核原因<textarea name="reason" rows="3" required maxlength="2000" placeholder="例如：上次标签点选错误"></textarea></label>
      <label class="checkbox"><input name="confirmed" type="checkbox" required> 我确认撤回当前审核结论并重新审核；旧结论将保留在审核事件中。</label>
      <div class="review-action-row"><button type="submit">确认进入重新审核</button><button type="button" class="secondary" data-cancel-rereview>取消</button></div>
    </form>` : ""}
    ${sample.status === "reviewed" || sample.status === "excluded" ? `<form id="archive-sample-form" class="patchcore-inline-action" hidden novalidate>
      <p class="warning">归档后本版本不支持重新启用；原图、哈希和审核事件仍会保留。</p>
      <label class="checkbox"><input name="confirmed" type="checkbox" required> 我确认归档这条样本。</label>
      <div class="review-action-row"><button type="submit" class="danger">确认归档</button><button type="button" class="secondary" data-cancel-archive>取消</button></div>
    </form>` : ""}
    <p id="patchcore-review-message" aria-live="polite"></p></section>`;
  return `<section class="panel patchcore-review-panel"><h2>whole_image人工审核</h2>
    <div class="review-label-boundaries">
      <p><strong>good：</strong>在当前检测范围和成像条件下，人工确认整张图像未观察到目标异常。不是产品质量合格证明，不代表所有可能缺陷均不存在。</p>
      <p><strong>anomaly：</strong>整张图像包含异常区域或不符合正常表面分布的现象；不等于已知具体缺陷类别，也不等于产品判废。</p>
      <p><strong>uncertain：</strong>当前证据不足，暂无法确认整图级正常性；不得进入正式训练或阈值集。</p>
    </div>
    <form id="patchcore-review-form" class="patchcore-sample-form" novalidate>
      <label>整图标签<select name="whole_image_label" required>${options(["good","anomaly","uncertain"], "uncertain")}</select></label>
      <label>用途建议<select name="intended_usage" required>${options(REVIEW_USAGE_BY_LABEL.uncertain, "unassigned")}</select></label>
      <label data-anomaly-only>已知异常类别（仅anomaly，可空）<input name="known_anomaly_class"></label>
      <label data-anomaly-only>异常是否局部（仅anomaly）<select name="anomaly_is_local"><option value="">未提供</option><option value="true">是</option><option value="false">否</option></select></label>
      <label class="wide">审核说明<textarea name="review_note" required rows="4" placeholder="请说明已观察整张图像、当前检测范围、观察结论及限制"></textarea><small id="review-note-hint" class="muted"></small><button id="fill-review-note-template" type="button" class="secondary">填入当前标签的推荐说明</button></label>
      <label class="wide checkbox"><input name="confirmed_manual_whole_image_review" type="checkbox" required> 我确认这是对整张图像的人工观察结论。</label>
      <label class="wide checkbox"><input name="confirmed_not_based_on_model_absence" type="checkbox"> good结论不以YOLO无检测或其他模型输出为依据。</label>
      <label class="wide checkbox"><input name="confirmed_not_based_on_instance_false_positive" type="checkbox"> good结论不以某个检测框被判为false_positive为依据。</label>
      <label>操作人ID（无认证，可空）<input name="actor_id" autocomplete="off"></label>
      <div class="wide review-action-row"><button type="submit">保存整图审核</button><button id="exclude-sample" type="button" class="danger secondary">排除样本</button></div>
      <div class="wide"><div id="exclude-sample-panel" class="patchcore-inline-action" hidden>
        <label>排除原因<textarea name="exclusion_reason" rows="3" maxlength="2000" placeholder="请说明为什么不让该样本进入候选数据集"></textarea></label>
        <label class="checkbox"><input name="confirmed_exclusion" type="checkbox"> 我确认排除这条样本。</label>
        <div class="review-action-row"><button id="confirm-exclude-sample" type="button" class="danger">确认排除</button><button type="button" class="secondary" data-cancel-exclusion>取消</button></div>
      </div></div>
      <p id="patchcore-review-message" class="wide" aria-live="assertive"></p>
    </form>
  </section>`;
}

function bindDetail(root, sample) {
  const form = root.querySelector("#patchcore-review-form");
  if (form) {
    const labelSelect = form.elements.whole_image_label;
    const usageSelect = form.elements.intended_usage;
    const reviewNote = form.elements.review_note;
    const goodConfirmations = [form.elements.confirmed_not_based_on_model_absence, form.elements.confirmed_not_based_on_instance_false_positive];
    const syncReviewFields = () => {
      const label = String(labelSelect.value);
      const allowedUsages = reviewUsagesForLabel(label);
      const selectedUsage = allowedUsages.includes(usageSelect.value) ? usageSelect.value : "unassigned";
      usageSelect.innerHTML = options(allowedUsages, selectedUsage);
      const anomaly = label === "anomaly";
      form.querySelectorAll("[data-anomaly-only]").forEach((wrapper) => {
        wrapper.hidden = !anomaly;
        wrapper.querySelectorAll("input, select").forEach((control) => {
          control.disabled = !anomaly;
          if (!anomaly) control.value = "";
        });
      });
      const good = label === "good";
      goodConfirmations.forEach((control) => { control.required = good; });
      reviewNote.minLength = good ? 8 : 1;
      form.querySelector("#review-note-hint").textContent = good
        ? "good审核说明至少8个字符，并明确整图范围。例如：已人工审核整张图像，在当前检测范围内未观察到目标异常。"
        : "请记录整图观察依据和结论限制。";
    };
    labelSelect.addEventListener("change", syncReviewFields);
    form.querySelector("#fill-review-note-template").addEventListener("click", (event) => {
      const templates = {
        good: "已人工审核整张图像，在当前检测范围和成像条件下未观察到目标异常；该结论不是产品整体质量合格证明。",
        anomaly: "已人工审核整张图像，在当前检测范围内观察到可见异常区域；该结论不等同于具体缺陷类别或产品判废。",
        uncertain: "已人工审核整张图像，但当前证据不足，无法确认整图正常性，建议补充成像或复核证据。",
      };
      if (reviewNote.value.trim() && !event.currentTarget.dataset.overwriteConfirmed) {
        event.currentTarget.dataset.overwriteConfirmed = "true";
        event.currentTarget.textContent = "再次点击覆盖现有说明";
        showReviewMessage(root.querySelector("#patchcore-review-message"), "warning", "审核说明已有内容；再次点击才会覆盖。 ");
        return;
      }
      reviewNote.value = templates[labelSelect.value] || "";
      delete event.currentTarget.dataset.overwriteConfirmed;
      event.currentTarget.textContent = "填入当前标签的推荐说明";
      reviewNote.focus();
    });
    syncReviewFields();
  }
  if (form) form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const message = root.querySelector("#patchcore-review-message");
    const data = new FormData(form); const label = String(data.get("whole_image_label"));
    const usage = String(data.get("intended_usage"));
    const note = String(data.get("review_note") || "").trim();
    if (!reviewUsagesForLabel(label).includes(usage)) {
      showReviewMessage(message, "error", "用途建议与整图标签不一致，请重新选择。");
      return;
    }
    if (!note) {
      showReviewMessage(message, "error", "请填写审核说明，记录整图观察依据和结论限制。");
      form.elements.review_note.focus();
      return;
    }
    if (!data.has("confirmed_manual_whole_image_review")) {
      showReviewMessage(message, "error", "请确认本次结论来自对整张图像的人工观察。");
      form.elements.confirmed_manual_whole_image_review.focus();
      return;
    }
    if (label === "good" && note.length < 8) {
      showReviewMessage(message, "error", "good审核说明至少8个字符，并明确已观察整张图像及当前检测范围。");
      form.elements.review_note.focus();
      return;
    }
    if (label === "good" && (!data.has("confirmed_not_based_on_model_absence") || !data.has("confirmed_not_based_on_instance_false_positive"))) {
      showReviewMessage(message, "error", "good审核必须确认结论不来自模型无检测或单个检测框误检。");
      return;
    }
    const anomalyLocalValue = data.get("anomaly_is_local");
    const payload = {
      whole_image_label: label, intended_usage: usage, review_note: note,
      known_anomaly_class: String(data.get("known_anomaly_class") || "").trim() || null,
      anomaly_is_local: anomalyLocalValue == null || anomalyLocalValue === "" ? null : anomalyLocalValue === "true",
      confirmed_manual_whole_image_review: data.has("confirmed_manual_whole_image_review"),
      confirmed_not_based_on_model_absence: data.has("confirmed_not_based_on_model_absence"),
      confirmed_not_based_on_instance_false_positive: data.has("confirmed_not_based_on_instance_false_positive"),
      actor_id: String(data.get("actor_id") || "").trim() || null, expected_row_version: sample.row_version,
    };
    await runDetailAction(root, form.querySelector("button[type=submit]"), message, () => api.submitPatchCoreSampleReview(sample.sample_id, payload), sample.sample_id);
  });
  root.querySelector("#exclude-sample")?.addEventListener("click", () => {
    const panel = root.querySelector("#exclude-sample-panel");
    panel.hidden = false;
    panel.querySelector("textarea").focus();
  });
  root.querySelector("[data-cancel-exclusion]")?.addEventListener("click", () => {
    root.querySelector("#exclude-sample-panel").hidden = true;
  });
  root.querySelector("#confirm-exclude-sample")?.addEventListener("click", async () => {
    const panel = root.querySelector("#exclude-sample-panel");
    const reason = panel.querySelector("textarea").value.trim();
    const message = root.querySelector("#patchcore-review-message");
    if (!reason) { showReviewMessage(message, "error", "请输入排除原因。"); return; }
    if (!panel.querySelector("input[name=confirmed_exclusion]").checked) { showReviewMessage(message, "error", "请先确认排除这条样本。"); return; }
    await runDetailAction(root, root.querySelector("#confirm-exclude-sample"), message, () => api.excludePatchCoreSample(sample.sample_id, { reason, actor_id: null, expected_row_version: sample.row_version }), sample.sample_id);
  });
  root.querySelector("#archive-sample")?.addEventListener("click", () => {
    root.querySelector("#archive-sample-form").hidden = false;
  });
  root.querySelector("[data-cancel-archive]")?.addEventListener("click", () => {
    root.querySelector("#archive-sample-form").hidden = true;
  });
  root.querySelector("#archive-sample-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!event.currentTarget.elements.confirmed.checked) {
      showReviewMessage(root.querySelector("#patchcore-review-message"), "error", "请先确认归档这条样本。");
      return;
    }
    const message = root.querySelector("#patchcore-review-message");
    await runDetailAction(root, event.currentTarget.querySelector("button[type=submit]"), message, () => api.archivePatchCoreSample(sample.sample_id, { note: "用户在样本管理页显式归档。", actor_id: null, expected_row_version: sample.row_version }), sample.sample_id);
  });
  root.querySelector("#request-rereview")?.addEventListener("click", () => {
    const rereviewForm = root.querySelector("#request-rereview-form");
    rereviewForm.hidden = false;
    rereviewForm.elements.reason.focus();
  });
  root.querySelector("[data-cancel-rereview]")?.addEventListener("click", () => {
    root.querySelector("#request-rereview-form").hidden = true;
  });
  root.querySelector("#request-rereview-form")?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const reason = event.currentTarget.elements.reason.value.trim();
    const message = root.querySelector("#patchcore-review-message");
    if (!reason) { showReviewMessage(message, "error", "请输入重新审核原因。"); return; }
    if (!event.currentTarget.elements.confirmed.checked) { showReviewMessage(message, "error", "请先确认撤回当前结论并重新审核。"); return; }
    await runDetailAction(root, event.currentTarget.querySelector("button[type=submit]"), message, () => api.requestPatchCoreSampleRereview(sample.sample_id, {
      reason, actor_id: null, expected_row_version: sample.row_version,
    }), sample.sample_id);
  });
}

async function runDetailAction(root, button, message, action, sampleId) {
  button.disabled = true;
  showReviewMessage(message, "muted", "正在保存…");
  try { await action(); }
  catch (error) {
    showReviewMessage(message, "error", safeError(error));
    if (error.status === 409) setTimeout(() => renderPatchCoreSamples(root, { segments: [sampleId] }), 500);
    button.disabled = false;
    return;
  }
  showReviewMessage(message, "success", "审核操作已保存，正在刷新最新状态…");
  try {
    await renderPatchCoreSamples(root, { segments: [sampleId] });
  } catch {
    showReviewMessage(message, "warning", "审核操作已经保存，但页面刷新失败；请手工刷新，不要重复提交。");
    button.disabled = false;
  }
}

function reviewUsagesForLabel(label) { return REVIEW_USAGE_BY_LABEL[label] || ["unassigned"]; }
function showReviewMessage(message, className, text) {
  if (!message) return;
  message.className = className;
  message.textContent = text;
  message.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

function metadataTable(sample) {
  const rows = [["来源", sample.source_type],["来源数据集", sample.source_dataset],["材料", sample.material_type],["牌号", sample.material_grade],["工艺", sample.process_type],["batch", sample.batch_id],["产线", sample.production_line],["设备", sample.acquisition_device],["相机位置", sample.camera_position],["照明", sample.illumination],["倍率", sample.magnification],["采集时间", sample.acquisition_time],["资源角色", sample.asset_role]];
  return `<table><tbody>${rows.map(([key,value]) => `<tr><th>${key}</th><td>${escapeHtml(value || "未提供")}</td></tr>`).join("")}</tbody></table>`;
}

function qualityView(sample) {
  const metrics = sample.quality?.metrics || {};
  const v1 = adaptImageQualityAssessment(sample.quality?.quality_v1);
  return `<section class="panel"><h2>旧版图像质量</h2><p><span class="badge quality-${escapeHtml(sample.quality_status)}">${escapeHtml(sample.quality_status)}</span></p><table><tbody>
    ${[["尺寸", metrics.width && metrics.height ? `${metrics.width}×${metrics.height}` : null],["亮度", metrics.brightness_mean],["暗像素比", metrics.dark_pixel_ratio],["亮像素比", metrics.bright_pixel_ratio],["对比度", metrics.contrast],["清晰度", metrics.sharpness]].map(([key,value]) => `<tr><th>${key}</th><td>${escapeHtml(value == null ? "未计算" : String(value))}</td></tr>`).join("")}
  </tbody></table>${sample.quality?.issues?.length ? `<p class="warning">质量问题：${sample.quality.issues.map(escapeHtml).join("、")}</p>` : ""}<p class="muted">质量、许可证与人工标签互相独立；warning 可进入人工审核，quality pass 也不会自动生成 good。</p></section>${renderImageQualityCard(v1, { title: "PatchCore 样本质量门控 V1" })}`;
}

function conflictView(sample) {
  return `<p><strong>SHA-256：</strong><code>${escapeHtml(shortId(sample.image_sha256))}</code></p><p><strong>重复组：</strong>${escapeHtml(sample.duplicate_group || "无")}</p><p><strong>冲突：</strong>${escapeHtml(sample.conflict_status || "none")}</p>${sample.conflict_reasons?.length ? `<p class="error">${sample.conflict_reasons.map(escapeHtml).join("、")}</p>` : ""}<p class="muted">重复样本不会自动删除；最终冻结时同组只能进入同一split。</p>`;
}

function renderEvents(events) {
  return `<section class="panel patchcore-event-panel"><h2>审核事件</h2><ol class="audit-timeline">${events.map((event) => `<li><div class="timeline-marker"></div><div><strong>${escapeHtml(event.event_type)}</strong><span class="muted">${escapeHtml(event.created_at)}</span><p>${escapeHtml(event.from_status || "初始")} → ${escapeHtml(event.to_status || "未指定")}</p>${event.payload?.reason ? `<p>原因：${escapeHtml(event.payload.reason)}</p>` : ""}<p class="muted">操作人：${escapeHtml(event.actor_id || "未记录（当前无身份认证）")}</p></div></li>`).join("")}</ol></section>`;
}

function metric(label, value) { return `<div class="metric"><div class="label">${escapeHtml(label)}</div><div class="value">${Number(value || 0)}</div></div>`; }
function options(values, selected) { return values.map((value) => `<option value="${escapeHtml(value)}" ${value === selected ? "selected" : ""}>${escapeHtml(value)}</option>`).join(""); }
function shortId(value) { const text = String(value || ""); return text.length > 18 ? `${text.slice(0, 10)}…${text.slice(-6)}` : text || "未提供"; }
function labelText(value) { return ({ good: "整图good", anomaly: "整图anomaly", uncertain: "uncertain", unreviewed: "未审核" }[value] || value || "未审核"); }
function statusText(value) { return ({ uploaded: "已上传", quality_checked: "质量已检查", pending_review: "待整图审核", reviewed: "已审核", excluded: "已排除", archived: "已归档" }[value] || value); }
function reasonText(value) { return escapeHtml(({ INSUFFICIENT_TRAINING_GOOD: "训练good不足", INSUFFICIENT_VALIDATION_GOOD: "验证good不足", INSUFFICIENT_VALIDATION_ANOMALY: "验证anomaly不足", INSUFFICIENT_TEST_GOOD: "测试good不足", INSUFFICIENT_TEST_ANOMALY: "测试anomaly不足", INSUFFICIENT_SOURCE_GROUPS: "独立来源组不足", MISSING_METADATA_RATIO_TOO_HIGH: "采集元数据缺失比例过高", UNRESOLVED_SAMPLE_CONFLICTS: "存在未解决重复/标签冲突" }[value] || value)); }
function safeError(error) {
  if (error?.status === 409) return "样本状态已发生变化，正在重新读取服务器状态。";
  if (error?.status === 422) return error.message || "字段不合法；已保留当前输入。";
  if (!error?.status && /failed to fetch|networkerror|load failed/i.test(String(error?.message || ""))) {
    return `暂时无法连接后端 API（${API_BASE}），请确认服务正在运行后重试。`;
  }
  if (error?.message) return `操作未完成：${error.message}`;
  return "操作未完成，请稍后重试。";
}

export { renderSummary as renderPatchCoreSampleSummary, renderSampleTable, reviewUsagesForLabel };
