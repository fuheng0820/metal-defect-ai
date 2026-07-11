import { api, assetUrl } from "../../api/client.js";
import { fmt, percent, riskBadge } from "../../utils/format.js";
import { escapeHtml, escapedJson } from "../../utils/html.js";

const MAX_BATCH_FILES = 20;

export async function renderDetection(root) {
  const models = (await api.get("/api/models")).filter((model) => ["detection", "object_detection"].includes(model.task_type));
  if (!models.length) {
    root.innerHTML = '<section class="panel"><p class="warning">当前没有可用的目标检测模型。</p></section>';
    return;
  }

  const state = {
    currentName: "",
    results: [],
    running: false,
    stopRequested: false,
    total: 0,
  };

  root.innerHTML = `
    <section class="panel">
      <div class="section-heading">
        <div><h2>快速检测工作台</h2><p class="muted">选择 1-${MAX_BATCH_FILES} 张图片后按顺序检测，结果会自动保存到识别记录和报告中心。</p></div>
        <span class="badge fast-mode">快速检测</span>
      </div>
      <form id="detect-form">
        <div class="toolbar">
          <input id="image-files" type="file" accept="image/*" multiple required />
          <select id="model-id">${models.map((model) => `<option value="${escapeHtml(model.id)}" ${model.is_active ? "selected" : ""}>${escapeHtml(model.name)}</option>`).join("")}</select>
          <button id="start-detection" type="submit">开始检测</button>
          <button id="stop-detection" class="secondary" type="button" disabled>完成当前后停止</button>
        </div>
        <p id="file-selection" class="muted">尚未选择图片。</p>
      </form>
    </section>
    <section id="batch-progress" style="margin-top:14px;"></section>
    <section id="batch-summary" style="margin-top:14px;"></section>
    <section id="batch-results" style="margin-top:14px;"></section>
    <section id="detect-detail" style="margin-top:14px;"></section>
  `;

  const fileInput = root.querySelector("#image-files");
  const startButton = root.querySelector("#start-detection");
  const stopButton = root.querySelector("#stop-detection");
  fileInput.addEventListener("change", () => renderFileSelection(root, fileInput.files, startButton));
  stopButton.addEventListener("click", () => {
    state.stopRequested = true;
    stopButton.disabled = true;
    stopButton.textContent = "将在当前图片完成后停止";
  });

  root.querySelector("#detect-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const files = [...fileInput.files];
    if (!files.length || files.length > MAX_BATCH_FILES || state.running) return;

    state.currentName = "";
    state.results = [];
    state.running = true;
    state.stopRequested = false;
    state.total = files.length;
    startButton.disabled = true;
    stopButton.disabled = false;
    stopButton.textContent = "完成当前后停止";
    root.querySelector("#detect-detail").innerHTML = "";
    renderBatchState(root, state);

    const batchId = buildBatchId();
    const modelId = root.querySelector("#model-id").value;
    for (let index = 0; index < files.length; index += 1) {
      if (state.stopRequested) break;
      const file = files[index];
      state.currentName = file.name;
      renderBatchState(root, state);
      const form = new FormData();
      form.append("file", file);
      form.append("mode", "fast");
      form.append("model_id", modelId);
      form.append("batch_id", batchId);
      try {
        const result = await api.upload("/api/inference/image", form);
        state.results.push({ index: index + 1, file_name: file.name, result, status: "completed" });
      } catch (error) {
        state.results.push({ index: index + 1, file_name: file.name, error: error.message, status: "failed" });
      }
      renderBatchState(root, state);
    }

    state.currentName = "";
    state.running = false;
    startButton.disabled = false;
    stopButton.disabled = true;
    stopButton.textContent = "完成当前后停止";
    renderBatchState(root, state);
  });
}

function renderFileSelection(root, fileList, startButton) {
  const files = [...fileList];
  const selection = root.querySelector("#file-selection");
  startButton.disabled = !files.length || files.length > MAX_BATCH_FILES;
  if (!files.length) {
    selection.textContent = "尚未选择图片。";
    return;
  }
  if (files.length > MAX_BATCH_FILES) {
    selection.innerHTML = `<span class="error">一次最多选择 ${MAX_BATCH_FILES} 张图片，当前选择 ${files.length} 张。</span>`;
    return;
  }
  const names = files.slice(0, 5).map((file) => escapeHtml(file.name)).join("、");
  const remaining = files.length > 5 ? `，其余 ${files.length - 5} 张` : "";
  selection.innerHTML = `已选择 <strong>${files.length}</strong> 张：${names}${remaining}`;
}

function renderBatchState(root, state) {
  const completed = state.results.length;
  const successResults = state.results.filter((item) => item.status === "completed");
  const failedResults = state.results.filter((item) => item.status === "failed");
  const highRiskCount = successResults.filter((item) => item.result?.defects?.some((defect) => defect.risk_level === "high")).length;
  const progressPercent = state.total ? Math.round((completed / state.total) * 100) : 0;
  const statusText = state.running
    ? `正在处理 ${completed + 1}/${state.total}：${escapeHtml(state.currentName)}`
    : state.stopRequested && completed < state.total
      ? `已在完成 ${completed} 张后停止。`
      : completed
        ? `批量检测完成：${completed}/${state.total}。`
        : "";

  root.querySelector("#batch-progress").innerHTML = state.total
    ? `<section class="panel progress-panel">
        <div class="progress-label"><strong>${statusText}</strong><span>${progressPercent}%</span></div>
        <div class="progress-track"><span style="width:${progressPercent}%"></span></div>
      </section>`
    : "";

  root.querySelector("#batch-summary").innerHTML = completed
    ? `<section class="grid cols-4">
        <div class="metric"><div class="label">已完成</div><div class="value">${completed}/${state.total}</div></div>
        <div class="metric"><div class="label">成功</div><div class="value">${successResults.length}</div></div>
        <div class="metric"><div class="label">失败</div><div class="value">${failedResults.length}</div></div>
        <div class="metric"><div class="label">高风险样本</div><div class="value">${highRiskCount}</div></div>
      </section>`
    : "";

  root.querySelector("#batch-results").innerHTML = completed
    ? `<section class="panel">
        <div class="section-heading"><h2>批量结果</h2><button id="clear-session-results" class="secondary" type="button" ${state.running ? "disabled" : ""}>清除本页结果</button></div>
        ${renderResultTable(state.results)}
      </section>`
    : "";

  const clearButton = root.querySelector("#clear-session-results");
  if (clearButton) {
    clearButton.addEventListener("click", () => {
      state.results = [];
      state.total = 0;
      state.stopRequested = false;
      root.querySelector("#detect-detail").innerHTML = "";
      renderBatchState(root, state);
    });
  }
  root.querySelectorAll("button[data-result-index]").forEach((button) => {
    button.addEventListener("click", () => {
      const item = state.results.find((result) => result.index === Number(button.dataset.resultIndex));
      if (item?.result) root.querySelector("#detect-detail").innerHTML = renderResult(item.result);
    });
  });
}

function renderResultTable(items) {
  const rows = items.map((item) => {
    if (item.status === "failed") {
      return `<tr><td>${item.index}</td><td>${escapeHtml(item.file_name)}</td><td colspan="5"><span class="error">失败：${escapeHtml(item.error)}</span></td></tr>`;
    }
    const primary = item.result.defects?.[0] || {};
    return `<tr>
      <td>${item.index}</td>
      <td>${escapeHtml(item.file_name)}</td>
      <td>${escapeHtml(primary.defect_class || "none")}</td>
      <td>${primary.confidence == null ? "N/A" : fmt(primary.confidence, 4)}</td>
      <td>${riskBadge(primary.risk_level || "review_required")}</td>
      <td class="row-actions">
        <button class="secondary" type="button" data-result-index="${item.index}">查看</button>
        <a class="text-link" href="${escapeHtml(assetUrl(item.result.report_url))}" target="_blank" rel="noreferrer">报告</a>
      </td>
    </tr>`;
  }).join("");
  return `<div class="table-wrap"><table>
    <thead><tr><th>#</th><th>图片</th><th>缺陷类别</th><th>置信度</th><th>风险</th><th>操作</th></tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

function buildBatchId() {
  const timestamp = new Date().toISOString().replace(/[-:TZ.]/g, "").slice(0, 14);
  const suffix = Math.random().toString(36).slice(2, 8).toUpperCase();
  return `BATCH_${timestamp}_${suffix}`;
}

function renderResult(result) {
  const primary = result.defects?.[0] || {};
  const detector = result.model_info?.detector || result.model?.name || "N/A";
  const notices = [
    result.fallback_used
      ? "当前检测器不可用，系统已使用 U-Net 通用疑似缺陷区域兜底模式；该模式不提供可靠多类别判定。"
      : "当前使用本地 YOLOv8n 进行 GC10-DET 10 类缺陷检测。",
    result.quantification_status === "provisional_unet_cross_dataset"
      ? "几何量化来自映射到原图坐标的 Severstal U-Net 辅助 mask，仅用于辅助复检排序。"
      : result.quantification_status === "unavailable"
        ? "当前没有可用的像素级 mask，不展示基于 mask 的几何量化或风险分数。"
        : "",
  ].filter(Boolean);
  return `
    <div class="grid cols-2">
      <section class="panel">
        <h2>识别详情</h2>
        <p><strong>记录编号：</strong>${escapeHtml(result.record_id)}</p>
        <p><strong>批次编号：</strong>${escapeHtml(result.batch_id || "单图检测")}</p>
        <p><strong>实际使用模型：</strong>${escapeHtml(detector)} + ${escapeHtml(result.model_info?.segmenter || "N/A")}</p>
        <p><strong>缺陷类别：</strong>${escapeHtml(primary.defect_class || "none")}</p>
        <p><strong>置信度：</strong>${primary.confidence == null ? "N/A" : fmt(primary.confidence, 4)}</p>
        <p><strong>bbox：</strong>${escapedJson(primary.bbox)}</p>
        <p><strong>风险等级：</strong>${riskBadge(primary.risk_level || "review_required")}</p>
        <p><strong>复检建议：</strong>${escapeHtml(primary.suggestion || "建议结合人工复检确认。")}</p>
        ${notices.map((notice) => `<p class="warning">${escapeHtml(notice)}</p>`).join("")}
        <a class="button" href="${escapeHtml(assetUrl(result.report_url))}" target="_blank" rel="noreferrer">打开 HTML 报告</a>
      </section>
      <section class="panel">
        <h2>量化指标</h2>
        <table><tbody>
          <tr><th>量化状态</th><td>${escapeHtml(result.quantification_status || "unknown")}</td></tr>
          <tr><th>mask 支持</th><td>${primary.mask_evidence ? "是" : "否"}</td></tr>
          <tr><th>面积占比</th><td>${primary.area_ratio == null ? "N/A" : percent(primary.area_ratio)}</td></tr>
          <tr><th>缺陷数量</th><td>${primary.defect_count ?? "N/A"}</td></tr>
          <tr><th>最大缺陷区域</th><td>${primary.max_area_px == null ? "N/A" : `${primary.max_area_px} px`}</td></tr>
          <tr><th>长度</th><td>${primary.length_px == null ? "N/A" : `${primary.length_px} px`}</td></tr>
          <tr><th>长宽比</th><td>${primary.aspect_ratio == null ? "N/A" : fmt(primary.aspect_ratio, 3)}</td></tr>
          <tr><th>风险分数</th><td>${primary.risk_score == null ? "N/A" : fmt(primary.risk_score, 4)}</td></tr>
        </tbody></table>
      </section>
    </div>
    <section class="panel" style="margin-top:14px;">
      <h2>图像结果</h2>
      <div class="image-grid">
        ${imageTile("原图", result.image_url)}
        ${imageTile("检测框图", result.result_image_url)}
        ${imageTile("mask 叠加图", result.mask_image_url)}
        ${imageTile("热力图", result.heatmap_image_url)}
      </div>
    </section>
  `;
}

function imageTile(label, url) {
  const safeLabel = escapeHtml(label);
  return `<div class="image-tile"><h3>${safeLabel}</h3><img src="${escapeHtml(assetUrl(url))}" alt="${safeLabel}" /></div>`;
}
