import { api, assetUrl } from "../../api/client.js";
import { adaptInspectionResult, withFallbackWarning } from "../../adapters/inspectionResult.js";
import {
  applyFinalQuality,
  createPendingFile,
  disposePendingFile,
  isDetectionEnabled,
  precheckItems,
  qualitySummary,
  submittableItems,
} from "../../adapters/qualityPrecheck.js";
import { fmt, percent, riskBadge } from "../../utils/format.js";
import { escapeHtml, escapedJson } from "../../utils/html.js";
import { reasonCodeText, reasonText } from "../../adapters/review.js";
import { adaptImageQualityBlockedResponse } from "../../adapters/imageQuality.js";
import { renderImageQualityBlocked, renderImageQualityCard } from "../../components/ImageQuality.js";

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
    pendingFiles: [],
    selectionToken: 0,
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
        <div id="file-selection" class="muted">尚未选择图片。</div>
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
  fileInput.addEventListener("change", () => handleFileSelection(root, state, fileInput.files, startButton));
  window.addEventListener("hashchange", () => clearPendingFiles(state), { once: true });
  stopButton.addEventListener("click", () => {
    state.stopRequested = true;
    stopButton.disabled = true;
    stopButton.textContent = "将在当前图片完成后停止";
  });

  root.querySelector("#detect-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const files = submittableItems(state.pendingFiles);
    if (!isDetectionEnabled(state.pendingFiles, state.running)) return;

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
      const pending = files[index];
      const file = pending.file;
      pending.inferenceStatus = "running";
      state.currentName = pending.filename;
      renderBatchState(root, state);
      const form = new FormData();
      form.append("file", file);
      form.append("mode", "fast");
      form.append("model_id", modelId);
      form.append("batch_id", batchId);
      try {
        const legacyResult = await api.upload("/api/inference/image", form);
        let result;
        try {
          const v1Result = await api.getInspectionResult(legacyResult.record_id);
          result = adaptInspectionResult(v1Result);
        } catch (v1Error) {
          result = withFallbackWarning(
            adaptInspectionResult(legacyResult),
            `版本化结果读取失败，已显示兼容结果：${v1Error.message}`,
          );
        }
        applyFinalQuality(pending, result);
        pending.inferenceStatus = "completed";
        state.results.push({ index: index + 1, file_name: file.name, result, status: "completed" });
      } catch (error) {
        const receipt = adaptImageQualityBlockedResponse(error.payload, error.status);
        if (receipt.blocked) {
          pending.inferenceStatus = "blocked";
          pending.precheckStatus = "blocked";
          pending.blockedReceipt = receipt;
          pending.quality = receipt.quality;
          state.results.push({ index: index + 1, file_name: file.name, receipt, status: "blocked" });
        } else {
          pending.inferenceStatus = "failed";
          state.results.push({ index: index + 1, file_name: file.name, error: error.message, status: "failed" });
        }
      }
      renderFileSelection(root, state, startButton);
      renderBatchState(root, state);
    }

    state.currentName = "";
    state.running = false;
    startButton.disabled = !isDetectionEnabled(state.pendingFiles, false);
    stopButton.disabled = true;
    stopButton.textContent = "完成当前后停止";
    renderBatchState(root, state);
  });
}

async function handleFileSelection(root, state, fileList, startButton) {
  const files = [...fileList];
  clearPendingFiles(state);
  const token = ++state.selectionToken;
  if (files.length > MAX_BATCH_FILES) {
    root.querySelector("#file-selection").innerHTML = `<p class="error">一次最多选择 ${MAX_BATCH_FILES} 张图片，当前选择 ${files.length} 张。</p>`;
    startButton.disabled = true;
    return;
  }
  state.pendingFiles = files.map((file) => createPendingFile(file));
  renderFileSelection(root, state, startButton);
  await precheckItems(state.pendingFiles, api.assessImageQuality, {
    concurrency: 3,
    onUpdate: () => {
      if (token === state.selectionToken) renderFileSelection(root, state, startButton);
    },
  });
  if (token === state.selectionToken) renderFileSelection(root, state, startButton);
}

function renderFileSelection(root, state, startButton) {
  const files = state.pendingFiles;
  const selection = root.querySelector("#file-selection");
  startButton.disabled = !isDetectionEnabled(files, state.running);
  if (!files.length) {
    selection.innerHTML = "<p>尚未选择图片。</p>";
    return;
  }
  const summary = qualitySummary(files);
  selection.innerHTML = `
    <section class="panel" style="margin-top:12px;">
      <div class="section-heading"><h2>上传预检</h2><span class="muted">并发上限 3</span></div>
      <div class="grid cols-4">
        <div class="metric"><div class="label">总图片</div><div class="value">${summary.total}</div></div>
        <div class="metric"><div class="label">通过 / 警告 / 暂定拒绝</div><div class="value">${summary.pass} / ${summary.warning} / ${summary.provisional_reject}</div></div>
        <div class="metric"><div class="label">技术阻断 / 暂不可用</div><div class="value">${summary.blocked} / ${summary.unavailable + summary.failed + summary.error}</div></div>
        <div class="metric"><div class="label">实际将提交</div><div class="value">${summary.submittable}</div></div>
      </div>
      ${summary.checking ? `<p class="muted">正在检查 ${summary.checking} 张图片……</p>` : ""}
      <div class="quality-file-list">${files.map(renderPendingFile).join("")}</div>
    </section>`;
  selection.querySelectorAll("button[data-remove-file]").forEach((button) => {
    button.addEventListener("click", () => {
      const index = state.pendingFiles.findIndex((item) => item.id === button.dataset.removeFile);
      if (index < 0) return;
      disposePendingFile(state.pendingFiles[index]);
      state.pendingFiles.splice(index, 1);
      renderFileSelection(root, state, startButton);
    });
  });
}

function renderPendingFile(item) {
  const status = qualityStatusMeta(item.precheckStatus);
  const quality = item.quality;
  return `<article class="panel" style="margin-top:10px;">
    <div class="section-heading">
      <div class="toolbar"><img src="${escapeHtml(item.previewUrl || "")}" alt="本地预览" style="width:88px;height:58px;object-fit:cover;border-radius:6px" /><div><strong>${escapeHtml(item.filename)}</strong><div class="${status.className}">${status.label}</div></div></div>
      <button class="secondary compact" type="button" data-remove-file="${escapeHtml(item.id)}" ${item.inferenceStatus === "running" ? "disabled" : ""}>移除</button>
    </div>
    ${item.error ? `<p class="warning">${escapeHtml(item.error)}</p>` : ""}
    ${item.blockedReceipt ? renderImageQualityBlocked(item.blockedReceipt) : ""}
    ${quality ? renderImageQualityCard(quality, { title: item.qualitySource === "backend_final" ? "后端最终质量门控 V1" : "图像质量预检" }) : ""}
  </article>`;
}

function clearPendingFiles(state) {
  state.selectionToken += 1;
  state.pendingFiles.forEach((item) => disposePendingFile(item));
  state.pendingFiles = [];
}

function qualityStatusMeta(status) {
  return ({
    idle: { label: "等待质量检查", className: "muted" },
    checking: { label: "质量检查中", className: "muted" },
    pass: { label: "图像满足当前技术输入要求", className: "success" },
    warning: { label: "存在质量警告，可继续检测", className: "warning" },
    provisional_reject: { label: "经验阈值建议复核，technical-only 未阻断", className: "warning" },
    blocked: { label: "技术性阻断，检测不会执行", className: "error" },
    unavailable: { label: "质量评估暂不可用，不能视为通过", className: "warning" },
    failed: { label: "质量评估失败，不能视为通过", className: "error" },
    error: { label: "预检状态未知，不能视为通过", className: "warning" },
  })[status] || { label: "预检状态未知", className: "warning" };
}

function renderBatchState(root, state) {
  const completed = state.results.length;
  const successResults = state.results.filter((item) => item.status === "completed");
  const failedResults = state.results.filter((item) => item.status === "failed");
  const blockedResults = state.results.filter((item) => item.status === "blocked");
  const highRiskCount = successResults.filter((item) => item.result?.risk?.level === "high").length;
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
        <div class="metric"><div class="label">技术阻断 / 失败</div><div class="value">${blockedResults.length} / ${failedResults.length}</div></div>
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
      if (item?.result) root.querySelector("#detect-detail").innerHTML = renderInspectionResult(item.result);
      else if (item?.receipt) root.querySelector("#detect-detail").innerHTML = renderImageQualityBlocked(item.receipt);
    });
  });
}

function renderResultTable(items) {
  const rows = items.map((item) => {
    if (item.status === "blocked") {
      return `<tr><td>${item.index}</td><td>${escapeHtml(item.file_name)}</td><td colspan="3"><span class="warning">技术性输入阻断，模型未执行</span></td><td><button class="secondary" type="button" data-result-index="${item.index}">查看回执</button></td></tr>`;
    }
    if (item.status === "failed") {
      return `<tr><td>${item.index}</td><td>${escapeHtml(item.file_name)}</td><td colspan="5"><span class="error">失败：${escapeHtml(item.error)}</span></td></tr>`;
    }
    const primary = item.result.defects?.[0] || {};
    return `<tr>
      <td>${item.index}</td>
      <td>${escapeHtml(item.file_name)}</td>
      <td>${escapeHtml(primary.className || "none")}</td>
      <td>${primary.confidence == null ? "N/A" : fmt(primary.confidence, 4)}</td>
      <td>${riskBadge(primary.risk?.level || item.result.risk.level || "review_required")}</td>
      <td class="row-actions">
        <button class="secondary" type="button" data-result-index="${item.index}">查看</button>
        ${item.result.artifacts.htmlReport ? `<a class="text-link" href="${escapeHtml(assetUrl(item.result.artifacts.htmlReport))}" target="_blank" rel="noreferrer">报告</a>` : '<span class="muted">无报告</span>'}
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

export function renderInspectionResult(result, options = {}) {
  const primary = result.defects?.[0] || {};
  const detector = result.modelRuns.detection;
  const segmenter = result.modelRuns.segmentation;
  const notices = [...result.warnings];
  if (result.risk.provisional) notices.push("启发式风险评估，仅用于辅助复核优先级。");
  if (segmenter.executed) notices.push("像素级量化可能来自跨数据集 U-Net 辅助结果，需结合人工复核。");
  return `
    <div class="grid cols-2">
      <section class="panel">
        <h2>识别详情</h2>
        <p><strong>记录编号：</strong>${escapeHtml(result.recordId || "N/A")}</p>
        <p><strong>批次编号：</strong>${escapeHtml(result.batchId || "单图检测")}</p>
        <p><strong>检测模型：</strong>${escapeHtml(detector.modelName || "N/A")}（${modelStatusText(detector.status)}）</p>
        <p><strong>分割模型：</strong>${escapeHtml(segmenter.modelName || "N/A")}（${modelStatusText(segmenter.status)}）</p>
        <p><strong>缺陷类别：</strong>${escapeHtml(primary.className || "none")}</p>
        <p><strong>检测框模型输出 confidence：</strong>${primary.confidence == null ? "N/A" : fmt(primary.confidence, 4)}</p>
        <p><strong>bbox（xyxy px）：</strong>${primary.bboxXyxy ? escapedJson(primary.bboxXyxy) : "暂无可靠数据"}</p>
        <p><strong>风险等级：</strong>${result.risk.level ? riskBadge(result.risk.level) : "暂无可靠数据"}</p>
        <p><strong>复检建议：</strong>${escapeHtml(result.risk.suggestion || "建议结合人工复检确认。")}</p>
        ${renderReviewNotice(result.review)}
        ${notices.map((notice) => `<p class="warning">${escapeHtml(notice)}</p>`).join("")}
        ${result.recordId ? `<p><a class="button secondary assistant-entry-link" href="#/Assistant?record_id=${encodeURIComponent(result.recordId)}">AI分析（只读）</a></p>` : ""}
        ${result.artifacts.htmlReport ? `<a class="button" href="${escapeHtml(assetUrl(result.artifacts.htmlReport))}" target="_blank" rel="noreferrer">打开 HTML 报告</a>` : ""}
      </section>
      <section class="panel">
        <h2>量化指标</h2>
        <table><tbody>
          <tr><th>测量基础</th><td>${measurementBasisText(result.quantification.measurementBasis)}</td></tr>
          <tr><th>图像缺陷实例数</th><td>${reliable(result.quantification.defectCount)}</td></tr>
          <tr><th>框内连通区域数</th><td>${reliable(primary.geometry?.connectedComponentCount)}</td></tr>
          <tr><th>面积占比</th><td>${primary.geometry?.areaRatio == null ? "暂无可靠数据" : percent(primary.geometry.areaRatio)}</td></tr>
          <tr><th>最大连通区域面积</th><td>${primary.geometry?.largestComponentAreaPx == null ? "暂无可靠数据" : `${primary.geometry.largestComponentAreaPx} px²`}</td></tr>
          <tr><th>长度</th><td>${primary.geometry?.lengthPx == null ? "暂无可靠数据" : `${primary.geometry.lengthPx} px`}</td></tr>
          <tr><th>长宽比</th><td>${primary.geometry?.aspectRatio == null ? "暂无可靠数据" : fmt(primary.geometry.aspectRatio, 3)}</td></tr>
          <tr><th>风险分数</th><td>${result.risk.score == null ? "暂无可靠数据" : fmt(result.risk.score, 4)}</td></tr>
        </tbody></table>
        ${renderQualityDetails(result.quality, "旧版质量信息", result.qualityStatusUpdated)}
      </section>
    </div>
    ${renderImageQualityCard(result.quality?.v1, { title: "图像质量门控 V1" })}
    ${renderAnomalyEvidence(result)}
    ${renderConfidence(result.confidence, result.review, options)}
    <section class="panel" style="margin-top:14px;">
      <h2>图像结果</h2>
      <div class="image-grid">
        ${imageTile("原图", result.artifacts.originalImage)}
        ${imageTile("检测框图", result.artifacts.resultOverlay)}
        ${imageTile("分割掩膜", result.artifacts.segmentationMask)}
        ${imageTile("分割可视化", result.artifacts.visualizationHeatmap)}
        ${result.anomaly.executed ? imageTile("异常检测热图", result.artifacts.anomalyHeatmap) : ""}
      </div>
    </section>
  `;
}

function imageTile(label, url) {
  if (!url) return "";
  const safeLabel = escapeHtml(label);
  return `<div class="image-tile"><h3>${safeLabel}</h3><img src="${escapeHtml(assetUrl(url))}" alt="${safeLabel}" onerror="this.hidden=true;this.nextElementSibling.hidden=false" /><p class="error" hidden>图片产物加载失败。</p></div>`;
}

function modelStatusText(status) {
  return ({ succeeded: "运行成功", failed: "运行失败", unavailable: "模型不可用", not_executed: "本次未运行", unknown: "状态未知" })[status] || "状态未知";
}

function measurementBasisText(value) { return value === "pixel" ? "像素尺度" : value === "normalized" ? "归一化尺度" : "暂无可靠数据"; }
function reliable(value) { return value == null ? "暂无可靠数据" : escapeHtml(value); }

function renderAnomaly(anomaly) {
  if (!anomaly.executed) return `<h3>异常检测</h3><p class="muted">异常检测未运行；异常分数：—</p>`;
  return `<h3>异常检测</h3><p>状态：${modelStatusText(anomaly.status)}</p><p>异常分数：${anomaly.score == null ? "—" : fmt(anomaly.score, 4)}</p>${anomaly.isAnomalous == null ? "" : `<p>异常判断：${anomaly.isAnomalous ? "是" : "否"}</p>`}`;
}

export function renderAnomalyEvidence(result = {}) {
  const anomaly = result.anomaly || {};
  const run = result.modelRuns?.anomaly || {};
  const heatmap = anomaly.executed === true ? result.artifacts?.anomalyHeatmap : null;
  const warnings = [...new Set([...(run.warnings || []), ...(anomaly.warnings || [])])];
  const status = anomalyEvidenceStatus(anomaly, run);
  const score = anomaly.score == null ? "未计算" : fmt(anomaly.score, 6);
  const threshold = anomaly.threshold == null ? "未标定" : fmt(anomaly.threshold, 6);
  return `<section class="panel anomaly-evidence-panel">
    <div class="section-heading">
      <div><h2>异常检测证据</h2><p class="muted">PatchCore证据独立于YOLO检测框 confidence 和系统可信度评分。</p></div>
      <span class="badge anomaly-status-${escapeHtml(status.key)}">${escapeHtml(status.label)}</span>
    </div>
    <p class="anomaly-state-message ${status.key === "failed" ? "error" : status.key === "uncalibrated" ? "warning" : "muted"}">${escapeHtml(status.message)}</p>
    <div class="grid cols-2 anomaly-evidence-grid">
      <div>
        <h3>运行信息</h3>
        <table><tbody>
          <tr><th>是否配置 / 启用</th><td>${run.enabled === true || anomaly.enabled === true ? "是" : "否"}</td></tr>
          <tr><th>是否执行</th><td>${anomaly.executed === true ? "是" : "否"}</td></tr>
          <tr><th>执行状态</th><td>${escapeHtml(modelStatusText(run.status || anomaly.status))}</td></tr>
          <tr><th>模型</th><td>${escapeHtml(run.modelName || "未提供")} / ${escapeHtml(run.modelVersion || "未提供")}</td></tr>
          <tr><th>model_id</th><td><code title="${escapeHtml(run.modelId || "")}">${escapeHtml(shortModelId(run.modelId))}</code></td></tr>
          <tr><th>运行设备</th><td>${escapeHtml(run.device || anomaly.device || "后端未提供")}</td></tr>
          <tr><th>推理耗时</th><td>${(run.durationMs ?? anomaly.durationMs) == null ? "未提供" : `${fmt(run.durationMs ?? anomaly.durationMs, 3)} ms`}</td></tr>
        </tbody></table>
      </div>
      <div>
        <h3>分数与阈值</h3>
        <p><strong>PatchCore原始异常距离分数：</strong><span class="anomaly-raw-score">${score}</span></p>
        <p><strong>当前阈值：</strong>${threshold}</p>
        <p><strong>阈值状态：</strong>${escapeHtml(thresholdStateText(anomaly))}</p>
        <p><strong>阈值结论：</strong>${escapeHtml(anomalyConclusionText(anomaly))}</p>
        <p class="muted anomaly-score-boundary">该分数不是概率，不等同于异常概率、缺陷概率或<span>产品不</span><span>合格概率</span>。不同模型、特征层和memory bank之间的分数不能直接横向比较。</p>
      </div>
    </div>
    ${anomaly.message && anomaly.message !== status.message ? `<p>${escapeHtml(anomaly.message)}</p>` : ""}
    ${warnings.length ? `<div class="anomaly-warnings"><h3>运行警告</h3><ul>${warnings.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul></div>` : ""}
    ${heatmap ? `<div class="anomaly-heatmap-block"><h3>PatchCore异常热图</h3><a href="${escapeHtml(assetUrl(heatmap))}" target="_blank" rel="noreferrer" title="查看PatchCore异常热图大图"><img src="${escapeHtml(assetUrl(heatmap))}" alt="PatchCore异常热图" /></a><p class="muted">颜色表示相对异常响应；该图不是分割mask，不能直接作为缺陷真实边界。点击图片可查看大图。</p></div>` : ""}
    <div class="anomaly-model-boundary"><h3>模型关系说明</h3><ul><li>YOLO用于已知缺陷检测与分类。</li><li>分割模型用于缺陷区域辅助量化。</li><li>PatchCore用于衡量图像局部特征与正常样本memory bank的偏离程度。</li><li>高PatchCore分数不等于未知缺陷；未发现YOLO缺陷也不等于PatchCore应为低分。</li></ul></div>
  </section>`;
}

export function anomalyEvidenceStatus(anomaly = {}, run = {}) {
  const enabled = run.enabled === true || anomaly.enabled === true;
  const status = run.status || anomaly.status;
  if (!enabled || status === "unavailable" || status === "not_configured") return { key: "not-configured", label: "未配置", message: "当前未配置可用的PatchCore异常检测模型，本次未执行异常检测。" };
  if (status === "failed") return { key: "failed", label: "执行失败", message: "PatchCore异常检测执行失败，其他检测结果仍然有效。" };
  if (anomaly.executed !== true) return { key: "not-executed", label: "未执行", message: anomaly.message || "PatchCore本次未执行。" };
  if (anomaly.threshold == null && anomaly.isAnomalous == null) return { key: "uncalibrated", label: "已执行·未标定", message: "已计算原始异常分数，但模型尚未完成独立阈值标定，当前无法自动判断异常或正常。" };
  if (anomaly.threshold != null && anomaly.provisional === true) return { key: "provisional", label: "暂定阈值", message: "当前结论使用暂定工程阈值，仅供辅助分析，尚未完成工业验证。" };
  if (anomaly.thresholdValidated === true) return { key: "validated", label: "验证阈值", message: "已使用当前注册模型的验证阈值进行判断。" };
  return { key: "threshold-unknown", label: "阈值状态未确认", message: "后端提供了阈值结论，但未明确阈值验证状态。" };
}

export function anomalyConclusionText(anomaly = {}) {
  if (anomaly.isAnomalous === true) return "超过当前模型阈值，检测到异常证据。";
  if (anomaly.isAnomalous === false) return "未超过当前模型阈值。";
  return "当前尚无可用阈值结论。";
}

function thresholdStateText(anomaly) {
  if (anomaly.threshold == null) return "尚未完成独立阈值标定";
  if (anomaly.provisional === true) return "暂定工程阈值，尚未完成工业验证";
  if (anomaly.thresholdValidated === true) return "后端明确标记为已验证";
  return "后端未明确提供验证状态";
}

function shortModelId(value) {
  const textValue = String(value || "");
  return textValue ? (textValue.length > 14 ? `${textValue.slice(0, 14)}…` : textValue) : "未提供";
}

function renderQualityDetails(quality, sourceLabel, updated = false) {
  if (!quality?.evaluated) return `<h3>${escapeHtml(sourceLabel)}</h3><p class="muted">质量指标未评估。</p>`;
  const highlighted = quality.checks.filter((item) => ["warning", "fail"].includes(item.status));
  const passed = quality.checks.filter((item) => item.status === "pass");
  return `<div class="quality-details">
    <h3>${escapeHtml(sourceLabel)}</h3>
    ${updated ? '<p class="warning">后端复核后的质量状态已更新，以下以后端最终结果为准。</p>' : ""}
    <p class="muted">暂定工程评分和阈值仅用于基础输入质量提示，不代表工业级质量认证。</p>
    ${quality.provisional ? '<p class="warning">阈值尚未经过真实产线数据标定，仅用于基础输入质量提示。</p>' : ""}
    <table><tbody>
      <tr><th>状态</th><td>${escapeHtml(quality.status)}</td></tr>
      <tr><th>暂定工程评分</th><td>${quality.score == null ? "未评估" : `${fmt(quality.score, 2)} / 100`}</td></tr>
      <tr><th>图片尺寸</th><td>${quality.width == null || quality.height == null ? "未评估" : `${quality.width} × ${quality.height} px`}</td></tr>
      <tr><th>亮度均值</th><td>${quality.brightness == null ? "未评估" : fmt(quality.brightness, 2)}</td></tr>
      <tr><th>暗像素比例</th><td>${quality.darkPixelRatio == null ? "未评估" : percent(quality.darkPixelRatio)}</td></tr>
      <tr><th>亮像素比例</th><td>${quality.brightPixelRatio == null ? "未评估" : percent(quality.brightPixelRatio)}</td></tr>
      <tr><th>对比度</th><td>${quality.contrast == null ? "未评估" : fmt(quality.contrast, 2)}</td></tr>
      <tr><th>清晰度代理值</th><td>${quality.sharpness == null ? "未评估" : fmt(quality.sharpness, 2)}</td></tr>
    </tbody></table>
    ${highlighted.map(renderQualityCheck).join("")}
    ${quality.issues.length ? `<p class="warning">问题：${escapeHtml(quality.issues.join("、"))}</p>` : ""}
    ${quality.recommendation ? `<p>${escapeHtml(quality.recommendation)}</p>` : ""}
    ${passed.length ? `<details><summary>查看 ${passed.length} 项通过检查</summary>${passed.map(renderQualityCheck).join("")}</details>` : ""}
  </div>`;
}

function renderQualityCheck(check) {
  const className = check.status === "fail" ? "error" : check.status === "warning" ? "warning" : "muted";
  const value = check.value == null ? "未评估" : typeof check.value === "object" ? escapedJson(check.value) : escapeHtml(check.value);
  const threshold = check.threshold == null ? "未配置" : typeof check.threshold === "object" ? escapedJson(check.threshold) : escapeHtml(check.threshold);
  return `<p class="${className}"><strong>${escapeHtml(check.name)}</strong>：${value}；暂定阈值：${threshold}${check.message ? `；${escapeHtml(check.message)}` : ""}</p>`;
}

function renderReviewNotice(review) {
  if (!review.required) return "";
  const reasons = review.reasons.length ? review.reasons.join("、") : "模型结果需要进一步确认";
  return `<p class="warning"><strong>建议人工复核。</strong> 原因：${escapeHtml(reasons)}${review.priority ? `；优先级：${escapeHtml(review.priority)}` : ""}</p>`;
}

const CONFIDENCE_STATUS_TEXT = {
  reliable: "当前规则下未发现关键可信度警告",
  caution: "结果可供参考，但存在可信度警告",
  review_required: "建议人工复核",
  blocked: "当前证据不足，无法自动处理",
  unknown: "可信度暂无法评估",
};
const CONFIDENCE_DECISION_TEXT = {
  allow: "可按当前自动流程继续",
  allow_with_warning: "可继续，但需关注警告",
  review: "建议转人工复核",
  block: "停止自动处理，等待人工判断",
  unknown: "自动处理决策未知",
};
const CONFIDENCE_SOURCE_TEXT = {
  persisted: "推理时保存的可信度快照",
  runtime_derived: "历史记录按当前规则临时评估",
  unknown: "评估来源未知",
};
const PRIORITY_TEXT = { low: "低", medium: "中", high: "高", urgent: "紧急" };
const COMPONENT_TEXT = {
  detection_confidence: "检测框 confidence 证据",
  image_quality: "输入图像质量",
  segmentation_evidence: "分割辅助证据",
  model_availability: "核心模型可用性",
  risk_signal: "风险复核信号",
  anomaly_evidence: "异常检测证据",
};
export function renderConfidence(confidence, review = {}, options = {}) {
  if (!confidence?.available) return `<section class="panel confidence-panel"><h2>结果可信度与处理建议</h2><p class="muted">该记录尚无系统可信度评估。</p>${options.formalTaskExists ? '<p class="muted">该检测结果已关联正式人工复核任务。</p>' : ""}</section>`;
  const source = CONFIDENCE_SOURCE_TEXT[confidence.assessmentSource] || CONFIDENCE_SOURCE_TEXT.unknown;
  const digest = confidence.configDigest;
  const reviewRecommended = ["review", "block"].includes(confidence.decision) || review.required === true;
  const reviewPriority = confidence.reviewPriority || review.priority;
  const reviewReasons = confidence.reasons.length ? confidence.reasons.map(reasonText).join("；") : (review.reasons || []).map(reasonText).join("；");
  return `<section class="panel confidence-panel">
    <div class="section-heading"><h2>结果可信度与处理建议</h2><span class="badge confidence-${escapeHtml(confidence.status || "unknown")}">${escapeHtml(confidence.status || "unknown")}</span></div>
    <div class="grid cols-2 confidence-summary">
      <div><h3>可信度状态</h3><p>${escapeHtml(CONFIDENCE_STATUS_TEXT[confidence.status] || CONFIDENCE_STATUS_TEXT.unknown)}</p></div>
      <div><h3>自动处理决策</h3><p>${escapeHtml(CONFIDENCE_DECISION_TEXT[confidence.decision] || CONFIDENCE_DECISION_TEXT.unknown)}</p></div>
    </div>
    ${confidence.decision === "block" ? '<p class="warning">该状态不表示产品不合格，仅表示当前检测证据不足以支持自动处理结论。</p>' : ""}
    <p><strong>规则化可信度辅助分数：</strong>${confidence.score == null ? "未评估" : `${fmt(confidence.score, 2)} / 100`}</p>
    <p class="muted">该分数由工程规则计算，不是模型正确概率、统计置信区间或产品合格概率。</p>
    <table><tbody>
      <tr><th>评估来源</th><td>${escapeHtml(source)}</td></tr>
      <tr><th>评估时间</th><td>${escapeHtml(confidence.assessedAt || "未提供")}</td></tr>
      <tr><th>评估 / 配置版本</th><td>${escapeHtml(confidence.assessmentVersion || "未提供")} / ${escapeHtml(confidence.configVersion || "未提供")}</td></tr>
      <tr><th>配置摘要</th><td>${digest ? `<code title="${escapeHtml(digest)}">${escapeHtml(shortDigest(digest))}</code>${digest.length > 12 ? `<details><summary>查看完整摘要</summary><code class="digest-full">${escapeHtml(digest)}</code></details>` : ""}` : "未提供"}</td></tr>
    </tbody></table>
    ${confidence.assessmentSource === "runtime_derived" ? '<p class="warning">该历史结果根据当前配置临时生成，规则或阈值更新后可能发生变化；原始检测结果未被修改。</p>' : ""}
    ${confidence.provisional ? '<p class="muted">当前采用暂定工程规则，尚未使用真实产线数据完成标定。</p>' : ""}
    ${renderConfidenceMessages(confidence)}
    ${renderConfidenceComponents(confidence.components)}
    <div class="review-advice"><h3>复核建议</h3><p><strong>${reviewRecommended ? "建议人工复核" : "当前未触发人工复核建议"}</strong>；优先级：${escapeHtml(PRIORITY_TEXT[reviewPriority] || "未指定")}</p>${reviewReasons ? `<p>原因：${escapeHtml(reviewReasons)}</p>` : ""}<p class="muted">${options.formalTaskExists ? "该检测结果已关联正式人工复核任务。" : "当前仅生成复核建议，系统尚未创建正式人工复核任务。"}</p></div>
    <p class="muted">风险表示缺陷严重程度的启发式排序；可信度表示当前检测结论是否适合自动处理。高风险不等于低模型置信度，低风险也不表示检测结果必然正确。</p>
  </section>`;
}

function renderConfidenceMessages(confidence) {
  const reasons = confidence.reasons.map((item) => `<li><strong>${escapeHtml(item.code)}</strong>：${escapeHtml(reasonText(item))}</li>`).join("");
  const warnings = confidence.warnings.map((item) => `<li>${escapeHtml(item)}</li>`).join("");
  if (!reasons && !warnings) return "";
  return `<div class="confidence-messages">${reasons ? `<h3>触发原因</h3><ul>${reasons}</ul>` : ""}${warnings ? `<h3>评估警告</h3><ul>${warnings}</ul>` : ""}</div>`;
}

function renderConfidenceComponents(components = {}) {
  const entries = Object.entries(components);
  if (!entries.length) return "";
  return `<details class="confidence-components"><summary>查看证据组件（${entries.length}）</summary>${entries.map(([name, item]) => {
    const detection = name === "detection_confidence" ? `<p>检测框数：${item.count ?? "未评估"}；最小 / 最大 / 均值：${item.minConfidence ?? "—"} / ${item.maxConfidence ?? "—"} / ${item.meanConfidence ?? "—"}</p>` : "";
    const unavailable = !item.available && name === "anomaly_evidence" ? "异常检测证据不可用" : (!item.available ? "该组件不可用" : "");
    const provisional = name === "segmentation_evidence" && ["provisional", "cross_dataset"].some((token) => String(item.status).includes(token)) ? "分割结果存在跨数据集辅助证据限制" : "";
    return `<article class="confidence-component"><h3>${escapeHtml(COMPONENT_TEXT[name] || name)}</h3><p>可用性：${item.available ? "可用" : "不可用"}；状态：${escapeHtml(item.status)}</p>${item.score == null ? "" : `<p>组件规则分数：${fmt(item.score, 2)} / 100</p>`}${item.value == null ? "" : `<p>值：${typeof item.value === "object" ? escapedJson(item.value) : escapeHtml(item.value)}</p>`}${detection}${item.message ? `<p>${escapeHtml(item.message)}</p>` : ""}${unavailable ? `<p class="warning">${unavailable}</p>` : ""}${provisional ? `<p class="warning">${provisional}</p>` : ""}${item.reasons.length ? `<p>原因：${escapeHtml(item.reasons.map(reasonCodeText).join("；"))}</p>` : ""}</article>`;
  }).join("")}</details>`;
}

function shortDigest(value) { return value.length <= 12 ? value : `${value.slice(0, 12)}…`; }
