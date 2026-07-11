import { api } from "../../api/client.js";
import { table } from "../../components/Table.js";
import { fmt } from "../../utils/format.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderEvaluation(root) {
  const [models, datasets, evaluations] = await Promise.all([
    api.get("/api/models"),
    api.get("/api/datasets"),
    api.get("/api/evaluation/records"),
  ]);
  const evaluableModels = models.filter((model) => ["detection", "object_detection"].includes(model.task_type));
  const datasetOptions = datasets.filter((dataset) => dataset.task_type === "object_detection" && dataset.dataset_path);
  if (!evaluableModels.length || !datasetOptions.length) {
    root.innerHTML = '<section class="panel"><p class="warning">没有同时具备检测模型和注册 data.yaml 的可评估组合。</p></section>';
    return;
  }
  root.innerHTML = `
    <section class="panel">
      <div class="toolbar">
        <select id="eval-model">${evaluableModels.map((model) => `<option value="${escapeHtml(model.id)}">${escapeHtml(model.name)}</option>`).join("")}</select>
        <select id="eval-dataset">${datasetOptions.map((dataset) => `<option value="${escapeHtml(dataset.id)}">${escapeHtml(dataset.name)}</option>`).join("")}</select>
        <button id="run-eval">开始评估</button>
      </div>
      <div id="eval-result" class="muted">YOLO 评估会读取本地权重和本地数据集，不会下载模型。</div>
    </section>
    <section class="panel" style="margin-top:14px;">
      <h2>评估记录</h2>
      ${table(
        ["评估编号", "模型", "测试集", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95", "平均推理时间", "状态", "创建时间"],
        evaluations.map(
          (item) => `<tr>
            <td>${escapeHtml(item.eval_id)}</td>
            <td>${escapeHtml(item.model_id)}</td>
            <td>${escapeHtml(item.dataset_id)}</td>
            <td>${fmt(item.metrics?.precision ?? item.metrics?.Precision, 4)}</td>
            <td>${fmt(item.metrics?.recall ?? item.metrics?.Recall, 4)}</td>
            <td>${fmt(item.metrics?.map50 ?? item.metrics?.mAP, 4)}</td>
            <td>${fmt(item.metrics?.map50_95 ?? item.metrics?.Dice, 4)}</td>
            <td>${fmt(item.metrics?.avg_inference_time_ms ?? item.metrics?.FPS, 2)} ms</td>
            <td>${escapeHtml(item.metrics?.status || "mock")}</td>
            <td>${escapeHtml(item.created_at)}</td>
          </tr>`,
        ),
      )}
    </section>
  `;
  root.querySelector("#run-eval").addEventListener("click", async () => {
    const resultRoot = root.querySelector("#eval-result");
    const modelId = root.querySelector("#eval-model").value;
    const datasetId = root.querySelector("#eval-dataset").value;
    resultRoot.innerHTML = "评估中...";
    try {
      const result = await api.post("/api/evaluation/yolo", {
        model_id: modelId,
        dataset_id: datasetId,
      });
      resultRoot.innerHTML = renderResult(result);
    } catch (error) {
      resultRoot.innerHTML = `<p class="warning">${escapeHtml(error.message)}</p>`;
    }
  });
}

function renderResult(result) {
  return `
    <div class="grid cols-3" style="margin-top:12px;">
      <div class="metric"><div class="label">Precision</div><div class="value">${fmt(result.precision, 4)}</div></div>
      <div class="metric"><div class="label">Recall</div><div class="value">${fmt(result.recall, 4)}</div></div>
      <div class="metric"><div class="label">mAP@0.5</div><div class="value">${fmt(result.map50, 4)}</div></div>
      <div class="metric"><div class="label">mAP@0.5:0.95</div><div class="value">${fmt(result.map50_95, 4)}</div></div>
      <div class="metric"><div class="label">平均推理时间</div><div class="value">${fmt(result.avg_inference_time_ms, 2)} ms</div></div>
       <div class="metric"><div class="label">评估状态</div><div class="value">${escapeHtml(result.status)}</div></div>
    </div>
  `;
}
