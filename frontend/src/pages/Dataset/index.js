import { api } from "../../api/client.js";
import { table } from "../../components/Table.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderDataset(root) {
  const [datasets, yoloStatus, hardCases] = await Promise.all([
    api.get("/api/datasets"),
    api.get("/api/datasets/yolo/status").catch((error) => ({
      status: "api_error",
      message: error.message,
      splits: {},
      class_distribution: {},
      small_object_ratio: 0,
    })),
    api.get("/api/records/hard-cases?limit=500").catch(() => []),
  ]);

  root.innerHTML = `
    ${renderYoloStatus(yoloStatus)}
    ${renderHardCases(hardCases)}
    <section class="panel" style="margin-top:14px;">
      <div class="toolbar">
        <button id="create-dataset">新建数据集</button>
      </div>
      ${renderTable(datasets)}
    </section>
  `;
  root.querySelector("#create-dataset").addEventListener("click", async () => {
    await api.post("/api/datasets", {
      name: `本地数据集 ${new Date().toLocaleTimeString()}`,
      task_type: "object_detection",
      image_count: 0,
      class_count: 0,
      annotation_status: "unlabeled",
    });
    renderDataset(root);
  });
}

function renderHardCases(items) {
  const counts = { false_positive: 0, false_negative: 0, class_confusion: 0, bad_mask: 0 };
  (items || []).forEach((item) => {
    if (Object.prototype.hasOwnProperty.call(counts, item.case_type)) counts[item.case_type] += 1;
  });
  return `
    <section class="panel" style="margin-top:14px;">
      <div class="section-heading">
        <div>
          <h2>Hard Cases 回流</h2>
          <p class="muted">这些样本来自人工复核，不会自动参与训练，用于后续 dataset_v2 清洗和再训练。</p>
        </div>
        <div class="muted">总数 ${(items || []).length}</div>
      </div>
      <div class="grid cols-4">
        ${Object.entries(counts).map(([name, count]) => `<div class="metric"><div class="label">${escapeHtml(name)}</div><div class="value">${count}</div></div>`).join("")}
      </div>
    </section>
  `;
}

function renderYoloStatus(status) {
  const splits = status.splits || {};
  const warning = status.status === "missing_dataset"
    ? "当前未检测到 GC10-DET YOLO 数据集，请按 storage/datasets/yolo_defect/ 结构准备数据。"
    : !status.names_match_gc10
      ? "当前数据集类别与 GC10-DET 10 类配置不一致，请检查 data.yaml 和 label class id。"
      : "";

  return `
    <section class="panel">
      <h2>GC10-DET YOLO 数据集状态</h2>
      ${warning ? `<p class="warning">${warning}</p>` : ""}
      <div class="grid cols-2">
        <div>
          <p><strong>最近一次检查状态：</strong>${escapeHtml(status.status || "N/A")}</p>
          <p><strong>数据集路径：</strong>${escapeHtml(status.dataset_dir || "storage/datasets/yolo_defect/")}</p>
          <p><strong>data.yaml：</strong>${status.data_yaml_exists ? "存在" : "不存在"}</p>
          <p><strong>nc 是否为 10：</strong>${status.nc === 10 ? "是" : "否"} (${status.nc || 0})</p>
          <p><strong>names 匹配 GC10-DET 10 类：</strong>${status.names_match_gc10 ? "是" : "否"}</p>
          <p><strong>小目标比例：</strong>${percent(status.small_object_ratio)}</p>
          <p><strong>最近检查：</strong>${escapeHtml(status.checked_at || "N/A")}</p>
          <p><strong>检查报告：</strong>${escapeHtml(status.report_path || "N/A")}</p>
        </div>
        <div>
          ${renderSplitStats(splits)}
        </div>
      </div>
      <h3>类别分布</h3>
      ${renderClassDistribution(status.class_distribution || {})}
      ${renderMessages("问题", status.issues)}
      ${renderMessages("Warning", status.warnings)}
    </section>
  `;
}

function renderSplitStats(splits) {
  const rows = ["train", "val", "test"].map((split) => {
    const item = splits[split] || {};
    return `<tr>
      <td>${split}</td>
      <td>${item.image_count ?? 0}</td>
      <td>${item.label_count ?? 0}</td>
      <td>${item.missing_label_count ?? 0}</td>
      <td>${item.bad_label_count ?? 0}</td>
      <td>${percent(item.small_object_ratio)}</td>
    </tr>`;
  });
  return table(["split", "图片数", "标签数", "缺失标签", "坏标签", "小目标比例"], rows);
}

function renderClassDistribution(distribution) {
  const rows = Object.entries(distribution).map(
    ([name, count]) => `<tr><td>${escapeHtml(name)}</td><td>${count}</td></tr>`,
  );
  return table(["类别", "目标框数量"], rows);
}

function renderMessages(title, items = []) {
  if (!items.length) return "";
  return `
    <h3>${escapeHtml(title)}</h3>
    <ul>${items.map((item) => `<li>${escapeHtml(item)}</li>`).join("")}</ul>
  `;
}

function renderTable(datasets) {
  return table(
    ["数据集名称", "任务类型", "图片数量", "类别数量", "标注状态", "创建时间"],
    datasets.map(
      (item) => `<tr>
        <td>${escapeHtml(item.name)}</td>
        <td>${escapeHtml(item.task_type)}</td>
        <td>${item.image_count}</td>
        <td>${item.class_count}</td>
        <td>${escapeHtml(item.annotation_status)}</td>
        <td>${escapeHtml(item.created_at)}</td>
      </tr>`,
    ),
  );
}

function percent(value) {
  const numeric = Number(value || 0);
  return `${(numeric * 100).toFixed(2)}%`;
}
