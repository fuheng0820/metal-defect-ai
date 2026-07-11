import { api } from "../../api/client.js";
import { table } from "../../components/Table.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderModel(root) {
  const models = await api.get("/api/models");
  root.innerHTML = `
    <section class="panel">
      <h2>模型注册表</h2>
      ${table(
        ["模型名称", "算法", "任务", "状态", "权重路径", "操作"],
        models.map((model) => {
          const activatable = ["detection", "object_detection"].includes(model.task_type) && model.runtime_status === "权重已加载";
          return `<tr>
            <td>${escapeHtml(model.name)}</td>
            <td>${escapeHtml(model.algorithm_type)}</td>
            <td>${escapeHtml(model.task_type)}</td>
            <td>${escapeHtml(model.status)}${model.is_active ? " / active_model" : ""}</td>
            <td>${escapeHtml(model.weights_path || model.artifact_path || model.model_dir || "")}</td>
            <td><button data-model="${escapeHtml(model.id)}" ${model.is_active || !activatable ? "disabled" : ""}>设为当前检测模型</button></td>
          </tr>`;
        }),
      )}
    </section>
  `;
  root.querySelectorAll("button[data-model]").forEach((button) => {
    button.addEventListener("click", async () => {
      try {
        await api.post(`/api/models/${encodeURIComponent(button.dataset.model)}/activate`, {});
        renderModel(root);
      } catch (error) {
        window.alert(error.message);
      }
    });
  });
}
