import { api } from "../../api/client.js";
import { escapeHtml } from "../../utils/html.js";

export async function renderKnowledgeBase(root) {
  const data = await api.get("/api/system/knowledge-base");
  const defects = data.defects || {};
  root.innerHTML = `
    <section class="grid cols-2">
      ${Object.entries(defects)
        .map(
          ([name, item]) => `<div class="panel">
            <h2>${escapeHtml(name)}</h2>
            <p><strong>形貌特征：</strong>${escapeHtml(item.morphology)}</p>
            <p><strong>可能材料影响：</strong>${escapeHtml(item.material_impact)}</p>
            <p><strong>可能工艺风险：</strong>${escapeHtml(item.process_risk)}</p>
            <p><strong>复检建议：</strong>${escapeHtml(item.reinspection)}</p>
          </div>`,
        )
        .join("")}
    </section>
  `;
}
