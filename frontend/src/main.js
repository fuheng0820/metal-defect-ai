import { renderLayout } from "./components/Layout.js";
import { renderDashboard } from "./pages/Dashboard/index.js";
import { renderDataset } from "./pages/Dataset/index.js";
import { renderModel } from "./pages/Model/index.js";
import { renderEvaluation } from "./pages/Evaluation/index.js";
import { renderDetection } from "./pages/Detection/index.js";
import { renderRecords } from "./pages/Records/index.js";
import { renderBatchDetail } from "./pages/Records/batch.js";
import { renderReports } from "./pages/Reports/index.js";
import { renderKnowledgeBase } from "./pages/KnowledgeBase/index.js";
import { renderSystem } from "./pages/System/index.js";
import { escapeHtml } from "./utils/html.js";

const pages = {
  Dashboard: renderDashboard,
  Dataset: renderDataset,
  Model: renderModel,
  Evaluation: renderEvaluation,
  Detection: renderDetection,
  Records: renderRecords,
  Batch: renderBatchDetail,
  Reports: renderReports,
  KnowledgeBase: renderKnowledgeBase,
  System: renderSystem,
};

async function render() {
  const hash = location.hash.replace(/^#\/?/, "") || "Dashboard";
  const [routePart, queryString = ""] = hash.split("?");
  const [route, ...segments] = routePart.split("/");
  const page = pages[route] || renderDashboard;
  renderLayout(route);
  const root = document.querySelector("#page-root");
  try {
    await page(root, { route, segments, query: new URLSearchParams(queryString) });
  } catch (error) {
    root.innerHTML = `<section class="panel"><h2>页面加载失败</h2><p class="error">${escapeHtml(error.message)}</p></section>`;
  }
}

window.addEventListener("hashchange", render);
render();
