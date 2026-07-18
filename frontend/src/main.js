import { renderLayout } from "./components/Layout.js";
import { renderDashboard } from "./pages/Dashboard/index.js";
import { renderDatasets } from "./pages/Datasets/index.js";
import { renderModel } from "./pages/Model/index.js";
import { renderPatchCoreModels } from "./pages/PatchCoreModels/index.js";
import { renderPatchCoreSamples } from "./pages/PatchCoreSamples/index.js?v=20260715.7";
import { renderPatchCoreExperiments } from "./pages/PatchCoreExperiments/index.js?v=20260715.8";
import { renderEvaluation } from "./pages/Evaluation/index.js";
import { renderDetection } from "./pages/Detection/index.js";
import { renderRecords } from "./pages/Records/index.js";
import { renderBatchDetail } from "./pages/Records/batch.js";
import { renderReports } from "./pages/Reports/index.js";
import { renderKnowledgeBase } from "./pages/KnowledgeBase/index.js";
import { renderSystem } from "./pages/System/index.js";
import { renderReviews } from "./pages/Reviews/index.js";
import { renderCaseCandidates } from "./pages/CaseCandidates/index.js";
import { renderCases } from "./pages/Cases/index.js";
import { renderDemo } from "./pages/Demo/index.js";
import { renderAssistant } from "./pages/Assistant/index.js";
import { renderImageQualityPolicy } from "./pages/ImageQualityPolicy/index.js";
import { renderTraining, stopTrainingPage } from "./pages/Training/index.js";
import { renderModelRelease, stopModelReleasePage } from "./pages/ModelRelease/index.js";
import { escapeHtml } from "./utils/html.js";

const pages = {
  Dashboard: renderDashboard,
  Dataset: renderDatasets,
  Datasets: renderDatasets,
  datasets: renderDatasets,
  DatasetVersions: renderDatasets,
  "dataset-versions": renderDatasets,
  Model: renderModel,
  PatchCoreModels: renderPatchCoreModels,
  PatchCoreSamples: renderPatchCoreSamples,
  PatchCoreExperiments: renderPatchCoreExperiments,
  PatchCoreExperimentRuns: renderPatchCoreExperiments,
  Evaluation: renderEvaluation,
  Detection: renderDetection,
  Records: renderRecords,
  Batch: renderBatchDetail,
  Reports: renderReports,
  KnowledgeBase: renderKnowledgeBase,
  System: renderSystem,
  Reviews: renderReviews,
  reviews: renderReviews,
  CaseCandidates: renderCaseCandidates,
  "case-candidates": renderCaseCandidates,
  Cases: renderCases,
  cases: renderCases,
  Demo: renderDemo,
  Assistant: renderAssistant,
  ImageQualityPolicy: renderImageQualityPolicy,
  Training: renderTraining,
  training: renderTraining,
  TrainingJobs: renderTraining,
  "training-jobs": renderTraining,
  TrainingRuns: renderTraining,
  "training-runs": renderTraining,
  TrainingWorkers: renderTraining,
  "training-workers": renderTraining,
  ModelCandidates: renderModelRelease,
  ModelReleases: renderModelRelease,
  ModelAssignments: renderModelRelease,
  ModelRegistry: renderModelRelease,
};

async function render() {
  stopTrainingPage();
  stopModelReleasePage();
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
