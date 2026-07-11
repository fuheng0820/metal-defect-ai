import { API_BASE } from "../api/client.js";

const dailyItems = [
  ["Dashboard", "总控制台"],
  ["Detection", "检测中心"],
  ["Records", "识别记录"],
  ["Reports", "报告中心"],
];

const managementItems = [
  ["Dataset", "数据中心"],
  ["Model", "模型中心"],
  ["Evaluation", "模型评估"],
  ["KnowledgeBase", "知识库管理"],
  ["System", "系统管理"],
];

export function renderLayout(activeRoute) {
  const app = document.querySelector("#app");
  const managementOpen = managementItems.some(([route]) => route === activeRoute);
  const activeLabel =
    activeRoute === "Batch"
      ? "批次详情"
      : [...dailyItems, ...managementItems].find(([route]) => route === activeRoute)?.[1] || dailyItems[0][1];
  app.innerHTML = `
    <div class="app-shell">
      <aside class="sidebar">
        <div class="brand">MaterialInspect AI</div>
        <nav class="nav" aria-label="主导航">
          <div class="nav-section-label">日常检测</div>
          ${renderLinks(dailyItems, activeRoute)}
          <button id="toggle-management" class="nav-group-toggle" type="button" aria-expanded="${managementOpen}">高级管理 <span>${managementOpen ? "收起" : "展开"}</span></button>
          <div id="management-nav" class="nav-management ${managementOpen ? "" : "is-collapsed"}">
            ${renderLinks(managementItems, activeRoute)}
          </div>
        </nav>
      </aside>
      <main class="main">
        <div class="topbar">
          <h1>${activeLabel}</h1>
          <div class="api-base">API ${API_BASE}</div>
        </div>
        <div id="page-root"></div>
      </main>
    </div>
  `;
  const toggle = app.querySelector("#toggle-management");
  toggle.addEventListener("click", () => {
    const management = app.querySelector("#management-nav");
    const collapsed = management.classList.toggle("is-collapsed");
    toggle.setAttribute("aria-expanded", String(!collapsed));
    toggle.querySelector("span").textContent = collapsed ? "展开" : "收起";
  });
}

function renderLinks(items, activeRoute) {
  return items
    .map(([route, label]) => `<a class="${route === activeRoute ? "active" : ""}" href="#/${route}">${label}</a>`)
    .join("");
}
