import { api, assetUrl } from "../../api/client.js";
import { mockBadge, riskBadge } from "../../utils/format.js";
import { escapeHtml } from "../../utils/html.js";

const PAGE_SIZE = 20;

export async function renderRecords(root, context = {}) {
  const models = (await api.get("/api/models")).filter((model) => ["detection", "object_detection"].includes(model.task_type));
  const state = {
    filters: {
      keyword: "",
      risk_level: "",
      model_id: "",
      date_from: "",
      date_to: "",
      include_legacy: context.query?.get("include_legacy") === "true",
    },
    page: 1,
    result: { items: [], total: 0, page: 1, page_size: PAGE_SIZE, filters: {} },
    selectedIds: new Set(),
  };

  root.innerHTML = `
    <section class="panel">
      <div class="section-heading">
        <div>
          <h2>识别记录</h2>
          <p class="muted">默认隐藏归档历史。永久删除会同步删除原图、结果图、mask、热力图和 HTML 报告。</p>
        </div>
        <button id="archive-legacy" class="secondary" type="button">归档历史记录</button>
      </div>
      <form id="record-filters" class="filter-grid">
        <input id="filter-keyword" type="search" placeholder="搜索记录、批次、图片或缺陷" />
        <select id="filter-risk"><option value="">全部风险</option><option value="high">高风险</option><option value="medium">中风险</option><option value="low">低风险</option><option value="review_required">待人工复检</option></select>
        <select id="filter-model"><option value="">全部模型</option>${models.map((model) => `<option value="${escapeHtml(model.id)}">${escapeHtml(model.name)}</option>`).join("")}</select>
        <input id="filter-date-from" type="date" aria-label="开始日期" />
        <input id="filter-date-to" type="date" aria-label="结束日期" />
        <label class="inline-check"><input id="filter-legacy" type="checkbox" ${state.filters.include_legacy ? "checked" : ""} /> 显示归档</label>
        <div class="toolbar filter-actions"><button type="submit">查询</button><button id="reset-filters" class="secondary" type="button">重置</button></div>
      </form>
      <div class="toolbar record-actions">
        <span id="record-count" class="muted"></span>
        <button id="delete-selected" class="danger" type="button" disabled>删除选中</button>
        <button id="purge-filtered" class="danger-outline" type="button" disabled>清空筛选结果</button>
      </div>
      <div id="record-feedback" aria-live="polite"></div>
      <div id="record-table"></div>
      <div id="record-pagination" class="pagination"></div>
    </section>
    <div id="record-confirm-modal"></div>
  `;

  root.querySelector("#record-filters").addEventListener("submit", async (event) => {
    event.preventDefault();
    state.filters = readFilters(root);
    state.page = 1;
    state.selectedIds.clear();
    await loadRecords(root, state);
  });
  root.querySelector("#reset-filters").addEventListener("click", async () => {
    root.querySelector("#record-filters").reset();
    root.querySelector("#filter-legacy").checked = false;
    state.filters = { keyword: "", risk_level: "", model_id: "", date_from: "", date_to: "", include_legacy: false };
    state.page = 1;
    state.selectedIds.clear();
    await loadRecords(root, state);
  });
  root.querySelector("#archive-legacy").addEventListener("click", async () => {
    const preview = await api.post("/api/records/archive-legacy", { dry_run: true });
    if (!preview.candidate_count) {
      setFeedback(root, "success", "没有需要归档的历史记录。");
      return;
    }
    showArchiveConfirmation(root, preview, async () => {
      const result = await api.post("/api/records/archive-legacy", { dry_run: false });
      setFeedback(root, "success", `已归档 ${result.archived_count} 条历史记录，未删除任何图片或报告。`);
      state.selectedIds.clear();
      await loadRecords(root, state);
    });
  });
  root.querySelector("#delete-selected").addEventListener("click", () => {
    const recordIds = [...state.selectedIds];
    if (!recordIds.length) return;
    showDeleteConfirmation(root, recordIds.length, async () => {
      const result = await api.post("/api/records/delete", { record_ids: recordIds });
      setFeedback(root, result.failed_records?.length ? "warning" : "success", deleteMessage(result));
      state.selectedIds.clear();
      await loadRecords(root, state);
    });
  });
  root.querySelector("#purge-filtered").addEventListener("click", () => {
    if (!state.result.total) return;
    showDeleteConfirmation(root, state.result.total, async () => {
      const result = await api.post("/api/records/purge", {
        filters: state.filters,
        expected_count: state.result.total,
        confirm: true,
      });
      setFeedback(root, result.failed_records?.length ? "warning" : "success", deleteMessage(result));
      state.selectedIds.clear();
      state.page = 1;
      await loadRecords(root, state);
    });
  });

  await loadRecords(root, state);
}

async function loadRecords(root, state) {
  const params = new URLSearchParams({
    ...state.filters,
    include_legacy: String(Boolean(state.filters.include_legacy)),
    page: String(state.page),
    page_size: String(PAGE_SIZE),
  });
  root.querySelector("#record-table").innerHTML = '<p class="muted">正在加载识别记录...</p>';
  try {
    state.result = await api.get(`/api/records/search?${params.toString()}`);
    const maxPage = Math.max(1, Math.ceil(state.result.total / state.result.page_size));
    if (state.page > maxPage) {
      state.page = maxPage;
      return loadRecords(root, state);
    }
    renderRecordList(root, state);
  } catch (error) {
    root.querySelector("#record-table").innerHTML = `<p class="error">${escapeHtml(error.message)}</p>`;
  }
}

function renderRecordList(root, state) {
  const items = state.result.items || [];
  state.selectedIds = new Set([...state.selectedIds].filter((recordId) => items.some((item) => item.record_id === recordId)));
  root.querySelector("#record-count").textContent = `共 ${state.result.total} 条，当前第 ${state.result.page} 页`;
  const deleteSelected = root.querySelector("#delete-selected");
  const purgeFiltered = root.querySelector("#purge-filtered");
  deleteSelected.disabled = !state.selectedIds.size;
  purgeFiltered.disabled = !state.result.total;
  purgeFiltered.textContent = hasActiveFilters(state.filters) ? `清空筛选结果 (${state.result.total})` : `清空当前列表 (${state.result.total})`;

  const rows = items.map((record) => `<tr class="${record.record_status === "legacy" ? "legacy-row" : ""}">
    <td><input type="checkbox" data-select-record="${escapeHtml(record.record_id)}" ${state.selectedIds.has(record.record_id) ? "checked" : ""} aria-label="选择 ${escapeHtml(record.record_id)}" /></td>
    <td>${escapeHtml(record.record_id)} ${mockBadge(record.is_mock)} ${statusBadge(record.record_status)}</td>
    <td>${escapeHtml(record.image_name)}</td>
    <td>${escapeHtml(record.defect_type || "none")}</td>
    <td>${riskBadge(record.risk_level)}</td>
    <td>${escapeHtml(record.model_name)}</td>
    <td>${batchLink(record)}</td>
    <td>${escapeHtml(record.created_at)}</td>
    <td class="row-actions"><a class="text-link assistant-entry-link" href="#/Assistant?record_id=${encodeURIComponent(record.record_id)}">AI分析</a><a class="text-link" href="${escapeHtml(assetUrl(record.report_url))}" target="_blank" rel="noreferrer">报告</a><button class="secondary compact" type="button" data-hard-case="${escapeHtml(record.record_id)}">回流</button><button class="danger-outline" type="button" data-delete-record="${escapeHtml(record.record_id)}">删除</button></td>
  </tr>`).join("");
  root.querySelector("#record-table").innerHTML = `<div class="table-wrap"><table>
    <thead><tr><th><input id="select-page-records" type="checkbox" aria-label="选择当前页" ${items.length && items.every((item) => state.selectedIds.has(item.record_id)) ? "checked" : ""} /></th><th>记录编号</th><th>图片</th><th>缺陷</th><th>风险</th><th>模型</th><th>批次</th><th>检测时间</th><th>操作</th></tr></thead>
    <tbody>${rows || '<tr><td colspan="9" class="muted">暂无符合条件的识别记录。</td></tr>'}</tbody>
  </table></div>`;
  root.querySelector("#record-pagination").innerHTML = renderPagination(state.result);

  const selectAll = root.querySelector("#select-page-records");
  if (selectAll) {
    selectAll.addEventListener("change", () => {
      items.forEach((item) => (selectAll.checked ? state.selectedIds.add(item.record_id) : state.selectedIds.delete(item.record_id)));
      renderRecordList(root, state);
    });
  }
  root.querySelectorAll("input[data-select-record]").forEach((checkbox) => {
    checkbox.addEventListener("change", () => {
      const recordId = checkbox.dataset.selectRecord;
      if (checkbox.checked) state.selectedIds.add(recordId);
      else state.selectedIds.delete(recordId);
      deleteSelected.disabled = !state.selectedIds.size;
    });
  });
  root.querySelectorAll("button[data-delete-record]").forEach((button) => {
    button.addEventListener("click", () => {
      const recordId = button.dataset.deleteRecord;
      showDeleteConfirmation(root, 1, async () => {
        await api.delete(`/api/records/${encodeURIComponent(recordId)}`);
        setFeedback(root, "success", "识别记录已永久删除。");
        state.selectedIds.delete(recordId);
        await loadRecords(root, state);
      });
    });
  });
  root.querySelectorAll("button[data-hard-case]").forEach((button) => {
    button.addEventListener("click", () => {
      showHardCaseModal(root, button.dataset.hardCase, async (payload) => {
        const result = await api.post("/api/records/hard-cases", payload);
        setFeedback(root, "success", `已回流 hard case：${result.case_type} / ${result.record_id}`);
      });
    });
  });
  root.querySelectorAll("button[data-page]").forEach((button) => {
    button.addEventListener("click", async () => {
      state.page = Number(button.dataset.page);
      state.selectedIds.clear();
      await loadRecords(root, state);
    });
  });
}

function batchLink(record) {
  if (!record.batch_id) return "单图";
  const suffix = record.record_status === "legacy" ? "?include_legacy=true" : "";
  return `<a class="text-link" href="#/Batch/${encodeURIComponent(record.batch_id)}${suffix}">${escapeHtml(record.batch_id)}</a>`;
}

function statusBadge(status) {
  if (status !== "legacy") return "";
  return `<span class="badge legacy">legacy</span>`;
}

function renderPagination(result) {
  const totalPages = Math.max(1, Math.ceil(result.total / result.page_size));
  return `<button class="secondary" type="button" data-page="${result.page - 1}" ${result.page <= 1 ? "disabled" : ""}>上一页</button>
    <span>第 ${result.page} / ${totalPages} 页</span>
    <button class="secondary" type="button" data-page="${result.page + 1}" ${result.page >= totalPages ? "disabled" : ""}>下一页</button>`;
}

function readFilters(root) {
  return {
    keyword: root.querySelector("#filter-keyword").value.trim(),
    risk_level: root.querySelector("#filter-risk").value,
    model_id: root.querySelector("#filter-model").value,
    date_from: root.querySelector("#filter-date-from").value,
    date_to: root.querySelector("#filter-date-to").value,
    include_legacy: root.querySelector("#filter-legacy").checked,
  };
}

function hasActiveFilters(filters) {
  return Object.entries(filters).some(([key, value]) => key !== "include_legacy" && Boolean(value));
}

function showArchiveConfirmation(root, preview, onConfirm) {
  const modalRoot = root.querySelector("#record-confirm-modal");
  modalRoot.innerHTML = `<div class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="archive-modal-title">
    <div class="modal">
      <h2 id="archive-modal-title">归档历史记录</h2>
      <p>将 ${preview.candidate_count} 条 mock、旧模型或旧占位模式记录标记为 legacy。不会删除数据库记录、图片、结果图或报告。</p>
      <div class="toolbar modal-actions"><button id="confirm-archive" type="button">确认归档</button><button id="cancel-archive" class="secondary" type="button">取消</button></div>
    </div>
  </div>`;
  modalRoot.querySelector("#cancel-archive").addEventListener("click", () => { modalRoot.innerHTML = ""; });
  modalRoot.querySelector("#confirm-archive").addEventListener("click", async () => {
    const confirmButton = modalRoot.querySelector("#confirm-archive");
    confirmButton.disabled = true;
    confirmButton.textContent = "归档中...";
    try {
      await onConfirm();
      modalRoot.innerHTML = "";
    } catch (error) {
      confirmButton.disabled = false;
      confirmButton.textContent = "确认归档";
      modalRoot.querySelector(".modal p").innerHTML = `<span class="error">${escapeHtml(error.message)}</span>`;
    }
  });
}

function showDeleteConfirmation(root, count, onConfirm) {
  const modalRoot = root.querySelector("#record-confirm-modal");
  modalRoot.innerHTML = `<div class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="delete-modal-title">
    <div class="modal">
      <h2 id="delete-modal-title">永久删除识别记录</h2>
      <p>将永久删除 ${count} 条识别记录及关联原图、结果图、mask、热力图和 HTML 报告。此操作不可恢复。</p>
      <div class="toolbar modal-actions"><button id="confirm-delete" class="danger" type="button">永久删除</button><button id="cancel-delete" class="secondary" type="button">取消</button></div>
    </div>
  </div>`;
  modalRoot.querySelector("#cancel-delete").addEventListener("click", () => { modalRoot.innerHTML = ""; });
  modalRoot.querySelector("#confirm-delete").addEventListener("click", async () => {
    const confirmButton = modalRoot.querySelector("#confirm-delete");
    confirmButton.disabled = true;
    confirmButton.textContent = "删除中...";
    try {
      await onConfirm();
      modalRoot.innerHTML = "";
    } catch (error) {
      confirmButton.disabled = false;
      confirmButton.textContent = "永久删除";
      modalRoot.querySelector(".modal p").innerHTML = `<span class="error">${escapeHtml(error.message)}</span>`;
    }
  });
}

function showHardCaseModal(root, recordId, onConfirm) {
  const modalRoot = root.querySelector("#record-confirm-modal");
  modalRoot.innerHTML = `<div class="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="hard-case-modal-title">
    <div class="modal">
      <h2 id="hard-case-modal-title">回流 hard case</h2>
      <p class="muted">将该记录的原图、结果图、mask、热力图和报告复制到 hard cases 目录，用于后续数据集迭代。</p>
      <div class="modal-form">
        <label>问题类型
          <select id="hard-case-type">
            <option value="false_positive">误检 false_positive</option>
            <option value="false_negative">漏检 false_negative</option>
            <option value="class_confusion">类别混淆 class_confusion</option>
            <option value="bad_mask">分割不准 bad_mask</option>
          </select>
        </label>
        <label>人工修正类别
          <input id="hard-case-corrected-class" type="text" placeholder="例如 oil_spot，未知可留空" />
        </label>
        <label>备注
          <textarea id="hard-case-note" rows="4" placeholder="说明误检、漏检或需要复核的位置"></textarea>
        </label>
      </div>
      <div class="toolbar modal-actions"><button id="confirm-hard-case" type="button">确认回流</button><button id="cancel-hard-case" class="secondary" type="button">取消</button></div>
    </div>
  </div>`;
  modalRoot.querySelector("#cancel-hard-case").addEventListener("click", () => { modalRoot.innerHTML = ""; });
  modalRoot.querySelector("#confirm-hard-case").addEventListener("click", async () => {
    const confirmButton = modalRoot.querySelector("#confirm-hard-case");
    confirmButton.disabled = true;
    confirmButton.textContent = "回流中...";
    try {
      await onConfirm({
        record_id: recordId,
        case_type: modalRoot.querySelector("#hard-case-type").value,
        corrected_class: modalRoot.querySelector("#hard-case-corrected-class").value.trim(),
        note: modalRoot.querySelector("#hard-case-note").value.trim(),
      });
      modalRoot.innerHTML = "";
    } catch (error) {
      confirmButton.disabled = false;
      confirmButton.textContent = "确认回流";
      modalRoot.querySelector(".modal p").innerHTML = `<span class="error">${escapeHtml(error.message)}</span>`;
    }
  });
}

function setFeedback(root, type, message) {
  root.querySelector("#record-feedback").innerHTML = `<p class="${type === "success" ? "success-message" : "warning"}">${escapeHtml(message)}</p>`;
}

function deleteMessage(result) {
  const failedCount = result.failed_records?.length || 0;
  return failedCount ? `已删除 ${result.deleted_count} 条；${failedCount} 条未能删除。` : `已永久删除 ${result.deleted_count} 条识别记录。`;
}
