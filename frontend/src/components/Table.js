export function table(headers, rows) {
  return `
    <div class="table-wrap">
      <table>
        <thead><tr>${headers.map((header) => `<th>${header}</th>`).join("")}</tr></thead>
        <tbody>
          ${rows.length ? rows.join("") : `<tr><td colspan="${headers.length}" class="muted">暂无数据</td></tr>`}
        </tbody>
      </table>
    </div>
  `;
}

