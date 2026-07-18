export function fmt(value, digits = 2) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "N/A";
  return number.toFixed(digits);
}

export function percent(value) {
  const number = Number(value);
  if (!Number.isFinite(number)) return "N/A";
  return `${(number * 100).toFixed(2)}%`;
}

export function riskBadge(level) {
  const candidate = String(level || "low").toLowerCase();
  const normalized = ["low", "medium", "high", "review_required"].includes(candidate) ? candidate : "low";
  return `<span class="badge ${normalized}">${normalized}</span>`;
}

export function mockBadge(isMock) {
  return isMock ? `<span class="badge mock">mock</span>` : "";
}
