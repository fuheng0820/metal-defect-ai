import fs from "node:fs";
import path from "node:path";

function escapeCell(value) {
  return String(value ?? "").replaceAll("|", "\\|").replaceAll("\n", " ");
}

export function buildAuditMarkdown(summary) {
  const lines = [
    "# MaterialInspect browser audit",
    "",
    `- Generated: ${summary.generatedAt}`,
    `- Target: ${summary.targetUrl || "not configured"}`,
    `- Navigation source: ${summary.navigationSource}`,
    `- Pages audited: ${summary.totals.pagesAudited}/${summary.totals.pagesExpected}`,
    `- Issues: ${summary.totals.issues}`,
    `- Intentional navigation aborts ignored: ${summary.totals.intentionalNavigationAborts || 0}`,
    `- Result: ${summary.passed ? "PASS" : "FAIL"}`,
    "",
    "## Page results",
    "",
    "| Route | HTTP | Screenshot | Overflow | Load |",
    "| --- | ---: | --- | --- | --- |",
  ];

  for (const page of summary.pages) {
    lines.push(
      `| ${escapeCell(page.route)} | ${escapeCell(page.httpStatus ?? "n/a")} | ${escapeCell(page.screenshot)} | ${page.horizontalOverflow ? "yes" : "no"} | ${page.loaded ? "ok" : "failed"} |`,
    );
  }

  lines.push("", "## Captured issues", "");
  if (!summary.issues.length) {
    lines.push("No JavaScript, console, request, response, resource, load, or overflow issues were captured.");
  } else {
    lines.push("| Category | Route | Status | URL / message |", "| --- | --- | ---: | --- |");
    for (const issue of summary.issues) {
      lines.push(
        `| ${escapeCell(issue.category)} | ${escapeCell(issue.route || "n/a")} | ${escapeCell(issue.status ?? "n/a")} | ${escapeCell(issue.url || issue.message)} |`,
      );
    }
  }
  lines.push("");
  return `${lines.join("\n")}\n`;
}

export function writeAuditSummary(summary, rootDirectory = process.cwd()) {
  fs.writeFileSync(
    path.join(rootDirectory, "audit-summary.json"),
    `${JSON.stringify(summary, null, 2)}\n`,
    "utf8",
  );
  fs.writeFileSync(
    path.join(rootDirectory, "audit-summary.md"),
    buildAuditMarkdown(summary),
    "utf8",
  );
}
