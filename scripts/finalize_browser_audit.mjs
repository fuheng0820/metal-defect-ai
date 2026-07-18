import fs from "node:fs";
import path from "node:path";
import { unzipSync, zipSync, strToU8 } from "fflate";
import { writeAuditSummary } from "./browser_audit_report.mjs";

const rootDirectory = process.cwd();
const testResultsDirectory = path.join(rootDirectory, "test-results");
const reportDirectory = path.join(rootDirectory, "playwright-report");

function walkFiles(directory) {
  if (!fs.existsSync(directory)) return [];
  return fs.readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const target = path.join(directory, entry.name);
    return entry.isDirectory() ? walkFiles(target) : [target];
  });
}

function replacementBytes(length) {
  const marker = Buffer.from("[REDACTED]", "utf8");
  const output = Buffer.alloc(length, 0x2a);
  marker.copy(output, 0, 0, Math.min(marker.length, output.length));
  return output;
}

function redactBytes(bytes, sensitiveValues) {
  const output = Buffer.from(bytes);
  for (const value of sensitiveValues) {
    const needle = Buffer.from(value, "utf8");
    if (!needle.length) continue;
    let offset = 0;
    while ((offset = output.indexOf(needle, offset)) !== -1) {
      replacementBytes(needle.length).copy(output, offset);
      offset += needle.length;
    }
  }
  return new Uint8Array(output);
}

function sanitizeTrace(tracePath, sensitiveValues) {
  const entries = unzipSync(new Uint8Array(fs.readFileSync(tracePath)));
  for (const [name, bytes] of Object.entries(entries)) {
    entries[name] = redactBytes(bytes, sensitiveValues);
  }
  fs.writeFileSync(tracePath, Buffer.from(zipSync(entries, { level: 6 })));
}

const password = process.env.MATERIALINSPECT_PREVIEW_PASSWORD || "";
const user = process.env.MATERIALINSPECT_PREVIEW_USER || "";
const authorizationToken =
  user && password ? Buffer.from(`${user}:${password}`, "utf8").toString("base64") : "";
const sensitiveValues = [password, authorizationToken, `Basic ${authorizationToken}`].filter(Boolean);

const traceArchives = [testResultsDirectory, reportDirectory]
  .flatMap(walkFiles)
  .filter((filePath) => filePath.toLowerCase().endsWith(".zip"));

for (const traceArchive of traceArchives) {
  sanitizeTrace(traceArchive, sensitiveValues);
}

const rootTrace = path.join(rootDirectory, "trace.zip");
const testTrace = traceArchives.find((filePath) => filePath.startsWith(testResultsDirectory));
if (testTrace) {
  fs.copyFileSync(testTrace, rootTrace);
} else {
  fs.writeFileSync(
    rootTrace,
    Buffer.from(zipSync({ "trace-unavailable.txt": strToU8("Playwright trace was not produced.\n") })),
  );
}

const summaryPath = path.join(rootDirectory, "audit-summary.json");
if (!fs.existsSync(summaryPath)) {
  writeAuditSummary({
    generatedAt: new Date().toISOString(),
    targetUrl: process.env.MATERIALINSPECT_PREVIEW_URL || null,
    navigationSource: "frontend/src/components/Layout.js",
    pages: [],
    issues: [
      {
        category: "audit-infrastructure-failure",
        route: null,
        message: "The Playwright process exited before it could write an audit summary.",
      },
    ],
    totals: { pagesExpected: 0, pagesAudited: 0, issues: 1 },
    passed: false,
  });
}

console.log(`Finalized ${traceArchives.length} Playwright trace archive(s); secret values were redacted.`);
