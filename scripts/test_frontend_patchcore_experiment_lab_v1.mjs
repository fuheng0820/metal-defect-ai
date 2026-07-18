import fs from "node:fs";

const files = {
  page: fs.readFileSync("frontend/src/pages/PatchCoreExperiments/index.js", "utf8"),
  client: fs.readFileSync("frontend/src/api/client.js", "utf8"),
  main: fs.readFileSync("frontend/src/main.js", "utf8"),
  layout: fs.readFileSync("frontend/src/components/Layout.js", "utf8"),
  styles: fs.readFileSync("frontend/src/styles.css", "utf8"),
};

function check(condition, message) {
  if (!condition) throw new Error(message);
}

check(files.main.includes("PatchCoreExperiments") && files.main.includes("PatchCoreExperimentRuns"), "experiment routes missing");
check(files.layout.includes("PatchCore实验室"), "experiment lab navigation missing");
for (const method of ["listPatchCoreExperimentalModels", "getPatchCoreExperimentalModel", "getPatchCoreExperimentEvaluation", "runPatchCoreExperiment", "listPatchCoreExperimentRuns", "getPatchCoreExperimentRun"]) {
  check(files.client.includes(method), `central API client method missing: ${method}`);
}
for (const marker of ["EXPERIMENTAL", "非生产用途", "provisional threshold", "KSDD2", "非冷轧钢目标域", "测试集仅10张", "不是异常概率", "实验结果：不可用于生产判定"]) {
  check(files.page.includes(marker), `required experiment boundary marker missing: ${marker}`);
}
for (const forbidden of ["activateModel(", "submitReview", "approveCase", "runDetection", "createCaseCandidate"]) {
  check(!files.page.includes(forbidden), `forbidden production action leaked into experiment page: ${forbidden}`);
}
check(files.page.includes("button.disabled = true"), "duplicate-run guard missing");
check(files.page.includes("AbortController"), "navigation cancellation guard missing");
check(files.styles.includes("experiment-result-watermark"), "visible experiment result watermark style missing");
console.log("FRONTEND PATCHCORE EXPERIMENT LAB V1 CHECK PASSED");
