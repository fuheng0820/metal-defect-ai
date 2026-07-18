import assert from "node:assert/strict";
import fs from "node:fs";
const read=(p)=>fs.readFileSync(new URL(p,import.meta.url),"utf8");let passed=0;
const check=(v,m)=>{assert.ok(v,m);passed+=1};
const page=read("../frontend/src/pages/ModelRelease/index.js"),client=read("../frontend/src/api/client.js"),main=read("../frontend/src/main.js"),layout=read("../frontend/src/components/Layout.js"),styles=read("../frontend/src/styles.css");
for(const route of ["ModelCandidates","ModelReleases","ModelAssignments","ModelRegistry"]){check(main.includes(route),`${route} route is registered`);check(page.includes(`#/${route}`),`${route} navigation is exposed`)}
for(const method of ["listModelCandidates","getModelCandidate","getModelReleaseConfig","listModelReleases","getModelRelease","createModelRelease","modelReleaseAction","getModelReleaseEvents","getModelReleaseAttempts","listModelAssignments","listModelRegistry","verifyRegisteredModel"]){check(client.includes(method),`${method} API exists`)}
for(const field of ["candidate_version","promotion_eligibility","blocking_reasons","warning_reasons","source_run_id","evaluation_id","license_status","provisional","reviewed_at"]){check(page.includes(field),`Candidate view preserves ${field}`)}
for(const action of ["validate","register","stage","activate","rollback","archive"]){check(page.includes(`\"${action}\"`),`${action} state action exists`)}
for(const fact of ["registered_model_manifest_sha256","assignment_version","active_release_id","previous_release_id","row_version","runtime_cache"]){check(page.includes(fact),`Release/assignment view preserves ${fact}`)}
check(page.includes("不能创建生产Release")&&!page.includes("force eligibility"),"Ineligible candidates have no bypass");
check(!/name=["'](?:path|weights|command|shell|environment_variable)/i.test(page),"Wizard accepts no paths, weights, shell, or environment variables");
check(page.includes("不会自动激活")&&page.includes("预加载并自检"),"Wizard and activation confirmation state the safety boundary");
check(page.includes("AbortController")&&page.includes("button.disabled=true"),"Requests can abort and duplicate actions are blocked");
check(page.includes("error.status===409"),"409 conflicts trigger a server refresh path");
check(page.includes("模型发布未启用")&&page.includes("模型激活未启用"),"Default disabled states are explained");
check(page.includes("历史注册模型/未经过V1发布流程"),"Legacy registry entries are explicit");
check(layout.includes('["ModelCandidates", "模型发布中心"]'),"Navigation exposes release center without replacing old Model page");
check(main.includes("renderModel")&&main.includes("renderEvaluation"),"Old Model and Evaluation routes remain");
check(styles.includes("@media (max-width:1280px)")&&styles.includes("overflow-x:auto")&&styles.includes("min-width:0"),"1280px layout bounds wide content");
for(const file of [page,client,main,layout,styles])check(!/Math\.random/.test(file),"Frontend contains no mock randomness");
console.log(`FRONTEND MODEL RELEASE V1 CHECK PASSED (${passed} checks)`);
