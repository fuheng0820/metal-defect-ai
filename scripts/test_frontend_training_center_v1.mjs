import assert from "node:assert/strict";
import fs from "node:fs";

const adapters = await import("../frontend/src/adapters/trainingCenter.js");
let passed=0;
const check=(condition,message)=>{assert.ok(condition,message);passed+=1;};

const job=adapters.adaptTrainingJob({job_id:"TJ_1",name:"smoke",status:"blocked",blocked_reasons:[{code:"WORKER_OFFLINE"}],row_version:"4",current_attempt:"1",provisional:true,requested_resources:{device_type:"cuda"}});
check(job.id==="TJ_1"&&job.rowVersion===4,"Job identity and row_version are normalized");
check(job.blockedReasons[0].code==="WORKER_OFFLINE","Backend blocked reasons are preserved");
check(job.provisional&&job.resources.device_type==="cuda","Provisional and requested resource facts are preserved");

const run=adapters.adaptTrainingRun({run_id:"TR_1",job_id:"TJ_1",attempt:"2",status:"running",progress:"0.25",current_epoch:"1",total_epochs:"4",resume_from_run_id:"TR_0",environment_snapshot:{torch_version:"2"}});
check(run.attempt===2&&run.progress===0.25,"Run attempt and real progress are normalized");
check(run.resumeFromRunId==="TR_0"&&run.environment.torch_version==="2","Resume chain and safe environment snapshot are preserved");
check(adapters.adaptTrainingRun({exit_code:null,current_epoch:null,progress:null}).exitCode===null,"Missing numeric run facts are not fabricated as zero");

const checkpoint=adapters.adaptTrainingCheckpoint({checkpoint_id:"CK_1",complete:1,resumable:true,verified:false,size_bytes:"1024"});
check(checkpoint.complete&&checkpoint.resumable&&!checkpoint.verified,"Checkpoint capability flags remain distinct");
check(checkpoint.sizeBytes===1024,"Checkpoint size is numeric");
const artifact=adapters.adaptTrainingArtifact({artifact_id:"TA_1",relative_path:"runs/TR_1/checkpoints/best.pt"});
check(artifact.displayName==="best.pt","Artifact adapter exposes only a display basename");
const worker=adapters.adaptTrainingWorker({worker_id:"TW_1",status:"offline",process_instance_id:"opaque-instance",hostname_alias:"must-not-surface"});
check(worker.status==="offline"&&!Object.hasOwn(worker,"hostname"),"Worker adapter excludes hostname identity");
const version=adapters.adaptTrainableVersion({dataset_version_id:"DV_1",status:"frozen",adapter_id:"deeplabv3plus-v1",training_supported:true,manifest_sha256:"a".repeat(64)});
check(version.adapterId==="deeplabv3plus-v1"&&version.trainingSupported,"Eligible DatasetVersion uses backend adapter mapping");
const error=adapters.adaptTrainingError({status:409,code:"TRAINING_JOB_VERSION_CONFLICT",data:{details:{server_row_version:5}}});
check(error.status===409&&error.details.length===1&&error.suggestion.includes("服务器"),"409 conflict keeps structured detail and remediation");

const page=fs.readFileSync(new URL("../frontend/src/pages/Training/index.js",import.meta.url),"utf8");
const client=fs.readFileSync(new URL("../frontend/src/api/client.js",import.meta.url),"utf8");
const main=fs.readFileSync(new URL("../frontend/src/main.js",import.meta.url),"utf8");
const layout=fs.readFileSync(new URL("../frontend/src/components/Layout.js",import.meta.url),"utf8");
const styles=fs.readFileSync(new URL("../frontend/src/styles.css",import.meta.url),"utf8");

for(const token of ["renderHome","renderJob","renderRun","renderWorkers","training-create-form","confirm_draft","confirm_submit","expected_row_version","expected_job_row_version","after_sequence","after_cursor","verifyTrainingCheckpoint","retryTrainingRun","resumeTrainingRun","cancelTrainingRun","document.hidden","AbortController","TERMINAL"]){
  check(page.includes(token),`Training Center page contains ${token}`);
}
for(const method of ["listTrainingJobs","createTrainingJob","submitTrainingJob","listTrainingRuns","getTrainingEvents","getTrainingLogsTail","getTrainingArtifacts","getTrainingCheckpoints","listTrainingWorkers","getTrainingResourceSummary","listTrainingAdapters","listTrainableDatasetVersions"]){
  check(client.includes(method),`API client contains ${method}`);
}
for(const route of ["Training","TrainingJobs","training-jobs","TrainingRuns","training-runs","TrainingWorkers","training-workers"]){
  check(main.includes(route),`Route ${route} is registered`);
}
check(layout.includes('["Training", "训练中心"]'),"Navigation exposes Training Center");
check(styles.includes(".training-log-view")&&styles.includes("height:340px")&&styles.includes("max-width:1280px"),"Logs are bounded and layout is responsive at 1280px");
check(!/Math\.random|window\.(prompt|confirm|alert)/.test(page),"Training UI contains no mock randomness or blocking dialogs");
check(!/activateModel|createModelCandidate|createRelease|publishModel/.test(page),"Training UI does not publish or activate models");
check(!/input[^>]+name=["'](?:path|command|shell|environment)/i.test(page),"Training forms do not accept paths, commands, shells, or environment variables");

console.log(`FRONTEND TRAINING CENTER V1 CHECK PASSED (${passed} checks)`);
