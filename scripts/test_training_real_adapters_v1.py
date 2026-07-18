"""Destructive-to-temporary-only real YOLO/PatchCore smoke acceptance for 12D-2."""

from __future__ import annotations

import hashlib,json,os,shutil,sys,tempfile,threading,time,uuid
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from backend.app.database import sqlite as database
from backend.app.services import training_center_service as training
from backend.app.training import artifacts,control_plane
from backend.app.training.worker import execute_claim
from backend.app.evaluation.real_evaluator import evaluate as real_evaluate
from backend.app.evaluation.worker import claim_next_evaluation,execute_claim as execute_evaluation_claim
from backend.app.services import evaluation_platform_service as evaluations
from backend.app.schemas.evaluation_platform import EvaluationCreate
from scripts.test_training_job_backend_v1 import config,freeze_gc10,freeze_patchcore,make_ksdd2_manifest

def business_snapshot()->dict:
    with database.get_connection() as c:
        tables={r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        counts={name:c.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in ("models","inference_records","review_tasks","case_candidates","cases") if name in tables}
        active=[tuple(r) for r in c.execute("SELECT id,task_type FROM models WHERE is_active=1 ORDER BY id")]
    return {"counts":counts,"active":active}

def make_job(version:dict,adapter:str)->tuple[dict,dict]:
    if adapter=="yolo":
        cfg=config("detection","yolo","yolo11n")|{"epochs":1,"image_size":64,"batch_size":1,"num_workers":0,"precision":"fp32"}; task="detection";base="yolo11n"
    else:
        cfg=config("anomaly_detection","patchcore","patchcore-resnet18")|{"image_size":64,"input_size":64,"batch_size":2,"coreset_ratio":.05,"num_workers":0,"precision":"fp32"}; task="anomaly_detection";base="patchcore-resnet18"
    device="cuda"
    job=training.create_job({"name":f"real-smoke-{adapter}","task_type":task,"dataset_version_id":version["dataset_version_id"],"model_family":adapter,"base_model":base,"purpose":"experiment","config":cfg,
        "requested_resources":{"device_type":device,"gpu_count":0 if device=="cpu" else 1,"minimum_gpu_memory_mb":0 if device=="cpu" else 1024,"cpu_cores":1,"system_memory_mb":1024,"disk_space_mb":512,"max_runtime_seconds":1800},"requested_by":"12d2-smoke","priority":"urgent"})
    job=training.submit_job(job["job_id"],job["row_version"],"12d2-smoke");return job,training.list_job_runs(job["job_id"])[0]

def main()->None:
    old_db=database.DATABASE_PATH; prod_before=business_snapshot(); prod_path=Path(old_db); prod_sha_before=hashlib.sha256(prod_path.read_bytes()).hexdigest() if prod_path.is_file() else None
    temp=Path(tempfile.mkdtemp(prefix="training_real_v1_")); token=uuid.uuid4().hex[:8]; output_rel=f"runtime/training/smoke_{token}"; output=ROOT/output_rel
    old_env={k:os.environ.get(k) for k in ("MATERIALINSPECT_DATASET_ASSET_ROOT","MATERIALINSPECT_DATASET_MANIFEST_ROOT","MATERIALINSPECT_DATASET_IMPORT_ROOT")}
    summary={"schema_version":"training-and-evaluation-smoke-v1","engineering_acceptance_only":True,"runs":[],"evaluations":[]};evaluation_roots=[]
    try:
        database.DATABASE_PATH=temp/"isolated.sqlite3";os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"]=str(ROOT);os.environ["MATERIALINSPECT_DATASET_MANIFEST_ROOT"]=str(temp/"manifests");os.environ["MATERIALINSPECT_DATASET_IMPORT_ROOT"]=str(temp/"imports")
        make_ksdd2_manifest(temp/"imports");database.initialize_database();gc10=freeze_gc10();ksdd2=freeze_patchcore()
        cfg=control_plane.load_config()|{"enabled":True,"output_root":output_rel,"heartbeat_interval_seconds":2,"lease_ttl_seconds":30}
        caps=control_plane.probe_capabilities();assert caps["cuda_available"],"CUDA is required for this isolated acceptance"
        worker,process=f"WKR_{token.upper():0<16}"[:20],f"PROC_{token.upper():0<16}"[:21];control_plane.register_worker(worker,process,"12d2-smoke",caps,cfg)
        models_before=business_snapshot()["counts"]["models"]
        for adapter,version in (("yolo",gc10),("patchcore",ksdd2)):
            job,run=make_job(version,adapter);claim=control_plane.claim_next_training_run(worker,process,cfg);assert claim and claim["adapter_id"]==f"{adapter}-v1"
            execute_claim(claim,worker,process,cfg);final=training.get_run(run["run_id"]);registered=artifacts.list_artifacts(run["run_id"])
            if final["status"]!="succeeded":
                log_path=output/run["run_id"]/"logs"/"runner.log"
                raise AssertionError({"run":final,"runner_log":log_path.read_text(encoding="utf-8",errors="replace")[-4000:] if log_path.is_file() else "missing"})
            assert final["artifact_manifest_sha256"] and registered
            summary["runs"].append({"adapter":adapter,"status":final["status"],"artifact_manifest_sha256":final["artifact_manifest_sha256"],"artifact_count":len(registered),"metrics":final["metrics_summary"]})
            source_type="best_weights" if adapter=="yolo" else "memory_bank";source=next(item for item in registered if item["artifact_type"]==source_type)
            create={"source_run_id":final["run_id"],"source_artifact_id":source["artifact_id"],"evaluation_dataset_version_id":version["dataset_version_id"],"evaluation_split":"test","extensions":{"engineering_smoke_only":True}}
            if adapter=="patchcore":create.update({"threshold_dataset_version_id":version["dataset_version_id"],"threshold_split":"validation"})
            evaluation=evaluations.create_evaluation(EvaluationCreate.model_validate(create).model_dump(mode="json"));evaluation=evaluations.submit_evaluation(evaluation["evaluation_id"],evaluation["row_version"],"12g1-smoke")
            evaluation_claim=claim_next_evaluation(worker,process,30);assert evaluation_claim and evaluation_claim["adapter_id"]==f"{adapter}-v1"
            evaluated=execute_evaluation_claim(evaluation_claim,real_evaluate);evaluation_roots.append(ROOT/"runtime"/"evaluations"/evaluated["evaluation_id"])
            if evaluated["status"]!="succeeded":
                stderr=ROOT/"runtime"/"evaluations"/evaluated["evaluation_id"]/"logs"/"stderr.log"
                raise AssertionError({"evaluation":evaluated,"adapter_stderr":stderr.read_text(encoding="utf-8",errors="replace")[-5000:] if stderr.is_file() else "missing"})
            candidate=evaluations.create_candidate({"evaluation_id":evaluated["evaluation_id"],"source_artifact_id":source["artifact_id"],"candidate_version":f"real-smoke-{adapter}","purpose":"experiment","extensions":{"engineering_smoke_only":True}})
            summary["evaluations"].append({"adapter":adapter,"status":evaluated["status"],"metrics":evaluated["metrics_summary"],"failure_case_count":evaluations.list_failure_cases(evaluated["evaluation_id"])["total"],"candidate_status":candidate["status"],"promotion_eligibility":candidate["promotion_eligibility"]})
        oom_cfg=config("detection","yolo","yolo11n")|{"epochs":1,"image_size":64,"batch_size":1,"num_workers":0,"precision":"fp32"}
        oom=training.create_job({"name":"adapter-oom","task_type":"detection","dataset_version_id":gc10["dataset_version_id"],"model_family":"yolo","base_model":"yolo11n","purpose":"experiment","config":oom_cfg,
            "requested_resources":{"device_type":"cpu","gpu_count":0,"cpu_cores":1,"system_memory_mb":512,"disk_space_mb":256,"max_runtime_seconds":300},"requested_by":"12d2-smoke","priority":"urgent","extensions":{"simulate_adapter_oom":True}})
        oom=training.submit_job(oom["job_id"],oom["row_version"],"12d2-smoke");oom_run=training.list_job_runs(oom["job_id"])[0];oom_claim=control_plane.claim_next_training_run(worker,process,cfg);execute_claim(oom_claim,worker,process,cfg)
        assert training.get_run(oom_run["run_id"])["error_code"]=="GPU_OUT_OF_MEMORY" and len(training.list_job_runs(oom["job_id"]))==1
        summary["oom"]={"status":"failed_as_expected","error_code":"GPU_OUT_OF_MEMORY","automatic_retry":False}
        cancel_cfg=oom_cfg|{"epochs":100}
        cancel=training.create_job({"name":"adapter-cancel","task_type":"detection","dataset_version_id":gc10["dataset_version_id"],"model_family":"yolo","base_model":"yolo11n","purpose":"experiment","config":cancel_cfg,
            "requested_resources":{"device_type":"cpu","gpu_count":0,"cpu_cores":1,"system_memory_mb":512,"disk_space_mb":256,"max_runtime_seconds":1800},"requested_by":"12d2-smoke","priority":"urgent"})
        cancel=training.submit_job(cancel["job_id"],cancel["row_version"],"12d2-smoke");cancel_run=training.list_job_runs(cancel["job_id"])[0];cancel_claim=control_plane.claim_next_training_run(worker,process,cfg)
        execution=threading.Thread(target=execute_claim,args=(cancel_claim,worker,process,cfg));execution.start();time.sleep(1);current=training.get_job(cancel["job_id"]);training.cancel_job(current["job_id"],current["row_version"],"12d2-smoke");execution.join(timeout=15)
        assert not execution.is_alive() and training.get_run(cancel_run["run_id"])["status"]=="cancelled" and not artifacts.list_artifacts(cancel_run["run_id"])
        summary["cancel"]={"status":"cancelled","artifact_manifest_created":False}
        assert business_snapshot()["counts"]["models"]==models_before
        print(json.dumps(summary,ensure_ascii=False,indent=2))
    finally:
        database.DATABASE_PATH=old_db
        for key,value in old_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        shutil.rmtree(output,ignore_errors=True)
        for path in evaluation_roots:shutil.rmtree(path,ignore_errors=True)
        shutil.rmtree(temp,ignore_errors=True)
        prod_after=business_snapshot();prod_sha_after=hashlib.sha256(prod_path.read_bytes()).hexdigest() if prod_path.is_file() else None
        if prod_before!=prod_after:raise AssertionError("production business snapshot changed")
        # initialize_database may update the physical SQLite file; business rows are the authoritative protected snapshot.
        print(json.dumps({"production_business_snapshot_unchanged":True,"database_sha_before":prod_sha_before,"database_sha_after":prod_sha_after,"temporary_artifacts_cleaned":not output.exists()},ensure_ascii=False))

if __name__=="__main__":main()
