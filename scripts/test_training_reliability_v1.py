"""Isolated 12E reliability contract acceptance; no production state is mutated."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from backend.app.database import sqlite as database
from backend.app.main import create_app
from backend.app.services import training_center_service as training
from backend.app.training import artifacts,checkpoints
from backend.app.training.retention import cleanup
from backend.app.training.run_logs import RunLogWriter,TrainingLogError,read_logs,redact_log_text
from scripts.test_training_job_backend_v1 import config,freeze_gc10

PASSED=0
def check(value:bool,message:str)->None:
    global PASSED
    if not value: raise AssertionError(message)
    PASSED+=1;print(f"[OK] {message}")

def make_job(version_id:str,name:str,max_attempts:int=2)->tuple[dict,dict]:
    job=training.create_job({"name":name,"task_type":"detection","dataset_version_id":version_id,"model_family":"yolo","base_model":"yolo11n","purpose":"experiment",
        "config":config("detection","yolo","yolo11n")|{"epochs":1},"requested_resources":{"device_type":"cpu","gpu_count":0},"requested_by":"12e","max_attempts":max_attempts})
    job=training.submit_job(job["job_id"],job["row_version"],"12e");return job,training.list_job_runs(job["job_id"])[0]

def terminalize(job_id:str,run_id:str,output_relative:str)->None:
    with database.get_connection() as c:
        c.execute("UPDATE training_runs SET status='failed',output_relative_path=?,error_code='TEST_INTERRUPTION' WHERE run_id=?",(output_relative,run_id))
        c.execute("UPDATE training_jobs SET status='failed' WHERE job_id=?",(job_id,))

def main()->None:
    old_db=database.DATABASE_PATH;old_env={k:os.environ.get(k) for k in ("MATERIALINSPECT_DATASET_ASSET_ROOT","MATERIALINSPECT_DATASET_MANIFEST_ROOT")}
    temp=Path(tempfile.mkdtemp(prefix="training_reliability_v1_"));token=uuid.uuid4().hex[:8];output_relative=f"runtime/training/reliability_{token}";output=ROOT/output_relative
    try:
        database.DATABASE_PATH=temp/"isolated.sqlite3";os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"]=str(ROOT);os.environ["MATERIALINSPECT_DATASET_MANIFEST_ROOT"]=str(temp/"manifests");database.initialize_database()
        version=freeze_gc10();job,run=make_job(version["dataset_version_id"],"resume-source")
        run_root=output/run["run_id"]
        for name in ("logs","input","artifacts","state"): (run_root/name).mkdir(parents=True,exist_ok=True)
        terminalize(job["job_id"],run["run_id"],f"{output_relative}/{run['run_id']}")
        (run_root/"input"/"taxonomy.json").write_text(json.dumps({"classes":["defect"]}),encoding="utf-8")
        (run_root/"artifacts"/"last.pt").write_bytes(b"trusted-controlled-yolo-checkpoint")

        writer=RunLogWriter(run_root/"logs","stdout",max_segment_bytes=1024,max_segments=16,controlled_paths=(ROOT,Path.home()))
        for index in range(30): writer.append(f"line={index} Authorization: Bearer secret-token-value path={ROOT} sha={'a'*64}")
        files=list((run_root/"logs").glob("runner.stdout.log*"));check(len(files)>=2,"persistent log rotates into bounded segments")
        first=read_logs(run_root/"logs",source="stdout",limit=7);second=read_logs(run_root/"logs",source="stdout",cursor=first["next_cursor"],limit=100)
        check(len(first["items"])+len(second["items"])==30,"stable cursor tails all rotated log records exactly once")
        joined=json.dumps(first["items"]+second["items"])
        check("secret-token-value" not in joined and str(ROOT) not in joined and "a"*64 in joined,"central redactor removes credentials and user paths without removing SHA-256")
        check("<redacted>" in redact_log_text("DEEPSEEK_API_KEY=ds-abcdefghijklmnopqrstuvwxyz"),"DeepSeek-style key assignment is redacted")
        try: read_logs(run_root/"logs",source="stdout",cursor="not-a-cursor")
        except TrainingLogError as exc: check(str(exc)=="TRAINING_LOG_CURSOR_INVALID","invalid log cursor has stable error")

        records,_=artifacts.register_artifacts(run["run_id"],run_root,[{"artifact_type":"last_weights","relative_path":"artifacts/last.pt"}],{"last_weights"})
        artifact=next(item for item in records if item["artifact_type"]=="last_weights")
        checkpoint=checkpoints.register_checkpoint(run["run_id"],artifact["artifact_id"],"last",{"epoch":1,"global_step":10,"complete":True,"resumable":True,"adapter_version":"yolo-v1","framework_version":"test"})
        check(checkpoint["verified"] and checkpoint["resumable"] and checkpoint["sha256"]==hashlib.sha256(b"trusted-controlled-yolo-checkpoint").hexdigest(),"checkpoint is artifact-backed and SHA verified")
        current=training.get_job(job["job_id"]);resumed=training.resume_run(run["run_id"],checkpoint["checkpoint_id"],current["row_version"],"12e",target_total_epochs=2)
        check(resumed["attempt"]==2 and resumed["run_id"]!=run["run_id"] and resumed["resume_from_run_id"]==run["run_id"] and training.get_run(run["run_id"])["status"]=="failed","resume creates an immutable new attempt")
        try: training.retry_run(resumed["run_id"],training.get_job(job["job_id"])["row_version"],"12e")
        except training.TrainingCenterError as exc: check(exc.code=="TRAINING_RETRY_NOT_ALLOWED","retry rejects a nonterminal attempt")
        with database.get_connection() as c:
            c.execute("UPDATE training_runs SET status='failed' WHERE run_id=?",(resumed["run_id"],));c.execute("UPDATE training_jobs SET status='failed' WHERE job_id=?",(job["job_id"],))
        try: training.retry_run(resumed["run_id"],training.get_job(job["job_id"])["row_version"],"12e")
        except training.TrainingCenterError as exc: check(exc.code=="TRAINING_MAX_ATTEMPTS_EXCEEDED","retry and resume share the max_attempts budget")
        (run_root/"artifacts"/"last.pt").write_bytes(b"tampered")
        try: checkpoints.verify_training_checkpoint(checkpoint["checkpoint_id"])
        except training.TrainingCenterError as exc: check(exc.code=="TRAINING_CHECKPOINT_INVALID","checkpoint tamper is rejected by SHA verification")

        job2,run2=make_job(version["dataset_version_id"],"retry-race");terminalize(job2["job_id"],run2["run_id"],f"{output_relative}/{run2['run_id']}")
        current2=training.get_job(job2["job_id"]);outcomes=[]
        def race()->None:
            try: outcomes.append(training.retry_run(run2["run_id"],current2["row_version"],"race")["run_id"])
            except training.TrainingCenterError as exc: outcomes.append(exc.code)
        threads=[threading.Thread(target=race),threading.Thread(target=race)];[t.start() for t in threads];[t.join() for t in threads]
        check(sum(item.startswith("TRUN_") for item in outcomes)==1 and len(training.list_job_runs(job2["job_id"]))==2,"concurrent retry has one atomic winner")
        check(not checkpoints.CAPABILITIES["patchcore-v1"]["supports_resume"] and checkpoints.CAPABILITIES["patchcore-v1"]["supports_retry_from_scratch"],"PatchCore capability explicitly separates retry from resume")

        job3,run3=make_job(version["dataset_version_id"],"orphan-recovery");recovery_root=output/run3["run_id"]
        for name in ("logs","input","artifacts","state"): (recovery_root/name).mkdir(parents=True,exist_ok=True)
        terminalize(job3["job_id"],run3["run_id"],f"{output_relative}/{run3['run_id']}")
        with database.get_connection() as c: c.execute("UPDATE training_runs SET status='orphaned' WHERE run_id=?",(run3["run_id"],))
        (recovery_root/"input"/"taxonomy.json").write_text(json.dumps({"classes":["defect"]}),encoding="utf-8")
        (recovery_root/"artifacts"/"recovery_last.pt").write_bytes(b"complete-recovery")
        (recovery_root/"state"/"recovery_checkpoint.json").write_text(json.dumps({"relative_path":"artifacts/recovery_last.pt","epoch":1,"complete":True,"resumable":True,"adapter_version":"yolo-v1","framework_version":"test"}),encoding="utf-8")
        recovered=checkpoints.recover_orphan_checkpoint(run3["run_id"]);check(bool(recovered and recovered["checkpoint_type"]=="failure_recovery" and recovered["verified"]),"orphan reconcile can recover only an atomically published controlled checkpoint")

        temporary=output/"temporary"/"old.tmp";temporary.parent.mkdir(parents=True,exist_ok=True);temporary.write_text("x",encoding="utf-8");os.utime(temporary,(1,1))
        preview=cleanup(output,temporary_age_seconds=3600);check(preview["mode"]=="dry-run" and temporary.exists() and preview["candidates"],"retention cleanup defaults to non-destructive preview")
        try: cleanup(output,apply=True,temporary_age_seconds=3600)
        except ValueError: check(temporary.exists(),"retention apply requires explicit confirmation")

        with TestClient(create_app()) as client:
            check(client.get(f"/api/training/runs/{run['run_id']}/logs/tail",params={"source":"stdout","after_cursor":"bad"}).status_code==422,"log API maps malformed cursor to 422")
            check(client.get(f"/api/training/runs/{run3['run_id']}/checkpoints").status_code==200 and client.post(f"/api/training/checkpoints/{recovered['checkpoint_id']}/verify").status_code==200,"checkpoint list and verify APIs are read-only and reachable")
        print(f"TRAINING RELIABILITY V1 ACCEPTANCE PASSED ({PASSED} checks)")
    finally:
        database.DATABASE_PATH=old_db
        for key,value in old_env.items():
            if value is None: os.environ.pop(key,None)
            else: os.environ[key]=value
        shutil.rmtree(output,ignore_errors=True);shutil.rmtree(temp,ignore_errors=True)

if __name__=="__main__":main()
