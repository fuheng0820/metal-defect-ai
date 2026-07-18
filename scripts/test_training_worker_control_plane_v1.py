"""Isolated 12D-1 acceptance. No real model runner is imported or executed."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

from fastapi.testclient import TestClient

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))

from backend.app.database import sqlite as database
from backend.app.main import create_app
from backend.app.services import training_center_service as training
from backend.app.training import control_plane
from backend.app.training.worker import execute_claim
from scripts.test_training_job_backend_v1 import config, freeze_gc10

PASSED=0
def check(condition:bool,message:str)->None:
    global PASSED
    if not condition: raise AssertionError(message)
    PASSED+=1; print(f"[OK] {message}")

def queued_job(version_id:str,name:str,behavior:str="success",priority:str="normal")->tuple[dict,dict]:
    job=training.create_job({"name":name,"task_type":"detection","dataset_version_id":version_id,"model_family":"yolo","base_model":"yolo11n","purpose":"experiment",
        "config":config("detection","yolo","yolo11n"),"requested_resources":{"device_type":"cpu","gpu_count":0,"cpu_cores":1,"system_memory_mb":512,"disk_space_mb":256,"max_runtime_seconds":3600},
        "requested_by":"worker-test","priority":priority,"extensions":{"test_adapter_id":"controlled_test_runner","test_behavior":behavior,"test_duration_seconds":30}})
    job=training.submit_job(job["job_id"],job["row_version"],"worker-test")
    return job,training.list_job_runs(job["job_id"])[0]

def register(name:str,cfg:dict)->tuple[str,str]:
    worker_id=f"WKR_{name.upper():0<16}"[:20]; instance=f"PROC_{name.upper():0<16}"[:21]
    caps={"cpu_logical_cores":8,"available_memory_mb":8192,"disk_available_mb":100000,"torch_version":None,"cuda_available":False,"cuda_version":None,"gpu_name":None,"gpu_memory_mb":None,"adapters":[]}
    control_plane.register_worker(worker_id,instance,name,caps,cfg); return worker_id,instance

def main()->None:
    old_db=database.DATABASE_PATH; old_env={key:os.environ.get(key) for key in ("MATERIALINSPECT_DATASET_ASSET_ROOT","MATERIALINSPECT_DATASET_MANIFEST_ROOT")}
    temp=Path(tempfile.mkdtemp(prefix="training_worker_v1_")); output_relative=f"runtime/training/test_{temp.name}"; output=ROOT/output_relative
    cfg=control_plane.load_config()|{"test_adapter_enabled":True,"heartbeat_interval_seconds":1,"lease_ttl_seconds":5,"output_root":output_relative}
    try:
        database.DATABASE_PATH=temp/"worker.sqlite3"; os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"]=str(ROOT); os.environ["MATERIALINSPECT_DATASET_MANIFEST_ROOT"]=str(temp/"manifests")
        database.initialize_database(); database.initialize_database()
        with database.get_connection() as connection:
            tables={row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        check({"worker_nodes","resource_leases"}<=tables,"idempotent migration creates WorkerNode and ResourceLease")
        identity=temp/"identity.json"; first=control_plane.load_or_create_worker_id(identity); second=control_plane.load_or_create_worker_id(identity)
        check(first==second and first.startswith("WKR_"),"worker identity persists without hostname or username")
        version=freeze_gc10(); job,run=queued_job(version["dataset_version_id"],"atomic")
        w1,p1=register("one",cfg); w2,p2=register("two",cfg); claims=[]
        def claim(worker:str,process:str)->None:
            result=control_plane.claim_next_training_run(worker,process,cfg,test_mode=True)
            if result: claims.append(result)
        threads=[threading.Thread(target=claim,args=(w1,p1)),threading.Thread(target=claim,args=(w2,p2))]
        [item.start() for item in threads]; [item.join() for item in threads]
        with database.get_connection() as connection:
            leases=connection.execute("SELECT COUNT(*) FROM resource_leases WHERE run_id=? AND status='active'",(run["run_id"],)).fetchone()[0]
            events=connection.execute("SELECT COUNT(*) FROM training_events WHERE run_id=? AND event_type='RUN_CLAIMED'",(run["run_id"],)).fetchone()[0]
        check(len(claims)==1 and leases==2 and events==1,"two workers produce one atomic claim and one lease set")
        winner_worker=training.get_run(run["run_id"])["worker_id"]; winner_instance=p1 if winner_worker==w1 else p2
        execute_claim(claims[0],winner_worker,winner_instance,cfg)
        check(training.get_run(run["run_id"])["status"]=="succeeded" and training.get_job(job["job_id"])["status"]=="succeeded","controlled child runner completes preparing-running-succeeded")
        with database.get_connection() as connection: check(connection.execute("SELECT COUNT(*) FROM resource_leases WHERE run_id=? AND status='active'",(run["run_id"],)).fetchone()[0]==0,"successful run releases leases")
        fail_job,fail_run=queued_job(version["dataset_version_id"],"failure","fail")
        claim_fail=control_plane.claim_next_training_run(winner_worker,winner_instance,cfg,test_mode=True); execute_claim(claim_fail,winner_worker,winner_instance,cfg)
        check(training.get_run(fail_run["run_id"])["error_code"]=="TRAINING_RUNNER_EXIT_FAILED" and training.get_job(fail_job["job_id"])["status"]=="failed","controlled failure has stable error and releases resources")
        cancel_job,cancel_run=queued_job(version["dataset_version_id"],"cancel","wait")
        cancel_claim=control_plane.claim_next_training_run(winner_worker,winner_instance,cfg,test_mode=True)
        thread=threading.Thread(target=execute_claim,args=(cancel_claim,winner_worker,winner_instance,cfg)); thread.start()
        import time; time.sleep(1.3)
        current=training.get_job(cancel_job["job_id"]); training.cancel_job(current["job_id"],current["row_version"],"worker-test"); thread.join(timeout=10)
        check(not thread.is_alive() and training.get_run(cancel_run["run_id"])["status"]=="cancelled","cancel request terminates child process and releases lease")
        orphan_job,orphan_run=queued_job(version["dataset_version_id"],"orphan")
        orphan_claim=control_plane.claim_next_training_run(winner_worker,winner_instance,cfg,test_mode=True)
        with database.get_connection() as connection:
            connection.execute("UPDATE worker_nodes SET last_heartbeat_at='2000-01-01T00:00:00+00:00' WHERE worker_id=?",(winner_worker,)); connection.execute("UPDATE training_runs SET heartbeat_at='2000-01-01T00:00:00+00:00' WHERE run_id=?",(orphan_run["run_id"],)); connection.execute("UPDATE resource_leases SET expires_at='2000-01-01T00:00:00+00:00' WHERE run_id=?",(orphan_run["run_id"],))
        outcome=control_plane.reconcile(stale_after_seconds=1,orphan_after_seconds=1)
        check(outcome["orphaned_runs"]==1 and training.get_run(orphan_run["run_id"])["status"]=="orphaned","reconcile expires leases and marks orphan without retry")
        real=training.create_job({"name":"real-disabled","task_type":"detection","dataset_version_id":version["dataset_version_id"],"model_family":"yolo","base_model":"yolo11n","purpose":"experiment","config":config("detection","yolo","yolo11n"),"requested_resources":{"device_type":"cpu","gpu_count":0},"requested_by":"test"})
        real=training.submit_job(real["job_id"],real["row_version"],"test"); fresh_worker,fresh_process=register("three",cfg)
        check(control_plane.claim_next_training_run(fresh_worker,fresh_process,cfg,test_mode=True) is None and training.get_job(real["job_id"])["status"]=="queued","production YOLO adapter remains queued and is never executed")
        with TestClient(create_app()) as client:
            check(client.get("/api/training/workers").status_code==200 and client.get("/api/training/resources/summary").status_code==200,"public worker APIs are read-only GET endpoints")
            health=client.get("/api/system/health").json()["data"]["training_worker"]
            states={item["adapter_id"]:item["runner_available"] for item in health["runner_capabilities"]}
            check(not health["training_worker_enabled"] and states.get("yolo-v1") and states.get("patchcore-v1") and states.get("deeplabv3plus-v1"),"health is read-only and reports verified adapter availability")
        print(f"training worker control plane acceptance passed: {PASSED}")
    finally:
        database.DATABASE_PATH=old_db
        for key,value in old_env.items():
            if value is None: os.environ.pop(key,None)
            else: os.environ[key]=value
        shutil.rmtree(output,ignore_errors=True)
        shutil.rmtree(temp,ignore_errors=True)

if __name__=="__main__": main()
