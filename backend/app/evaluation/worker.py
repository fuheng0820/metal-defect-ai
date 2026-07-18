"""Independent EvaluationRun claim/execution control; never runs inside FastAPI."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime,timedelta,timezone
from typing import Any,Callable

from backend.app.database.sqlite import get_connection
from backend.app.services import evaluation_platform_service as service
from backend.app.training.control_plane import ControlPlaneError


Evaluator=Callable[[dict[str,Any]],dict[str,Any]]


def reconcile_orphaned(stale_after_seconds:int=90)->list[str]:
    """Mark abandoned active evaluations orphaned without touching the source TrainingRun."""
    cutoff=(datetime.now(timezone.utc)-timedelta(seconds=max(stale_after_seconds,30))).isoformat(timespec="seconds");orphaned=[]
    with get_connection() as c:
        c.execute("BEGIN IMMEDIATE")
        rows=c.execute("SELECT evaluation_id,worker_id FROM evaluation_runs WHERE status IN ('preparing','running','cancelling') AND COALESCE(heartbeat_at,started_at,created_at)<?",(cutoff,)).fetchall()
        for row in rows:
            cursor=c.execute("UPDATE evaluation_runs SET status='orphaned',error_code='EVALUATION_WORKER_LOST',error_summary='evaluation worker heartbeat expired',finished_at=?,updated_at=?,row_version=row_version+1 WHERE evaluation_id=? AND status IN ('preparing','running','cancelling')",(service._now(),service._now(),row["evaluation_id"]))
            if not cursor.rowcount:continue
            c.execute("UPDATE resource_leases SET status='expired',released_at=?,release_reason='evaluation_orphaned',row_version=row_version+1 WHERE status='active' AND json_extract(extensions_json,'$.evaluation_id')=?",(service._now(),row["evaluation_id"]))
            c.execute("UPDATE worker_nodes SET current_job_count=MAX(current_job_count-1,0),row_version=row_version+1 WHERE worker_id=?",(row["worker_id"],))
            service._event(c,row["evaluation_id"],"EVALUATION_ORPHANED",level="error",message="evaluation worker heartbeat expired",actor_type="system");orphaned.append(row["evaluation_id"])
    return orphaned


def claim_next_evaluation(worker_id:str,process_instance_id:str,lease_ttl_seconds:int=45)->dict[str,Any]|None:
    now=datetime.now(timezone.utc);stamp=now.isoformat(timespec="seconds");expiry=(now+timedelta(seconds=lease_ttl_seconds)).isoformat(timespec="seconds")
    with get_connection() as c:
        c.execute("BEGIN IMMEDIATE");worker=c.execute("SELECT * FROM worker_nodes WHERE worker_id=?",(worker_id,)).fetchone()
        if not worker:raise ControlPlaneError("WORKER_NOT_FOUND","worker not found")
        if worker["process_instance_id"]!=process_instance_id:raise ControlPlaneError("WORKER_INSTANCE_MISMATCH","worker process instance changed")
        if worker["status"]!="online" or worker["current_job_count"]>=worker["max_concurrent_jobs"]:return None
        capabilities=json.loads(worker["capabilities_json"] or "{}");allowed={x.get("adapter_id") for x in capabilities.get("adapters",[]) if x.get("runner_available") and x.get("environment_ready")}
        rows=c.execute("SELECT * FROM evaluation_runs WHERE status='queued' ORDER BY created_at,evaluation_id").fetchall();chosen=None
        for row in rows:
            if row["adapter_id"] in allowed:chosen=row;break
        if not chosen:return None
        config=json.loads(chosen["config_snapshot_json"]);wants_gpu=config.get("device_preference")=="cuda";resource_type="gpu" if wants_gpu else "cpu_slot";resource_id=f"{worker_id}:{'gpu' if wants_gpu else 'cpu'}:0";leases=[(f"LEASE_{uuid.uuid4().hex[:16].upper()}","worker_slot",f"{worker_id}:worker:0"),(f"LEASE_{uuid.uuid4().hex[:16].upper()}",resource_type,resource_id)]
        try:
            for lease_id,kind,identifier in leases:c.execute("""INSERT INTO resource_leases(lease_id,worker_id,run_id,resource_type,resource_identifier,status,acquired_at,heartbeat_at,expires_at,row_version,extensions_json) VALUES(?,?,?,?,?,'active',?,?,?,1,?)""",(lease_id,worker_id,chosen["source_run_id"],kind,identifier,stamp,stamp,expiry,json.dumps({"process_instance_id":process_instance_id,"workload_type":"evaluation","evaluation_id":chosen["evaluation_id"]},sort_keys=True)))
        except sqlite3.IntegrityError as exc:raise ControlPlaneError("RESOURCE_LEASE_CONFLICT","training or evaluation resource is already leased") from exc
        cursor=c.execute("UPDATE evaluation_runs SET status='preparing',worker_id=?,lease_id=?,started_at=?,heartbeat_at=?,updated_at=?,row_version=row_version+1 WHERE evaluation_id=? AND status='queued'",(worker_id,leases[0][0],stamp,stamp,stamp,chosen["evaluation_id"]))
        if cursor.rowcount!=1:raise ControlPlaneError("EVALUATION_CLAIM_CONFLICT","evaluation was claimed concurrently")
        c.execute("UPDATE worker_nodes SET current_job_count=current_job_count+1,last_heartbeat_at=?,row_version=row_version+1 WHERE worker_id=?",(stamp,worker_id));service._event(c,chosen["evaluation_id"],"EVALUATION_CLAIMED",actor_type="worker",actor_id=worker_id,payload={"lease_id":leases[0][0]})
    return service.get_evaluation(chosen["evaluation_id"])


def execute_claim(claim:dict[str,Any],evaluator:Evaluator)->dict[str,Any]:
    evaluation_id=claim["evaluation_id"]
    stop=threading.Event()
    def heartbeat()->None:
        while not stop.wait(10):
            moment=datetime.now(timezone.utc);stamp=moment.isoformat(timespec="seconds");expiry=(moment+timedelta(seconds=45)).isoformat(timespec="seconds")
            with get_connection() as c:
                c.execute("UPDATE evaluation_runs SET heartbeat_at=?,updated_at=? WHERE evaluation_id=? AND status IN ('preparing','running','cancelling')",(stamp,stamp,evaluation_id))
                c.execute("UPDATE resource_leases SET heartbeat_at=?,expires_at=?,row_version=row_version+1 WHERE status='active' AND json_extract(extensions_json,'$.evaluation_id')=?",(stamp,expiry,evaluation_id))
                c.execute("UPDATE worker_nodes SET last_heartbeat_at=?,row_version=row_version+1 WHERE worker_id=?",(stamp,claim.get("worker_id")))
    heartbeat_thread=threading.Thread(target=heartbeat,name=f"evaluation-heartbeat-{evaluation_id}",daemon=True);heartbeat_thread.start()
    try:
        with get_connection() as c:c.execute("UPDATE evaluation_runs SET status='running',updated_at=?,row_version=row_version+1 WHERE evaluation_id=? AND status='preparing'",(service._now(),evaluation_id));service._event(c,evaluation_id,"EVALUATION_DATASET_VERIFIED",actor_type="worker");service._event(c,evaluation_id,"EVALUATION_MODEL_VERIFIED",actor_type="worker");service._event(c,evaluation_id,"EVALUATION_STARTED",actor_type="worker")
        result=evaluator(service.get_evaluation(evaluation_id))
        if service.get_evaluation(evaluation_id)["status"]=="cancelling":return service.finish_cancelled(evaluation_id)
        return service.complete_evaluation(evaluation_id,result["metrics"],result.get("per_class",{}),result.get("limitations",[]),result.get("failure_cases",[]),result.get("artifacts",[]),environment=result.get("environment",{}))
    except Exception as exc:
        if isinstance(exc,service.EvaluationError):code=exc.code;summary=str(exc)
        else:code="EVALUATION_ADAPTER_UNAVAILABLE";summary="fixed evaluation adapter execution failed"
        return service.fail_evaluation(evaluation_id,code,summary)
    finally:
        stop.set();heartbeat_thread.join(timeout=2)
        with get_connection() as c:
            c.execute("UPDATE resource_leases SET status='released',released_at=?,release_reason='evaluation_finished',row_version=row_version+1 WHERE status='active' AND json_extract(extensions_json,'$.evaluation_id')=?",(service._now(),evaluation_id));c.execute("UPDATE worker_nodes SET current_job_count=MAX(current_job_count-1,0),row_version=row_version+1 WHERE worker_id=?",(claim.get("worker_id"),))
