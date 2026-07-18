"""Independent training worker CLI. It is never started by FastAPI."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from backend.app.database.sqlite import initialize_database
from backend.app.services import training_center_service as training
from backend.app.training import control_plane
from backend.app.training import artifacts as artifact_service
from backend.app.training import checkpoints as checkpoint_service
from backend.app.training.run_logs import RunLogWriter, TrainingLogError
from backend.app.training.materialization import load_verified_manifest, materialize
from backend.app.utils.paths import MODELS_DIR, PROJECT_ROOT, RUNTIME_DIR, resolve_project_path


def _manifest_root() -> Path:
    return Path(os.getenv("MATERIALINSPECT_DATASET_MANIFEST_ROOT", str(RUNTIME_DIR / "dataset_manifests"))).resolve()


def _fail(run_id: str, job_id: str, code: str, summary: str, exit_code: int | None = None) -> None:
    timestamp = control_plane.now()
    with control_plane.get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("UPDATE training_runs SET status='failed',error_code=?,error_summary=?,exit_code=?,finished_at=?,updated_at=?,row_version=row_version+1 WHERE run_id=? AND status NOT IN ('succeeded','failed','cancelled','orphaned')",
                           (code, summary[:500], exit_code, timestamp, timestamp, run_id))
        connection.execute("UPDATE training_jobs SET status='failed',completed_at=?,updated_at=?,row_version=row_version+1 WHERE job_id=? AND status IN ('active','cancelling')", (timestamp,timestamp,job_id))
        training._append_event(connection, job_id=job_id, run_id=run_id, event_type="RUN_FAILED", level="error",
                               actor_type="worker", payload={"error_code": code, "exit_code": exit_code})
    control_plane.release_run(run_id, code.lower())


def _prepare(claim: dict[str, Any], config: dict[str, Any]) -> Path:
    run_id, job_id = claim["run_id"], claim["job_id"]
    if not control_plane.RUN_ID_PATTERN.fullmatch(run_id):
        raise control_plane.ControlPlaneError("OUTPUT_DIRECTORY_CONFLICT", "invalid run identifier")
    with control_plane.get_connection() as connection:
        row = connection.execute("""SELECT r.*,j.status job_status,j.cancel_requested,j.task_type,j.model_family,j.config_json,
            j.extensions_json job_extensions_json,d.status dataset_status,d.task_type dataset_task_type FROM training_runs r JOIN training_jobs j ON j.job_id=r.job_id
            JOIN dataset_versions d ON d.dataset_version_id=r.dataset_version_id WHERE r.run_id=?""", (run_id,)).fetchone()
    if not row or row["status"] != "preparing" or row["job_status"] != "active" or row["cancel_requested"]:
        raise control_plane.ControlPlaneError("DATASET_REVERIFY_FAILED", "run state changed during preparation")
    if row["dataset_status"] != "frozen": raise control_plane.ControlPlaneError("DATASET_REVERIFY_FAILED", "dataset version is not frozen")
    if row["dataset_task_type"] != row["task_type"]: raise control_plane.ControlPlaneError("DATASET_REVERIFY_FAILED", "dataset task type changed")
    if json.loads(row["config_json"]) != json.loads(row["config_snapshot_json"]):
        raise control_plane.ControlPlaneError("CONFIG_SNAPSHOT_MISMATCH", "training config snapshot changed")
    relative = Path(row["dataset_manifest_relative_path"])
    if relative.is_absolute() or ".." in relative.parts: raise control_plane.ControlPlaneError("DATASET_REVERIFY_FAILED", "manifest path is unsafe")
    manifest = (_manifest_root() / relative).resolve()
    try: manifest.relative_to(_manifest_root())
    except ValueError as exc: raise control_plane.ControlPlaneError("DATASET_REVERIFY_FAILED", "manifest escaped its root") from exc
    if not manifest.is_file(): raise control_plane.ControlPlaneError("DATASET_REVERIFY_FAILED", "manifest is missing")
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != row["dataset_manifest_sha256"]:
        raise control_plane.ControlPlaneError("DATASET_REVERIFY_FAILED", "manifest digest mismatch")
    manifest_payload=load_verified_manifest(manifest,row["dataset_manifest_sha256"])
    output_root = resolve_project_path(str(config["output_root"])).resolve()
    output_root.mkdir(parents=True, exist_ok=True); run_root = output_root / run_id
    if run_root.exists() and any(run_root.iterdir()): raise control_plane.ControlPlaneError("OUTPUT_DIRECTORY_CONFLICT", "run output already exists")
    for name in ("input", "work", "logs", "artifacts", "state"): (run_root / name).mkdir(parents=True, exist_ok=True)
    snapshot = {"run_id":run_id,"job_id":job_id,"manifest_sha256":row["dataset_manifest_sha256"],"config":json.loads(row["config_snapshot_json"])}
    (run_root / "input" / "snapshot.json").write_text(json.dumps(snapshot, sort_keys=True), encoding="utf-8")
    (run_root/"input"/"dataset_manifest.json").write_bytes(manifest.read_bytes())
    (run_root/"input"/"config_snapshot.json").write_text(row["config_snapshot_json"],encoding="utf-8")
    (run_root/"input"/"taxonomy.json").write_text(json.dumps({"taxonomy":manifest_payload.get("taxonomy")},sort_keys=True),encoding="utf-8")
    if claim["adapter_id"]!="controlled-test-v1": materialize(manifest_payload,run_root,claim["adapter_id"])
    with control_plane.get_connection() as connection:
        connection.execute("UPDATE training_runs SET output_relative_path=?,updated_at=?,row_version=row_version+1 WHERE run_id=?", (f"{str(config['output_root']).rstrip('/')}/{run_id}",control_plane.now(),run_id))
    return run_root


def _complete(run_id: str, job_id: str, result: dict[str, Any], exit_code: int, artifact_sha: str | None = None) -> None:
    timestamp = control_plane.now()
    with control_plane.get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("UPDATE training_runs SET status='succeeded',exit_code=?,progress=1,metrics_summary_json=?,artifact_manifest_sha256=?,finished_at=?,updated_at=?,row_version=row_version+1 WHERE run_id=? AND status='running'",
                           (exit_code,json.dumps(result.get("metrics") or {},sort_keys=True),artifact_sha,timestamp,timestamp,run_id))
        connection.execute("UPDATE training_jobs SET status='succeeded',completed_at=?,updated_at=?,row_version=row_version+1 WHERE job_id=? AND status='active'", (timestamp,timestamp,job_id))
        training._append_event(connection,job_id=job_id,run_id=run_id,event_type="RUN_SUCCEEDED",actor_type="worker",progress=1,payload={"exit_code":exit_code})
    control_plane.release_run(run_id,"completed")


def _ingest_child_events(run_id:str,job_id:str,run_root:Path,seen:int=0)->int:
    path=run_root/"state"/"events.jsonl"
    if not path.is_file(): return seen
    allowed={"EPOCH_STARTED","EPOCH_COMPLETED"}; last_progress=0.0
    lines=path.read_text(encoding="utf-8",errors="replace").splitlines()
    with control_plane.get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        for raw in lines[seen:]:
            try: item=json.loads(raw)
            except json.JSONDecodeError: continue
            event_type=item.get("event_type")
            if event_type not in allowed: continue
            progress=max(last_progress,min(float(item.get("progress",last_progress)),.95)); last_progress=progress
            metrics={str(k):float(v) for k,v in (item.get("metrics") or {}).items() if isinstance(v,(int,float))}
            training._append_event(connection,job_id=job_id,run_id=run_id,event_type=event_type,actor_type="worker",progress=progress,
                epoch=int(item["epoch"]) if item.get("epoch") is not None else None,metrics=metrics,payload={})
            connection.execute("UPDATE training_runs SET progress=MAX(progress,?),current_epoch=COALESCE(?,current_epoch),updated_at=?,row_version=row_version+1 WHERE run_id=?",(progress,item.get("epoch"),control_plane.now(),run_id))
    return len(lines)


def _terminate_process_tree(process: subprocess.Popen[Any], grace_seconds: float, worker_log: RunLogWriter,
                            run_id: str, job_id: str) -> bool:
    forced=False
    with control_plane.get_connection() as connection:
        training._append_event(connection,job_id=job_id,run_id=run_id,event_type="CANCEL_SIGNAL_SENT",actor_type="worker",payload={"grace_seconds":grace_seconds})
    worker_log.append("cancellation signal sent to controlled process group", "warning")
    try:
        if os.name == "nt":
            try: process.send_signal(signal.CTRL_BREAK_EVENT)
            except (OSError, ValueError): process.terminate()
        else: os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        forced=True
        try:
            import psutil
            parent=psutil.Process(process.pid); descendants=parent.children(recursive=True)
            for child in descendants: child.kill()
            parent.kill()
            psutil.wait_procs(descendants+[parent],timeout=5)
        except Exception:
            if os.name == "nt": process.kill()
            else: os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
        with control_plane.get_connection() as connection:
            training._append_event(connection,job_id=job_id,run_id=run_id,event_type="CANCEL_FORCE_TERMINATED",level="warning",actor_type="worker",payload={})
        worker_log.append("controlled process tree force terminated after grace period", "warning")
    return forced


def execute_claim(claim: dict[str, Any], worker_id: str, instance_id: str, config: dict[str, Any]) -> None:
    run_id, job_id = claim["run_id"], claim["job_id"]
    try: run_root = _prepare(claim,config)
    except control_plane.ControlPlaneError as exc: _fail(run_id,job_id,exc.code,str(exc)); return
    try:
        worker_log=RunLogWriter(run_root/"logs","worker",max_segment_bytes=int(config.get("log_segment_bytes",2*1024*1024)),
                                max_segments=int(config.get("log_max_segments",8)),controlled_paths=(PROJECT_ROOT,Path.home(),run_root))
        stdout_log=RunLogWriter(run_root/"logs","stdout",max_segment_bytes=int(config.get("log_segment_bytes",2*1024*1024)),
                                max_segments=int(config.get("log_max_segments",8)),controlled_paths=(PROJECT_ROOT,Path.home(),run_root))
        stderr_log=RunLogWriter(run_root/"logs","stderr",max_segment_bytes=int(config.get("log_segment_bytes",2*1024*1024)),
                                max_segments=int(config.get("log_max_segments",8)),controlled_paths=(PROJECT_ROOT,Path.home(),run_root))
        worker_log.append("run preparation completed")
    except (OSError,TrainingLogError): _fail(run_id,job_id,"TRAINING_LOG_WRITE_FAILED","persistent training log initialization failed"); return
    with control_plane.get_connection() as connection:
        extensions = json.loads(connection.execute("SELECT extensions_json FROM training_jobs WHERE job_id=?",(job_id,)).fetchone()[0] or "{}")
        timestamp=control_plane.now()
        connection.execute("UPDATE training_runs SET status='running',started_at=?,updated_at=?,row_version=row_version+1 WHERE run_id=? AND status='preparing'",(timestamp,timestamp,run_id))
        training._append_event(connection,job_id=job_id,run_id=run_id,event_type="TRAINING_STARTED",actor_type="worker",payload={"adapter_id":claim["adapter_id"]})
    if claim["adapter_id"]=="controlled-test-v1":
        context = {"behavior":extensions.get("test_behavior","success"),"duration_seconds":extensions.get("test_duration_seconds",300),"exit_code":extensions.get("test_exit_code",23)}
        module="backend.app.training.controlled_test_runner"
    else:
        with control_plane.get_connection() as connection:
            run_row=connection.execute("SELECT config_snapshot_json,extensions_json,resume_from_run_id FROM training_runs WHERE run_id=?",(run_id,)).fetchone()
            leases=connection.execute("SELECT resource_type FROM resource_leases WHERE run_id=? AND status='active'",(run_id,)).fetchall()
        resource_types={row[0] for row in leases}; device="cuda" if "gpu" in resource_types else "cpu"
        environment=control_plane.probe_capabilities(); run_config=json.loads(run_row[0]); environment.update({"python_version":sys.version.split()[0],"operating_system":sys.platform,"adapter_version":claim["adapter_id"],"device":device,
            "random_seed":run_config.get("seed"),"precision":run_config.get("precision"),"num_workers":run_config.get("num_workers")})
        (run_root/"input"/"environment_snapshot.json").write_text(json.dumps(environment,sort_keys=True),encoding="utf-8")
        run_extensions=json.loads(run_row["extensions_json"] or "{}"); resume_checkpoint_id=run_extensions.get("resume_checkpoint_id")
        resume_checkpoint=None
        if resume_checkpoint_id:
            try: resume_checkpoint=str(checkpoint_service.resolve_resume_path(resume_checkpoint_id,claim["adapter_id"]))
            except training.TrainingCenterError as exc: _fail(run_id,job_id,exc.code,str(exc)); return
        context={"adapter_id":claim["adapter_id"],"config":run_config,"device":device,"base_weights":str(MODELS_DIR/"gc10_yolov8n_best.pt"),"simulate_oom":bool(extensions.get("simulate_adapter_oom",False)),
            "dataset_version_id":training.get_run(run_id)["dataset_version_id"],"dataset_manifest_sha256":training.get_run(run_id)["dataset_manifest_sha256"],"engineering_smoke_only":bool(extensions.get("engineering_smoke_only",False))}
        if resume_checkpoint: context["resume_checkpoint"]=resume_checkpoint
        module="backend.app.training.real_runner"
        with control_plane.get_connection() as connection:
            connection.execute("UPDATE training_runs SET environment_snapshot_json=?,device_json=?,total_epochs=?,updated_at=?,row_version=row_version+1 WHERE run_id=?",
                (json.dumps(environment,sort_keys=True),json.dumps({"device_type":device},sort_keys=True),run_config.get("epochs"),control_plane.now(),run_id))
            training._append_event(connection,job_id=job_id,run_id=run_id,event_type="DATASET_VERIFIED",actor_type="worker",payload={"manifest_sha256_verified":True})
            training._append_event(connection,job_id=job_id,run_id=run_id,event_type="ENVIRONMENT_VERIFIED",actor_type="worker",payload={"adapter_id":claim["adapter_id"],"device_type":device})
            if resume_checkpoint_id: training._append_event(connection,job_id=job_id,run_id=run_id,event_type="RUN_RESUMED",actor_type="worker",payload={"checkpoint_id":resume_checkpoint_id,"resume_from_run_id":run_row["resume_from_run_id"]})
    context_path=run_root / "state" / "context.json"; context_path.write_text(json.dumps(context),encoding="utf-8")
    try:
        child_env={key:value for key,value in os.environ.items() if key.upper() not in {"PYTHONPATH","CUDA_VISIBLE_DEVICES"} and not any(part in key.upper() for part in ("TOKEN","SECRET","API_KEY","AUTHORIZATION"))}
        child_env["PYTHONPATH"]=str(PROJECT_ROOT)
        process=subprocess.Popen([sys.executable,"-m",module,"--context",str(context_path)],cwd=str(run_root),env=child_env,
                                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding="utf-8",errors="replace",bufsize=1,shell=False,
                                 start_new_session=os.name!="nt",creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name=="nt" else 0)
    except OSError:
        _fail(run_id,job_id,"TRAINING_RUNNER_START_FAILED","controlled runner could not start"); return
    log_failed: list[Exception]=[]
    def consume(stream:Any, writer:RunLogWriter, level:str)->None:
        try:
            for line in iter(stream.readline,""): writer.append(line.rstrip("\r\n"),level)
        except Exception as exc: log_failed.append(exc)
        finally: stream.close()
    threads=[threading.Thread(target=consume,args=(process.stdout,stdout_log,"info"),daemon=True),threading.Thread(target=consume,args=(process.stderr,stderr_log,"error"),daemon=True)]
    for thread in threads: thread.start()
    heartbeat_interval=max(1,int(config.get("heartbeat_interval_seconds",15))); last=0.0
    cancelled=False; seen_events=0
    while process.poll() is None:
        current=time.monotonic()
        if current-last>=heartbeat_interval:
            try: control_plane.heartbeat(worker_id,instance_id,int(config.get("lease_ttl_seconds",45)))
            except control_plane.ControlPlaneError: pass
            last=current
            with control_plane.get_connection() as connection:
                state=connection.execute("SELECT cancel_requested FROM training_jobs WHERE job_id=?",(job_id,)).fetchone()
            if state and state[0]:
                cancelled=True; _terminate_process_tree(process,float(config.get("cancel_grace_seconds",10)),worker_log,run_id,job_id)
                break
            if claim["adapter_id"]!="controlled-test-v1": seen_events=_ingest_child_events(run_id,job_id,run_root,seen_events)
        time.sleep(0.1)
    process.wait()
    for thread in threads: thread.join(timeout=5)
    if log_failed: _fail(run_id,job_id,"TRAINING_LOG_WRITE_FAILED","persistent runner log write failed",process.returncode); return
    if claim["adapter_id"]!="controlled-test-v1": _ingest_child_events(run_id,job_id,run_root,seen_events)
    if cancelled:
        cancellation_checkpoint=None
        try: cancellation_checkpoint=checkpoint_service.recover_controlled_checkpoint(run_id,"cancellation")
        except Exception as exc: worker_log.append(f"cancellation checkpoint was not registered: {type(exc).__name__}","warning")
        timestamp=control_plane.now()
        with control_plane.get_connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("UPDATE training_runs SET status='cancelled',exit_code=?,finished_at=?,updated_at=?,row_version=row_version+1 WHERE run_id=?",(process.returncode,timestamp,timestamp,run_id))
            connection.execute("UPDATE training_jobs SET status='cancelled',completed_at=?,updated_at=?,row_version=row_version+1 WHERE job_id=?",(timestamp,timestamp,job_id))
            if cancellation_checkpoint:
                training._append_event(connection,job_id=job_id,run_id=run_id,event_type="CHECKPOINT_SAVED",actor_type="worker",epoch=cancellation_checkpoint.get("epoch"),payload={"checkpoint_id":cancellation_checkpoint["checkpoint_id"],"checkpoint_type":"cancellation","resumable":True})
            training._append_event(connection,job_id=job_id,run_id=run_id,event_type="RUN_CANCELLED",actor_type="worker",payload={"cancellation_checkpoint_id":cancellation_checkpoint and cancellation_checkpoint["checkpoint_id"]})
        control_plane.release_run(run_id,"cancelled"); return
    if process.returncode != 0:
        try: checkpoint_service.recover_controlled_checkpoint(run_id,"failure_recovery")
        except Exception: pass
        if claim["adapter_id"]=="controlled-test-v1":
            _fail(run_id,job_id,"TRAINING_RUNNER_EXIT_FAILED","controlled runner exited unsuccessfully",process.returncode); return
        error_path=run_root/"state"/"error.json"; error=json.loads(error_path.read_text(encoding="utf-8")) if error_path.is_file() else {}
        native_code=process.returncode & 0xFFFFFFFF
        if claim["adapter_id"]=="yolo-v1" and native_code==0xC0000409:fallback="YOLO_NATIVE_PROCESS_CRASH"
        else:fallback={"yolo-v1":"YOLO_TRAINING_FAILED","deeplabv3plus-v1":"DEEPLAB_TRAINING_FAILED","patchcore-v1":"PATCHCORE_TRAINING_FAILED"}.get(claim["adapter_id"],"TRAINING_PROCESS_EXIT_NONZERO")
        _fail(run_id,job_id,error.get("error_code",fallback),"training adapter exited unsuccessfully",process.returncode); return
    result_path=run_root / "state" / "result.json"
    result=json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    if claim["adapter_id"]=="controlled-test-v1": _complete(run_id,job_id,result,process.returncode); return
    try:
        common=[{"artifact_type":"config_snapshot","relative_path":"input/config_snapshot.json"},{"artifact_type":"environment_snapshot","relative_path":"input/environment_snapshot.json"},{"artifact_type":"dataset_manifest","relative_path":"input/dataset_manifest.json"}]
        required={"config_snapshot","environment_snapshot","dataset_manifest","metrics_json"}
        if claim["adapter_id"]=="yolo-v1": required|={"best_weights","last_weights","training_log","label_map"}
        if claim["adapter_id"]=="patchcore-v1": required|={"memory_bank","checkpoint","threshold_config","evaluation_report"}
        if claim["adapter_id"]=="deeplabv3plus-v1": required|={"best_weights","last_weights","label_map","prediction_sample"}
        with control_plane.get_connection() as connection:
            training._append_event(connection,job_id=job_id,run_id=run_id,event_type="EVALUATION_STARTED",actor_type="worker",progress=.96,payload={})
        records,artifact_sha=artifact_service.register_artifacts(run_id,run_root,common+result.get("artifacts",[]),required)
        by_path={item["relative_path"]:item for item in records}
        registered_checkpoints=[]
        for spec in result.get("checkpoints",[]):
            artifact=by_path.get(spec.get("relative_path"))
            if not artifact: raise control_plane.ControlPlaneError("TRAINING_ARTIFACT_MISSING","checkpoint artifact was not registered")
            registered_checkpoints.append(checkpoint_service.register_checkpoint(run_id,artifact["artifact_id"],spec["checkpoint_type"],spec.get("metadata",{})))
        with control_plane.get_connection() as connection:
            for checkpoint in registered_checkpoints:
                training._append_event(connection,job_id=job_id,run_id=run_id,event_type="CHECKPOINT_SAVED",actor_type="worker",progress=.95,epoch=checkpoint.get("epoch"),
                                       payload={"checkpoint_id":checkpoint["checkpoint_id"],"checkpoint_type":checkpoint["checkpoint_type"],"resumable":checkpoint["resumable"]})
            training._append_event(connection,job_id=job_id,run_id=run_id,event_type="EVALUATION_COMPLETED",actor_type="worker",progress=.99,metrics=result.get("metrics",{}),payload={"artifact_count":len(records)})
        _complete(run_id,job_id,result,process.returncode,artifact_sha)
    except (control_plane.ControlPlaneError,training.TrainingCenterError) as exc: _fail(run_id,job_id,exc.code,str(exc),process.returncode)


class Worker:
    def __init__(self,args:argparse.Namespace):
        self.args=args; self.config=control_plane.load_config(); self.instance_id=f"PROC_{uuid.uuid4().hex[:16].upper()}"; self.stop=False
        if args.database:
            from backend.app.database import sqlite as database
            database.DATABASE_PATH=Path(args.database).resolve()
        if args.poll_interval is not None: self.config["poll_interval_seconds"]=args.poll_interval
        if args.heartbeat_interval is not None: self.config["heartbeat_interval_seconds"]=args.heartbeat_interval
        self.test_mode=bool(args.test_mode)
        self.worker_id=control_plane.load_or_create_worker_id(Path(args.identity_file).resolve() if args.identity_file else control_plane.WORKER_IDENTITY)

    def start(self) -> None:
        initialize_database(); caps=control_plane.probe_capabilities(test_mode=self.test_mode,test_adapter_enabled=bool(self.config.get("test_adapter_enabled")))
        control_plane.register_worker(self.worker_id,self.instance_id,self.args.worker_name or "local-training-worker",caps,self.config)

    def run_once(self) -> bool:
        control_plane.heartbeat(self.worker_id,self.instance_id,int(self.config.get("lease_ttl_seconds",45)))
        claim=control_plane.claim_next_training_run(self.worker_id,self.instance_id,self.config,test_mode=self.test_mode)
        if not claim: return False
        execute_claim(claim,self.worker_id,self.instance_id,self.config); return True

    def close(self) -> None:
        try: control_plane.stop_worker(self.worker_id,self.instance_id)
        except control_plane.ControlPlaneError: pass


def parser() -> argparse.ArgumentParser:
    result=argparse.ArgumentParser(description="MaterialInspect independent training worker V1")
    mode=result.add_mutually_exclusive_group(); mode.add_argument("--once",action="store_true"); mode.add_argument("--loop",action="store_true"); mode.add_argument("--status",action="store_true"); mode.add_argument("--drain",action="store_true"); mode.add_argument("--reconcile",action="store_true")
    result.add_argument("--worker-name"); result.add_argument("--poll-interval",type=float); result.add_argument("--heartbeat-interval",type=float)
    result.add_argument("--database"); result.add_argument("--identity-file",help=argparse.SUPPRESS); result.add_argument("--test-mode",action="store_true")
    return result


def main() -> int:
    args=parser().parse_args()
    if args.database:
        from backend.app.database import sqlite as database
        database.DATABASE_PATH=Path(args.database).resolve()
    initialize_database()
    if args.status:
        print(json.dumps(control_plane.health_summary(),ensure_ascii=False)); return 0
    if args.reconcile:
        cfg=control_plane.load_config(); print(json.dumps(control_plane.reconcile(stale_after_seconds=int(cfg["worker_stale_after_seconds"]),orphan_after_seconds=int(cfg["orphan_detection_seconds"])),ensure_ascii=False)); return 0
    worker=Worker(args); worker.start()
    if args.drain: control_plane.set_draining(worker.worker_id,worker.instance_id); print(json.dumps({"worker_id":worker.worker_id,"status":"draining"})); return 0
    def stop_handler(*_:Any)->None: worker.stop=True
    signal.signal(signal.SIGINT,stop_handler)
    if hasattr(signal,"SIGTERM"): signal.signal(signal.SIGTERM,stop_handler)
    try:
        if args.once or not args.loop: worker.run_once()
        else:
            while not worker.stop:
                if not worker.run_once(): time.sleep(float(worker.config.get("poll_interval_seconds",5)))
    finally: worker.close()
    return 0


if __name__ == "__main__": raise SystemExit(main())
