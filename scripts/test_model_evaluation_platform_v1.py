"""Isolated 12G-1 acceptance. Uses controlled evidence, never writes the production database."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
if str(PROJECT_ROOT) not in sys.path: sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.database import sqlite as database
from backend.app.evaluation import metrics
from backend.app.evaluation import worker as evaluation_worker
from backend.app.main import create_app
from backend.app.schemas.evaluation_platform import EvaluationCreate
from backend.app.services import evaluation_platform_service as evaluation
from backend.app.services import training_center_service as training
from backend.app.training import artifacts, control_plane
from scripts.test_training_job_backend_v1 import config, freeze_gc10

PASSED = 0


def check(condition: bool, message: str) -> None:
    global PASSED
    if not condition: raise AssertionError(message)
    PASSED += 1
    print(f"[OK] {message}")


def expect(code: str, operation, message: str) -> None:
    try: operation()
    except evaluation.EvaluationError as exc: check(exc.code == code, message)
    else: raise AssertionError(message)


def successful_run(version: dict, runtime_root: Path, best_bytes: bytes | None = None) -> tuple[dict, dict]:
    job = training.create_job({"name":"evaluation fixture","task_type":"detection","dataset_version_id":version["dataset_version_id"],
        "model_family":"yolo","base_model":"yolo11n","purpose":"experiment","config":config("detection","yolo","yolo11n"),
        "requested_resources":{"device_type":"cpu","gpu_count":0},"requested_by":"acceptance"})
    job = training.submit_job(job["job_id"], job["row_version"], "acceptance")
    run = training.list_job_runs(job["job_id"])[0]
    relative = Path("runtime") / "training" / run["run_id"]
    root = runtime_root / relative
    specs = []
    artifact_types = {
        "best_weights":"artifacts/best.pt", "last_weights":"artifacts/last.pt", "training_log":"logs/train.csv",
        "label_map":"input/label_map.json", "metrics_json":"artifacts/metrics.json", "config_snapshot":"input/config.json",
        "environment_snapshot":"input/environment.json", "dataset_manifest":"input/dataset_manifest.json",
    }
    for artifact_type, name in artifact_types.items():
        path = root / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(best_bytes if artifact_type=="best_weights" and best_bytes is not None else (artifact_type + "\n").encode())
        specs.append({"artifact_type":artifact_type,"relative_path":name,"metadata":{"controlled_acceptance":True}})
    records, digest = artifacts.register_artifacts(run["run_id"], root, specs, set(artifact_types))
    selected = next(item for item in records if item["artifact_type"] == "best_weights")
    with database.get_connection() as connection:
        connection.execute("UPDATE training_runs SET status='succeeded',progress=1,output_relative_path=?,artifact_manifest_sha256=?,finished_at=datetime('now'),row_version=row_version+1 WHERE run_id=?",(relative.as_posix(),digest,run["run_id"]))
    return training.get_run(run["run_id"]), selected


def evaluator_result(run: dict, *, map_value: float = .61) -> dict:
    root = evaluation.PROJECT_ROOT / "runtime" / "evaluations" / run["evaluation_id"]
    payloads = {
        "metrics/summary.json":{"map50_95":map_value},
        "metrics/per_class.json":{"scratch":{"ap50_95":map_value}},
        "metrics/confusion.json":{"matrix":[[7,1],[2,6]]},
    }
    specs=[]
    types=["metrics_json","per_class_metrics","confusion_matrix"]
    for (name,payload),artifact_type in zip(payloads.items(),types):
        path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(payload),encoding="utf-8")
        specs.append({"artifact_type":artifact_type,"relative_path":name})
    metric_summary={"precision":.75,"recall":.75,"map50":.72,"map50_95":map_value,"sample_count":9,
        "class_support":{"scratch":8},"false_positives":1,"false_negatives":2}
    return {"metrics":metric_summary,"per_class":{"scratch":{"precision":.75,"recall":.75,"ap50":.72,"ap50_95":map_value,"support":8}},
        "limitations":[{"code":"ENGINEERING_SMOKE_ONLY","message":"controlled metric-contract acceptance; not a performance claim"}],
        "failure_cases":[{"item_id":"fixture-test-1","failure_type":"false_negative","ground_truth":{"class":"scratch"},
            "prediction":{"detected":False},"score":.12,"class_name":"scratch","source_reference":{"source_entity_id":"controlled:1"}}],
        "artifacts":specs,"environment":{"acceptance":"isolated","engineering_smoke_only":True}}


def main() -> None:
    old_db=database.DATABASE_PATH; old_root=evaluation.PROJECT_ROOT
    old_env={key:os.environ.get(key) for key in ("MATERIALINSPECT_DATASET_ASSET_ROOT","MATERIALINSPECT_DATASET_MANIFEST_ROOT","MATERIALINSPECT_DATASET_IMPORT_ROOT")}
    root=Path(tempfile.mkdtemp(prefix="evaluation_platform_v1_"))
    try:
        database.DATABASE_PATH=root/"acceptance.sqlite3";evaluation.PROJECT_ROOT=root
        os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"]=str(PROJECT_ROOT)
        os.environ["MATERIALINSPECT_DATASET_MANIFEST_ROOT"]=str(root/"manifests")
        os.environ["MATERIALINSPECT_DATASET_IMPORT_ROOT"]=str(root/"imports")
        database.initialize_database();database.initialize_database()
        with database.get_connection() as connection:
            tables={row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            triggers={row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
            baseline={name:connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in ("models","inference_records","review_tasks","case_candidates","cases")}
            active=[tuple(row) for row in connection.execute("SELECT id,is_active FROM models WHERE is_active=1 ORDER BY id")]
        check({"evaluation_runs","evaluation_events","evaluation_artifacts","evaluation_failure_cases","model_candidates","promotion_decisions"}<=tables,"idempotent migration creates 12G-1 entities")
        check({"trg_evaluation_events_no_update","trg_promotion_decisions_no_delete"}<=triggers,"audit entities are append-only")
        with database.get_connection() as connection:
            release_rows=connection.execute("SELECT COUNT(*) FROM model_releases").fetchone()[0];assignment_rows=connection.execute("SELECT COUNT(*) FROM active_model_assignments").fetchone()[0]
        check({"model_releases","active_model_assignments"}<=tables and release_rows==0 and assignment_rows==0,"12G-2 control tables coexist additively and evaluation creates no release or assignment")
        version=freeze_gc10();run,source=successful_run(version,root)
        check(run["status"]=="succeeded" and bool(run["artifact_manifest_sha256"]),"eligible fixture source has succeeded state and canonical artifact manifest")
        payload=EvaluationCreate.model_validate({"source_run_id":run["run_id"],"source_artifact_id":source["artifact_id"],
            "evaluation_dataset_version_id":version["dataset_version_id"],"evaluation_split":"test","extensions":{"engineering_smoke_only":True}}).model_dump(mode="json")
        draft=evaluation.create_evaluation(payload)
        check(draft["status"]=="draft" and draft["row_version"]==1,"EvaluationRun starts as a versioned draft")
        check(draft["adapter_id"]=="yolo-v1" and draft["model_family"]=="yolo","task identity resolves to the fixed YOLO adapter")
        check(draft["evaluation_split"]=="test" and draft["threshold_dataset_version_id"] is None,"test and optional threshold sources remain explicit")
        check(draft["evaluation_manifest_sha256"]==version["manifest_sha256"],"evaluation manifest digest is snapshotted")
        check(not draft["leakage_report"]["hard_leakage"],"independent frozen test has no hard leakage")
        expect("EVALUATION_VERSION_CONFLICT",lambda:evaluation.submit_evaluation(draft["evaluation_id"],99),"stale submit is rejected")
        queued=evaluation.submit_evaluation(draft["evaluation_id"],draft["row_version"])
        check(queued["status"]=="queued" and queued["row_version"]==2,"validated draft queues atomically")
        capabilities={"cuda_available":False,"adapters":[{"adapter_id":"yolo-v1","runner_available":True,"environment_ready":True}]}
        control_plane.register_worker("EVAL_WORKER","PROC_EVAL","evaluation-worker",capabilities,{"max_concurrent_jobs":1})
        claim=evaluation_worker.claim_next_evaluation("EVAL_WORKER","PROC_EVAL")
        check(claim and claim["status"]=="preparing" and claim["lease_id"],"evaluation Worker atomically claims and leases the queued run")
        completed=evaluation_worker.execute_claim(claim,evaluator_result)
        check(completed["status"]=="succeeded" and not completed["validated"],"controlled small-sample evaluation succeeds but is not declared validated")
        check(any(item["code"]=="SMALL_SAMPLE_WARNING" for item in completed["limitations"]),"small samples receive an explicit reliability warning")
        check(len(evaluation.list_artifacts(completed["evaluation_id"]))==4,"canonical artifact manifest is registered with metric artifacts")
        registered=evaluation.list_artifacts(completed["evaluation_id"])
        check(all(not Path(item["relative_path"]).is_absolute() and len(item["sha256"])==64 for item in registered),"EvaluationArtifact exposes only relative paths and SHA-256 digests")
        check(any(item["artifact_type"]=="artifact_manifest" for item in registered),"evaluation canonical manifest is itself registered")
        check(evaluation.list_failure_cases(completed["evaluation_id"])["total"]==1,"top-K failure case remains traceable")
        event_types=[item["event_type"] for item in evaluation.list_events(completed["evaluation_id"])]
        check({"EVALUATION_CREATED","EVALUATION_QUEUED","EVALUATION_CLAIMED","EVALUATION_STARTED","EVALUATION_SUCCEEDED"}<=set(event_types),"evaluation lifecycle is append-only and complete")
        check([item["sequence"] for item in evaluation.list_events(completed["evaluation_id"])]==list(range(1,len(event_types)+1)),"EvaluationEvent sequence is monotonic")
        with database.get_connection() as connection:
            lease_count=connection.execute("SELECT COUNT(*) FROM resource_leases WHERE status='active' AND json_extract(extensions_json,'$.evaluation_id')=?",(completed["evaluation_id"],)).fetchone()[0]
            worker_count=connection.execute("SELECT current_job_count FROM worker_nodes WHERE worker_id='EVAL_WORKER'").fetchone()[0]
        check(lease_count==0 and worker_count==0,"evaluation completion releases resource leases and Worker capacity")

        candidate=evaluation.create_candidate({"evaluation_id":completed["evaluation_id"],"source_artifact_id":source["artifact_id"],"candidate_version":"fixture-1","purpose":"experiment","created_by":None,"extensions":{}})
        check(candidate["status"]=="pending_review" and not candidate["promotion_eligibility"],"provisional experiment creates only an ineligible pending-review candidate")
        check(any(item["code"]=="EXPERIMENT_NOT_PRODUCTION_ELIGIBLE" or item["code"]=="SMALL_SAMPLE_WARNING" for item in candidate["blocking_reasons"]),"candidate preserves promotion blockers")
        check(candidate["source_artifact_id"]==completed["source_artifact_id"] and candidate["evaluation_id"]==completed["evaluation_id"],"candidate references only the evaluated registered artifact")
        check("CANDIDATE_CREATED" in [item["event_type"] for item in evaluation.list_events(completed["evaluation_id"])],"candidate creation is present in the append-only evidence timeline")
        approved=evaluation.approve_candidate(candidate["candidate_id"],candidate["row_version"],"evidence package reviewed",None,"REQ_APPROVE")
        check(approved["status"]=="approved" and approved["reviewed_by"] is None,"unauthenticated approval does not invent actor identity")
        decisions=evaluation.list_decisions(candidate["candidate_id"])
        check(len(decisions)==1 and decisions[0]["decision"]=="approved_for_release_review","approval appends a PromotionDecision")
        check(decisions[0]["metrics_snapshot"]["map50_95"]==completed["metrics_summary"]["map50_95"],"PromotionDecision snapshots evaluation metrics")
        try:
            with database.get_connection() as connection:connection.execute("UPDATE promotion_decisions SET reason='tamper'")
        except sqlite3.IntegrityError:check(True,"PromotionDecision cannot be mutated")

        failed_job=training.create_job({"name":"failed fixture","task_type":"detection","dataset_version_id":version["dataset_version_id"],"model_family":"yolo","base_model":"yolo11n","purpose":"experiment","config":config("detection","yolo","yolo11n"),"requested_by":"acceptance"})
        failed_job=training.submit_job(failed_job["job_id"],failed_job["row_version"],"acceptance");failed_run=training.list_job_runs(failed_job["job_id"])[0]
        with database.get_connection() as connection:connection.execute("UPDATE training_runs SET status='failed' WHERE run_id=?",(failed_run["run_id"],))
        expect("TRAINING_RUN_NOT_ELIGIBLE_FOR_EVALUATION",lambda:evaluation.verify_training_source(failed_run["run_id"],source["artifact_id"]),"failed TrainingRun is rejected")
        original=(root/Path(run["output_relative_path"])/source["relative_path"]).read_bytes();(root/Path(run["output_relative_path"])/source["relative_path"]).write_bytes(b"tamper")
        expect("MODEL_ARTIFACT_HASH_MISMATCH",lambda:evaluation.verify_training_source(run["run_id"],source["artifact_id"]),"artifact tamper blocks evaluation")
        (root/Path(run["output_relative_path"])/source["relative_path"]).write_bytes(original)
        cancelled=evaluation.create_evaluation(payload);cancelled=evaluation.cancel_evaluation(cancelled["evaluation_id"],cancelled["row_version"])
        check(cancelled["status"]=="cancelled" and cancelled["finished_at"],"draft EvaluationRun cancellation is terminal and timestamped")
        expect("EVALUATION_STATE_CONFLICT",lambda:evaluation.cancel_evaluation(cancelled["evaluation_id"],cancelled["row_version"]),"terminal EvaluationRun rejects repeated cancellation")

        rejected=evaluation.create_candidate({"evaluation_id":completed["evaluation_id"],"source_artifact_id":source["artifact_id"],"candidate_version":"fixture-reject","purpose":"experiment","extensions":{}})
        rejected=evaluation.reject_candidate(rejected["candidate_id"],rejected["row_version"],"insufficient evidence")
        check(rejected["status"]=="rejected" and evaluation.list_decisions(rejected["candidate_id"])[0]["decision"]=="rejected","candidate rejection is versioned and append-only")
        archived=evaluation.create_candidate({"evaluation_id":completed["evaluation_id"],"source_artifact_id":source["artifact_id"],"candidate_version":"fixture-archive","purpose":"experiment","extensions":{}})
        archived=evaluation.archive_candidate(archived["candidate_id"],archived["row_version"],"superseded")
        check(archived["status"]=="archived" and evaluation.list_decisions(archived["candidate_id"])[0]["decision"]=="archived","candidate archival is versioned and append-only")

        detection_summary,detection_class=metrics.detection_metrics({"scratch":{"tp":7,"fp":1,"fn":2,"ap50":.7,"ap50_95":.6}})
        check(detection_summary["map50_95"]==.6 and detection_class["scratch"]["support"]==9,"YOLO metric kernel emits required aggregate and per-class evidence")
        segmentation_summary,segmentation_class=metrics.segmentation_metrics([[90,10],[5,45]],["background","defect"])
        check("mean_iou" in segmentation_summary and "dice" in segmentation_summary and "defect" in segmentation_class,"DeepLab metric kernel emits mIoU, Dice, and per-class evidence")
        patch=metrics.binary_metrics([0,0,1,1],[0,1,1,1],[.1,.8,.7,.9])
        check(patch["image_auroc"] is not None and patch["image_auprc"] is not None and patch["specificity"]==.5,"PatchCore metric kernel preserves score-based and thresholded evidence")
        expect("EVALUATION_METRICS_INVALID",lambda:evaluation._metric_schema("detection",{"precision":1.0},{},[]),"incomplete detection metric schema is rejected")
        unavailable=evaluation.comparison(completed["evaluation_id"])
        check(not unavailable["comparison_valid"] and unavailable["metrics"]==[],"missing compatible active baseline never fabricates deltas")
        with database.get_connection() as connection:active_model=dict(connection.execute("SELECT * FROM models WHERE is_active=1 AND task_type IN ('detection','object_detection') LIMIT 1").fetchone())
        active_source=PROJECT_ROOT/active_model["artifact_path"];active_copy=root/active_model["artifact_path"];active_copy.parent.mkdir(parents=True,exist_ok=True);active_copy.write_bytes(active_source.read_bytes())
        baseline_run,baseline_source=successful_run(version,root,active_copy.read_bytes())
        baseline_payload=payload|{"source_run_id":baseline_run["run_id"],"source_artifact_id":baseline_source["artifact_id"],"extensions":{"baseline_model_id":active_model["id"],"engineering_smoke_only":True}}
        baseline_eval=evaluation.create_evaluation(baseline_payload);baseline_eval=evaluation.submit_evaluation(baseline_eval["evaluation_id"],baseline_eval["row_version"])
        baseline_claim=evaluation_worker.claim_next_evaluation("EVAL_WORKER","PROC_EVAL");baseline_eval=evaluation_worker.execute_claim(baseline_claim,lambda value:evaluator_result(value,map_value=.50))
        compared=evaluation.comparison(completed["evaluation_id"])
        check(compared["comparison_valid"] and compared["baseline_evaluation_id"]==baseline_eval["evaluation_id"],"same-condition active baseline comparison is valid only after weights SHA matches")
        map_delta=next(item for item in compared["metrics"] if item["metric_name"]=="map50_95")
        check(abs(map_delta["absolute_delta"]-.11)<1e-9 and map_delta["relative_delta"] is not None,"baseline comparison computes truthful absolute and relative deltas")
        expect("MODEL_CANDIDATE_NOT_ELIGIBLE",lambda:evaluation.create_candidate({"evaluation_id":completed["evaluation_id"],"source_artifact_id":source["artifact_id"],"candidate_version":"benchmark-1","purpose":"benchmark","extensions":{}}),"unvalidated evaluation cannot create benchmark candidate")
        expect("MODEL_CANDIDATE_LICENSE_BLOCKED",lambda:evaluation.create_candidate({"evaluation_id":completed["evaluation_id"],"source_artifact_id":source["artifact_id"],"candidate_version":"production-1","purpose":"production_candidate","extensions":{}}),"license_unknown evidence cannot create production candidate")

        with TestClient(create_app()) as client:
            check(client.get("/api/evaluations/NOPE").status_code==404,"Evaluation API provides stable 404")
            invalid=client.post("/api/evaluations",json={"source_run_id":"x"})
            check(invalid.status_code==422 and invalid.json()["data"]["error_code"]=="EVALUATION_CONFIG_INVALID","Evaluation API provides structured 422")
            stale=client.post(f"/api/model-candidates/{candidate['candidate_id']}/approve",json={"expected_row_version":1,"review_note":"again"})
            check(stale.status_code==409,"Candidate API provides stable state/version conflict")
            openapi=client.get("/openapi.json").json()
            check("/api/evaluations/{evaluation_id}/comparison" in openapi["paths"] and "/api/model-candidates/{candidate_id}/approve" in openapi["paths"],"OpenAPI exposes evaluation and review actions without force-success")
            check(not any("success" in path or "activate" in path for path in openapi["paths"] if path.startswith("/api/evaluations") or path.startswith("/api/model-candidates")),"12G-1 API exposes no force-success or activation action")
            check(client.get("/api/system/health").status_code==200,"FastAPI health check passes")

        cli=subprocess.run([sys.executable,str(PROJECT_ROOT/"scripts"/"manage_model_evaluations_v1.py"),"list-evaluations","--database",str(database.DATABASE_PATH)],capture_output=True,text=True,check=False)
        check(cli.returncode==0 and completed["evaluation_id"] in cli.stdout,"safe CLI reads isolated EvaluationRuns")
        guarded=subprocess.run([sys.executable,str(PROJECT_ROOT/"scripts"/"manage_model_evaluations_v1.py"),"cancel-evaluation","--database",str(database.DATABASE_PATH),"--evaluation-id",completed["evaluation_id"],"--expected-row-version",str(completed["row_version"])],capture_output=True,text=True,check=False)
        check(guarded.returncode!=0 and "--apply" in guarded.stderr,"CLI write operations require explicit --apply")

        with database.get_connection() as connection:
            after={name:connection.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in baseline}
            active_after=[tuple(row) for row in connection.execute("SELECT id,is_active FROM models WHERE is_active=1 ORDER BY id")]
            release_rows_after=connection.execute("SELECT COUNT(*) FROM model_releases").fetchone()[0];assignment_rows_after=connection.execute("SELECT COUNT(*) FROM active_model_assignments").fetchone()[0]
        check(after==baseline,"isolated acceptance does not touch production-chain tables")
        check(active_after==active,"active detector/PatchCore assignments remain unchanged")
        check(release_rows_after==0 and assignment_rows_after==0,"12G-1 evaluation creates no ModelRelease or active assignment rows")
        print(json.dumps({"success":True,"checks":PASSED,"database":str(database.DATABASE_PATH),"runtime":str(root)},ensure_ascii=False))
    finally:
        database.DATABASE_PATH=old_db;evaluation.PROJECT_ROOT=old_root
        for key,value in old_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        shutil.rmtree(root,ignore_errors=True)


if __name__=="__main__":main()
