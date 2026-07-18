"""Independent EvaluationRun, baseline comparison, and ModelCandidate domain service."""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.database.sqlite import get_connection
from backend.app.services import dataset_center_service as datasets
from backend.app.training.artifacts import sha256_file
from backend.app.utils.paths import PROJECT_ROOT, RUNTIME_DIR, resolve_project_path


class EvaluationError(RuntimeError):
    def __init__(self, code: str, message: str, status_code: int = 422, details: dict[str, Any] | None = None):
        super().__init__(message); self.code=code; self.status_code=status_code; self.details=details or {}


ADAPTERS={"detection":("yolo","yolo-v1"),"segmentation":("deeplabv3plus","deeplabv3plus-v1"),"anomaly_detection":("patchcore","patchcore-v1")}
REQUIRED_ARTIFACT={"detection":"best_weights","segmentation":"best_weights","anomaly_detection":"memory_bank"}
REQUIRED_SOURCE_ARTIFACTS={
    "detection":{"best_weights","last_weights","training_log","label_map","metrics_json","config_snapshot","environment_snapshot","dataset_manifest","artifact_manifest"},
    "segmentation":{"best_weights","last_weights","label_map","prediction_sample","metrics_json","config_snapshot","environment_snapshot","dataset_manifest","artifact_manifest"},
    "anomaly_detection":{"memory_bank","checkpoint","threshold_config","evaluation_report","metrics_json","config_snapshot","environment_snapshot","dataset_manifest","artifact_manifest"},
}
PRIMARY_METRICS={"detection":["precision","recall","map50","map50_95","sample_count","class_support"],"segmentation":["mean_iou","dice","pixel_precision","pixel_recall","pixel_accuracy","sample_count","class_support"],"anomaly_detection":["image_auroc","image_auprc","accuracy","precision","recall","specificity","f1","threshold","threshold_source","sample_count"]}
TERMINAL={"succeeded","failed","cancelled","orphaned","archived"}


def _now()->str:return datetime.now(timezone.utc).isoformat(timespec="seconds")
def _id(prefix:str)->str:return f"{prefix}_{uuid.uuid4().hex[:16].upper()}"
def _json(value:Any)->str:return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def _loads(value:Any,default:Any)->Any:
    if value in (None,""):return default
    try:return json.loads(value)
    except (TypeError,json.JSONDecodeError):return default


def _public(row:Any)->dict[str,Any]:
    value=dict(row)
    for key in list(value):
        if key.endswith("_json"):
            value[key[:-5]]=_loads(value.pop(key),[] if key.endswith(("limitations_json","reasons_json")) else {})
    for key in ("validated","provisional","promotion_eligibility"):
        if key in value:value[key]=bool(value[key])
    return value


def _one(sql:str,params:tuple[Any,...])->Any:
    with get_connection() as c:return c.execute(sql,params).fetchone()


def get_evaluation(evaluation_id:str)->dict[str,Any]:
    row=_one("SELECT * FROM evaluation_runs WHERE evaluation_id=?",(evaluation_id,))
    if not row:raise EvaluationError("EVALUATION_NOT_FOUND","evaluation run not found",404)
    return _public(row)


def list_evaluations(filters:dict[str,Any],limit:int=100,offset:int=0)->dict[str,Any]:
    allowed={"status","task_type","model_family","source_run_id","evaluation_dataset_version_id"};clauses=[];params=[]
    for key,value in filters.items():
        if key in allowed and value is not None:clauses.append(f"{key}=?");params.append(value)
    where=" WHERE "+" AND ".join(clauses) if clauses else ""
    with get_connection() as c:
        total=c.execute(f"SELECT COUNT(*) FROM evaluation_runs{where}",params).fetchone()[0]
        rows=c.execute(f"SELECT * FROM evaluation_runs{where} ORDER BY created_at DESC,evaluation_id LIMIT ? OFFSET ?",(*params,min(max(limit,1),500),max(offset,0))).fetchall()
    return {"items":[_public(r) for r in rows],"total":total,"limit":min(max(limit,1),500),"offset":max(offset,0)}


def _event(c:Any,evaluation_id:str,event_type:str,*,level:str="info",message:str="",payload:dict[str,Any]|None=None,actor_type:str="system",actor_id:str|None=None,request_id:str|None=None)->None:
    sequence=c.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM evaluation_events WHERE evaluation_id=?",(evaluation_id,)).fetchone()[0]
    c.execute("INSERT INTO evaluation_events VALUES(?,?,?,?,?,?,?,?,?,?,?)",(_id("EEVT"),evaluation_id,sequence,event_type,level,_now(),message,_json(payload or {}),actor_type,actor_id,request_id))


def _training_run(run_id:str)->dict[str,Any]:
    row=_one("SELECT * FROM training_runs WHERE run_id=?",(run_id,))
    if not row:raise EvaluationError("TRAINING_RUN_NOT_ELIGIBLE_FOR_EVALUATION","source training run does not exist",422)
    return _public(row)


def _artifact(artifact_id:str)->dict[str,Any]:
    row=_one("SELECT * FROM training_artifacts WHERE artifact_id=?",(artifact_id,))
    if not row:raise EvaluationError("MODEL_ARTIFACT_NOT_FOUND","registered model artifact not found",422)
    return _public(row)


def _safe_run_root(run:dict[str,Any])->Path:
    relative=Path(str(run.get("output_relative_path") or ""))
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:raise EvaluationError("TRAINING_RUN_ARTIFACT_INCONSISTENT","source run output root is unavailable",422)
    root=resolve_project_path(relative).resolve()
    legacy_root=(PROJECT_ROOT/relative).resolve()
    if not root.exists() and legacy_root.exists():root=legacy_root
    try:
        if root.is_relative_to(RUNTIME_DIR.resolve()):pass
        else:root.relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:raise EvaluationError("TRAINING_RUN_ARTIFACT_INCONSISTENT","source run output root is unsafe",422) from exc
    return root


def verify_training_source(run_id:str,artifact_id:str)->tuple[dict[str,Any],dict[str,Any]]:
    run=_training_run(run_id)
    if run["status"]!="succeeded":raise EvaluationError("TRAINING_RUN_NOT_ELIGIBLE_FOR_EVALUATION","only succeeded training runs can be evaluated",422)
    if not run.get("artifact_manifest_sha256") or not run.get("dataset_version_id") or not run.get("config_snapshot"):
        _audit_inconsistent_source(run_id,"missing immutable run snapshot")
        raise EvaluationError("TRAINING_RUN_ARTIFACT_INCONSISTENT","source run snapshot or artifact manifest is incomplete",422)
    family=str(run["config_snapshot"].get("model_family") or "");task=str(run["config_snapshot"].get("task_type") or "")
    if task not in ADAPTERS or ADAPTERS[task][0]!=family:raise EvaluationError("TRAINING_RUN_NOT_ELIGIBLE_FOR_EVALUATION","source run adapter identity is invalid",422)
    selected=_artifact(artifact_id)
    if selected["run_id"]!=run_id or selected["artifact_type"]!=REQUIRED_ARTIFACT[task]:raise EvaluationError("MODEL_ARTIFACT_NOT_FOUND",f"registered {REQUIRED_ARTIFACT[task]} artifact is required",422)
    root=_safe_run_root(run); rows=[]
    with get_connection() as c:rows=c.execute("SELECT * FROM training_artifacts WHERE run_id=? ORDER BY relative_path",(run_id,)).fetchall()
    present={r["artifact_type"] for r in rows}
    required=REQUIRED_SOURCE_ARTIFACTS[task]
    if not required<=present:
        _audit_inconsistent_source(run_id,"required artifacts missing")
        raise EvaluationError("TRAINING_RUN_ARTIFACT_INCONSISTENT","required registered artifacts are missing",422,{"required":sorted(required)})
    for row in rows:
        relative=Path(row["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:raise EvaluationError("TRAINING_RUN_ARTIFACT_INCONSISTENT","registered artifact path is unsafe",422)
        path=(root/relative).resolve()
        try:path.relative_to(root)
        except ValueError as exc:raise EvaluationError("TRAINING_RUN_ARTIFACT_INCONSISTENT","registered artifact escaped run root",422) from exc
        if not path.is_file():raise EvaluationError("MODEL_ARTIFACT_NOT_FOUND","registered artifact file is missing",422)
        if sha256_file(path)!=row["sha256"]:raise EvaluationError("MODEL_ARTIFACT_HASH_MISMATCH","registered artifact hash mismatch",422,{"artifact_id":row["artifact_id"]})
        if row["artifact_type"]=="artifact_manifest" and row["sha256"]!=run["artifact_manifest_sha256"]:
            raise EvaluationError("TRAINING_RUN_ARTIFACT_INCONSISTENT","run artifact manifest digest differs from registered manifest",422)
    return run,selected


def _audit_inconsistent_source(run_id:str,reason:str)->None:
    # No TrainingRun mutation: append a training audit event only when its Job is available.
    with get_connection() as c:
        run=c.execute("SELECT job_id FROM training_runs WHERE run_id=?",(run_id,)).fetchone()
        if not run:return
        sequence=c.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM training_events WHERE run_id=?",(run_id,)).fetchone()[0]
        c.execute("""INSERT INTO training_events(event_id,job_id,run_id,sequence,event_type,level,occurred_at,metrics_json,message,payload_json,actor_type,created_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",(_id("TEVT"),run["job_id"],run_id,sequence,"TRAINING_RUN_ARTIFACT_INCONSISTENT","error",_now(),"{}","evaluation source verification failed",_json({"reason":reason}),"system",_now()))


def _verify_dataset(version_id:str,task_type:str,split:str,*,threshold:bool=False)->dict[str,Any]:
    try:version=datasets.get_version(version_id)
    except Exception as exc:raise EvaluationError("EVALUATION_DATASET_NOT_FROZEN","evaluation DatasetVersion not found",422) from exc
    if version["status"]!="frozen":raise EvaluationError("EVALUATION_DATASET_NOT_FROZEN","evaluation DatasetVersion must be frozen",422)
    if version["task_type"]!=task_type:raise EvaluationError("EVALUATION_DATASET_TASK_MISMATCH","evaluation DatasetVersion task does not match model",422)
    allowed={"validation","threshold_calibration"} if threshold else {"validation","test","holdout"}
    if split not in allowed:raise EvaluationError("THRESHOLD_CALIBRATION_SPLIT_INVALID" if threshold else "EVALUATION_SPLIT_INVALID","evaluation split is invalid",422)
    verified=datasets.verify_frozen_manifest(version_id,verify_sources=True)
    if not verified["valid"]:raise EvaluationError("EVALUATION_DATASET_NOT_FROZEN","evaluation manifest or source hashes are invalid",422)
    items=[item for item in datasets.frozen_items(version_id) if item["split"]==split]
    if not items:raise EvaluationError("EVALUATION_SPLIT_INVALID","selected evaluation split is empty",422)
    return {"version":version,"items":items}


def leakage_report(training_version_id:str,evaluation_version_id:str,evaluation_split:str,threshold_version_id:str|None=None,threshold_split:str|None=None)->dict[str,Any]:
    train=[x for x in datasets.frozen_items(training_version_id) if x["split"]=="train"]
    evaluation=[x for x in datasets.frozen_items(evaluation_version_id) if x["split"]==evaluation_split]
    def overlap(field:str,left:list[dict[str,Any]],right:list[dict[str,Any]])->list[str]:
        a={str(x.get(field)) for x in left if x.get(field)};b={str(x.get(field)) for x in right if x.get(field)};return sorted(a&b)[:100]
    report={"image_sha_overlap":overlap("frozen_image_sha256",train,evaluation),"perceptual_duplicate_overlap":overlap("duplicate_group",train,evaluation),"lineage_overlap":overlap("lineage_group",train,evaluation),"source_group_overlap":[],"case_overlap":[],"batch_overlap":[],"threshold_test_overlap":[]}
    def nested(items:list[dict[str,Any]],container:str,key:str)->set[str]:
        out=set()
        for item in items:
            value=_loads(item.get(container),{})
            if value.get(key):out.add(str(value[key]))
        return out
    for label,container,key in (("source_group_overlap","source_reference_snapshot_json","source_entity_id"),("case_overlap","source_reference_snapshot_json","case_id"),("batch_overlap","frozen_metadata_snapshot_json","batch_id")):
        report[label]=sorted(nested(train,container,key)&nested(evaluation,container,key))[:100]
    if threshold_version_id and threshold_split:
        calibration=[x for x in datasets.frozen_items(threshold_version_id) if x["split"]==threshold_split]
        report["threshold_test_overlap"]=overlap("frozen_image_sha256",calibration,evaluation)
    hard=[key for key,value in report.items() if value]
    report.update({"hard_leakage":bool(hard),"hard_reasons":hard,"training_count":len(train),"evaluation_count":len(evaluation)})
    return report


def create_evaluation(payload:dict[str,Any])->dict[str,Any]:
    run,artifact=verify_training_source(payload["source_run_id"],payload["source_artifact_id"])
    task=str(run["config_snapshot"]["task_type"]);family,adapter=ADAPTERS[task]
    evaluation=_verify_dataset(payload["evaluation_dataset_version_id"],task,payload["evaluation_split"])
    threshold=None
    if payload.get("threshold_dataset_version_id"):
        threshold=_verify_dataset(payload["threshold_dataset_version_id"],task,payload["threshold_split"],threshold=True)
    leak=leakage_report(run["dataset_version_id"],payload["evaluation_dataset_version_id"],payload["evaluation_split"],payload.get("threshold_dataset_version_id"),payload.get("threshold_split"))
    provisional=bool(evaluation["version"].get("provisional")) or (task=="anomaly_detection" and threshold is None)
    evaluation_id=_id("EVALRUN");now=_now();config=payload["config"]
    with get_connection() as c:
        c.execute("""INSERT INTO evaluation_runs(evaluation_id,source_run_id,source_artifact_id,task_type,model_family,adapter_id,evaluation_dataset_version_id,evaluation_split,threshold_dataset_version_id,threshold_split,status,config_snapshot_json,source_artifact_manifest_sha256,evaluation_manifest_sha256,threshold_manifest_sha256,evaluator_version,limitations_json,leakage_report_json,validated,provisional,created_by,created_at,updated_at,extensions_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",(evaluation_id,run["run_id"],artifact["artifact_id"],task,family,adapter,payload["evaluation_dataset_version_id"],payload["evaluation_split"],payload.get("threshold_dataset_version_id"),payload.get("threshold_split"),"draft",_json(config),run["artifact_manifest_sha256"],evaluation["version"]["manifest_sha256"],threshold and threshold["version"]["manifest_sha256"],config["evaluator_version"],_json([]),_json(leak),0,int(provisional),payload.get("created_by"),now,now,_json(payload.get("extensions",{}))))
        _event(c,evaluation_id,"EVALUATION_CREATED",actor_type="user",actor_id=payload.get("created_by"),payload={"provisional":provisional})
    return get_evaluation(evaluation_id)


def submit_evaluation(evaluation_id:str,expected:int,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:
    current=get_evaluation(evaluation_id)
    if current["status"]!="draft":raise EvaluationError("EVALUATION_STATE_CONFLICT","only draft evaluations can be submitted",409)
    # Revalidate mutable external facts without changing the TrainingRun.
    run,_=verify_training_source(current["source_run_id"],current["source_artifact_id"])
    evaluation=_verify_dataset(current["evaluation_dataset_version_id"],current["task_type"],current["evaluation_split"])
    threshold=None
    if current.get("threshold_dataset_version_id"):
        threshold=_verify_dataset(current["threshold_dataset_version_id"],current["task_type"],current["threshold_split"],threshold=True)
    if evaluation["version"]["manifest_sha256"]!=current["evaluation_manifest_sha256"] or (threshold and threshold["version"]["manifest_sha256"]!=current["threshold_manifest_sha256"]):
        raise EvaluationError("EVALUATION_DATASET_NOT_FROZEN","dataset manifest changed after EvaluationRun creation",422)
    leak=leakage_report(run["dataset_version_id"],current["evaluation_dataset_version_id"],current["evaluation_split"],current.get("threshold_dataset_version_id"),current.get("threshold_split"))
    with get_connection() as c:
        c.execute("BEGIN IMMEDIATE");row=c.execute("SELECT status,row_version FROM evaluation_runs WHERE evaluation_id=?",(evaluation_id,)).fetchone()
        if not row:raise EvaluationError("EVALUATION_NOT_FOUND","evaluation run not found",404)
        if row["row_version"]!=expected:raise EvaluationError("EVALUATION_VERSION_CONFLICT","evaluation row_version conflict",409)
        _event(c,evaluation_id,"EVALUATION_VALIDATION_STARTED",actor_type="api",actor_id=actor_id,request_id=request_id)
        if leak.get("hard_leakage"):
            c.execute("UPDATE evaluation_runs SET status='failed',error_code='EVALUATION_DATASET_LEAKAGE',error_summary='hard dataset leakage detected',finished_at=?,updated_at=?,row_version=row_version+1 WHERE evaluation_id=?",(_now(),_now(),evaluation_id))
            _event(c,evaluation_id,"EVALUATION_BLOCKED",level="error",message="hard dataset leakage detected",payload={"reasons":leak.get("hard_reasons",[])},actor_type="api",actor_id=actor_id,request_id=request_id)
        else:
            c.execute("UPDATE evaluation_runs SET status='queued',leakage_report_json=?,updated_at=?,row_version=row_version+1 WHERE evaluation_id=?",(_json(leak),_now(),evaluation_id));_event(c,evaluation_id,"EVALUATION_QUEUED",actor_type="api",actor_id=actor_id,request_id=request_id)
    result=get_evaluation(evaluation_id)
    if result["status"]=="failed":raise EvaluationError("EVALUATION_DATASET_LEAKAGE","hard dataset leakage blocks evaluation",422,{"evaluation_id":evaluation_id})
    return result


def cancel_evaluation(evaluation_id:str,expected:int,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:
    with get_connection() as c:
        c.execute("BEGIN IMMEDIATE");row=c.execute("SELECT status,row_version FROM evaluation_runs WHERE evaluation_id=?",(evaluation_id,)).fetchone()
        if not row:raise EvaluationError("EVALUATION_NOT_FOUND","evaluation run not found",404)
        if row["row_version"]!=expected:raise EvaluationError("EVALUATION_VERSION_CONFLICT","evaluation row_version conflict",409)
        if row["status"] in TERMINAL:raise EvaluationError("EVALUATION_STATE_CONFLICT","terminal evaluation cannot be cancelled",409)
        target="cancelling" if row["status"] in {"preparing","running"} else "cancelled";finished=_now() if target=="cancelled" else None
        c.execute("UPDATE evaluation_runs SET status=?,finished_at=?,updated_at=?,row_version=row_version+1 WHERE evaluation_id=?",(target,finished,_now(),evaluation_id));_event(c,evaluation_id,"EVALUATION_CANCEL_REQUESTED",actor_type="user",actor_id=actor_id,request_id=request_id)
        if target=="cancelled":_event(c,evaluation_id,"EVALUATION_CANCELLED",actor_type="api",actor_id=actor_id,request_id=request_id)
    return get_evaluation(evaluation_id)


def list_events(evaluation_id:str)->list[dict[str,Any]]:
    get_evaluation(evaluation_id)
    with get_connection() as c:rows=c.execute("SELECT * FROM evaluation_events WHERE evaluation_id=? ORDER BY sequence",(evaluation_id,)).fetchall()
    return [_public(r) for r in rows]


def list_artifacts(evaluation_id:str)->list[dict[str,Any]]:
    get_evaluation(evaluation_id)
    with get_connection() as c:rows=c.execute("SELECT * FROM evaluation_artifacts WHERE evaluation_id=? ORDER BY relative_path",(evaluation_id,)).fetchall()
    return [_public(r) for r in rows]


def list_failure_cases(evaluation_id:str,limit:int=100,offset:int=0)->dict[str,Any]:
    get_evaluation(evaluation_id)
    with get_connection() as c:
        total=c.execute("SELECT COUNT(*) FROM evaluation_failure_cases WHERE evaluation_id=?",(evaluation_id,)).fetchone()[0]
        rows=c.execute("SELECT * FROM evaluation_failure_cases WHERE evaluation_id=? ORDER BY score DESC,failure_case_id LIMIT ? OFFSET ?",(evaluation_id,min(max(limit,1),500),max(offset,0))).fetchall()
    return {"items":[_public(r) for r in rows],"total":total,"limit":min(max(limit,1),500),"offset":max(offset,0)}


def _metric_schema(task:str,metrics:dict[str,Any],per_class:dict[str,Any],limitations:list[Any])->None:
    missing=[key for key in PRIMARY_METRICS[task] if key not in metrics]
    if missing:raise EvaluationError("EVALUATION_METRICS_INVALID","required evaluation metrics are missing",422,{"missing":missing})
    for key,value in metrics.items():
        if isinstance(value,float) and not math.isfinite(value):raise EvaluationError("EVALUATION_METRICS_INVALID","metrics contain non-finite values",422)
    if task in {"detection","segmentation"} and not per_class:raise EvaluationError("EVALUATION_METRICS_INVALID","per-class metrics are required",422)
    if not isinstance(limitations,list):raise EvaluationError("EVALUATION_METRICS_INVALID","limitations must be a list",422)


def complete_evaluation(evaluation_id:str,metrics:dict[str,Any],per_class:dict[str,Any],limitations:list[dict[str,Any]],failure_cases:list[dict[str,Any]],artifact_specs:list[dict[str,Any]],*,environment:dict[str,Any]|None=None)->dict[str,Any]:
    """Worker-only completion hook; no API exposes this transition."""
    current=get_evaluation(evaluation_id)
    if current["status"] not in {"preparing","running"}:raise EvaluationError("EVALUATION_STATE_CONFLICT","worker can complete only an active evaluation",409)
    _metric_schema(current["task_type"],metrics,per_class,limitations)
    root=(RUNTIME_DIR/"evaluations"/evaluation_id).resolve();root.mkdir(parents=True,exist_ok=True)
    records=[]
    for spec in artifact_specs:
        relative=Path(str(spec["relative_path"]));path=(root/relative).resolve()
        try:path.relative_to(root)
        except ValueError as exc:raise EvaluationError("EVALUATION_METRICS_INVALID","evaluation artifact path is unsafe",422) from exc
        if relative.is_absolute() or ".." in relative.parts or not path.is_file() or path.is_symlink():raise EvaluationError("EVALUATION_METRICS_INVALID","evaluation artifact is missing or unsafe",422)
        records.append({"artifact_id":_id("EART"),"evaluation_id":evaluation_id,"artifact_type":spec["artifact_type"],"relative_path":relative.as_posix(),"sha256":sha256_file(path),"size_bytes":path.stat().st_size,"metadata":spec.get("metadata",{})})
    material=[{k:r[k] for k in ("artifact_type","relative_path","sha256","size_bytes")} for r in sorted(records,key=lambda x:x["relative_path"])]
    manifest_path=root/"artifacts"/"artifact_manifest.json";manifest_path.parent.mkdir(parents=True,exist_ok=True);manifest_path.write_text(_json({"schema_version":"evaluation-artifact-manifest-v1","evaluation_id":evaluation_id,"artifacts":material}),encoding="utf-8")
    records.append({"artifact_id":_id("EART"),"evaluation_id":evaluation_id,"artifact_type":"artifact_manifest","relative_path":"artifacts/artifact_manifest.json","sha256":sha256_file(manifest_path),"size_bytes":manifest_path.stat().st_size,"metadata":{}})
    max_failures=int(current["config_snapshot"].get("maximum_failure_cases",50));failure_cases=failure_cases[:max_failures]
    small=int(metrics.get("sample_count",0))<30
    if small and not any(x.get("code")=="SMALL_SAMPLE_WARNING" for x in limitations):limitations=[*limitations,{"code":"SMALL_SAMPLE_WARNING","message":"sample count is too small for automatic production promotion"}]
    validated=not current["provisional"] and not small and not current["leakage_report"].get("hard_leakage")
    with get_connection() as c:
        c.execute("BEGIN IMMEDIATE")
        for r in records:c.execute("INSERT INTO evaluation_artifacts VALUES(?,?,?,?,?,?,?,?,1)",(r["artifact_id"],evaluation_id,r["artifact_type"],r["relative_path"],r["sha256"],r["size_bytes"],_json(r["metadata"]),_now()))
        for item in failure_cases:c.execute("""INSERT INTO evaluation_failure_cases VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",(_id("FAIL"),evaluation_id,item["item_id"],current["evaluation_split"],item["failure_type"],_json(item.get("ground_truth",{})),_json(item.get("prediction",{})),item.get("score"),item.get("class_name"),_json(item.get("source_reference",{})),item.get("preview_artifact_id"),_now()))
        c.execute("""UPDATE evaluation_runs SET status='succeeded',environment_snapshot_json=?,metrics_summary_json=?,per_class_metrics_json=?,limitations_json=?,validated=?,finished_at=?,updated_at=?,row_version=row_version+1 WHERE evaluation_id=?""",(_json(environment or {}),_json(metrics),_json(per_class),_json(limitations),int(validated),_now(),_now(),evaluation_id))
        _event(c,evaluation_id,"EVALUATION_METRICS_COMPUTED",actor_type="worker",payload={"sample_count":metrics.get("sample_count")});_event(c,evaluation_id,"EVALUATION_ARTIFACTS_REGISTERED",actor_type="worker",payload={"count":len(records)});_event(c,evaluation_id,"EVALUATION_SUCCEEDED",actor_type="worker",payload={"validated":validated})
    return get_evaluation(evaluation_id)


def fail_evaluation(evaluation_id:str,code:str,summary:str)->dict[str,Any]:
    with get_connection() as c:
        cursor=c.execute("UPDATE evaluation_runs SET status='failed',error_code=?,error_summary=?,finished_at=?,updated_at=?,row_version=row_version+1 WHERE evaluation_id=? AND status IN ('queued','preparing','running')",(code,summary[:500],_now(),_now(),evaluation_id))
        if cursor.rowcount:_event(c,evaluation_id,"EVALUATION_FAILED",level="error",message=summary[:500],payload={"error_code":code},actor_type="worker")
    return get_evaluation(evaluation_id)


def finish_cancelled(evaluation_id:str)->dict[str,Any]:
    """Worker acknowledgement for a cancellation; idempotent for an already-cancelled run."""
    with get_connection() as c:
        cursor=c.execute("UPDATE evaluation_runs SET status='cancelled',finished_at=?,updated_at=?,row_version=row_version+1 WHERE evaluation_id=? AND status='cancelling'",(_now(),_now(),evaluation_id))
        if cursor.rowcount:_event(c,evaluation_id,"EVALUATION_CANCELLED",actor_type="worker")
    return get_evaluation(evaluation_id)


def _active_baseline(task_type:str)->dict[str,Any]|None:
    with get_connection() as c:
        if task_type=="detection":row=c.execute("SELECT * FROM models WHERE is_active=1 AND task_type IN ('detection','object_detection') ORDER BY created_at DESC LIMIT 1").fetchone()
        elif task_type=="anomaly_detection":row=c.execute("SELECT * FROM models WHERE is_active=1 AND (task_type='anomaly_detection' OR algorithm_type='PatchCore') ORDER BY created_at DESC LIMIT 1").fetchone()
        else:row=c.execute("SELECT * FROM models WHERE is_active=1 AND task_type='segmentation' ORDER BY created_at DESC LIMIT 1").fetchone()
    return _public(row) if row else None


def _baseline_artifact_sha(model:dict[str,Any])->str|None:
    relative=Path(str(model.get("artifact_path") or ""))
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:return None
    path=resolve_project_path(relative).resolve()
    legacy_path=(PROJECT_ROOT/relative).resolve()
    if not path.exists() and legacy_path.exists():path=legacy_path
    try:
        if path.is_relative_to(resolve_project_path(relative.parts[0]).resolve()):pass
        else:path.relative_to(PROJECT_ROOT.resolve())
    except ValueError:return None
    return sha256_file(path) if path.is_file() and not path.is_symlink() else None


def comparison(evaluation_id:str)->dict[str,Any]:
    candidate=get_evaluation(evaluation_id);baseline_model=_active_baseline(candidate["task_type"])
    if not baseline_model:return {"comparison_valid":False,"baseline_available":False,"incompatibility_reasons":["BASELINE_NOT_AVAILABLE"],"metrics":[]}
    with get_connection() as c:
        rows=c.execute("SELECT * FROM evaluation_runs WHERE status='succeeded' AND evaluation_id!=? AND task_type=? AND evaluation_dataset_version_id=? AND evaluation_split=? AND evaluator_version=? ORDER BY finished_at DESC",(evaluation_id,candidate["task_type"],candidate["evaluation_dataset_version_id"],candidate["evaluation_split"],candidate["evaluator_version"])).fetchall()
    baseline=None;baseline_weights_sha=_baseline_artifact_sha(baseline_model)
    for row in rows:
        item=_public(row)
        if item.get("extensions",{}).get("baseline_model_id")!=baseline_model["id"]:continue
        source=_artifact(item["source_artifact_id"])
        if baseline_weights_sha and source["sha256"]==baseline_weights_sha:baseline=item;break
    if not baseline:return {"comparison_valid":False,"baseline_available":True,"baseline_model_id":baseline_model["id"],"incompatibility_reasons":["BASELINE_NOT_EVALUATED_UNDER_COMPATIBLE_CONDITIONS"],"metrics":[]}
    reasons=[]
    for key in ("evaluation_dataset_version_id","evaluation_split","evaluator_version","task_type"):
        if candidate[key]!=baseline[key]:reasons.append(f"{key.upper()}_MISMATCH")
    if candidate.get("threshold_dataset_version_id")!=baseline.get("threshold_dataset_version_id") or candidate.get("threshold_split")!=baseline.get("threshold_split"):reasons.append("THRESHOLD_SOURCE_MISMATCH")
    if reasons:return {"comparison_valid":False,"baseline_available":True,"baseline_model_id":baseline_model["id"],"baseline_evaluation_id":baseline["evaluation_id"],"incompatibility_reasons":reasons,"metrics":[]}
    names={"detection":["map50_95","recall","false_negatives"],"segmentation":["mean_iou","dice"],"anomaly_detection":["image_auprc","specificity","false_positives"]}[candidate["task_type"]]
    lower_better={"false_negatives","false_positives"};metrics=[]
    for name in names:
        cv=candidate["metrics_summary"].get(name);bv=baseline["metrics_summary"].get(name)
        if not isinstance(cv,(int,float)) or not isinstance(bv,(int,float)):continue
        delta=cv-bv;metrics.append({"metric_name":name,"candidate_value":cv,"baseline_value":bv,"absolute_delta":delta,"relative_delta":None if bv==0 else delta/abs(bv),"comparison_valid":True,"regression":delta>0 if name in lower_better else delta<0,"significance_warning":"descriptive comparison; no industrial significance threshold established"})
    return {"comparison_valid":True,"baseline_available":True,"baseline_model_id":baseline_model["id"],"baseline_model_version":baseline_model.get("version"),"baseline_weights_sha256":baseline_weights_sha,"baseline_evaluation_id":baseline["evaluation_id"],"evaluated_at":baseline.get("finished_at"),"incompatibility_reasons":[],"metrics":metrics,"regression":any(x["regression"] for x in metrics)}


def _license_status(version:dict[str,Any])->str:
    summary=version.get("license_summary") or _loads(version.get("license_summary_json"),{})
    if not summary:return "unknown"
    if any("unknown" in str(key).lower() and int(value or 0)>0 for key,value in summary.items()):return "license_unknown"
    return "production_compatible"


def promotion_assessment(evaluation:dict[str,Any],purpose:str)->tuple[bool,list[dict[str,str]],list[dict[str,str]]]:
    blocking=[];warnings=[];metrics=evaluation["metrics_summary"];limits=evaluation["limitations"];version=datasets.get_version(evaluation["evaluation_dataset_version_id"]);license_status=_license_status(version)
    def block(code:str,message:str)->None:blocking.append({"code":code,"message":message})
    def warn(code:str,message:str)->None:warnings.append({"code":code,"message":message})
    if evaluation["status"]!="succeeded":block("EVALUATION_NOT_SUCCEEDED","independent evaluation has not succeeded")
    if evaluation["leakage_report"].get("hard_leakage"):block("EVALUATION_DATASET_LEAKAGE","hard leakage was detected")
    if any(x.get("code")=="SMALL_SAMPLE_WARNING" for x in limits):block("SMALL_SAMPLE_WARNING","test sample is too small for automatic promotion")
    if evaluation.get("provisional"):block("PROVISIONAL_EVALUATION","evaluation or threshold is provisional")
    if evaluation.get("extensions",{}).get("engineering_smoke_only"):block("ENGINEERING_SMOKE_ONLY","engineering fixture cannot qualify for production")
    if not evaluation.get("validated"):block("EVALUATION_NOT_VALIDATED","evaluation is not validated")
    if evaluation["evaluation_split"] not in {"test","holdout"}:block("INDEPENDENT_TEST_REQUIRED","production promotion requires test or holdout")
    if purpose=="production_candidate" and license_status!="production_compatible":block("MODEL_CANDIDATE_LICENSE_BLOCKED","production candidate requires compatible licenses")
    if evaluation["adapter_id"] in {"yolo-v1","patchcore-v1"}:warn("ADAPTER_NATIVE_STABILITY_UNVERIFIED","Windows native process exits remain under investigation; failed attempts must remain visible")
    compare=comparison(evaluation["evaluation_id"])
    if purpose=="production_candidate" and (not compare["comparison_valid"] or compare.get("regression")):block("BASELINE_COMPARISON_INCOMPATIBLE" if not compare["comparison_valid"] else "KEY_METRIC_REGRESSION","compatible non-regressing baseline comparison is required")
    if purpose=="experiment":
        # Experiment candidates are reviewable evidence packages but never production-eligible.
        if not blocking:block("EXPERIMENT_NOT_PRODUCTION_ELIGIBLE","experiment candidates cannot enter production promotion")
    return not blocking,blocking,warnings


def get_candidate(candidate_id:str)->dict[str,Any]:
    row=_one("SELECT * FROM model_candidates WHERE candidate_id=?",(candidate_id,))
    if not row:raise EvaluationError("MODEL_CANDIDATE_NOT_ELIGIBLE","model candidate not found",404)
    return _public(row)


def list_candidates(filters:dict[str,Any],limit:int=100,offset:int=0)->dict[str,Any]:
    allowed={"status","purpose","task_type","model_family"};clauses=[];params=[]
    for key,value in filters.items():
        if key in allowed and value is not None:clauses.append(f"{key}=?");params.append(value)
    where=" WHERE "+" AND ".join(clauses) if clauses else ""
    with get_connection() as c:
        total=c.execute(f"SELECT COUNT(*) FROM model_candidates{where}",params).fetchone()[0];rows=c.execute(f"SELECT * FROM model_candidates{where} ORDER BY created_at DESC LIMIT ? OFFSET ?",(*params,min(max(limit,1),500),max(offset,0))).fetchall()
    return {"items":[_public(r) for r in rows],"total":total,"limit":min(max(limit,1),500),"offset":max(offset,0)}


def create_candidate(payload:dict[str,Any])->dict[str,Any]:
    evaluation=get_evaluation(payload["evaluation_id"])
    if evaluation["status"]!="succeeded":raise EvaluationError("MODEL_CANDIDATE_NOT_ELIGIBLE","only succeeded evaluations can create candidates",422)
    run,artifact=verify_training_source(evaluation["source_run_id"],payload["source_artifact_id"])
    if artifact["artifact_id"]!=evaluation["source_artifact_id"]:raise EvaluationError("MODEL_ARTIFACT_NOT_FOUND","candidate must reference the evaluated registered artifact",422)
    if not evaluation["limitations"] or not evaluation["metrics_summary"]:raise EvaluationError("MODEL_CANDIDATE_NOT_ELIGIBLE","metrics and limitations are required",422)
    failures=list_failure_cases(evaluation["evaluation_id"]);required_failure_output=bool(evaluation["config_snapshot"].get("save_failure_cases",True))
    if required_failure_output and failures["total"]==0 and int(evaluation["metrics_summary"].get("false_positives",0))+int(evaluation["metrics_summary"].get("false_negatives",0))>0:raise EvaluationError("MODEL_CANDIDATE_NOT_ELIGIBLE","declared failures require traceable failure cases",422)
    if not evaluation["validated"] and payload["purpose"]=="benchmark":raise EvaluationError("MODEL_CANDIDATE_NOT_ELIGIBLE","only experiment candidates may use an explicitly provisional evaluation",422)
    eligible,blocking,warnings=promotion_assessment(evaluation,payload["purpose"]);comparison_value=comparison(evaluation["evaluation_id"]);version=datasets.get_version(evaluation["evaluation_dataset_version_id"]);license_status=_license_status(version)
    if payload["purpose"]=="production_candidate" and any(x["code"]=="MODEL_CANDIDATE_LICENSE_BLOCKED" for x in blocking):raise EvaluationError("MODEL_CANDIDATE_LICENSE_BLOCKED","evaluation license blocks production candidate",422,{"blocking_reasons":blocking})
    if payload["purpose"]=="production_candidate" and blocking:raise EvaluationError("MODEL_CANDIDATE_PRODUCTION_BLOCKED","evaluation evidence does not satisfy production-candidate requirements",422,{"blocking_reasons":blocking})
    candidate_id=_id("MCAND");now=_now()
    with get_connection() as c:
        c.execute("""INSERT INTO model_candidates(candidate_id,source_run_id,source_artifact_id,evaluation_id,task_type,model_family,adapter_id,candidate_version,status,purpose,promotion_eligibility,blocking_reasons_json,warning_reasons_json,baseline_model_id,baseline_evaluation_id,comparison_summary_json,license_status,dataset_version_id,evaluation_dataset_version_id,provisional,created_by,created_at,updated_at,extensions_json)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",(candidate_id,run["run_id"],artifact["artifact_id"],evaluation["evaluation_id"],evaluation["task_type"],evaluation["model_family"],evaluation["adapter_id"],payload["candidate_version"],"pending_review",payload["purpose"],int(eligible),_json(blocking),_json(warnings),comparison_value.get("baseline_model_id"),comparison_value.get("baseline_evaluation_id"),_json(comparison_value),license_status,run["dataset_version_id"],evaluation["evaluation_dataset_version_id"],int(evaluation["provisional"] or bool(blocking)),payload.get("created_by"),now,now,_json(payload.get("extensions",{}))))
        _event(c,evaluation["evaluation_id"],"CANDIDATE_CREATED",actor_type="user",actor_id=payload.get("created_by"),payload={"candidate_id":candidate_id,"purpose":payload["purpose"],"promotion_eligibility":eligible})
    return get_candidate(candidate_id)


def _decision(candidate_id:str,expected:int,decision:str,note:str|None,actor_id:str|None,request_id:str|None)->dict[str,Any]:
    target={"approved_for_release_review":"approved","rejected":"rejected","archived":"archived"}[decision]
    with get_connection() as c:
        c.execute("BEGIN IMMEDIATE");row=c.execute("SELECT * FROM model_candidates WHERE candidate_id=?",(candidate_id,)).fetchone()
        if not row:raise EvaluationError("MODEL_CANDIDATE_NOT_ELIGIBLE","model candidate not found",404)
        current=_public(row)
        if current["row_version"]!=expected:raise EvaluationError("MODEL_CANDIDATE_VERSION_CONFLICT","candidate row_version conflict",409)
        if current["status"]!="pending_review":raise EvaluationError("MODEL_CANDIDATE_STATE_CONFLICT","only pending review candidates can be decided",409)
        if decision=="approved_for_release_review" and not note:raise EvaluationError("MODEL_CANDIDATE_STATE_CONFLICT","approval review_note is required",422)
        c.execute("UPDATE model_candidates SET status=?,reviewed_by=?,reviewed_at=?,review_note=?,updated_at=?,row_version=row_version+1 WHERE candidate_id=?",(target,actor_id,_now(),note,_now(),candidate_id))
        evaluation=get_evaluation(current["evaluation_id"])
        c.execute("INSERT INTO promotion_decisions VALUES(?,?,?,?,?,?,?,?,?,?)",(_id("PDEC"),candidate_id,decision,actor_id,note or decision,_json(current["blocking_reasons"]),_json(evaluation["metrics_summary"]),_json(current["comparison_summary"]),_now(),request_id))
    return get_candidate(candidate_id)


def approve_candidate(candidate_id:str,expected:int,note:str|None,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:return _decision(candidate_id,expected,"approved_for_release_review",note,actor_id,request_id)
def reject_candidate(candidate_id:str,expected:int,note:str|None,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:return _decision(candidate_id,expected,"rejected",note,actor_id,request_id)
def archive_candidate(candidate_id:str,expected:int,note:str|None,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:return _decision(candidate_id,expected,"archived",note,actor_id,request_id)


def list_decisions(candidate_id:str)->list[dict[str,Any]]:
    get_candidate(candidate_id)
    with get_connection() as c:rows=c.execute("SELECT * FROM promotion_decisions WHERE candidate_id=? ORDER BY occurred_at,decision_id",(candidate_id,)).fetchall()
    return [_public(r) for r in rows]
