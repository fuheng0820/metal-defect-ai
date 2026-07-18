"""Controlled immutable registry, staging, activation, compensation, and rollback service."""

from __future__ import annotations

import hashlib,json,os,re,shutil,threading,uuid
from datetime import datetime,timezone
from pathlib import Path
from typing import Any

import yaml

from backend.app.database.sqlite import get_connection
from backend.app.model_release import runtime
from backend.app.services import evaluation_platform_service as evaluations
from backend.app.training.artifacts import sha256_file
from backend.app.utils.paths import PROJECT_ROOT


class ModelReleaseError(RuntimeError):
    def __init__(self,code:str,message:str,status_code:int=422,details:dict[str,Any]|None=None):super().__init__(message);self.code=code;self.status_code=status_code;self.details=details or {}


SLOTS={"detection":"detector","segmentation":"segmenter","anomaly_detection":"anomaly_detector"};_SWITCH_LOCKS={slot:threading.Lock() for slot in SLOTS.values()}
def _now()->str:return datetime.now(timezone.utc).isoformat(timespec="seconds")
def _id(prefix:str)->str:return f"{prefix}_{uuid.uuid4().hex[:16].upper()}"
def _json(value:Any)->str:return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))
def _loads(value:Any,default:Any)->Any:
    try:return json.loads(value) if value not in (None,"") else default
    except (TypeError,json.JSONDecodeError):return default


def config()->dict[str,Any]:
    path=Path(os.getenv("MATERIALINSPECT_MODEL_RELEASE_CONFIG",str(PROJECT_ROOT/"configs/model_release.yaml"))).resolve();raw=yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    required={"release_enabled","activation_enabled","registry_root","allowed_target_environments","require_authenticated_actor","allowed_slots","adapter_versions"}
    if raw.get("schema_version")!="model-release-config-v1" or not required<=set(raw):raise ModelReleaseError("MODEL_RELEASE_DISABLED","model release configuration is invalid",503)
    return raw


def _registry_root(cfg:dict[str,Any])->Path:
    value=Path(os.getenv("MATERIALINSPECT_MODEL_REGISTRY_ROOT",str(cfg["registry_root"])));root=(value if value.is_absolute() else PROJECT_ROOT/value).resolve()
    if os.getenv("MATERIALINSPECT_ISOLATED_ACCEPTANCE")!="1":
        try:root.relative_to((PROJECT_ROOT/"storage/models/registry").resolve())
        except ValueError as exc:raise ModelReleaseError("MODEL_REGISTRY_WRITE_FAILED","registry root is outside controlled model storage",503) from exc
    return root


def _enabled(kind:str,actor_id:str|None)->dict[str,Any]:
    cfg=config();flag="release_enabled" if kind=="release" else "activation_enabled";code="MODEL_RELEASE_DISABLED" if kind=="release" else "MODEL_ACTIVATION_DISABLED"
    if not cfg.get(flag):raise ModelReleaseError(code,f"controlled model {kind} is disabled",503)
    if cfg.get("require_authenticated_actor") and not actor_id:raise ModelReleaseError("MODEL_RELEASE_AUTH_REQUIRED","authenticated actor is required",503)
    return cfg


def _public(row:Any)->dict[str,Any]:
    value=dict(row)
    for key in list(value):
        if key.endswith("_json"):value[key[:-5]]=_loads(value.pop(key),{})
    if "provisional" in value:value["provisional"]=bool(value["provisional"])
    return value


def get_release(release_id:str)->dict[str,Any]:
    with get_connection() as c:row=c.execute("SELECT * FROM model_releases WHERE release_id=?",(release_id,)).fetchone()
    if not row:raise ModelReleaseError("MODEL_RELEASE_NOT_FOUND","model release not found",404)
    return _public(row)


def list_releases(filters:dict[str,Any],limit:int=100,offset:int=0)->dict[str,Any]:
    clauses=[];params=[]
    for key in ("status","task_type","model_family","target_environment","candidate_id"):
        if filters.get(key) is not None:clauses.append(f"{key}=?");params.append(filters[key])
    where=" WHERE "+" AND ".join(clauses) if clauses else ""
    with get_connection() as c:total=c.execute(f"SELECT COUNT(*) FROM model_releases{where}",params).fetchone()[0];rows=c.execute(f"SELECT * FROM model_releases{where} ORDER BY created_at DESC LIMIT ? OFFSET ?",(*params,min(max(limit,1),500),max(offset,0))).fetchall()
    return {"items":[_public(row) for row in rows],"total":total,"limit":min(max(limit,1),500),"offset":max(offset,0)}


def _event(c:Any,release_id:str,event_type:str,actor_id:str|None=None,request_id:str|None=None,*,level:str="info",message:str="",payload:dict[str,Any]|None=None)->None:
    seq=c.execute("SELECT COALESCE(MAX(sequence),0)+1 FROM model_release_events WHERE release_id=?",(release_id,)).fetchone()[0];now=_now()
    c.execute("INSERT INTO model_release_events VALUES(?,?,?,?,?,?,?,?,?,?,?)",(_id("MREVT"),release_id,seq,event_type,level,now,actor_id,request_id,message,_json(payload or {}),now))


def _operation(c:Any,action:str,detail:dict[str,Any],actor_id:str|None)->None:
    c.execute("INSERT INTO operation_logs(log_id,action,operator,detail,created_at) VALUES(?,?,?,?,?)",(_id("LOG"),action,actor_id or "unauthenticated",_json(detail),_now()))


def _candidate_evidence(candidate_id:str)->tuple[dict[str,Any],dict[str,Any],dict[str,Any],dict[str,Any]]:
    try:candidate=evaluations.get_candidate(candidate_id)
    except evaluations.EvaluationError as exc:raise ModelReleaseError("MODEL_CANDIDATE_NOT_APPROVED","model candidate not found",422) from exc
    if candidate["status"]!="approved":raise ModelReleaseError("MODEL_CANDIDATE_NOT_APPROVED","candidate must be approved",422)
    if not candidate["promotion_eligibility"] or candidate["blocking_reasons"]:raise ModelReleaseError("MODEL_CANDIDATE_NOT_PROMOTION_ELIGIBLE","candidate is not promotion eligible",422)
    if candidate["purpose"]!="production_candidate":raise ModelReleaseError("MODEL_CANDIDATE_NOT_PROMOTION_ELIGIBLE","only production candidates can create releases",422)
    if candidate["provisional"]:raise ModelReleaseError("MODEL_CANDIDATE_PROVISIONAL","provisional candidate cannot create a release",422)
    if candidate["license_status"]!="production_compatible":raise ModelReleaseError("MODEL_CANDIDATE_LICENSE_BLOCKED","candidate license blocks release",422)
    evaluation=evaluations.get_evaluation(candidate["evaluation_id"])
    if evaluation["status"]!="succeeded" or not evaluation["validated"] or evaluation["provisional"] or evaluation["evaluation_split"] not in {"test","holdout"} or evaluation["leakage_report"].get("hard_leakage"):raise ModelReleaseError("MODEL_CANDIDATE_NOT_PROMOTION_ELIGIBLE","independent validated test evidence is required",422)
    if evaluation.get("extensions",{}).get("engineering_smoke_only"):raise ModelReleaseError("MODEL_CANDIDATE_ENGINEERING_SMOKE_ONLY","engineering smoke candidate cannot create release",422)
    if any(item.get("code")=="ADAPTER_NATIVE_STABILITY_UNVERIFIED" for item in candidate["warning_reasons"]):raise ModelReleaseError("MODEL_CANDIDATE_NOT_PROMOTION_ELIGIBLE","adapter stability warning remains unresolved",422)
    try:run,artifact=evaluations.verify_training_source(candidate["source_run_id"],candidate["source_artifact_id"])
    except evaluations.EvaluationError as exc:raise ModelReleaseError(exc.code,str(exc),422,exc.details) from exc
    if artifact["artifact_id"]!=evaluation["source_artifact_id"]:raise ModelReleaseError("MODEL_REGISTRY_ARTIFACT_HASH_MISMATCH","candidate artifact differs from evaluated artifact",422)
    return candidate,evaluation,run,artifact


def create_release(payload:dict[str,Any])->dict[str,Any]:
    cfg=_enabled("release",payload.get("created_by"));candidate,evaluation,run,artifact=_candidate_evidence(payload["candidate_id"])
    if payload["target_environment"] not in cfg["allowed_target_environments"]:raise ModelReleaseError("MODEL_RELEASE_STATE_CONFLICT","target environment is not allowed",422)
    release_id=_id("MREL");now=_now();extensions={**payload.get("extensions",{}),"name":payload["name"],"release_note":payload.get("release_note","")}
    try:
        with get_connection() as c:
            c.execute("""INSERT INTO model_releases(release_id,candidate_id,model_id,task_type,model_family,adapter_id,version,target_environment,status,source_run_id,source_artifact_id,source_artifact_sha256,source_artifact_manifest_sha256,evaluation_id,created_by,created_at,updated_at,provisional,extensions_json)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",(release_id,candidate["candidate_id"],payload["model_id"],candidate["task_type"],candidate["model_family"],candidate["adapter_id"],payload["version"],payload["target_environment"],"draft",run["run_id"],artifact["artifact_id"],artifact["sha256"],run["artifact_manifest_sha256"],evaluation["evaluation_id"],payload.get("created_by"),now,now,0,_json(extensions)))
            _event(c,release_id,"RELEASE_CREATED",payload.get("created_by"),payload= {"candidate_id":candidate["candidate_id"],"target_environment":payload["target_environment"]});_operation(c,"create_model_release",{"release_id":release_id,"candidate_id":candidate["candidate_id"]},payload.get("created_by"))
    except Exception as exc:
        if "UNIQUE" in str(exc):raise ModelReleaseError("MODEL_REGISTRY_VERSION_CONFLICT","model version already exists",409) from exc
        raise
    return get_release(release_id)


def _versioned(release_id:str,expected:int,allowed:set[str])->dict[str,Any]:
    release=get_release(release_id)
    if release["row_version"]!=expected:raise ModelReleaseError("MODEL_RELEASE_VERSION_CONFLICT","release row_version conflict",409)
    if release["status"] not in allowed:raise ModelReleaseError("MODEL_RELEASE_STATE_CONFLICT","release state does not allow this operation",409)
    return release


def validate_release(release_id:str,expected:int,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:
    _enabled("release",actor_id);release=_versioned(release_id,expected,{"draft","blocked"});candidate,evaluation,run,artifact=_candidate_evidence(release["candidate_id"])
    result={"valid":True,"candidate_id":candidate["candidate_id"],"evaluation_id":evaluation["evaluation_id"],"artifact_sha256":artifact["sha256"],"artifact_manifest_sha256":run["artifact_manifest_sha256"],"slot":SLOTS[release["task_type"]]}
    with get_connection() as c:
        c.execute("BEGIN IMMEDIATE");_event(c,release_id,"RELEASE_VALIDATION_STARTED",actor_id,request_id);cursor=c.execute("UPDATE model_releases SET status='draft',validation_result_json=?,updated_at=?,row_version=row_version+1 WHERE release_id=? AND row_version=?",(_json(result),_now(),release_id,expected))
        if cursor.rowcount!=1:raise ModelReleaseError("MODEL_RELEASE_VERSION_CONFLICT","release row_version conflict",409)
    return get_release(release_id)


def _copy_file(source:Path,target:Path)->None:
    if source.is_symlink() or not source.is_file():raise ModelReleaseError("MODEL_REGISTRY_WRITE_FAILED","source model artifact is missing or unsafe",422)
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)


def register_release(release_id:str,expected:int,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:
    cfg=_enabled("release",actor_id);release=_versioned(release_id,expected,{"draft"})
    if not release["validation_result"].get("valid"):raise ModelReleaseError("MODEL_RELEASE_STATE_CONFLICT","release must be validated before registration",409)
    candidate,evaluation,run,artifact=_candidate_evidence(release["candidate_id"]);base=_registry_root(cfg)/release["task_type"]/release["model_id"];final=base/release["version"];temporary=base/f".{release['version']}.{uuid.uuid4().hex}.tmp"
    if final.exists():raise ModelReleaseError("MODEL_REGISTRY_VERSION_CONFLICT","registered model version already exists",409)
    try:
        temporary.mkdir(parents=True,exist_ok=False);source_root=evaluations._safe_run_root(run);source=source_root/artifact["relative_path"]
        if release["task_type"]=="anomaly_detection":
            model_relative=Path("model/patchcore/memory_bank.npy")
            for item in source.parent.iterdir():
                if item.is_file():_copy_file(item,temporary/"model/patchcore"/item.name)
        else:model_relative=Path("model/artifact.pt");_copy_file(source,temporary/model_relative)
        with get_connection() as c:aux=c.execute("SELECT artifact_type,relative_path FROM training_artifacts WHERE run_id=? AND artifact_type IN ('label_map','config_snapshot','environment_snapshot','dataset_manifest','artifact_manifest')",(run["run_id"],)).fetchall()
        for item in aux:_copy_file(source_root/item["relative_path"],temporary/"evidence"/f"{item['artifact_type']}{Path(item['relative_path']).suffix or '.json'}")
        _write_json(temporary/"evidence/evaluation_summary.json",{"evaluation_id":evaluation["evaluation_id"],"metrics":evaluation["metrics_summary"],"limitations":evaluation["limitations"],"manifest_sha256":evaluation["evaluation_manifest_sha256"]})
        _write_json(temporary/"release.json",{"release_id":release_id,"candidate_id":candidate["candidate_id"],"model_id":release["model_id"],"version":release["version"],"target_environment":release["target_environment"]})
        files=[]
        for path in sorted(p for p in temporary.rglob("*") if p.is_file()):files.append({"relative_path":path.relative_to(temporary).as_posix(),"sha256":sha256_file(path),"size_bytes":path.stat().st_size})
        manifest={"schema_version":"registered-model-manifest-v1","release_id":release_id,"model_id":release["model_id"],"version":release["version"],"task_type":release["task_type"],"model_family":release["model_family"],"adapter_id":release["adapter_id"],"model_artifact_relative_path":model_relative.as_posix(),"source_artifact_sha256":artifact["sha256"],"source_artifact_manifest_sha256":run["artifact_manifest_sha256"],"files":files}
        _write_json(temporary/"model_manifest.json",manifest);manifest_sha=sha256_file(temporary/"model_manifest.json");base.mkdir(parents=True,exist_ok=True);temporary.replace(final)
        relative=final.relative_to(_registry_root(cfg)).as_posix();artifact_relative=(final/model_relative).relative_to(PROJECT_ROOT).as_posix() if str(final).startswith(str(PROJECT_ROOT)) else relative+"/"+model_relative.as_posix()
        algorithm={"detection":"YOLO","segmentation":"DeepLabV3+","anomaly_detection":"PatchCore"}[release["task_type"]]
        with get_connection() as c:
            c.execute("BEGIN IMMEDIATE")
            c.execute("""INSERT INTO models(id,name,algorithm_type,task_type,version,status,metrics_json,artifact_path,metadata_json,validated,is_active,created_at,model_family,adapter_id,registry_relative_path,model_manifest_sha256,source_candidate_id,source_run_id,evaluation_id,release_id)
              VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",(release["model_id"],release["extensions"].get("name") or release["model_id"],algorithm,release["task_type"],release["version"],"registered",_json(evaluation["metrics_summary"]),artifact_relative,_json({"release_managed":True,"legacy":False}),1,0,_now(),release["model_family"],release["adapter_id"],relative,manifest_sha,candidate["candidate_id"],run["run_id"],evaluation["evaluation_id"],release_id))
            c.execute("UPDATE model_releases SET status='registered',registered_model_manifest_sha256=?,registry_relative_path=?,updated_at=?,row_version=row_version+1 WHERE release_id=? AND row_version=?",(manifest_sha,relative,_now(),release_id,expected));_event(c,release_id,"MODEL_REGISTERED",actor_id,request_id,payload={"manifest_sha256":manifest_sha});_operation(c,"register_model_release",{"release_id":release_id,"manifest_sha256":manifest_sha},actor_id)
    except ModelReleaseError:shutil.rmtree(temporary,ignore_errors=True);raise
    except Exception as exc:
        shutil.rmtree(temporary,ignore_errors=True)
        if final.exists():shutil.rmtree(final,ignore_errors=True)
        raise ModelReleaseError("MODEL_REGISTRY_WRITE_FAILED","model registry publication failed",422) from exc
    return get_release(release_id)


def _write_json(path:Path,value:Any)->None:path.parent.mkdir(parents=True,exist_ok=True);path.write_text(_json(value),encoding="utf-8")


def _registry(release:dict[str,Any],verify:bool=True)->tuple[Path,dict[str,Any]]:
    cfg=config();relative=Path(str(release.get("registry_relative_path") or ""));root=(_registry_root(cfg)/relative).resolve()
    try:root.relative_to(_registry_root(cfg))
    except ValueError as exc:raise ModelReleaseError("MODEL_REGISTRY_MANIFEST_INVALID","registry path is unsafe",422) from exc
    manifest_path=root/"model_manifest.json"
    if not manifest_path.is_file() or sha256_file(manifest_path)!=release.get("registered_model_manifest_sha256"):raise ModelReleaseError("MODEL_REGISTRY_MANIFEST_INVALID","registered model manifest is invalid",422)
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if verify:
        for item in manifest.get("files",[]):
            path=(root/Path(item["relative_path"])).resolve()
            try:path.relative_to(root)
            except ValueError as exc:raise ModelReleaseError("MODEL_REGISTRY_MANIFEST_INVALID","registry manifest path is unsafe",422) from exc
            if not path.is_file() or path.is_symlink() or sha256_file(path)!=item["sha256"]:raise ModelReleaseError("MODEL_REGISTRY_ARTIFACT_HASH_MISMATCH","registered model artifact hash mismatch",422)
    return root,manifest


def verify_registry(model_id:str,version:str)->dict[str,Any]:
    with get_connection() as c:row=c.execute("SELECT * FROM model_releases WHERE model_id=? AND version=?",(model_id,version)).fetchone()
    if not row:raise ModelReleaseError("MODEL_RELEASE_NOT_FOUND","registered model version not found",404)
    release=_public(row);_,manifest=_registry(release,True);return {"valid":True,"model_id":model_id,"version":version,"manifest_sha256":release["registered_model_manifest_sha256"],"file_count":len(manifest["files"])}


def stage_release(release_id:str,expected:int,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:
    _enabled("release",actor_id);release=_versioned(release_id,expected,{"registered"});root,manifest=_registry(release)
    with get_connection() as c:c.execute("UPDATE model_releases SET status='staging',updated_at=?,row_version=row_version+1 WHERE release_id=? AND row_version=?",(_now(),release_id,expected));_event(c,release_id,"STAGING_STARTED",actor_id,request_id)
    try:
        loaded=runtime.preload(release,root,manifest);result=runtime.health(loaded);runtime.unload(loaded)
        if not result.get("healthy"):raise RuntimeError("staging health failed")
    except Exception as exc:
        with get_connection() as c:c.execute("UPDATE model_releases SET status='failed',staging_result_json=?,updated_at=?,row_version=row_version+1 WHERE release_id=?",(_json({"passed":False,"error_code":"MODEL_STAGING_SELF_TEST_FAILED"}),_now(),release_id));_event(c,release_id,"STAGING_SELF_TEST_FAILED",actor_id,request_id,level="error",message="staging self-test failed")
        raise ModelReleaseError("MODEL_STAGING_SELF_TEST_FAILED","staging model load or self-test failed",422) from exc
    with get_connection() as c:
        c.execute("UPDATE model_releases SET status='staged',staging_result_json=?,staged_by=?,staged_at=?,updated_at=?,row_version=row_version+1 WHERE release_id=?",(_json(result),actor_id,_now(),_now(),release_id));c.execute("UPDATE models SET status='staged' WHERE release_id=?",(release_id,));_event(c,release_id,"STAGING_MODEL_LOADED",actor_id,request_id);_event(c,release_id,"STAGING_SELF_TEST_PASSED",actor_id,request_id,payload={"output_schema":result.get("output_schema")});_event(c,release_id,"RELEASE_STAGED",actor_id,request_id);_operation(c,"stage_model_release",{"release_id":release_id},actor_id)
    return get_release(release_id)


def _assignment(slot:str)->dict[str,Any]|None:
    with get_connection() as c:row=c.execute("SELECT * FROM active_model_assignments WHERE slot=?",(slot,)).fetchone()
    return _public(row) if row else None


def list_assignments()->list[dict[str,Any]]:
    result=[]
    for slot,task in (("detector","detection"),("segmenter","segmentation"),("anomaly_detector","anomaly_detection")):
        assignment=_assignment(slot)
        if assignment:
            active=get_release(assignment["active_release_id"]) if assignment.get("active_release_id") else None;cache=runtime.cache_status().get(slot)
            assignment.update({"legacy":False,"runtime_cache":cache,"model_id":active.get("model_id") if active else None,"version":active.get("version") if active else None,"cache_consistent":bool(cache and cache.get("release_id")==assignment.get("active_release_id") and cache.get("manifest_sha256")==assignment.get("model_manifest_sha256"))})
            result.append(assignment);continue
        with get_connection() as c:
            if slot=="detector":model=c.execute("SELECT id,name,version FROM models WHERE is_active=1 AND task_type IN ('detection','object_detection') LIMIT 1").fetchone()
            elif slot=="anomaly_detector":model=c.execute("SELECT id,name,version FROM models WHERE is_active=1 AND task_type='anomaly_detection' LIMIT 1").fetchone()
            else:model=c.execute("SELECT id,name,version FROM models WHERE is_active=1 AND task_type='segmentation' LIMIT 1").fetchone()
        result.append({"assignment_id":None,"slot":slot,"task_type":task,"active_release_id":None,"previous_release_id":None,"health_status":"unknown" if model else "unavailable","assignment_version":0,"row_version":0,"legacy":bool(model),"legacy_model":dict(model) if model else None,"model_id":model["id"] if model else None,"version":model["version"] if model else None,"runtime_cache":runtime.cache_status().get(slot),"cache_consistent":None})
    return result


def get_assignment(slot:str)->dict[str,Any]:
    if slot not in SLOTS.values():raise ModelReleaseError("MODEL_SLOT_TASK_MISMATCH","model slot is invalid",422)
    return next(item for item in list_assignments() if item["slot"]==slot)


def _attempt(c:Any,release:dict[str,Any],slot:str,action:str,source:str|None,expected:int|None,actor:str|None,request_id:str|None)->str:
    attempt=_id("MACT");now=_now();c.execute("INSERT INTO model_activation_attempts(attempt_id,release_id,slot,action,source_release_id,target_release_id,expected_assignment_version,status,actor_id,request_id,started_at,created_at) VALUES(?,?,?,?,?,?,?,'preparing',?,?,?,?)",(attempt,release["release_id"],slot,action,source,release["release_id"],expected,actor,request_id,now,now));return attempt


def activate_release(release_id:str,expected:int,expected_assignment:int|None,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:
    _enabled("activation",actor_id);release=_versioned(release_id,expected,{"staged","superseded","rolled_back"});return _switch(release,expected,expected_assignment,"activate",actor_id,request_id)


def rollback_release(release_id:str,expected:int,expected_assignment:int|None,target_release_id:str|None,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:
    _enabled("activation",actor_id);current=_versioned(release_id,expected,{"active"});assignment=_assignment(SLOTS[current["task_type"]]);target_id=target_release_id or (assignment and assignment.get("previous_release_id"))
    if not target_id:raise ModelReleaseError("MODEL_ROLLBACK_TARGET_INVALID","rollback target is required",422)
    target=get_release(target_id)
    if target["task_type"]!=current["task_type"] or target["status"] not in {"staged","superseded"}:raise ModelReleaseError("MODEL_ROLLBACK_TARGET_INVALID","rollback target is not a staged compatible release",422)
    result=_switch(target,target["row_version"],expected_assignment,"rollback",actor_id,request_id,current_release=current)
    return result


def _switch(target:dict[str,Any],expected_release:int,expected_assignment:int|None,action:str,actor_id:str|None,request_id:str|None,current_release:dict[str,Any]|None=None)->dict[str,Any]:
    slot=SLOTS[target["task_type"]];assignment=_assignment(slot);actual_version=assignment["assignment_version"] if assignment else 0
    if expected_assignment is None or expected_assignment!=actual_version:raise ModelReleaseError("MODEL_ACTIVATION_ASSIGNMENT_CONFLICT","active assignment version conflict",409,{"current_assignment_version":actual_version})
    root,manifest=_registry(target)
    try:loaded=runtime.preload(target,root,manifest)
    except Exception as exc:raise ModelReleaseError("MODEL_ACTIVATION_PRELOAD_FAILED","activation preload failed",422) from exc
    if not _SWITCH_LOCKS[slot].acquire(blocking=False):runtime.unload(loaded);raise ModelReleaseError("MODEL_ACTIVATION_ASSIGNMENT_CONFLICT","another slot switch is in progress",409)
    previous_cache=None;attempt_id=None;old_assignment=assignment;old_active_model=None
    try:
        with get_connection() as c:
            c.execute("BEGIN IMMEDIATE");fresh=c.execute("SELECT * FROM active_model_assignments WHERE slot=?",(slot,)).fetchone();fresh_version=fresh["assignment_version"] if fresh else 0
            if fresh_version!=expected_assignment:raise ModelReleaseError("MODEL_ACTIVATION_ASSIGNMENT_CONFLICT","active assignment changed during preload",409)
            old_release=fresh["active_release_id"] if fresh else None;old_model=c.execute("SELECT id FROM models WHERE is_active=1 AND task_type IN ('detection','object_detection')",()).fetchone() if slot=="detector" else c.execute("SELECT id FROM models WHERE is_active=1 AND task_type=?",(target["task_type"],)).fetchone();old_active_model=old_model[0] if old_model else None
            attempt_id=_attempt(c,target,slot,action,old_release,expected_assignment,actor_id,request_id);_event(c,target["release_id"],"ROLLBACK_REQUESTED" if action=="rollback" else "ACTIVATION_REQUESTED",actor_id,request_id);_event(c,target["release_id"],"ACTIVATION_PRELOAD_PASSED" if action=="activate" else "ROLLBACK_PRELOAD_PASSED",actor_id,request_id)
            if fresh:c.execute("UPDATE active_model_assignments SET active_release_id=?,previous_release_id=?,activated_at=?,activated_by=?,health_status='unknown',model_manifest_sha256=?,assignment_version=assignment_version+1,row_version=row_version+1 WHERE slot=? AND assignment_version=?",(target["release_id"],old_release,_now(),actor_id,target["registered_model_manifest_sha256"],slot,expected_assignment))
            else:c.execute("""INSERT INTO active_model_assignments(
              assignment_id,slot,task_type,active_release_id,previous_release_id,activated_at,activated_by,health_status,model_manifest_sha256,assignment_version,row_version,extensions_json
              ) VALUES(?,?,?,?,?,?,?,?,?,1,1,?)""",(_id("MASGN"),slot,target["task_type"],target["release_id"],None,_now(),actor_id,"unknown",target["registered_model_manifest_sha256"],_json({})))
            c.execute("UPDATE model_releases SET status='activating',updated_at=?,row_version=row_version+1 WHERE release_id=?",(_now(),target["release_id"]));c.execute("UPDATE model_activation_attempts SET status='switching',preload_result_json=? WHERE attempt_id=?",(_json(loaded.self_test),attempt_id));_event(c,target["release_id"],"ACTIVE_ASSIGNMENT_SWITCHED",actor_id,request_id,payload={"slot":slot,"previous_release_id":old_release})
        previous_cache=runtime.swap(slot,loaded)
        health=runtime.health(loaded)
        if not health.get("healthy"):raise ModelReleaseError("MODEL_POST_ACTIVATION_HEALTH_FAILED","post activation health check failed",422)
        with get_connection() as c:
            c.execute("BEGIN IMMEDIATE");source_id=(old_assignment or {}).get("active_release_id")
            if source_id:c.execute("UPDATE model_releases SET status=?,updated_at=?,row_version=row_version+1 WHERE release_id=?",("rolled_back" if action=="rollback" and current_release and source_id==current_release["release_id"] else "superseded",_now(),source_id))
            if slot=="detector":c.execute("UPDATE models SET is_active=0,status=CASE WHEN status='active' THEN 'staged' ELSE status END WHERE task_type IN ('detection','object_detection')")
            else:c.execute("UPDATE models SET is_active=0,status=CASE WHEN status='active' THEN 'staged' ELSE status END WHERE task_type=?",(target["task_type"],))
            c.execute("UPDATE models SET is_active=1,status='active' WHERE release_id=?",(target["release_id"],));c.execute("UPDATE model_releases SET status='active',activation_result_json=?,health_check_result_json=?,activated_by=?,activated_at=?,updated_at=?,row_version=row_version+1 WHERE release_id=?",(_json({"slot":slot,"assignment_version":expected_assignment+1}),_json(health),actor_id,_now(),_now(),target["release_id"]));c.execute("UPDATE active_model_assignments SET health_status='healthy' WHERE slot=?",(slot,));c.execute("UPDATE model_activation_attempts SET status='succeeded',switch_result_json=?,health_result_json=?,finished_at=? WHERE attempt_id=?",(_json({"assignment_version":expected_assignment+1}),_json(health),_now(),attempt_id));_event(c,target["release_id"],"POST_ACTIVATION_HEALTH_PASSED",actor_id,request_id);_event(c,target["release_id"],"ROLLBACK_COMPLETED" if action=="rollback" else "RELEASE_ACTIVATED",actor_id,request_id);_operation(c,"rollback_model_release" if action=="rollback" else "activate_model_release",{"release_id":target["release_id"],"slot":slot},actor_id)
        if previous_cache:runtime.unload(previous_cache)
        return get_release(target["release_id"])
    except Exception as exc:
        if previous_cache is not None or runtime.cache_status().get(slot,{}).get("release_id")==target["release_id"]:runtime.restore(slot,previous_cache)
        if attempt_id:
            with get_connection() as c:
                c.execute("BEGIN IMMEDIATE")
                if old_assignment:c.execute("UPDATE active_model_assignments SET active_release_id=?,previous_release_id=?,health_status=?,model_manifest_sha256=?,assignment_version=?,row_version=row_version+1 WHERE slot=?",(old_assignment["active_release_id"],old_assignment.get("previous_release_id"),old_assignment["health_status"],old_assignment.get("model_manifest_sha256"),old_assignment["assignment_version"],slot))
                else:c.execute("DELETE FROM active_model_assignments WHERE slot=?",(slot,))
                if slot=="detector":c.execute("UPDATE models SET is_active=0 WHERE task_type IN ('detection','object_detection')")
                else:c.execute("UPDATE models SET is_active=0 WHERE task_type=?",(target["task_type"],))
                if old_active_model:c.execute("UPDATE models SET is_active=1,status='active' WHERE id=?",(old_active_model,))
                c.execute("UPDATE model_releases SET status='staged',health_check_result_json=?,updated_at=?,row_version=row_version+1 WHERE release_id=?",(_json({"healthy":False,"compensated":True}),_now(),target["release_id"]));c.execute("UPDATE model_activation_attempts SET status='compensated',compensation_result_json=?,error_code=?,error_summary=?,finished_at=? WHERE attempt_id=?",(_json({"assignment_restored":True,"cache_restored":True}),getattr(exc,"code","MODEL_ACTIVATION_CACHE_SWITCH_FAILED"),"activation failed and was compensated",_now(),attempt_id));_event(c,target["release_id"],"POST_ACTIVATION_HEALTH_FAILED",actor_id,request_id,level="error",message="activation failed and was compensated")
        if isinstance(exc,ModelReleaseError):raise
        raise ModelReleaseError("MODEL_ACTIVATION_CACHE_SWITCH_FAILED","activation cache switch failed and was compensated",422) from exc
    finally:_SWITCH_LOCKS[slot].release()


def list_events(release_id:str)->list[dict[str,Any]]:
    get_release(release_id)
    with get_connection() as c:rows=c.execute("SELECT * FROM model_release_events WHERE release_id=? ORDER BY sequence",(release_id,)).fetchall()
    return [_public(row) for row in rows]


def list_attempts(release_id:str)->list[dict[str,Any]]:
    get_release(release_id)
    with get_connection() as c:rows=c.execute("SELECT * FROM model_activation_attempts WHERE release_id=? ORDER BY created_at DESC",(release_id,)).fetchall()
    return [_public(row) for row in rows]


def list_registry()->list[dict[str,Any]]:
    with get_connection() as c:rows=c.execute("SELECT id,name,version,task_type,status,is_active,registry_relative_path,model_manifest_sha256,release_id,created_at FROM models ORDER BY created_at DESC").fetchall()
    return [{**dict(row),"is_active":bool(row["is_active"]),"legacy":not bool(row["release_id"])} for row in rows]


def archive_release(release_id:str,expected:int,actor_id:str|None=None,request_id:str|None=None)->dict[str,Any]:
    _enabled("release",actor_id);release=_versioned(release_id,expected,{"draft","blocked","failed","rolled_back","superseded"})
    with get_connection() as c:c.execute("UPDATE model_releases SET status='archived',updated_at=?,row_version=row_version+1 WHERE release_id=? AND row_version=?",(_now(),release_id,expected));_event(c,release_id,"RELEASE_ARCHIVED",actor_id,request_id);_operation(c,"archive_model_release",{"release_id":release_id},actor_id)
    return get_release(release_id)


def startup_recovery()->dict[str,Any]:
    recovered=[];failed=[];fallbacks=[];cfg=config()
    for assignment in [item for item in list_assignments() if not item.get("legacy") and item.get("active_release_id")]:
        release=get_release(assignment["active_release_id"]);slot=assignment["slot"]
        try:
            root,manifest=_registry(release);loaded=runtime.preload(release,root,manifest);previous=runtime.swap(slot,loaded);health=runtime.health(loaded)
            if not health.get("healthy"):raise RuntimeError("startup health failed")
            with get_connection() as c:
                c.execute("BEGIN IMMEDIATE");c.execute("UPDATE active_model_assignments SET health_status='healthy',row_version=row_version+1 WHERE slot=?",(slot,));c.execute("UPDATE model_releases SET status='active',health_check_result_json=?,updated_at=?,row_version=row_version+1 WHERE release_id=?",(_json(health),_now(),release["release_id"]));c.execute("UPDATE models SET is_active=0 WHERE task_type IN ('detection','object_detection')" if slot=="detector" else "UPDATE models SET is_active=0 WHERE task_type=?",() if slot=="detector" else (release["task_type"],));c.execute("UPDATE models SET is_active=1,status='active' WHERE release_id=?",(release["release_id"],));attempt=_attempt(c,release,slot,"startup_recovery",release["release_id"],assignment["assignment_version"],None,None);c.execute("UPDATE model_activation_attempts SET status='succeeded',health_result_json=?,finished_at=? WHERE attempt_id=?",(_json(health),_now(),attempt));_event(c,release["release_id"],"STARTUP_RECOVERY_SUCCEEDED",payload={"slot":slot})
            if previous and previous is not loaded:runtime.unload(previous)
            recovered.append(slot)
        except Exception as exc:
            fallback_id=(cfg.get("known_good_fallbacks") or {}).get(slot)
            fallback=None
            if fallback_id and fallback_id!=release["release_id"]:
                try:
                    fallback=get_release(str(fallback_id))
                    if fallback["task_type"]!=release["task_type"] or fallback["status"] not in {"staged","superseded","rolled_back","active"}:raise ModelReleaseError("MODEL_ROLLBACK_TARGET_INVALID","configured startup fallback is not eligible",422)
                    root,manifest=_registry(fallback);loaded=runtime.preload(fallback,root,manifest);previous=runtime.swap(slot,loaded);health=runtime.health(loaded)
                    if not health.get("healthy"):raise RuntimeError("fallback startup health failed")
                    with get_connection() as c:
                        c.execute("BEGIN IMMEDIATE");attempt=_attempt(c,release,slot,"startup_recovery",release["release_id"],assignment["assignment_version"],None,None)
                        c.execute("UPDATE active_model_assignments SET active_release_id=?,previous_release_id=?,health_status='healthy',model_manifest_sha256=?,assignment_version=assignment_version+1,row_version=row_version+1 WHERE slot=?",(fallback["release_id"],release["release_id"],fallback["registered_model_manifest_sha256"],slot));c.execute("UPDATE model_releases SET status='failed',health_check_result_json=?,updated_at=?,row_version=row_version+1 WHERE release_id=?",(_json({"healthy":False,"startup_recovery_failed":True}),_now(),release["release_id"]));c.execute("UPDATE model_releases SET status='active',health_check_result_json=?,updated_at=?,row_version=row_version+1 WHERE release_id=?",(_json(health),_now(),fallback["release_id"]));c.execute("UPDATE models SET is_active=0 WHERE task_type IN ('detection','object_detection')" if slot=="detector" else "UPDATE models SET is_active=0 WHERE task_type=?",() if slot=="detector" else (fallback["task_type"],));c.execute("UPDATE models SET is_active=1,status='active' WHERE release_id=?",(fallback["release_id"],));c.execute("UPDATE model_activation_attempts SET status='succeeded',health_result_json=?,compensation_result_json=?,finished_at=? WHERE attempt_id=?",(_json(health),_json({"known_good_fallback_release_id":fallback["release_id"]}),_now(),attempt));_event(c,release["release_id"],"STARTUP_RECOVERY_FALLBACK_USED",level="warning",payload={"slot":slot,"fallback_release_id":fallback["release_id"]})
                    if previous and previous is not loaded:runtime.unload(previous)
                    recovered.append(slot);fallbacks.append(slot);continue
                except Exception:pass
            with get_connection() as c:
                c.execute("UPDATE active_model_assignments SET health_status='unavailable',row_version=row_version+1 WHERE slot=?",(slot,));attempt=_attempt(c,release,slot,"startup_recovery",release["release_id"],assignment["assignment_version"],None,None);c.execute("UPDATE model_activation_attempts SET status='failed',error_code='MODEL_STARTUP_RECOVERY_FAILED',error_summary=?,finished_at=? WHERE attempt_id=?",("active registry or health verification failed",_now(),attempt));_event(c,release["release_id"],"STARTUP_RECOVERY_FAILED",level="error",message="active model could not be restored")
            failed.append(slot)
    return {"recovered":recovered,"fallbacks":fallbacks,"failed":failed,"cache":runtime.cache_status()}
