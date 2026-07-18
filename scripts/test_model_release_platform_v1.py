"""Isolated 12G-2 acceptance; production database, registry, and cache are read-only snapshots."""
from __future__ import annotations
import json,os,shutil,tempfile,threading
import yaml
from pathlib import Path
from fastapi.testclient import TestClient
from PIL import Image
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from backend.app.database import sqlite as database
from backend.app.main import create_app
from backend.app.model_release import runtime
from backend.app.services import evaluation_platform_service as evaluations,model_release_service as releases,record_service
from backend.app.schemas.evaluation_platform import EvaluationCreate
from backend.app.services import training_center_service as training
from scripts.test_model_evaluation_platform_v1 import successful_run
from scripts.test_training_job_backend_v1 import freeze_gc10

PASSED=0
def check(value,message):
 global PASSED
 if not value:raise AssertionError(message)
 PASSED+=1;print(f"[OK] {message}")
def adapter_staging_fixtures(temp):
 import gc,torch
 from backend.app.training.deeplabv3plus import DeepLabV3Plus
 deep=temp/"adapter-staging/deeplab";deep.mkdir(parents=True);checkpoint=deep/"model.pt";model=DeepLabV3Plus(2,backbone="resnet50",pretrained=False);torch.save({"schema_version":"deeplab-checkpoint-v1","taxonomy_snapshot":{"background":0,"defect":1},"backbone":"resnet50","model_state_dict":model.state_dict(),"config_snapshot":{"image_size":32}},checkpoint);del model;gc.collect()
 loaded=runtime.preload({"release_id":"FIX_DEEPLAB","model_id":"fixture-deeplab","version":"1.0.0","registered_model_manifest_sha256":"d"*64,"task_type":"segmentation","adapter_id":"deeplabv3plus-v1"},deep,{"model_artifact_relative_path":"model.pt"});check(loaded.self_test["output_schema"]=="segmentation-logits-v1","DeepLabV3+ staging performs real checkpoint load and finite-logit self-test");runtime.unload(loaded)
 patch=temp/"adapter-staging/patchcore/model/patchcore";shutil.copytree(ROOT/"storage/models/patchcore/patchcore-experimental-ksdd2-v1-20260715",patch)
 loaded=runtime.preload({"release_id":"FIX_PATCHCORE","model_id":"fixture-patchcore","version":"1.0.0","registered_model_manifest_sha256":"p"*64,"task_type":"anomaly_detection","adapter_id":"patchcore-v1"},temp/"adapter-staging/patchcore",{"model_artifact_relative_path":"model/patchcore/memory_bank.npy"});check(loaded.self_test["output_schema"]=="patchcore-score-v1","PatchCore staging performs real artifact load and finite-score self-test");runtime.unload(loaded)
def expect(code,fn,message):
 try:fn()
 except releases.ModelReleaseError as exc:check(exc.code==code,message)
 else:raise AssertionError(message)
def snapshot():
 with database.get_connection() as c:
  names={r[0] for r in c.execute("select name from sqlite_master where type='table'")};counts={n:c.execute(f"select count(*) from {n}").fetchone()[0] for n in ("models","inference_records","review_tasks","case_candidates","cases") if n in names};active=[tuple(r) for r in c.execute("select id,is_active from models where is_active=1 order by id")]
 return {"counts":counts,"active":active}
def qualified_candidate(version,run,artifact,tag):
 payload=EvaluationCreate.model_validate({"source_run_id":run["run_id"],"source_artifact_id":artifact["artifact_id"],"evaluation_dataset_version_id":version["dataset_version_id"],"evaluation_split":"test","extensions":{"controlled_release_acceptance":True}}).model_dump(mode="json")
 evaluation=evaluations.create_evaluation(payload)
 with database.get_connection() as c:
  c.execute("UPDATE evaluation_runs SET status='succeeded',validated=1,provisional=0,metrics_summary_json=?,limitations_json=?,finished_at=datetime('now'),row_version=row_version+1 WHERE evaluation_id=?",(json.dumps({"sample_count":40,"precision":1,"recall":1,"map50":1,"map50_95":1,"class_support":{"fixture":40},"false_positives":0,"false_negatives":0}),json.dumps([{"code":"CONTROLLED_RELEASE_ACCEPTANCE","message":"isolated release-control fixture; not a production performance claim"}]),evaluation["evaluation_id"]))
  candidate_id=f"MCAND_{tag}";now=releases._now();c.execute("""INSERT INTO model_candidates(candidate_id,source_run_id,source_artifact_id,evaluation_id,task_type,model_family,adapter_id,candidate_version,status,purpose,promotion_eligibility,blocking_reasons_json,warning_reasons_json,comparison_summary_json,license_status,dataset_version_id,evaluation_dataset_version_id,provisional,reviewed_at,review_note,created_at,updated_at,extensions_json)
   VALUES(?,?,?,?,?,?,?,'qualified','approved','production_candidate',1,'[]','[]','{}','production_compatible',?,?,0,?,'controlled isolated approval',?,?,?)""",(candidate_id,run["run_id"],artifact["artifact_id"],evaluation["evaluation_id"],"detection","yolo","yolo-v1",version["dataset_version_id"],version["dataset_version_id"],now,now,now,json.dumps({"controlled_release_acceptance":True})))
 return candidate_id
def lifecycle(candidate_id,model_id,version):
 before_assignment=releases.get_assignment("detector")
 release=releases.create_release({"candidate_id":candidate_id,"model_id":model_id,"name":model_id,"version":version,"target_environment":"local_production","release_note":"isolated acceptance","created_by":None,"extensions":{}});check(release["status"]=="draft","qualified candidate creates draft Release")
 release=releases.validate_release(release["release_id"],release["row_version"]);check(release["validation_result"]["valid"],"Release evidence validation passes")
 release=releases.register_release(release["release_id"],release["row_version"]);check(release["status"]=="registered" and release["registered_model_manifest_sha256"],"immutable registration produces canonical manifest")
 assignment=releases.get_assignment("detector");check(assignment["assignment_version"]==before_assignment["assignment_version"] and assignment["active_release_id"]==before_assignment["active_release_id"],"registration does not activate or change assignment")
 release=releases.stage_release(release["release_id"],release["row_version"]);check(release["status"]=="staged" and release["staging_result"]["healthy"],"YOLO staging performs real load and self-test")
 return release
def main():
 old_db=database.DATABASE_PATH;old_eval_root=evaluations.PROJECT_ROOT;old_release_root=releases.PROJECT_ROOT;prod=Path(old_db);prod_before=snapshot();prod_bytes=prod.read_bytes() if prod.is_file() else None;temp=Path(tempfile.mkdtemp(prefix="release_v1_"));registry=temp/"registry";config_path=temp/"release.yaml";runtime.clear()
 old_env={k:os.environ.get(k) for k in ("MATERIALINSPECT_DATASET_ASSET_ROOT","MATERIALINSPECT_DATASET_MANIFEST_ROOT","MATERIALINSPECT_DATASET_IMPORT_ROOT","MATERIALINSPECT_MODEL_RELEASE_CONFIG","MATERIALINSPECT_MODEL_REGISTRY_ROOT","MATERIALINSPECT_ISOLATED_ACCEPTANCE")}
 try:
  database.DATABASE_PATH=temp/"isolated.sqlite3";evaluations.PROJECT_ROOT=temp;releases.PROJECT_ROOT=temp
  os.environ.update({"MATERIALINSPECT_DATASET_ASSET_ROOT":str(ROOT),"MATERIALINSPECT_DATASET_MANIFEST_ROOT":str(temp/"manifests"),"MATERIALINSPECT_DATASET_IMPORT_ROOT":str(temp/"imports"),"MATERIALINSPECT_MODEL_RELEASE_CONFIG":str(config_path),"MATERIALINSPECT_MODEL_REGISTRY_ROOT":str(registry),"MATERIALINSPECT_ISOLATED_ACCEPTANCE":"1"})
  config_path.write_text("""schema_version: model-release-config-v1
release_enabled: true
activation_enabled: true
registry_root: registry
allowed_target_environments: [local_staging, local_production]
staging_timeout_seconds: 900
activation_timeout_seconds: 900
health_check_timeout_seconds: 120
retain_previous_active_count: 2
known_good_fallbacks: {}
require_authenticated_actor: false
allowed_slots: [detector, segmenter, anomaly_detector]
adapter_versions: [yolo-v1, deeplabv3plus-v1, patchcore-v1]
cleanup_policy: {failed_temporary_registry: remove}
""",encoding="utf-8")
  database.initialize_database();database.initialize_database()
  with database.get_connection() as c:
   tables={r[0] for r in c.execute("select name from sqlite_master where type='table'")};triggers={r[0] for r in c.execute("select name from sqlite_master where type='trigger'")}
   initial_inference_count=c.execute("select count(*) from inference_records").fetchone()[0]
  check({"model_releases","active_model_assignments","model_release_events","model_activation_attempts"}<=tables,"migration is idempotent and creates release entities");check("trg_model_release_events_no_update" in triggers,"ReleaseEvent is append-only");adapter_staging_fixtures(temp)
  production_cfg=yaml.safe_load((ROOT/"configs/model_release.yaml").read_text(encoding="utf-8"));check(production_cfg["release_enabled"] is False and production_cfg["activation_enabled"] is False,"production release and activation are disabled by default");check(production_cfg["require_authenticated_actor"] is True,"production release operations require authenticated actor by default")
  version=freeze_gc10();weight=(ROOT/"storage/models/gc10_yolov8n_best.pt").read_bytes();run,artifact=successful_run(version,temp,weight)
  with database.get_connection() as c:
   now=releases._now();base=(run["run_id"],artifact["artifact_id"],version["dataset_version_id"],now)
   for suffix,status,purpose,eligible,provisional,license_status in (("UNAPP","pending_review","production_candidate",1,0,"production_compatible"),("EXPERIMENT","approved","experiment",1,0,"production_compatible"),("INELIGIBLE","approved","production_candidate",0,0,"production_compatible"),("PROVISIONAL","approved","production_candidate",1,1,"production_compatible"),("LICENSE","approved","production_candidate",1,0,"license_unknown")):
    c.execute("""INSERT INTO model_candidates(candidate_id,source_run_id,source_artifact_id,evaluation_id,task_type,model_family,adapter_id,candidate_version,status,purpose,promotion_eligibility,blocking_reasons_json,warning_reasons_json,comparison_summary_json,license_status,dataset_version_id,evaluation_dataset_version_id,provisional,created_at,updated_at,extensions_json)
     VALUES(?,?,?,'NO_EVAL','detection','yolo','yolo-v1',?,?,?,?,?,'[]','{}',?,?,?, ?,?,?,'{}')""",(f"MCAND_{suffix}",run["run_id"],artifact["artifact_id"],suffix,status,purpose,eligible,'[]' if eligible else '[{"code":"BLOCKED"}]',license_status,version["dataset_version_id"],version["dataset_version_id"],provisional,now,now))
  expect("MODEL_CANDIDATE_NOT_APPROVED",lambda:releases.create_release({"candidate_id":"MCAND_UNAPP","model_id":"bad-a","name":"bad","version":"1.0.0","target_environment":"local_production","created_by":None,"extensions":{}}),"unapproved candidate is rejected before Release creation")
  expect("MODEL_CANDIDATE_NOT_PROMOTION_ELIGIBLE",lambda:releases.create_release({"candidate_id":"MCAND_INELIGIBLE","model_id":"bad-b","name":"bad","version":"1.0.0","target_environment":"local_production","created_by":None,"extensions":{}}),"promotion-ineligible candidate is rejected")
  expect("MODEL_CANDIDATE_NOT_PROMOTION_ELIGIBLE",lambda:releases.create_release({"candidate_id":"MCAND_EXPERIMENT","model_id":"bad-c","name":"bad","version":"1.0.0","target_environment":"local_production","created_by":None,"extensions":{}}),"experiment candidate is rejected")
  expect("MODEL_CANDIDATE_PROVISIONAL",lambda:releases.create_release({"candidate_id":"MCAND_PROVISIONAL","model_id":"bad-d","name":"bad","version":"1.0.0","target_environment":"local_production","created_by":None,"extensions":{}}),"provisional candidate is rejected")
  expect("MODEL_CANDIDATE_LICENSE_BLOCKED",lambda:releases.create_release({"candidate_id":"MCAND_LICENSE","model_id":"bad-e","name":"bad","version":"1.0.0","target_environment":"local_production","created_by":None,"extensions":{}}),"license_unknown candidate is rejected")
  c1=qualified_candidate(version,run,artifact,"QUAL1");r1=lifecycle(c1,"controlled-yolo-v1","1.0.0");check(releases.verify_registry(r1["model_id"],r1["version"])["valid"],"registry SHA verification passes")
  r1=releases.activate_release(r1["release_id"],r1["row_version"],0);a1=releases.get_assignment("detector");check(r1["status"]=="active" and a1["active_release_id"]==r1["release_id"],"preload and slot switch activate first Release");identity=runtime.infer("detector",Image.new("RGB",(64,64)));check(identity["release_id"]==r1["release_id"],"inference cache records release identity")
  record_service.save_inference_record({"record_id":"REC_RELEASE_FIXTURE","image_id":"IMG_RELEASE_FIXTURE","image_name":"isolated-fixture.png","defect_type":"none","risk_level":"low","model_id":identity["model_id"],"model_name":"controlled fixture","mode":"fast","is_mock":False,"result":{"release_identity":identity},"schema_version":None,"result_v1":None,"image_url":"/isolated/original.png","result_image_url":"/isolated/result.png","mask_image_url":"/isolated/mask.png","heatmap_image_url":"/isolated/heatmap.png","report_url":"/isolated/report.html","created_at":releases._now(),"model_version":identity["model_version"],"release_id":identity["release_id"],"model_manifest_sha256":identity["model_manifest_sha256"],"active_assignment_version":a1["assignment_version"]})
  with database.get_connection() as c:persisted=c.execute("SELECT model_id,model_version,release_id,model_manifest_sha256,active_assignment_version FROM inference_records WHERE record_id='REC_RELEASE_FIXTURE'").fetchone()
  check(tuple(persisted)==(identity["model_id"],identity["model_version"],identity["release_id"],identity["model_manifest_sha256"],a1["assignment_version"]),"isolated inference record persists model, version, Release, manifest, and assignment identity")
  c2=qualified_candidate(version,run,artifact,"QUAL2");r2=lifecycle(c2,"controlled-yolo-v2","2.0.0");entered=threading.Event();finish=threading.Event();observed=[]
  def hold_old_reference():
   with runtime.acquire("detector") as loaded:observed.append(loaded.release_id);entered.set();finish.wait(30);observed.append(loaded.release_id)
  request=threading.Thread(target=hold_old_reference);request.start();entered.wait(10);r2=releases.activate_release(r2["release_id"],r2["row_version"],a1["assignment_version"]);check(observed==[r1["release_id"]],"in-flight inference retains its acquired old model during switch");finish.set();request.join(30);check(observed==[r1["release_id"],r1["release_id"]] and runtime.cache_status()["detector"]["release_id"]==r2["release_id"],"new inference cache uses new Release while old reference completes");check(r2["status"]=="active" and releases.get_release(r1["release_id"])["status"]=="superseded","second activation supersedes prior Release")
  expect("MODEL_ACTIVATION_ASSIGNMENT_CONFLICT",lambda:releases.activate_release(r1["release_id"],releases.get_release(r1["release_id"])["row_version"],0),"stale assignment version cannot overwrite the active slot")
  assignment=releases.get_assignment("detector");rolled=releases.rollback_release(r2["release_id"],r2["row_version"],assignment["assignment_version"],r1["release_id"]);check(rolled["release_id"]==r1["release_id"] and rolled["status"]=="active","explicit rollback reactivates staged historical Release")
  assignment=releases.get_assignment("detector");r2=releases.get_release(r2["release_id"]);runtime.set_isolated_test_faults("health");expect("MODEL_POST_ACTIVATION_HEALTH_FAILED",lambda:releases.activate_release(r2["release_id"],r2["row_version"],assignment["assignment_version"]),"post-activation health failure is surfaced");runtime.set_isolated_test_faults();check(releases.get_assignment("detector")["active_release_id"]==r1["release_id"],"health failure compensation restores assignment");check(runtime.cache_status()["detector"]["release_id"]==r1["release_id"],"health failure compensation restores cache")
  attempts=releases.list_attempts(r2["release_id"]);check(any(x["status"]=="compensated" for x in attempts),"failed activation attempt remains auditable");events=releases.list_events(r1["release_id"]);check([x["sequence"] for x in events]==list(range(1,len(events)+1)),"ReleaseEvent sequence is monotonic")
  recovery=releases.startup_recovery();check("detector" in recovery["recovered"],"startup recovery reloads assignment and verifies health")
  with TestClient(create_app()) as client:
   check(client.get("/api/model-releases/NOPE").status_code==404,"Release API returns stable 404");check(client.post("/api/model-releases",json={}).status_code==422,"Release API returns stable 422");check(client.get("/api/model-assignments").status_code==200,"assignment API exposes all slots");check(client.get("/api/model-registry").status_code==200,"registry API exposes legacy and managed models");check(client.post("/api/models/gc10_yolov8n_baseline/activate",json={}).status_code==503,"legacy direct activate endpoint cannot bypass Release control");check("/api/model-releases/{release_id}/rollback" in client.get("/openapi.json").json()["paths"],"OpenAPI exposes explicit controlled rollback")
  r1_artifact=registry/r1["registry_relative_path"] / "model/artifact.pt";r1_artifact.write_bytes(b"corrupted-active-artifact");config_text=config_path.read_text(encoding="utf-8");config_path.write_text(config_text.replace("known_good_fallbacks: {}",f"known_good_fallbacks: {{detector: {r2['release_id']}}}"),encoding="utf-8");runtime.clear();recovery=releases.startup_recovery();check("detector" in recovery["fallbacks"],"corrupted active artifact uses only configured known-good fallback");check(releases.get_assignment("detector")["active_release_id"]==r2["release_id"],"known-good fallback updates assignment identity")
  r2=releases.get_release(r2["release_id"]);r2_artifact=registry/r2["registry_relative_path"] / "model/artifact.pt";r2_artifact.write_bytes(b"corrupted-fallback-artifact");config_path.write_text(config_text,encoding="utf-8");runtime.clear();recovery=releases.startup_recovery();check("detector" in recovery["failed"],"corrupted active artifact without fallback does not select an arbitrary model");check(releases.get_assignment("detector")["health_status"]=="unavailable","no-fallback startup recovery exposes unavailable health")
  with database.get_connection() as c:
   check(c.execute("select count(*) from inference_records").fetchone()[0]==initial_inference_count+1,"only the explicit isolated inference fixture writes a formal record");check(c.execute("select count(*) from model_releases where status='active' and task_type='detection'").fetchone()[0]==1,"only one active Release exists per slot")
  print(json.dumps({"success":True,"checks":PASSED,"registry":str(registry),"cache":runtime.cache_status()}))
 finally:
  runtime.clear();database.DATABASE_PATH=old_db;evaluations.PROJECT_ROOT=old_eval_root;releases.PROJECT_ROOT=old_release_root
  for key,value in old_env.items():
   if value is None:os.environ.pop(key,None)
   else:os.environ[key]=value
  shutil.rmtree(temp,ignore_errors=True)
  check(snapshot()==prod_before,"production business snapshot remains unchanged")
  check((prod.read_bytes() if prod.is_file() else None)==prod_bytes,"production SQLite bytes remain unchanged during isolated acceptance")
if __name__=="__main__":main()
