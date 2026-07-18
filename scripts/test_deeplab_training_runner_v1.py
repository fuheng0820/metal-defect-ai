"""Isolated genuine DeepLabV3+ engineering-smoke acceptance."""

from __future__ import annotations

import hashlib,json,os,shutil,sys,tempfile,uuid
from pathlib import Path
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from backend.app.database import sqlite as database
from backend.app.services import dataset_center_service as datasets,training_center_service as training
from backend.app.training import artifacts,control_plane
from backend.app.training.materialization import decode_severstal_rle
from backend.app.training.worker import execute_claim
from backend.app.evaluation.real_evaluator import evaluate as real_evaluate
from backend.app.evaluation.worker import claim_next_evaluation,execute_claim as execute_evaluation_claim
from backend.app.services import evaluation_platform_service as evaluations
from backend.app.schemas.evaluation_platform import EvaluationCreate

def sha(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()
def encode_rle(mask:np.ndarray)->str:
    flat=mask.T.reshape(-1)>0;padded=np.concatenate([[False],flat,[False]]);changes=np.flatnonzero(padded[1:]!=padded[:-1]);starts=changes[0::2]+1;lengths=changes[1::2]-changes[0::2];return " ".join(str(value) for pair in zip(starts,lengths) for value in pair)
def snapshot()->dict:
    with database.get_connection() as c:
        tables={r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")};return {name:c.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] for name in ("models","inference_records","review_tasks","case_candidates","cases") if name in tables}|{"active":[tuple(r) for r in c.execute("SELECT id,task_type FROM models WHERE is_active=1 ORDER BY id")]}

def fixture(root:Path,import_root:Path)->None:
    items=[]
    for index in range(8):
        image=np.zeros((48,64,3),dtype=np.uint8);image[:]=[60+index*5,80,100];mask=np.zeros((48,64),dtype=np.uint8);mask[5+index:22+index,8+index:30+2*index]=255;image[mask>0]=[180,80,70]
        image_path=root/f"image_{index}.png";mask_path=root/f"mask_{index}.png";Image.fromarray(image).save(image_path);Image.fromarray(mask).save(mask_path)
        image_rel=image_path.relative_to(ROOT).as_posix();mask_rel=mask_path.relative_to(ROOT).as_posix()
        if index%2:
            annotation_path=root/f"mask_{index}.rle.txt";rle=encode_rle(mask);annotation_path.write_text(rle,encoding="utf-8");annotation_rel=annotation_path.relative_to(ROOT).as_posix();mask_annotations=[{"class_id":1,"encoding":"rle","rle":rle}]
        else:annotation_path=mask_path;annotation_rel=mask_rel;mask_annotations=[{"class_id":1,"mask_relative_path":mask_rel}]
        items.append({"source_entity_type":"manual_import","source_entity_id":f"deeplab:{index}","original_asset_id":f"fixture:{index}","image_relative_path":image_rel,"image_sha256":sha(image_path),"perceptual_hash":sha(image_path)[:16],
            "annotation_relative_path":annotation_rel,"annotation_sha256":sha(annotation_path),"label_type":"mask","class_labels":["defect"],"bbox_annotations":[],"mask_annotations":mask_annotations,"whole_image_label":None,
            "quality_status":"engineering_fixture","review_status":"human_confirmed","license_status":"internal_authorized","lineage_group":f"fixture:{index}","metadata":{"mask_dimensions":[48,64]},"eligibility":"eligible","exclusion_reasons":[]})
    import_root.mkdir(parents=True,exist_ok=True);(import_root/"deeplab_fixture.json").write_text(json.dumps({"items":items}),encoding="utf-8")

def main()->None:
    old_db=database.DATABASE_PATH;production_path=Path(old_db);before=snapshot();before_sha=sha(production_path)
    temp=Path(tempfile.mkdtemp(prefix="deeplab_v1_"));token=uuid.uuid4().hex[:8];fixture_root=ROOT/f"runtime/training/deeplab_fixture_{token}";output_rel=f"runtime/training/deeplab_smoke_{token}";output=ROOT/output_rel
    old_env={k:os.environ.get(k) for k in ("MATERIALINSPECT_DATASET_ASSET_ROOT","MATERIALINSPECT_DATASET_MANIFEST_ROOT","MATERIALINSPECT_DATASET_IMPORT_ROOT")};evaluation_root=None
    try:
        database.DATABASE_PATH=temp/"isolated.sqlite3";os.environ["MATERIALINSPECT_DATASET_ASSET_ROOT"]=str(ROOT);os.environ["MATERIALINSPECT_DATASET_MANIFEST_ROOT"]=str(temp/"manifests");os.environ["MATERIALINSPECT_DATASET_IMPORT_ROOT"]=str(temp/"imports")
        fixture_root.mkdir(parents=True);fixture(fixture_root,temp/"imports");database.initialize_database()
        dataset=datasets.create_dataset({"name":"DeepLab engineering fixture","task_type":"segmentation","source_type":"manual_import","license_status":"internal_authorized","defect_taxonomy_version":"fixture-bg-defect-v1","created_by":"12d3"})
        datasets.import_apply(dataset["dataset_id"],"controlled_manifest",limit=20,actor="12d3",manifest_name="deeplab_fixture.json")
        version=datasets.create_version(dataset["dataset_id"],{"version":"smoke-v1","purpose":"experiment","provisional":True,"actor":"12d3","extensions":{"taxonomy_classes":["defect"],"engineering_smoke_only":True}})
        version=datasets.split_version(version["dataset_version_id"],{"train":.5,"validation":.25,"test":.25},73,"group-stratified-v1",False,"primary_label",version["row_version"],"12d3");version=datasets.validate_version(version["dataset_version_id"],version["row_version"],"12d3")
        if not version.get("validation_result",{}).get("valid"):raise AssertionError(version.get("validation_result"))
        version=datasets.freeze_version(version["dataset_version_id"],version["row_version"],"12d3")
        cfg={"schema_version":"training-config-v1","task_type":"segmentation","model_family":"deeplabv3plus","base_model":"deeplabv3plus-resnet50","image_size":32,"batch_size":2,"epochs":1,"seed":73,"device_preference":"cpu","precision":"fp32","num_workers":0,
            "checkpoint_policy":{"save_best":True,"save_last":True},"evaluation_policy":{"evaluate_validation":True,"evaluate_test_after_training":False},"extensions":{"engineering_smoke_only":True},"backbone":"resnet50","pretrained_source":"none","optimizer":"AdamW","learning_rate":.001,"weight_decay":.0001,"loss":"cross_entropy","class_weights":None,"crop_size":32,"augmentation":{},"patience":2}
        job=training.create_job({"name":"deeplab-real-smoke","task_type":"segmentation","dataset_version_id":version["dataset_version_id"],"model_family":"deeplabv3plus","base_model":"deeplabv3plus-resnet50","purpose":"experiment","config":cfg,
            "requested_resources":{"device_type":"cpu","gpu_count":0,"cpu_cores":1,"system_memory_mb":1024,"disk_space_mb":512,"max_runtime_seconds":1800},"requested_by":"12d3","priority":"urgent","extensions":{"engineering_smoke_only":True}});job=training.submit_job(job["job_id"],job["row_version"],"12d3");run=training.list_job_runs(job["job_id"])[0]
        worker_cfg=control_plane.load_config()|{"enabled":True,"output_root":output_rel,"heartbeat_interval_seconds":2,"lease_ttl_seconds":30};caps=control_plane.probe_capabilities();worker=f"WKR_{token.upper():0<16}"[:20];process=f"PROC_{token.upper():0<16}"[:21];control_plane.register_worker(worker,process,"deeplab-smoke",caps,worker_cfg)
        claim=control_plane.claim_next_training_run(worker,process,worker_cfg);assert claim and claim["adapter_id"]=="deeplabv3plus-v1";execute_claim(claim,worker,process,worker_cfg);final=training.get_run(run["run_id"]);registered=artifacts.list_artifacts(run["run_id"])
        if final["status"]!="succeeded":raise AssertionError(final)
        types={item["artifact_type"] for item in registered};assert {"best_weights","last_weights","metrics_json","prediction_sample","artifact_manifest"}<=types
        source=next(item for item in registered if item["artifact_type"]=="best_weights")
        evaluation=evaluations.create_evaluation(EvaluationCreate.model_validate({"source_run_id":final["run_id"],"source_artifact_id":source["artifact_id"],"evaluation_dataset_version_id":version["dataset_version_id"],"evaluation_split":"test","extensions":{"engineering_smoke_only":True}}).model_dump(mode="json"))
        evaluation=evaluations.submit_evaluation(evaluation["evaluation_id"],evaluation["row_version"],"12g1-smoke");evaluation_claim=claim_next_evaluation(worker,process,30);assert evaluation_claim and evaluation_claim["adapter_id"]=="deeplabv3plus-v1"
        evaluated=execute_evaluation_claim(evaluation_claim,real_evaluate);evaluation_root=ROOT/"runtime"/"evaluations"/evaluated["evaluation_id"]
        if evaluated["status"]!="succeeded":
            stderr=evaluation_root/"logs"/"stderr.log";raise AssertionError({"evaluation":evaluated,"stderr":stderr.read_text(encoding="utf-8",errors="replace")[-5000:] if stderr.is_file() else "missing"})
        candidate=evaluations.create_candidate({"evaluation_id":evaluated["evaluation_id"],"source_artifact_id":source["artifact_id"],"candidate_version":"real-smoke-deeplab","purpose":"experiment","extensions":{"engineering_smoke_only":True}})
        decoded=decode_severstal_rle("1 2 5 1",2,3);assert decoded.shape==(2,3) and int(decoded.sum())==3 and int(decode_severstal_rle("",2,3).sum())==0
        try:decode_severstal_rle("0 2",2,3);raise AssertionError("invalid RLE accepted")
        except control_plane.ControlPlaneError as exc:assert exc.code=="DEEPLAB_RLE_INVALID"
        print(json.dumps({"status":"passed","engineering_smoke_only":True,"run_status":final["status"],"metrics":final["metrics_summary"],"artifact_count":len(registered),"artifact_manifest_sha256":final["artifact_manifest_sha256"],"evaluation_status":evaluated["status"],"evaluation_metrics":evaluated["metrics_summary"],"candidate_status":candidate["status"],"promotion_eligibility":candidate["promotion_eligibility"],"checkpoint_reload":"passed","rle_tests":"passed"},ensure_ascii=False,indent=2))
    finally:
        database.DATABASE_PATH=old_db
        for key,value in old_env.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
        shutil.rmtree(output,ignore_errors=True);shutil.rmtree(evaluation_root,ignore_errors=True) if evaluation_root else None;shutil.rmtree(fixture_root,ignore_errors=True);shutil.rmtree(temp,ignore_errors=True)
        assert snapshot()==before and sha(production_path)==before_sha
        print(json.dumps({"production_snapshot_unchanged":True,"temporary_artifacts_cleaned":not output.exists() and not fixture_root.exists()}))

if __name__=="__main__":main()
