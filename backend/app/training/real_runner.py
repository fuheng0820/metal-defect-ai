"""Fixed-schema real adapter child process. This module never opens the platform database."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
from datetime import datetime,timezone
from pathlib import Path
from typing import Any


def _write(path:Path,value:dict[str,Any])->None: path.write_text(json.dumps(value,sort_keys=True),encoding="utf-8")
def _event(root:Path,event_type:str,**values:Any)->None:
    with (root/"state"/"events.jsonl").open("a",encoding="utf-8") as handle: handle.write(json.dumps({"event_type":event_type,**values},sort_keys=True)+"\n")


def _yolo(context:dict[str,Any],root:Path)->dict[str,Any]:
    import torch
    from ultralytics import YOLO
    config=context["config"]; view=root/"input"/"view"; work=root/"work"/"yolo"
    resume_source=context.get("resume_checkpoint")
    if resume_source:
        trusted=torch.load(resume_source,map_location="cpu",weights_only=False)
        train_args=dict(trusted.get("train_args") or {})
        train_args.update({"project":str(work),"name":"train","save_dir":str(work/"train"),"data":str(view/"dataset.yaml"),"epochs":int(config["epochs"])})
        trusted["train_args"]=train_args
        controlled_resume=root/"state"/"resume.last.pt";torch.save(trusted,controlled_resume);resume_source=str(controlled_resume)
    model=YOLO(resume_source or context["base_weights"])
    epochs=int(config["epochs"])
    def epoch_callback(trainer:Any)->None:
        epoch=int(trainer.epoch)+1; metrics={str(k):float(v) for k,v in dict(getattr(trainer,"metrics",{}) or {}).items() if isinstance(v,(int,float))}
        _event(root,"EPOCH_COMPLETED",epoch=epoch,progress=min(epoch/epochs,.95),metrics=metrics)
    def checkpoint_callback(trainer:Any)->None:
        source=Path(str(trainer.last)); target=root/"artifacts"/"recovery_last.pt"
        if source.is_file():
            temp=target.with_suffix(".pt.tmp");shutil.copy2(source,temp);temp.replace(target)
            _write(root/"state"/"recovery_checkpoint.json",{"relative_path":"artifacts/recovery_last.pt","epoch":int(trainer.epoch)+1,"global_step":None,"complete":True,"resumable":True,"adapter_version":"yolo-v1","framework_version":str(__import__("ultralytics").__version__)})
    model.add_callback("on_train_epoch_end",epoch_callback)
    model.add_callback("on_model_save",checkpoint_callback)
    train_args=dict(data=str(view/"dataset.yaml"),epochs=epochs,imgsz=int(config["image_size"]),batch=int(config["batch_size"]),device=context["device"],
        workers=int(config.get("num_workers",0)),project=str(work),name="train",exist_ok=False,seed=int(config["seed"]),optimizer=config.get("optimizer","SGD"),
        lr0=float(config.get("learning_rate",.0025)),weight_decay=float(config.get("weight_decay",.0005)),warmup_epochs=float(config.get("warmup_epochs",0)),
        patience=int(config.get("patience",10)),amp=config.get("precision") in {"fp16","mixed"},cache=False,deterministic=False,plots=False,val=True,verbose=False)
    if resume_source: train_args["resume"]=resume_source
    model.train(**train_args)
    train=work/"train"; artifacts=root/"artifacts"; artifacts.mkdir(exist_ok=True)
    best=train/"weights"/"best.pt"; last=train/"weights"/"last.pt"; results=train/"results.csv"; recovery=artifacts/"recovery_last.pt"
    resumable_last=recovery if recovery.is_file() else last
    if not best.is_file() and resumable_last.is_file(): shutil.copy2(resumable_last,best)
    for source,name in ((best,"best.pt"),(resumable_last,"last.pt"),(results,"results.csv")):
        if not source.is_file(): raise RuntimeError(f"required YOLO output missing: {name}")
        shutil.copy2(source,artifacts/name)
    metrics={"epochs_completed":epochs}
    try:
        rows=results.read_text(encoding="utf-8").splitlines(); metrics["result_rows"]=max(0,len(rows)-1)
    except OSError: pass
    _write(artifacts/"metrics.json",metrics)
    version=str(__import__("ultralytics").__version__)
    return {"metrics":metrics,"artifacts":[
        {"artifact_type":"best_weights","relative_path":"artifacts/best.pt"},{"artifact_type":"last_weights","relative_path":"artifacts/last.pt"},
        {"artifact_type":"training_log","relative_path":"artifacts/results.csv"},{"artifact_type":"metrics_json","relative_path":"artifacts/metrics.json"},
        {"artifact_type":"label_map","relative_path":"input/view/label_map.json"}],"checkpoints":[
        {"relative_path":"artifacts/best.pt","checkpoint_type":"best","metadata":{"epoch":epochs,"complete":True,"resumable":False,"adapter_version":"yolo-v1","framework_version":version}},
        {"relative_path":"artifacts/last.pt","checkpoint_type":"last","metadata":{"epoch":epochs,"complete":True,"resumable":True,"adapter_version":"yolo-v1","framework_version":version}}]}


def _auc(labels:list[int],scores:list[float])->float:
    positives=[score for label,score in zip(labels,scores) if label]; negatives=[score for label,score in zip(labels,scores) if not label]
    if not positives or not negatives:return 0.0
    return sum((p>n)+.5*(p==n) for p in positives for n in negatives)/(len(positives)*len(negatives))


def _patchcore(context:dict[str,Any],root:Path)->dict[str,Any]:
    from scripts.train_patchcore import audit_training_dataset,build_artifact
    from ai_engine.anomaly.patchcore_detector import PatchCoreConfig,PatchCoreDetector,_file_sha256,save_heatmap
    config=context["config"]; view=root/"input"/"view"; artifacts=root/"artifacts"; artifacts.mkdir(exist_ok=True)
    pc=PatchCoreConfig(backbone="resnet18",feature_layers=tuple(config.get("layers",["layer2","layer3"])),input_size=int(config.get("input_size",128)),
        coreset_sampling_ratio=float(config.get("coreset_ratio",.1)),batch_size=int(config.get("batch_size",4)),device=context["device"],random_seed=int(config["seed"]))
    audit=audit_training_dataset(view,pc.minimum_image_size); model_dir=build_artifact(pc,audit,artifacts,"patchcore",context["device"])
    _event(root,"CHECKPOINT_SAVED",progress=.65,metrics={"memory_bank_created":1})
    detector=PatchCoreDetector().load_model(model_dir,context["device"])
    evaluations={}; threshold=None
    for split in ("validation","test"):
        labels=[]; scores=[]
        for label in ("good","anomaly"):
            for path in sorted((view/split/label).glob("*")):
                result=detector.infer(path); labels.append(1 if label=="anomaly" else 0); scores.append(float(result.anomaly_score))
                if split=="test" and label=="anomaly" and not (artifacts/"heatmap_sample.png").exists(): save_heatmap(result.anomaly_map,artifacts/"heatmap_sample.png")
        evaluations[split]={"count":len(labels),"image_auroc":_auc(labels,scores),"scores":scores,"labels":labels}
        if split=="validation" and scores:
            good=[s for s,l in zip(scores,labels) if not l]; bad=[s for s,l in zip(scores,labels) if l]
            threshold=(max(good)+min(bad))/2 if good and bad else max(scores)
    threshold_data={"threshold":threshold,"provisional":True,"calibration_status":"validation_calibrated","score_semantics":"raw_distance_not_probability"}
    _write(model_dir/"threshold.json",threshold_data)
    manifest=json.loads((model_dir/"manifest.json").read_text(encoding="utf-8")); manifest["artifact_sha256"]["threshold.json"]=_file_sha256(model_dir/"threshold.json"); _write(model_dir/"manifest.json",manifest)
    metrics={"validation_image_auroc":evaluations["validation"]["image_auroc"],"test_image_auroc":evaluations["test"]["image_auroc"],"threshold":threshold,"provisional":True}
    _write(artifacts/"metrics.json",metrics); _write(artifacts/"evaluation_report.json",evaluations)
    return {"metrics":metrics,"artifacts":[
        {"artifact_type":"memory_bank","relative_path":"artifacts/patchcore/memory_bank.npy"},
        {"artifact_type":"checkpoint","relative_path":"artifacts/patchcore/backbone_weights.npz"},
        {"artifact_type":"threshold_config","relative_path":"artifacts/patchcore/threshold.json"},
        {"artifact_type":"metrics_json","relative_path":"artifacts/metrics.json"},
        {"artifact_type":"evaluation_report","relative_path":"artifacts/evaluation_report.json"},
        {"artifact_type":"prediction_sample","relative_path":"artifacts/heatmap_sample.png"}],"checkpoints":[
        {"relative_path":"artifacts/patchcore/backbone_weights.npz","checkpoint_type":"last","metadata":{"complete":True,"resumable":False,"adapter_version":"patchcore-v1","framework_version":"torchvision"}}]}


def _deeplab(context:dict[str,Any],root:Path)->dict[str,Any]:
    import time
    import torch
    from PIL import Image
    from torch import nn
    from torch.nn.utils import clip_grad_norm_
    from torch.utils.data import DataLoader
    from backend.app.training.deeplabv3plus import ADAPTER_VERSION,ARCHITECTURE_VERSION,DeepLabV3Plus,SegmentationView,evaluate
    config=context["config"];view=root/"input"/"view";artifacts=root/"artifacts";artifacts.mkdir(exist_ok=True)
    label_map=json.loads((view/"label_map.json").read_text(encoding="utf-8"));num_classes=len(label_map);device=torch.device(context["device"])
    torch.manual_seed(int(config["seed"]));model=DeepLabV3Plus(num_classes,backbone=config.get("backbone","resnet50"),pretrained=False).to(device)
    train=DataLoader(SegmentationView(view,"train",int(config["image_size"]),augment=True),batch_size=int(config["batch_size"]),shuffle=True,num_workers=int(config.get("num_workers",0)),pin_memory=False,persistent_workers=False)
    validation=DataLoader(SegmentationView(view,"validation",int(config["image_size"])),batch_size=int(config["batch_size"]),shuffle=False,num_workers=0,pin_memory=False)
    criterion=nn.CrossEntropyLoss(ignore_index=255);optimizer=torch.optim.AdamW(model.parameters(),lr=float(config.get("learning_rate",1e-3)),weight_decay=float(config.get("weight_decay",1e-4)));scheduler=torch.optim.lr_scheduler.StepLR(optimizer,step_size=1,gamma=.9)
    use_amp=context["device"]=="cuda" and config.get("precision") in {"fp16","mixed"};scaler=torch.amp.GradScaler("cuda",enabled=use_amp);best=-1.;global_step=0;history=[];reference_logits=None;start_epoch=1;best_epoch=0
    if context.get("resume_checkpoint"):
        resumed=torch.load(context["resume_checkpoint"],map_location=device,weights_only=False)
        required={"model_state_dict","optimizer_state_dict","scheduler_state_dict","epoch","global_step","best_metric","dataset_manifest_sha256","config_snapshot","taxonomy_snapshot","schema_version","adapter_version"}
        if not required<=set(resumed) or resumed["schema_version"]!="deeplab-checkpoint-v1" or resumed["adapter_version"]!=ADAPTER_VERSION: raise RuntimeError("DEEPLAB_CHECKPOINT_SCHEMA_INVALID")
        if resumed["dataset_manifest_sha256"]!=context["dataset_manifest_sha256"] or resumed["taxonomy_snapshot"]!=label_map: raise RuntimeError("DEEPLAB_CHECKPOINT_INCOMPATIBLE")
        immutable=("task_type","model_family","base_model","image_size","seed","backbone","optimizer","loss","crop_size")
        if any(resumed["config_snapshot"].get(key)!=config.get(key) for key in immutable): raise RuntimeError("DEEPLAB_CHECKPOINT_INCOMPATIBLE")
        model.load_state_dict(resumed["model_state_dict"],strict=True);optimizer.load_state_dict(resumed["optimizer_state_dict"]);scheduler.load_state_dict(resumed["scheduler_state_dict"])
        if use_amp and resumed.get("scaler_state_dict") is not None: scaler.load_state_dict(resumed["scaler_state_dict"])
        best=float(resumed["best_metric"]);global_step=int(resumed["global_step"]);start_epoch=int(resumed["epoch"])+1;best_epoch=int(resumed["epoch"]);shutil.copy2(context["resume_checkpoint"],artifacts/"best.pt")
    if start_epoch>int(config["epochs"]): raise RuntimeError("DEEPLAB_CHECKPOINT_INCOMPATIBLE")
    for epoch in range(start_epoch,int(config["epochs"])+1):
        _event(root,"EPOCH_STARTED",epoch=epoch,progress=min((epoch-1)/int(config["epochs"]),.89))
        started=time.perf_counter();model.train();losses=[]
        for images,masks in train:
            images,masks=images.to(device),masks.to(device);optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",enabled=use_amp):logits=model(images);loss=criterion(logits,masks)
            if not torch.isfinite(loss):raise RuntimeError("non-finite DeepLab loss")
            scaler.scale(loss).backward();scaler.unscale_(optimizer);clip_grad_norm_(model.parameters(),1.0);scaler.step(optimizer);scaler.update();losses.append(float(loss));global_step+=1
        metrics=evaluate(model,validation,device,num_classes,criterion);metrics.update({"train_loss":sum(losses)/len(losses),"learning_rate":optimizer.param_groups[0]["lr"],"elapsed_seconds":time.perf_counter()-started,"epoch":epoch});history.append(metrics)
        scheduler.step()
        checkpoint={"schema_version":"deeplab-checkpoint-v1","adapter_version":ADAPTER_VERSION,"architecture":ARCHITECTURE_VERSION,"backbone":config.get("backbone","resnet50"),"model_state_dict":model.state_dict(),"optimizer_state_dict":optimizer.state_dict(),"scheduler_state_dict":scheduler.state_dict(),"scaler_state_dict":scaler.state_dict() if use_amp else None,
            "epoch":epoch,"global_step":global_step,"best_metric":max(best,float(metrics["mean_iou"])),"config_snapshot":config,"dataset_version_id":context["dataset_version_id"],"dataset_manifest_sha256":context["dataset_manifest_sha256"],"taxonomy_snapshot":label_map,
            "environment_snapshot":{"device":context["device"],"torch_version":torch.__version__},"random_seed":int(config["seed"]),"created_at":datetime.now(timezone.utc).isoformat()}
        temp=artifacts/"last.pt.tmp";torch.save(checkpoint,temp);temp.replace(artifacts/"last.pt")
        shutil.copy2(artifacts/"last.pt",artifacts/"recovery_last.pt.tmp");(artifacts/"recovery_last.pt.tmp").replace(artifacts/"recovery_last.pt")
        _write(root/"state"/"recovery_checkpoint.json",{"relative_path":"artifacts/recovery_last.pt","epoch":epoch,"global_step":global_step,"complete":True,"resumable":True,"adapter_version":ADAPTER_VERSION,"framework_version":str(torch.__version__)})
        if float(metrics["mean_iou"])>best:best=float(metrics["mean_iou"]);best_epoch=epoch;checkpoint["best_metric"]=best;temp=artifacts/"best.pt.tmp";torch.save(checkpoint,temp);temp.replace(artifacts/"best.pt")
        _event(root,"EPOCH_COMPLETED",epoch=epoch,progress=min(epoch/int(config["epochs"]),.9),metrics={k:v for k,v in metrics.items() if isinstance(v,(int,float))})
    _write(artifacts/"metrics.json",{"epochs":history,"best_mean_iou":best,"engineering_smoke_only":bool(context.get("engineering_smoke_only",False))})
    loaded=torch.load(artifacts/"best.pt",map_location=device,weights_only=False);model.load_state_dict(loaded["model_state_dict"],strict=True);model.eval();reloaded=DeepLabV3Plus(num_classes,pretrained=False).to(device);reloaded.load_state_dict(loaded["model_state_dict"],strict=True);reloaded.eval()
    sample_image,sample_mask=next(iter(validation));sample_image=sample_image.to(device)
    with torch.inference_mode():reference=model(sample_image);output=reloaded(sample_image)
    if output.shape[1]!=num_classes or output.shape[-2:]!=sample_mask.shape[-2:] or not torch.isfinite(output).all() or not torch.allclose(reference,output,atol=1e-6,rtol=1e-5):raise RuntimeError("DEEPLAB_CHECKPOINT_RELOAD_FAILED")
    prediction=output[0].argmax(0).byte().cpu().numpy();Image.fromarray(prediction,mode="L").save(artifacts/"validation_prediction.png")
    last_epoch=int(config["epochs"]);framework=str(torch.__version__)
    return {"metrics":history[-1],"artifacts":[{"artifact_type":"best_weights","relative_path":"artifacts/best.pt"},{"artifact_type":"last_weights","relative_path":"artifacts/last.pt"},
        {"artifact_type":"metrics_json","relative_path":"artifacts/metrics.json"},{"artifact_type":"prediction_sample","relative_path":"artifacts/validation_prediction.png"},{"artifact_type":"label_map","relative_path":"input/view/label_map.json"}],"checkpoints":[
        {"relative_path":"artifacts/best.pt","checkpoint_type":"best","metadata":{"epoch":best_epoch,"global_step":global_step,"metric_name":"mean_iou","metric_value":best,"complete":True,"resumable":False,"adapter_version":ADAPTER_VERSION,"framework_version":framework}},
        {"relative_path":"artifacts/last.pt","checkpoint_type":"last","metadata":{"epoch":last_epoch,"global_step":global_step,"metric_name":"mean_iou","metric_value":best,"complete":True,"resumable":True,"adapter_version":ADAPTER_VERSION,"framework_version":framework}}]}


def main()->int:
    parser=argparse.ArgumentParser(); parser.add_argument("--context",required=True); args=parser.parse_args(); path=Path(args.context).resolve(); root=path.parent.parent
    try:
        context=json.loads(path.read_text(encoding="utf-8")); adapter=context["adapter_id"]
        if context.get("simulate_oom"): raise RuntimeError("CUDA out of memory")
        if adapter=="yolo-v1": result=_yolo(context,root)
        elif adapter=="patchcore-v1": result=_patchcore(context,root)
        elif adapter=="deeplabv3plus-v1": result=_deeplab(context,root)
        else: raise RuntimeError("unknown fixed adapter")
        _write(root/"state"/"result.json",{"status":"succeeded",**result}); return 0
    except Exception as exc:
        message=str(exc)
        if "out of memory" in message.lower(): code="GPU_OUT_OF_MEMORY"
        elif message.startswith("DEEPLAB_"): code=message
        else: code={"yolo-v1":"YOLO_TRAINING_FAILED","patchcore-v1":"PATCHCORE_TRAINING_FAILED"}.get(context.get("adapter_id"),"TRAINING_PROCESS_EXIT_NONZERO")
        _write(root/"state"/"error.json",{"error_code":code,"error_summary":"adapter execution failed"})
        traceback.print_exc(); return 42


if __name__=="__main__": raise SystemExit(main())
