"""Fixed-schema real YOLO, DeepLabV3+, and PatchCore evaluation process."""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.evaluation.metrics import binary_metrics, segmentation_metrics


def _write(path:Path,value:Any)->None:path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,sort_keys=True),encoding="utf-8")


def _common(root:Path,metrics:dict[str,Any],per_class:dict[str,Any],confusion:Any,limitations:list[dict[str,str]],failures:list[dict[str,Any]])->dict[str,Any]:
    _write(root/"metrics"/"summary.json",metrics);_write(root/"metrics"/"per_class.json",per_class);_write(root/"metrics"/"confusion_matrix.json",{"matrix":confusion})
    return {"status":"succeeded","metrics":metrics,"per_class":per_class,"limitations":limitations,"failure_cases":failures,"artifacts":[
        {"artifact_type":"metrics_json","relative_path":"metrics/summary.json"},{"artifact_type":"per_class_metrics","relative_path":"metrics/per_class.json"},
        {"artifact_type":"confusion_matrix","relative_path":"metrics/confusion_matrix.json"}]}


def _yolo(context:dict[str,Any],root:Path)->dict[str,Any]:
    import torch
    from ultralytics import YOLO
    model=YOLO(context["model_path"]);cfg=context["config"]
    split=context["materialized_split"]
    requested=cfg["device_preference"];device=0 if requested=="cuda" or (requested=="auto" and torch.cuda.is_available()) else "cpu"
    result=model.val(data=str(root/"input"/"view"/"dataset.yaml"),split=split,batch=int(cfg["batch_size"]),device=device,
        workers=int(cfg["num_workers"]),half=cfg["precision"] in {"fp16","mixed"},plots=False,save_json=False,verbose=False)
    names={int(k):str(v) for k,v in result.names.items()};per_class={};background=len(names);confusion=np.zeros((background+1,background+1),dtype=np.int64)
    positions={int(class_id):position for position,class_id in enumerate(np.asarray(result.box.ap_class_index,dtype=int).tolist())}
    for index,name in names.items():
        if index in positions:precision,recall,ap50,ap=result.class_result(positions[index])
        else:precision=recall=ap50=ap=0.0
        per_class[name]={"precision":float(precision),"recall":float(recall),"ap50":float(ap50),"ap50_95":float(ap),"support":0}
    failures=[];images=sorted((root/"input"/"view"/split/"images").glob("*"));predictions=model.predict(source=[str(path) for path in images],device=device,conf=.25,iou=.5,verbose=False,stream=False)
    for image_path,prediction in zip(images,predictions):
        height,width=prediction.orig_shape;label_path=root/"input"/"view"/split/"labels"/f"{image_path.stem}.txt";ground=[]
        for line in label_path.read_text(encoding="utf-8").splitlines():
            cls,cx,cy,bw,bh=[float(value) for value in line.split()];ground.append((int(cls),((cx-bw/2)*width,(cy-bh/2)*height,(cx+bw/2)*width,(cy+bh/2)*height)))
        predicted=[(int(cls),tuple(float(v) for v in box),float(score)) for box,cls,score in zip(prediction.boxes.xyxy.cpu().tolist(),prediction.boxes.cls.cpu().tolist(),prediction.boxes.conf.cpu().tolist())]
        used=set()
        def iou(a:tuple[float,...],b:tuple[float,...])->float:
            ix=max(0.,min(a[2],b[2])-max(a[0],b[0]));iy=max(0.,min(a[3],b[3])-max(a[1],b[1]));intersection=ix*iy;return intersection/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection,1e-9)
        for gt_class,gt_box in ground:
            ranked=sorted(((iou(gt_box,box),index,pred_class,score) for index,(pred_class,box,score) in enumerate(predicted) if index not in used),reverse=True)
            best=ranked[0] if ranked else None
            if best and best[0]>=.5 and best[2]==gt_class:used.add(best[1]);confusion[gt_class,gt_class]+=1;continue
            failure_type="false_negative"
            if best and best[0]>=.5:failure_type="class_confusion";used.add(best[1]);confusion[gt_class,best[2]]+=1
            elif best and best[0]>0 and best[2]==gt_class:failure_type="localization_error";used.add(best[1]);confusion[gt_class,background]+=1
            else:confusion[gt_class,background]+=1
            failures.append({"item_id":image_path.stem,"failure_type":failure_type,"ground_truth":{"class":names[gt_class]},"prediction":{} if not best else {"class":names.get(best[2],str(best[2])),"iou":best[0]},"score":None if not best else best[3],"class_name":names[gt_class],"source_reference":{"item_id":image_path.stem}})
        for index,(pred_class,_,score) in enumerate(predicted):
            if index not in used:confusion[background,pred_class]+=1;failures.append({"item_id":image_path.stem,"failure_type":"false_positive","ground_truth":{},"prediction":{"class":names[pred_class]},"score":score,"class_name":names[pred_class],"source_reference":{"item_id":image_path.stem}})
    for index,name in names.items():per_class[name]["support"]=int(confusion[index,:].sum())
    false_positives=int(confusion[background,:background].sum());false_negatives=int(confusion[:background,background].sum())
    summary={"precision":float(result.box.mp),"recall":float(result.box.mr),"map50":float(result.box.map50),"map50_95":float(result.box.map),
        "sample_count":int(context["sample_count"]),"class_support":{name:value["support"] for name,value in per_class.items()},"false_positives":false_positives,"false_negatives":false_negatives}
    limits=[{"code":"PROJECT_THRESHOLD_PROVISIONAL","message":"failure cases use the fixed project baseline confidence=0.25 and IoU=0.5; test was not used to select them"}]
    if context["engineering_smoke_only"]:limits.append({"code":"ENGINEERING_SMOKE_ONLY","message":"engineering fixture metrics are not production evidence"})
    return _common(root,summary,per_class,confusion.tolist(),limits,failures)


def _deeplab(context:dict[str,Any],root:Path)->dict[str,Any]:
    import torch
    from torch.utils.data import DataLoader
    from backend.app.training.deeplabv3plus import DeepLabV3Plus,SegmentationView
    view=root/"input"/"view";labels=json.loads((view/"label_map.json").read_text(encoding="utf-8"));class_names=[labels[str(i)] for i in range(len(labels))]
    checkpoint=torch.load(context["model_path"],map_location="cpu",weights_only=False)
    if checkpoint.get("schema_version")!="deeplab-checkpoint-v1" or checkpoint.get("taxonomy_snapshot")!=labels:raise RuntimeError("DEEPLAB_CHECKPOINT_SCHEMA_INVALID")
    device=torch.device("cuda" if context["config"]["device_preference"]=="cuda" and torch.cuda.is_available() else "cpu")
    model=DeepLabV3Plus(len(labels),backbone=checkpoint.get("backbone","resnet50"),pretrained=False).to(device);model.load_state_dict(checkpoint["model_state_dict"],strict=True);model.eval()
    dataset=SegmentationView(view,context["materialized_split"],int(checkpoint["config_snapshot"]["image_size"]));loader=DataLoader(dataset,batch_size=int(context["config"]["batch_size"]),shuffle=False,num_workers=0)
    matrix=np.zeros((len(labels),len(labels)),dtype=np.int64);images=0;failures=[]
    with torch.inference_mode():
        for batch,masks in loader:
            pred=model(batch.to(device)).argmax(1).cpu();valid=masks!=255;indices=masks[valid]*len(labels)+pred[valid];matrix+=np.bincount(indices.numpy(),minlength=len(labels)**2).reshape(len(labels),len(labels))
            for local in range(len(batch)):
                truth_fg=(masks[local]>0)&(masks[local]!=255);pred_fg=pred[local]>0;fp=int((pred_fg&~truth_fg).sum());fn=int((~pred_fg&truth_fg).sum())
                if fp or fn:
                    path=dataset.images[images+local];failures.append({"item_id":path.stem,"failure_type":"over_segmentation" if fp>fn else "under_segmentation","ground_truth":{"foreground_pixels":int(truth_fg.sum())},"prediction":{"foreground_pixels":int(pred_fg.sum()),"false_positive_pixels":fp,"false_negative_pixels":fn},"score":(fp+fn)/max(int((masks[local]!=255).sum()),1),"class_name":"foreground","source_reference":{"item_id":path.stem}})
            images+=len(batch)
    summary,per_class=segmentation_metrics(matrix.tolist(),class_names);summary["sample_count"]=images
    limits=[]
    if context["engineering_smoke_only"]:limits.append({"code":"ENGINEERING_SMOKE_ONLY","message":"engineering fixture metrics are not production evidence"})
    return _common(root,summary,per_class,matrix.tolist(),limits,failures)


def _patchcore(context:dict[str,Any],root:Path)->dict[str,Any]:
    from ai_engine.anomaly.patchcore_detector import PatchCoreDetector,save_heatmap
    detector=PatchCoreDetector().load_model(Path(context["model_path"]).parent,context["config"]["device_preference"]);view=root/"input"/"view"/context["materialized_split"]
    labels=[];scores=[];failures=[]
    if detector.threshold is None:raise RuntimeError("PATCHCORE_THRESHOLD_MISSING")
    for label_name in ("good","anomaly"):
        for path in sorted((view/label_name).glob("*")):
            result=detector.infer(path);label=int(label_name=="anomaly");pred=int(result.anomaly_score>detector.threshold);labels.append(label);scores.append(float(result.anomaly_score))
            if label!=pred:failures.append({"item_id":path.stem,"failure_type":"false_negative" if label else "false_positive","ground_truth":{"label":label_name},"prediction":{"anomalous":bool(pred)},"score":float(result.anomaly_score),"class_name":"anomaly","source_reference":{"item_id":path.stem}})
            if label and not (root/"predictions"/"heatmap_sample.png").exists():save_heatmap(result.anomaly_map,root/"predictions"/"heatmap_sample.png")
    predictions=[int(score>detector.threshold) for score in scores];summary=binary_metrics(labels,predictions,scores);summary.update({"threshold":float(detector.threshold),"threshold_source":"registered_threshold_config","class_support":{"good":labels.count(0),"anomaly":labels.count(1)}})
    limits=[{"code":"PIXEL_GT_UNAVAILABLE","message":"pixel AUROC/AUPRC and region overlap were not computed because pixel ground truth is unavailable"},{"code":"ANOMALY_SCORE_RAW_DISTANCE","message":"anomaly score is a raw distance, not a probability"}]
    if detector.provisional:limits.append({"code":"PROVISIONAL_THRESHOLD","message":"registered threshold is provisional"})
    result=_common(root,summary,{},summary["confusion_matrix"],limits,failures)
    if (root/"predictions"/"heatmap_sample.png").is_file():result["artifacts"].append({"artifact_type":"prediction_sample","relative_path":"predictions/heatmap_sample.png"})
    return result


def main()->int:
    parser=argparse.ArgumentParser();parser.add_argument("--context",required=True);args=parser.parse_args();path=Path(args.context).resolve();root=path.parent.parent
    try:
        context=json.loads(path.read_text(encoding="utf-8"));adapter=context["adapter_id"]
        result={"yolo-v1":_yolo,"deeplabv3plus-v1":_deeplab,"patchcore-v1":_patchcore}[adapter](context,root);_write(root/"state"/"result.json",result);return 0
    except Exception:
        traceback.print_exc();return 42


if __name__=="__main__":raise SystemExit(main())
