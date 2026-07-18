"""Slot-scoped preload/cache primitives used by activation and isolated inference."""

from __future__ import annotations

import gc
import json
import math
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any,Iterator

import numpy as np
from PIL import Image


@dataclass
class LoadedModel:
    release_id:str;model_id:str;version:str;manifest_sha256:str;slot:str;adapter_id:str;instance:Any;self_test:dict[str,Any]


_LOCKS={name:threading.RLock() for name in ("detector","segmenter","anomaly_detector")}
_CACHE:dict[str,LoadedModel]={}
_REFS:dict[str,int]={}
_RETIRED:dict[str,list[LoadedModel]]={}
_TEST_FAULTS:set[str]=set()


def set_isolated_test_faults(*faults:str)->None:
    if os.getenv("MATERIALINSPECT_ISOLATED_ACCEPTANCE")!="1":raise RuntimeError("test faults require isolated acceptance")
    _TEST_FAULTS.clear();_TEST_FAULTS.update(faults)


def cache_status()->dict[str,Any]:
    return {slot:{"release_id":item.release_id,"model_id":item.model_id,"version":item.version,"manifest_sha256":item.manifest_sha256,"references":_REFS.get(slot,0)} for slot,item in _CACHE.items()}


@contextmanager
def acquire(slot:str)->Iterator[LoadedModel|None]:
    with _LOCKS[slot]:item=_CACHE.get(slot);_REFS[slot]=_REFS.get(slot,0)+int(item is not None)
    try:yield item
    finally:
        if item:
            retired=[]
            with _LOCKS[slot]:
                _REFS[slot]=max(_REFS.get(slot,1)-1,0)
                if _REFS[slot]==0:retired=_RETIRED.pop(slot,[])
            for old in retired:_unload_now(old)


def swap(slot:str,loaded:LoadedModel)->LoadedModel|None:
    if "cache_switch" in _TEST_FAULTS:raise RuntimeError("controlled cache switch failure")
    with _LOCKS[slot]:previous=_CACHE.get(slot);_CACHE[slot]=loaded;return previous


def restore(slot:str,previous:LoadedModel|None)->None:
    with _LOCKS[slot]:
        current=_CACHE.pop(slot,None)
        if previous:_CACHE[slot]=previous
    if current and current is not previous:unload(current)


def clear()->None:
    for slot in list(_CACHE):restore(slot,None)


def unload(loaded:LoadedModel)->None:
    with _LOCKS[loaded.slot]:
        if _REFS.get(loaded.slot,0)>0:
            if loaded not in _RETIRED.setdefault(loaded.slot,[]):_RETIRED[loaded.slot].append(loaded)
            return
    _unload_now(loaded)


def _unload_now(loaded:LoadedModel)->None:
    instance=loaded.instance
    if hasattr(instance,"unload"):instance.unload()
    del instance;gc.collect()
    try:
        import torch
        if torch.cuda.is_available():torch.cuda.empty_cache()
    except Exception:pass


def preload(release:dict[str,Any],registry_dir:Path,manifest:dict[str,Any])->LoadedModel:
    if "preload" in _TEST_FAULTS:raise RuntimeError("controlled preload failure")
    adapter=release["adapter_id"];slot={"detection":"detector","segmentation":"segmenter","anomaly_detection":"anomaly_detector"}[release["task_type"]]
    if adapter=="yolo-v1":instance,result=_load_yolo(registry_dir,manifest)
    elif adapter=="deeplabv3plus-v1":instance,result=_load_deeplab(registry_dir,manifest)
    elif adapter=="patchcore-v1":instance,result=_load_patchcore(registry_dir,manifest)
    else:raise RuntimeError("unsupported fixed release adapter")
    return LoadedModel(release["release_id"],release["model_id"],release["version"],release["registered_model_manifest_sha256"],slot,adapter,instance,result)


def health(loaded:LoadedModel)->dict[str,Any]:
    if "health" in _TEST_FAULTS:return {"healthy":False,"error_code":"CONTROLLED_HEALTH_FAILURE"}
    result=dict(loaded.self_test);result.update({"healthy":True,"cache_release_id":loaded.release_id,"manifest_sha256":loaded.manifest_sha256})
    return result


def infer(slot:str,image:Image.Image)->dict[str,Any]|None:
    with acquire(slot) as loaded:
        if not loaded:return None
        if loaded.adapter_id=="yolo-v1":
            prediction=loaded.instance.predict(image,verbose=False,device="cpu")[0];boxes=[]
            for box,score,cls in zip(prediction.boxes.xyxy.cpu().tolist(),prediction.boxes.conf.cpu().tolist(),prediction.boxes.cls.cpu().tolist()):boxes.append({"bbox":[float(x) for x in box],"confidence":float(score),"class_id":int(cls)})
            output={"boxes":boxes}
        elif loaded.adapter_id=="patchcore-v1":
            result=loaded.instance.infer(image);output={"anomaly_score":float(result.anomaly_score),"is_anomalous":result.is_anomalous}
        else:
            import torch
            size=int(loaded.self_test["input_size"]);array=np.asarray(image.convert("RGB").resize((size,size)),dtype=np.float32)/255.;tensor=torch.from_numpy(array).permute(2,0,1).unsqueeze(0)
            with torch.inference_mode():mask=loaded.instance(tensor).argmax(1)[0].numpy()
            output={"mask_shape":list(mask.shape),"classes":sorted(int(x) for x in np.unique(mask))}
        return {**output,"model_id":loaded.model_id,"model_version":loaded.version,"release_id":loaded.release_id,"model_manifest_sha256":loaded.manifest_sha256}


def _load_yolo(root:Path,manifest:dict[str,Any])->tuple[Any,dict[str,Any]]:
    from ultralytics import YOLO
    model=YOLO(str(root/manifest["model_artifact_relative_path"]));image=Image.new("RGB",(64,64),(96,96,96));result=model.predict(image,verbose=False,device="cpu")[0]
    for values in (result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy()):
        if not np.isfinite(values).all():raise RuntimeError("YOLO self-test produced non-finite values")
    return model,{"self_test":"passed","class_count":len(result.names),"output_schema":"bbox-v1","device":"cpu"}


def _load_deeplab(root:Path,manifest:dict[str,Any])->tuple[Any,dict[str,Any]]:
    import torch
    from backend.app.training.deeplabv3plus import DeepLabV3Plus
    checkpoint=torch.load(root/manifest["model_artifact_relative_path"],map_location="cpu",weights_only=False)
    if checkpoint.get("schema_version")!="deeplab-checkpoint-v1":raise RuntimeError("DeepLab checkpoint schema invalid")
    taxonomy=checkpoint.get("taxonomy_snapshot") or {};model=DeepLabV3Plus(len(taxonomy),backbone=checkpoint.get("backbone","resnet50"),pretrained=False);model.load_state_dict(checkpoint["model_state_dict"],strict=True);model.eval();size=min(int(checkpoint.get("config_snapshot",{}).get("image_size",32)),64)
    with torch.inference_mode():logits=model(torch.zeros((1,3,size,size)))
    if logits.shape!=(1,len(taxonomy),size,size) or not torch.isfinite(logits).all():raise RuntimeError("DeepLab self-test output invalid")
    return model,{"self_test":"passed","architecture":"DeepLabV3+","backbone":checkpoint.get("backbone"),"num_classes":len(taxonomy),"input_size":size,"output_schema":"segmentation-logits-v1","device":"cpu"}


def _load_patchcore(root:Path,manifest:dict[str,Any])->tuple[Any,dict[str,Any]]:
    from ai_engine.anomaly.patchcore_detector import PatchCoreDetector
    detector=PatchCoreDetector().load_model(root/Path(manifest["model_artifact_relative_path"]).parent,"cpu");size=detector.config.input_size;result=detector.infer(Image.new("RGB",(size,size),(96,96,96)))
    if not math.isfinite(float(result.anomaly_score)) or result.anomaly_map.shape!=(size,size):raise RuntimeError("PatchCore self-test output invalid")
    return detector,{"self_test":"passed","backbone":detector.config.backbone,"layers":list(detector.config.feature_layers),"embedding_dimension":int(detector.memory_bank.shape[1]),"threshold":detector.threshold,"score_semantics":"raw_distance_not_probability","heatmap_shape":list(result.anomaly_map.shape),"output_schema":"patchcore-score-v1","device":"cpu"}
