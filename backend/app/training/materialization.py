"""Frozen DatasetVersion materialization into adapter-specific controlled views."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml
import numpy as np
from PIL import Image

from backend.app.training.control_plane import ControlPlaneError
from backend.app.utils.paths import PROJECT_ROOT


def _asset_root()->Path: return Path(os.getenv("MATERIALINSPECT_DATASET_ASSET_ROOT",str(PROJECT_ROOT))).resolve()
def _sha(path:Path)->str: return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verified_manifest(manifest_path:Path,expected_sha:str)->dict[str,Any]:
    if not manifest_path.is_file() or _sha(manifest_path)!=expected_sha: raise ControlPlaneError("DATASET_REVERIFY_FAILED","dataset manifest verification failed")
    payload=json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema_version")!="dataset-manifest-v1" or not payload.get("items"): raise ControlPlaneError("DATASET_MATERIALIZATION_FAILED","dataset manifest is invalid")
    for item in payload["items"]:
        relative=Path(str(item.get("image_relative_path", "")))
        if relative.is_absolute() or ".." in relative.parts: raise ControlPlaneError("DATASET_MATERIALIZATION_FAILED","dataset source path is unsafe")
        source=(_asset_root()/relative).resolve()
        try: source.relative_to(_asset_root())
        except ValueError as exc: raise ControlPlaneError("DATASET_MATERIALIZATION_FAILED","dataset source escaped asset root") from exc
        if not source.is_file() or _sha(source)!=item.get("image_sha256"): raise ControlPlaneError("DATASET_REVERIFY_FAILED","dataset source digest mismatch")
        if item.get("annotation_relative_path") and item.get("annotation_sha256"):
            annotation=(_asset_root()/Path(str(item["annotation_relative_path"]))).resolve()
            try:annotation.relative_to(_asset_root())
            except ValueError as exc:raise ControlPlaneError("DATASET_MATERIALIZATION_FAILED","annotation escaped asset root") from exc
            if not annotation.is_file() or _sha(annotation)!=item["annotation_sha256"]:raise ControlPlaneError("DATASET_REVERIFY_FAILED","annotation source digest mismatch")
    return payload


def _copy(source:Path,destination:Path)->None:
    destination.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,destination)


def materialize(manifest:dict[str,Any],run_root:Path,adapter_id:str)->dict[str,Any]:
    view=run_root/"input"/"view"; view.mkdir(parents=True,exist_ok=False)
    if adapter_id=="yolo-v1": return _yolo(manifest,view)
    if adapter_id=="deeplabv3plus-v1": return _segmentation(manifest,view)
    if adapter_id=="patchcore-v1": return _patchcore(manifest,view)
    raise ControlPlaneError("DATASET_MATERIALIZATION_FAILED","unknown fixed adapter")


def _yolo(manifest:dict[str,Any],view:Path)->dict[str,Any]:
    labels=sorted({str(label) for item in manifest["items"] for label in item.get("label",{}).get("class_labels",[])})
    if not labels: raise ControlPlaneError("YOLO_DATASET_INVALID","empty class mapping")
    mapping={name:index for index,name in enumerate(labels)}
    split_map={"validation":"val","train":"train","test":"test"}
    for item in manifest["items"]:
        split=split_map.get(item["split"]); boxes=item.get("label",{}).get("bbox_annotations",[])
        if not split or not boxes: raise ControlPlaneError("YOLO_DATASET_INVALID","YOLO item has invalid split or empty labels")
        source=_asset_root()/item["image_relative_path"]; stem=item["item_id"]
        _copy(source,view/split/"images"/f"{stem}{source.suffix.lower()}")
        lines=[]
        for box in boxes:
            label=str(box.get("class_name") or box.get("class_label") or box.get("label") or box.get("class_id"))
            values=[float(value) for value in box.get("coordinates",[])]
            if label not in mapping or any(v<0 or v>1 for v in values) or values[2]<=0 or values[3]<=0: raise ControlPlaneError("YOLO_DATASET_INVALID","YOLO bbox is invalid")
            lines.append(f"{mapping[label]} "+" ".join(f"{v:.8f}" for v in values))
        target=view/split/"labels"/f"{stem}.txt"; target.parent.mkdir(parents=True,exist_ok=True); target.write_text("\n".join(lines)+"\n",encoding="utf-8")
    data={"path":str(view.resolve()),"train":"train/images","val":"val/images","test":"test/images","nc":len(labels),"names":{index:name for name,index in mapping.items()}}
    (view/"dataset.yaml").write_text(yaml.safe_dump(data,sort_keys=False,allow_unicode=True),encoding="utf-8")
    (view/"label_map.json").write_text(json.dumps(mapping,sort_keys=True),encoding="utf-8")
    return {"dataset_yaml":str((view/"dataset.yaml").resolve()),"label_map":"input/view/label_map.json","class_count":len(labels)}


def _patchcore(manifest:dict[str,Any],view:Path)->dict[str,Any]:
    counts={}
    for item in manifest["items"]:
        label=item.get("label",{}).get("whole_image_label")
        split=item["split"]
        if split=="train" and (label!="good" or item.get("review_status")!="human_confirmed"): raise ControlPlaneError("PATCHCORE_DATASET_INVALID","PatchCore train must be human-confirmed good only")
        if split not in {"train","validation","test"} or label not in {"good","anomaly"}: raise ControlPlaneError("PATCHCORE_DATASET_INVALID","PatchCore split or label is invalid")
        source=_asset_root()/item["image_relative_path"]; _copy(source,view/split/label/f"{item['item_id']}{source.suffix.lower()}")
        counts[f"{split}:{label}"]=counts.get(f"{split}:{label}",0)+1
    return {"dataset_root":str(view.resolve()),"counts":counts}


def _segmentation(manifest:dict[str,Any],view:Path)->dict[str,Any]:
    class_ids=sorted({int(mask.get("class_id",1)) for item in manifest["items"] for mask in item.get("label",{}).get("mask_annotations",[])})
    if not class_ids:raise ControlPlaneError("DEEPLAB_DATASET_INVALID","segmentation taxonomy is empty")
    class_map={source:index+1 for index,source in enumerate(class_ids)};overlap_pixels=0
    for item in manifest["items"]:
        masks=item.get("label",{}).get("mask_annotations",[])
        if not masks: raise ControlPlaneError("DEEPLAB_DATASET_INVALID","segmentation mask materialization is incomplete")
        source=_asset_root()/item["image_relative_path"]
        with Image.open(source) as opened:width,height=opened.size
        output=np.zeros((height,width),dtype=np.uint8)
        for annotation in sorted(masks,key=lambda value:int(value.get("class_id",1))):
            class_value=class_map[int(annotation.get("class_id",1))]
            if annotation.get("mask_relative_path"):
                mask_path=_asset_root()/Path(str(annotation["mask_relative_path"]));
                if not mask_path.is_file():raise ControlPlaneError("DEEPLAB_MASK_MATERIALIZATION_FAILED","segmentation mask is missing")
                with Image.open(mask_path) as mask_image:binary=np.asarray(mask_image.convert("L"))>0
                if binary.shape!=(height,width):raise ControlPlaneError("DEEPLAB_IMAGE_MASK_SIZE_MISMATCH","image and mask dimensions differ")
            elif annotation.get("encoding")=="rle":
                binary=decode_severstal_rle(str(annotation.get("rle") or ""),height,width)
            else:raise ControlPlaneError("DEEPLAB_MASK_MATERIALIZATION_FAILED","unsupported mask annotation")
            overlap_pixels+=int((binary&(output>0)).sum());output[(binary)&(output==0)]=class_value
        target_image=view/item["split"]/"images"/f"{item['item_id']}{source.suffix.lower()}";target_mask=view/item["split"]/"masks"/f"{item['item_id']}.png"
        _copy(source,target_image);target_mask.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(output,mode="L").save(target_mask)
    label_map={"0":"background",**{str(value):f"class_{source}" for source,value in class_map.items()}}
    (view/"label_map.json").write_text(json.dumps(label_map,sort_keys=True),encoding="utf-8")
    return {"dataset_root":str(view.resolve()),"num_classes":len(class_map)+1,"label_map":"input/view/label_map.json","overlap_policy":"lowest_class_id_wins","overlap_pixels":overlap_pixels}


def decode_severstal_rle(rle:str,height:int,width:int)->np.ndarray:
    """Decode 1-indexed, column-major Severstal RLE; an empty RLE is a valid empty mask."""
    output=np.zeros(height*width,dtype=np.uint8)
    if not rle.strip():return output.reshape((width,height)).T
    try:values=[int(value) for value in rle.split()]
    except ValueError as exc:raise ControlPlaneError("DEEPLAB_RLE_INVALID","RLE contains a non-integer") from exc
    if len(values)%2:raise ControlPlaneError("DEEPLAB_RLE_INVALID","RLE requires start-length pairs")
    for start,length in zip(values[0::2],values[1::2]):
        start-=1;end=start+length
        if start<0 or length<0 or end>len(output):raise ControlPlaneError("DEEPLAB_RLE_INVALID","RLE is outside image bounds")
        output[start:end]=1
    return output.reshape((width,height)).T
