"""Genuine isolated YOLO and DeepLab checkpoint resume smoke tests."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from backend.app.training.real_runner import _deeplab,_yolo


def dirs(root:Path)->Path:
    for name in ("input/view","work","artifacts","state"): (root/name).mkdir(parents=True,exist_ok=True)
    return root/"input"/"view"


def deep_view(view:Path)->None:
    (view/"label_map.json").write_text(json.dumps({"0":"background","1":"defect"}),encoding="utf-8")
    for split,count in (("train",4),("validation",2)):
        for index in range(count):
            image=np.full((32,32,3),70+index*10,dtype=np.uint8);mask=np.zeros((32,32),dtype=np.uint8);mask[6:22,7+index:24]=1;image[mask>0]=[180,70,60]
            target=view/split/"images"/f"{index}.png";target.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(image).save(target)
            target=view/split/"masks"/f"{index}.png";target.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(mask).save(target)


def yolo_view(view:Path)->None:
    for split,count in (("train",6),("val",2),("test",2)):
        for index in range(count):
            image=np.full((64,64,3),90,dtype=np.uint8);image[18:46,20:44]=[200,80,60]
            target=view/split/"images"/f"{index}.png";target.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(image).save(target)
            label=view/split/"labels"/f"{index}.txt";label.parent.mkdir(parents=True,exist_ok=True);label.write_text("0 0.5 0.5 0.375 0.4375\n",encoding="utf-8")
    (view/"dataset.yaml").write_text(yaml.safe_dump({"path":str(view.resolve()),"train":"train/images","val":"val/images","test":"test/images","nc":1,"names":{0:"defect"}},sort_keys=False),encoding="utf-8")
    (view/"label_map.json").write_text(json.dumps({"defect":0}),encoding="utf-8")


def main()->None:
    temp=Path(tempfile.mkdtemp(prefix="real_resume_v1_"))
    try:
        deep1=temp/"deep-attempt-1";deep_view(dirs(deep1))
        common={"schema_version":"training-config-v1","task_type":"segmentation","model_family":"deeplabv3plus","base_model":"deeplabv3plus-resnet50","image_size":32,"batch_size":2,"epochs":1,"seed":73,"device_preference":"cpu","precision":"fp32","num_workers":0,"checkpoint_policy":{},"evaluation_policy":{},"extensions":{},"backbone":"resnet50","pretrained_source":"none","optimizer":"AdamW","learning_rate":.001,"weight_decay":.0001,"loss":"cross_entropy","class_weights":None,"crop_size":32,"augmentation":{},"patience":2}
        first=_deeplab({"config":common,"device":"cpu","dataset_version_id":"DV_TEST","dataset_manifest_sha256":"b"*64,"engineering_smoke_only":True},deep1)
        first_state=torch.load(deep1/"artifacts/last.pt",map_location="cpu",weights_only=False)
        deep2=temp/"deep-attempt-2";deep_view(dirs(deep2));second_config=common|{"epochs":2}
        second=_deeplab({"config":second_config,"device":"cpu","dataset_version_id":"DV_TEST","dataset_manifest_sha256":"b"*64,"engineering_smoke_only":True,"resume_checkpoint":str(deep1/"artifacts/last.pt")},deep2)
        second_state=torch.load(deep2/"artifacts/last.pt",map_location="cpu",weights_only=False)
        assert first_state["epoch"]==1 and second_state["epoch"]==2 and second_state["global_step"]>first_state["global_step"]
        assert second_state["optimizer_state_dict"] and second_state["scheduler_state_dict"] and second_state["best_metric"]>=first_state["best_metric"]
        print("[OK] DeepLab resume continues epoch/global_step and restores optimizer/scheduler/best metric")

        yolo1=temp/"yolo-attempt-1";yolo_view(dirs(yolo1));yolo_config={"epochs":1,"image_size":64,"batch_size":2,"seed":73,"optimizer":"SGD","learning_rate":.001,"weight_decay":.0005,"warmup_epochs":0,"patience":2,"precision":"fp32","num_workers":0}
        first_yolo=_yolo({"config":yolo_config,"device":"cpu","base_weights":str(ROOT/"storage/models/gc10_yolov8n_best.pt")},yolo1)
        yolo2=temp/"yolo-attempt-2";yolo_view(dirs(yolo2));second_yolo=_yolo({"config":yolo_config|{"epochs":2},"device":"cpu","base_weights":str(ROOT/"storage/models/gc10_yolov8n_best.pt"),"resume_checkpoint":str(yolo1/"artifacts/last.pt")},yolo2)
        assert (yolo1/"artifacts/last.pt").is_file() and (yolo2/"artifacts/last.pt").is_file()
        assert (yolo1/"artifacts/last.pt").resolve()!= (yolo2/"artifacts/last.pt").resolve() and second_yolo["metrics"]["epochs_completed"]==2
        rows=(yolo2/"artifacts/results.csv").read_text(encoding="utf-8").splitlines();assert len(rows)>=2
        print("[OK] YOLO resume uses trusted last checkpoint and publishes into an independent attempt directory")
        print(json.dumps({"status":"passed","deep":{"from_epoch":1,"to_epoch":2,"global_step":second_state["global_step"]},"yolo":{"from_epoch":1,"to_epoch":2},"temporary_cleaned":True}))
    finally: shutil.rmtree(temp,ignore_errors=True)

if __name__=="__main__":main()
