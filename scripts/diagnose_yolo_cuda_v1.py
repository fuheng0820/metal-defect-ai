"""Fixed, path-redacted YOLO CUDA diagnostic matrix for Windows."""

from __future__ import annotations

import argparse,json,platform,shutil,subprocess,sys,tempfile,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def _stage(name:str,work:Path)->int:
    import torch
    started=time.perf_counter();result={"stage":name,"success":False,"cuda_initialized":torch.cuda.is_initialized()}
    try:
        if name=="cuda_tensor":
            value=torch.randn(32,32,device="cuda");(value@value).sum().item()
        elif name=="cuda_conv_backward":
            layer=torch.nn.Conv2d(3,8,3,padding=1).cuda();value=torch.randn(1,3,64,64,device="cuda",requires_grad=True);layer(value).mean().backward()
        elif name=="dataloader_workers0":
            from torch.utils.data import DataLoader,TensorDataset
            loader=DataLoader(TensorDataset(torch.randn(4,3,64,64),torch.arange(4)),batch_size=1,num_workers=0,pin_memory=False,persistent_workers=False)
            for images,_ in loader:images.cuda(non_blocking=False)
        elif name=="yolo_forward_backward":
            from ultralytics import YOLO
            model=YOLO(str(ROOT/"storage/models/gc10_yolov8n_best.pt")).model.cuda().train()
            for parameter in model.parameters():parameter.requires_grad_(True)
            output=model(torch.randn(1,3,64,64,device="cuda"))
            tensors=[]
            def collect(value):
                if torch.is_tensor(value):tensors.append(value)
                elif isinstance(value,dict):
                    for item in value.values():collect(item)
                elif isinstance(value,(list,tuple)):
                    for item in value:collect(item)
            collect(output);sum(item.float().mean() for item in tensors).backward()
        elif name.startswith("ultralytics_"):
            from ultralytics import YOLO
            batch=2 if name in {"ultralytics_batch2","ultralytics_original_profile"} else 1;image_size=96 if name in {"ultralytics_img96","ultralytics_original_profile"} else 64;deterministic=name in {"ultralytics_deterministic","ultralytics_original_profile"}
            result.update({"batch_size":batch,"image_size":image_size,"deterministic":deterministic})
            _tiny_dataset(work);YOLO(str(ROOT/"storage/models/gc10_yolov8n_best.pt")).train(data=str(work/"data.yaml"),epochs=1,imgsz=image_size,batch=batch,device="cuda",workers=0,amp=False,cache=False,deterministic=deterministic,plots=False,val=True,verbose=False,project=str(work/"output"),name="train",exist_ok=False)
        else:raise ValueError("unknown stage")
        result.update({"success":True,"cuda_initialized":torch.cuda.is_initialized()});code=0
    except Exception as exc:
        summary=str(exc).replace(str(ROOT),"<redacted_path>").replace(str(Path.home()),"<redacted_path>")
        result["error_classification"]="python_exception";result["summary"]=(type(exc).__name__+": "+summary)[:240];code=2
    result["elapsed_seconds"]=round(time.perf_counter()-started,3);(work/f"{name}.json").write_text(json.dumps(result,sort_keys=True),encoding="utf-8");return code


def _tiny_dataset(work:Path)->None:
    import yaml
    source=ROOT/"data/gc10-det"
    names=[line.strip() for line in (source/"names.txt").read_text(encoding="utf-8").splitlines() if line.strip()]
    for split,source_split in (("train","train"),("val","val")):
        images=sorted((source/source_split/"images").glob("*"))[:2]
        for image in images:
            destination=work/split/"images"/image.name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(image,destination)
            label=source/source_split/"labels"/f"{image.stem}.txt";target=work/split/"labels"/label.name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(label,target)
    (work/"data.yaml").write_text(yaml.safe_dump({"path":str(work),"train":"train/images","val":"val/images","nc":len(names),"names":{i:n for i,n in enumerate(names)}},sort_keys=False),encoding="utf-8")


def main()->int:
    parser=argparse.ArgumentParser();parser.add_argument("--stage",choices=["cuda_tensor","cuda_conv_backward","dataloader_workers0","yolo_forward_backward","ultralytics_epoch","ultralytics_deterministic","ultralytics_img96","ultralytics_batch2","ultralytics_original_profile"]);parser.add_argument("--work");args=parser.parse_args()
    if args.stage:return _stage(args.stage,Path(args.work).resolve())
    work=Path(tempfile.mkdtemp(prefix="yolo_cuda_diag_v1_"));stages=["cuda_tensor","cuda_conv_backward","dataloader_workers0","yolo_forward_backward","ultralytics_epoch","ultralytics_deterministic","ultralytics_img96","ultralytics_batch2","ultralytics_original_profile"];reports=[]
    try:
        for stage in stages:
            stage_root=work/stage;stage_root.mkdir();started=time.perf_counter()
            completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),"--stage",stage,"--work",str(stage_root)],cwd=str(ROOT),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,shell=False,timeout=180)
            result_path=stage_root/f"{stage}.json"
            if result_path.is_file():result=json.loads(result_path.read_text(encoding="utf-8"))
            else:
                native=completed.returncode & 0xFFFFFFFF;classification="native_stack_buffer_overrun" if native==0xC0000409 else "native_process_crash"
                result={"stage":stage,"success":False,"exit_code_hex":f"0x{native:08X}","elapsed_seconds":round(time.perf_counter()-started,3),"error_classification":classification,"summary":"native child exited before a structured result"}
            result.setdefault("batch_size",1);result.setdefault("image_size",64);result.setdefault("deterministic",False);result.update({"num_workers":0,"persistent_workers":False,"pin_memory":False,"amp":False});reports.append(result)
        import torch,ultralytics,torchvision
        report={"schema_version":"yolo-cuda-diagnostic-v1","platform":platform.system(),"python":platform.python_version(),"pytorch":torch.__version__,"torchvision":torchvision.__version__,"ultralytics":ultralytics.__version__,"cuda_runtime":torch.version.cuda,"gpu":"RTX 2060" if torch.cuda.is_available() else None,"stages":reports}
        print(json.dumps(report,ensure_ascii=False,indent=2));return 0
    finally:shutil.rmtree(work,ignore_errors=True)


if __name__=="__main__":raise SystemExit(main())
