"""Minimal genuine DeepLabV3+ (ResNet backbone, ASPP, low-level decoder) for training V1."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset
from torchvision.models import resnet50,ResNet50_Weights


ADAPTER_VERSION="deeplabv3plus-training-v1"
ARCHITECTURE_VERSION="deeplabv3plus-resnet50-os16-v1"


class ASPP(nn.Module):
    def __init__(self,in_channels:int,out_channels:int=256,rates:tuple[int,...]=(1,6,12,18),dropout:float=.1):
        super().__init__(); branches=[]
        for rate in rates:
            kernel=1 if rate==1 else 3; padding=0 if rate==1 else rate
            branches.append(nn.Sequential(nn.Conv2d(in_channels,out_channels,kernel,padding=padding,dilation=rate,bias=False),nn.BatchNorm2d(out_channels),nn.ReLU(inplace=True)))
        self.branches=nn.ModuleList(branches);self.project=nn.Sequential(nn.Conv2d(out_channels*len(rates),out_channels,1,bias=False),nn.BatchNorm2d(out_channels),nn.ReLU(inplace=True),nn.Dropout(dropout))
    def forward(self,x:torch.Tensor)->torch.Tensor:return self.project(torch.cat([branch(x) for branch in self.branches],dim=1))


class DeepLabV3Plus(nn.Module):
    def __init__(self,num_classes:int,backbone:str="resnet50",pretrained:bool=False,dropout:float=.1):
        super().__init__()
        if backbone!="resnet50" or num_classes<2:raise ValueError("DeepLabV3+ V1 requires resnet50 and at least two classes")
        network=resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None,replace_stride_with_dilation=[False,False,True])
        self.stem=nn.Sequential(network.conv1,network.bn1,network.relu,network.maxpool);self.layer1=network.layer1;self.layer2=network.layer2;self.layer3=network.layer3;self.layer4=network.layer4
        self.aspp=ASPP(2048,256,dropout=dropout);self.low_projection=nn.Sequential(nn.Conv2d(256,48,1,bias=False),nn.BatchNorm2d(48),nn.ReLU(inplace=True))
        self.decoder=nn.Sequential(nn.Conv2d(304,256,3,padding=1,bias=False),nn.BatchNorm2d(256),nn.ReLU(inplace=True),nn.Dropout(dropout),nn.Conv2d(256,256,3,padding=1,bias=False),nn.BatchNorm2d(256),nn.ReLU(inplace=True),nn.Conv2d(256,num_classes,1))
        self.num_classes=num_classes
    def forward(self,x:torch.Tensor)->torch.Tensor:
        size=x.shape[-2:];x=self.stem(x);low=self.layer1(x);x=self.layer2(low);x=self.layer3(x);high=self.layer4(x);high=self.aspp(high)
        high=F.interpolate(high,size=low.shape[-2:],mode="bilinear",align_corners=False);logits=self.decoder(torch.cat([self.low_projection(low),high],dim=1))
        return F.interpolate(logits,size=size,mode="bilinear",align_corners=False)


class SegmentationView(Dataset):
    def __init__(self,root:Path,split:str,image_size:int,augment:bool=False):
        self.images=sorted((root/split/"images").glob("*"));self.mask_root=root/split/"masks";self.image_size=image_size;self.augment=augment
        if not self.images:raise ValueError(f"empty segmentation split: {split}")
    def __len__(self)->int:return len(self.images)
    def __getitem__(self,index:int)->tuple[torch.Tensor,torch.Tensor]:
        path=self.images[index];image=Image.open(path).convert("RGB").resize((self.image_size,self.image_size),Image.Resampling.BILINEAR);mask=Image.open(self.mask_root/f"{path.stem}.png").resize((self.image_size,self.image_size),Image.Resampling.NEAREST)
        image_np=np.asarray(image,dtype=np.float32)/255.;mask_np=np.asarray(mask,dtype=np.int64)
        if self.augment and index%2==1:image_np=np.ascontiguousarray(image_np[:,::-1]);mask_np=np.ascontiguousarray(mask_np[:,::-1])
        tensor=torch.from_numpy(image_np).permute(2,0,1);tensor=(tensor-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        return tensor,torch.from_numpy(mask_np)


def segmentation_metrics(prediction:torch.Tensor,target:torch.Tensor,num_classes:int)->dict[str,Any]:
    pred=prediction.reshape(-1);truth=target.reshape(-1);per_class=[];dice=[]
    for cls in range(num_classes):
        p=pred==cls;t=truth==cls;intersection=int((p&t).sum());union=int((p|t).sum());den=int(p.sum()+t.sum())
        per_class.append(intersection/union if union else 1.0);dice.append(2*intersection/den if den else 1.0)
    positive_pred=pred>0;positive_truth=truth>0;tp=int((positive_pred&positive_truth).sum());fp=int((positive_pred&~positive_truth).sum());fn=int((~positive_pred&positive_truth).sum())
    return {"mean_iou":float(sum(per_class)/len(per_class)),"dice":float(sum(dice)/len(dice)),"per_class_iou":per_class,"pixel_precision":tp/max(tp+fp,1),"pixel_recall":tp/max(tp+fn,1)}


def evaluate(model:nn.Module,loader:DataLoader,device:torch.device,num_classes:int,criterion:nn.Module)->dict[str,Any]:
    model.eval();losses=[];predictions=[];targets=[]
    with torch.inference_mode():
        for images,masks in loader:
            images,masks=images.to(device),masks.to(device);logits=model(images);losses.append(float(criterion(logits,masks)));predictions.append(logits.argmax(1).cpu());targets.append(masks.cpu())
    return {"validation_loss":sum(losses)/len(losses),**segmentation_metrics(torch.cat(predictions),torch.cat(targets),num_classes)}
