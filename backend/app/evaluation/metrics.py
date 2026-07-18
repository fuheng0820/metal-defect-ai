"""Deterministic metric kernels used by fixed evaluation adapters."""

from __future__ import annotations

from typing import Any

import numpy as np


def binary_metrics(labels:list[int],predictions:list[int],scores:list[float]|None=None)->dict[str,Any]:
    if len(labels)!=len(predictions) or not labels:raise ValueError("non-empty aligned labels and predictions are required")
    tp=sum(y==1 and p==1 for y,p in zip(labels,predictions));tn=sum(y==0 and p==0 for y,p in zip(labels,predictions));fp=sum(y==0 and p==1 for y,p in zip(labels,predictions));fn=sum(y==1 and p==0 for y,p in zip(labels,predictions))
    result={"accuracy":(tp+tn)/len(labels),"precision":tp/max(tp+fp,1),"recall":tp/max(tp+fn,1),"specificity":tn/max(tn+fp,1),"f1":2*tp/max(2*tp+fp+fn,1),"false_positives":fp,"false_negatives":fn,"confusion_matrix":[[tn,fp],[fn,tp]],"sample_count":len(labels)}
    if scores is not None:
        result["image_auroc"]=_roc_auc(labels,scores);result["image_auprc"]=_average_precision(labels,scores)
    return result


def _roc_auc(labels:list[int],scores:list[float])->float|None:
    positive=[s for y,s in zip(labels,scores) if y];negative=[s for y,s in zip(labels,scores) if not y]
    if not positive or not negative:return None
    return sum((p>n)+.5*(p==n) for p in positive for n in negative)/(len(positive)*len(negative))


def _average_precision(labels:list[int],scores:list[float])->float|None:
    positives=sum(labels)
    if not positives:return None
    ranked=sorted(zip(scores,labels),reverse=True);tp=0;value=0.
    for rank,(_,label) in enumerate(ranked,1):
        if label:tp+=1;value+=tp/rank
    return value/positives


def segmentation_metrics(confusion:list[list[int]],class_names:list[str])->tuple[dict[str,Any],dict[str,Any]]:
    matrix=np.asarray(confusion,dtype=np.int64)
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or matrix.shape[0]!=len(class_names) or (matrix<0).any():raise ValueError("square non-negative confusion matrix and class names are required")
    total=int(matrix.sum());per_class={};ious=[];dices=[]
    for index,name in enumerate(class_names):
        tp=int(matrix[index,index]);fp=int(matrix[:,index].sum()-tp);fn=int(matrix[index,:].sum()-tp);support=int(matrix[index,:].sum());iou=tp/max(tp+fp+fn,1);dice=2*tp/max(2*tp+fp+fn,1);ious.append(iou);dices.append(dice);per_class[name]={"iou":iou,"dice":dice,"support_pixels":support}
    foreground=matrix[1:,1:].sum() if len(matrix)>1 else matrix.sum();fp=int(matrix[:,1:].sum()-foreground) if len(matrix)>1 else 0;fn=int(matrix[1:,:].sum()-foreground) if len(matrix)>1 else 0
    metrics={"mean_iou":float(np.mean(ious)),"dice":float(np.mean(dices)),"pixel_precision":float(foreground/max(foreground+fp,1)),"pixel_recall":float(foreground/max(foreground+fn,1)),"pixel_accuracy":float(np.trace(matrix)/max(total,1)),"sample_count":total,"class_support":{name:int(matrix[i,:].sum()) for i,name in enumerate(class_names)},"confusion_matrix":matrix.tolist()}
    return metrics,per_class


def detection_metrics(per_class_counts:dict[str,dict[str,int|float]])->tuple[dict[str,Any],dict[str,Any]]:
    if not per_class_counts:raise ValueError("per-class detection counts are required")
    per_class={};supports={};aps=[];precisions=[];recalls=[];fp=fn=0
    for name,row in per_class_counts.items():
        tp=int(row.get("tp",0));class_fp=int(row.get("fp",0));class_fn=int(row.get("fn",0));support=tp+class_fn;precision=tp/max(tp+class_fp,1);recall=tp/max(support,1);ap50=float(row.get("ap50",precision*recall));ap=float(row.get("ap50_95",ap50))
        per_class[name]={"precision":precision,"recall":recall,"ap50":ap50,"ap50_95":ap,"support":support};supports[name]=support;aps.append(ap);precisions.append(precision);recalls.append(recall);fp+=class_fp;fn+=class_fn
    metrics={"precision":sum(precisions)/len(precisions),"recall":sum(recalls)/len(recalls),"map50":sum(x["ap50"] for x in per_class.values())/len(per_class),"map50_95":sum(aps)/len(aps),"sample_count":sum(supports.values()),"class_support":supports,"false_positives":fp,"false_negatives":fn}
    return metrics,per_class
