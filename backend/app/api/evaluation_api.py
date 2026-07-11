"""Evaluation API for registered local detection models."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services import evaluation_service, record_service
from backend.app.utils.response import error_response, success_response


router = APIRouter(tags=["evaluations"])


@router.get("/api/evaluation/records")
def list_evaluation_records() -> dict:
    return success_response(record_service.list_evaluations(), "评估记录列表。")


@router.post("/api/evaluation/yolo")
def evaluate_yolo(payload: dict) -> dict:
    model_id = str(payload.get("model_id") or "")
    dataset_id = str(payload.get("dataset_id") or "")
    model = record_service.get_model(model_id)
    dataset = record_service.get_dataset(dataset_id)
    if not model:
        return error_response("评估模型不存在。", status_code=404)
    if str(model.get("task_type")) not in {"detection", "object_detection"}:
        return error_response("当前仅支持注册目标检测模型的 YOLO 评估。", status_code=422)
    if not dataset:
        return error_response("评估数据集不存在。", status_code=404)
    dataset_yaml = str(dataset.get("dataset_path") or "")
    if not dataset_yaml:
        return error_response("该数据集没有注册可评估的 data.yaml 路径。", status_code=422)
    result = evaluation_service.evaluate_yolo_model(
        model_path=model.get("weights_path") or model.get("artifact_path"),
        dataset_yaml=dataset_yaml,
        model_id=model_id,
        dataset_id=dataset_id,
        write_db=True,
    )
    data = {
        "model_path": result.get("model_path"),
        "dataset_yaml": result.get("dataset_yaml"),
        "model_id": model_id,
        "dataset_id": dataset_id,
        "precision": result.get("precision", 0.0),
        "recall": result.get("recall", 0.0),
        "map50": result.get("map50", 0.0),
        "map50_95": result.get("map50_95", 0.0),
        "avg_inference_time_ms": result.get("avg_inference_time_ms", 0.0),
        "status": result.get("status"),
    }
    if not result.get("success"):
        return error_response(str(result.get("message", "YOLO 评估未完成。")), data)
    return success_response(data, "YOLO 评估完成。")
