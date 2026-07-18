"""Evaluation API for registered local detection models."""

from __future__ import annotations

from fastapi import APIRouter, Query

from backend.app.services import evaluation_service, record_service
from backend.app.services import evaluation_platform_service as platform
from backend.app.schemas.evaluation_platform import CandidateCreate, EvaluationCreate, VersionedAction
from backend.app.utils.response import error_response, success_response


router = APIRouter(tags=["evaluations"])


def _platform_error(exc: platform.EvaluationError):
    return error_response(str(exc), {"error_code":exc.code, **exc.details}, exc.status_code)


@router.post("/api/evaluations", status_code=201)
def create_evaluation(payload: EvaluationCreate):
    try:return success_response(platform.create_evaluation(payload.model_dump(mode="json")),"Independent EvaluationRun draft created; no evaluation was executed.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.get("/api/evaluations")
def list_evaluations(status:str|None=None,task_type:str|None=None,model_family:str|None=None,source_run_id:str|None=None,evaluation_dataset_version_id:str|None=None,limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0)):
    return success_response(platform.list_evaluations({"status":status,"task_type":task_type,"model_family":model_family,"source_run_id":source_run_id,"evaluation_dataset_version_id":evaluation_dataset_version_id},limit,offset),"Independent evaluation runs.")


@router.get("/api/evaluations/{evaluation_id}")
def get_evaluation(evaluation_id:str):
    try:return success_response(platform.get_evaluation(evaluation_id),"Independent evaluation run.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.post("/api/evaluations/{evaluation_id}/submit")
def submit_evaluation(evaluation_id:str,payload:VersionedAction):
    try:return success_response(platform.submit_evaluation(evaluation_id,payload.expected_row_version,payload.actor_id,payload.request_id),"Evaluation queued for an isolated Worker.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.post("/api/evaluations/{evaluation_id}/cancel")
def cancel_evaluation(evaluation_id:str,payload:VersionedAction):
    try:return success_response(platform.cancel_evaluation(evaluation_id,payload.expected_row_version,payload.actor_id,payload.request_id),"Evaluation cancellation recorded.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.get("/api/evaluations/{evaluation_id}/events")
def evaluation_events(evaluation_id:str):
    try:return success_response(platform.list_events(evaluation_id),"Append-only evaluation events.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.get("/api/evaluations/{evaluation_id}/artifacts")
def evaluation_artifacts(evaluation_id:str):
    try:return success_response(platform.list_artifacts(evaluation_id),"Read-only evaluation artifacts.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.get("/api/evaluations/{evaluation_id}/failure-cases")
def evaluation_failure_cases(evaluation_id:str,limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0)):
    try:return success_response(platform.list_failure_cases(evaluation_id,limit,offset),"Traceable top-K failure cases.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.get("/api/evaluations/{evaluation_id}/comparison")
def evaluation_comparison(evaluation_id:str):
    try:return success_response(platform.comparison(evaluation_id),"Strict compatible-baseline comparison.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.post("/api/model-candidates",status_code=201)
def create_candidate(payload:CandidateCreate):
    try:return success_response(platform.create_candidate(payload.model_dump(mode="json")),"Pending-review candidate created; no model was registered or activated.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.get("/api/model-candidates")
def list_candidates(status:str|None=None,purpose:str|None=None,task_type:str|None=None,model_family:str|None=None,limit:int=Query(100,ge=1,le=500),offset:int=Query(0,ge=0)):
    return success_response(platform.list_candidates({"status":status,"purpose":purpose,"task_type":task_type,"model_family":model_family},limit,offset),"Model candidates awaiting review.")


@router.get("/api/model-candidates/{candidate_id}")
def get_candidate(candidate_id:str):
    try:return success_response(platform.get_candidate(candidate_id),"Model candidate.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.post("/api/model-candidates/{candidate_id}/approve")
def approve_candidate(candidate_id:str,payload:VersionedAction):
    try:return success_response(platform.approve_candidate(candidate_id,payload.expected_row_version,payload.review_note,payload.actor_id,payload.request_id),"Candidate approved only for a later release review; no publication occurred.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.post("/api/model-candidates/{candidate_id}/reject")
def reject_candidate(candidate_id:str,payload:VersionedAction):
    try:return success_response(platform.reject_candidate(candidate_id,payload.expected_row_version,payload.review_note,payload.actor_id,payload.request_id),"Candidate rejected.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.post("/api/model-candidates/{candidate_id}/archive")
def archive_candidate(candidate_id:str,payload:VersionedAction):
    try:return success_response(platform.archive_candidate(candidate_id,payload.expected_row_version,payload.review_note,payload.actor_id,payload.request_id),"Candidate archived.")
    except platform.EvaluationError as exc:return _platform_error(exc)


@router.get("/api/model-candidates/{candidate_id}/decisions")
def candidate_decisions(candidate_id:str):
    try:return success_response(platform.list_decisions(candidate_id),"Append-only promotion decisions.")
    except platform.EvaluationError as exc:return _platform_error(exc)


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
