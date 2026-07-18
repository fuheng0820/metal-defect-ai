"""HTTP API for isolated, non-production PatchCore experiments."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.app.services import patchcore_experiment_service as service
from backend.app.utils.image_upload import MAX_IMAGE_BYTES, validate_image_upload
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/patchcore-experiments", tags=["patchcore-experiments"])


@router.get("/models")
def list_models() -> dict:
    return success_response({"items": service.list_experimental_models()}, "可运行的PatchCore实验模型。")


@router.get("/models/{model_id}")
def get_model(model_id: str) -> dict:
    return _read_action(lambda: service.get_experimental_model(model_id), "PatchCore实验模型详情。")


@router.get("/models/{model_id}/evaluation")
def get_evaluation(model_id: str) -> dict:
    return _read_action(lambda: service.get_evaluation(model_id), "PatchCore实验评估结果。")


@router.post("/infer")
async def infer(model_id: str = Form(...), image: UploadFile = File(...)) -> dict:
    file_bytes = await image.read(MAX_IMAGE_BYTES + 1)
    validation = validate_image_upload(image.content_type, file_bytes)
    if validation:
        return error_response(validation, status_code=422)
    try:
        result = await run_in_threadpool(
            service.run_experiment,
            model_id,
            file_bytes,
            image.filename or "image.png",
        )
    except service.ExperimentModelNotFound as exc:
        return error_response(str(exc), status_code=404)
    except service.ExperimentModelUnavailable as exc:
        return error_response(str(exc), status_code=409)
    except service.PatchCoreExperimentError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, "隔离的PatchCore实验推理已完成；未写入正式检测链路。")


@router.get("/runs")
def list_runs(model_id: str = "", limit: int = 50, offset: int = 0) -> dict:
    return success_response(service.list_runs(model_id or None, limit, offset), "PatchCore实验运行历史。")


@router.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    return _read_action(lambda: service.get_run(run_id), "PatchCore实验运行详情。")


def _read_action(operation, message: str) -> dict:
    try:
        result = operation()
    except service.ExperimentModelNotFound as exc:
        return error_response(str(exc), status_code=404)
    except service.ExperimentModelUnavailable as exc:
        return error_response(str(exc), status_code=409)
    return success_response(result, message)
