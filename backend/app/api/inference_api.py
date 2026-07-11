"""Inference API."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.app.services.inference_service import InferenceUnavailableError, run_image_inference
from backend.app.utils.image_upload import MAX_IMAGE_BYTES, validate_image_upload
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/inference", tags=["inference"])


@router.post("/image")
async def infer_image(
    file: UploadFile = File(...),
    mode: str = Form("fast"),
    model_id: str | None = Form(None),
    batch_id: str | None = Form(None),
) -> dict:
    file_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    validation_error = validate_image_upload(file.content_type, file_bytes)
    if validation_error:
        return error_response(validation_error, status_code=422)
    try:
        result = await run_in_threadpool(
            run_image_inference,
            file_bytes=file_bytes,
            filename=file.filename,
            mode=mode,
            model_id=model_id,
            batch_id=batch_id,
        )
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    except InferenceUnavailableError as exc:
        return error_response(str(exc), status_code=503)
    return success_response(result, "图片推理完成。")
