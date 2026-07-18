"""Inference API."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.app.schemas.response import ImageQualityBlockedResponse
from backend.app.services import image_quality_service
from backend.app.services.inference_service import InferenceUnavailableError, QualityGateRejected, run_image_inference
from backend.app.utils.image_upload import MAX_IMAGE_BYTES
from backend.app.utils.response import error_response, image_quality_blocked_response, success_response


router = APIRouter(prefix="/api/inference", tags=["inference"])


@router.post("/image", responses={413: {"model": ImageQualityBlockedResponse}, 422: {"model": ImageQualityBlockedResponse}})
async def infer_image(
    file: UploadFile = File(...),
    mode: str = Form("fast"),
    model_id: str | None = Form(None),
    batch_id: str | None = Form(None),
) -> dict:
    file_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    try:
        result = await run_in_threadpool(
            run_image_inference,
            file_bytes=file_bytes,
            filename=file.filename,
            mode=mode,
            model_id=model_id,
            batch_id=batch_id,
            content_type=file.content_type,
        )
    except QualityGateRejected as exc:
        if exc.quality_v1 is not None and exc.quality_v1.inference_blocked:
            return image_quality_blocked_response(
                outcome=exc.quality_v1,
                request_id=exc.request_id,
                status_code=exc.status_code,
            )
        return error_response(str(exc), image_quality_service.structured_quality_payload(exc.assessment), status_code=422)
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    except InferenceUnavailableError as exc:
        return error_response(str(exc), status_code=503)
    return success_response(result, "图片推理完成。")
