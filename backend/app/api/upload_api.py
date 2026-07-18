"""Upload API."""

from __future__ import annotations

from fastapi import APIRouter, File, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.app.schemas.response import ImageQualityBlockedResponse
from backend.app.services import image_quality_runtime
from backend.app.services.inference_service import _new_record_id, _safe_filename
from backend.app.utils.image_upload import MAX_IMAGE_BYTES, decode_validated_image_upload
from backend.app.utils.paths import UPLOADS_DIR, ensure_storage_dirs, path_to_url
from backend.app.utils.response import error_response, image_quality_blocked_response, success_response


router = APIRouter(prefix="/api/upload", tags=["upload"])


@router.post("/image", responses={413: {"model": ImageQualityBlockedResponse}, 422: {"model": ImageQualityBlockedResponse}})
async def upload_image(file: UploadFile = File(...)) -> dict:
    """Save an image without running inference."""
    ensure_storage_dirs()
    file_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    decoded_image, validation_error = await run_in_threadpool(
        decode_validated_image_upload, file.content_type, file_bytes
    )
    if validation_error:
        quality_v1 = await run_in_threadpool(
            image_quality_runtime.evaluate_for_runtime,
            file_bytes,
            profile="inference",
            metadata={"filename": _safe_filename(file.filename), "content_type": file.content_type, "source": "standalone_upload"},
            file_size_bytes=len(file_bytes),
            safe_to_continue=False,
        )
        if quality_v1.inference_blocked:
            request_id = _new_record_id().replace("REC_", "QREQ_")
            return image_quality_blocked_response(
                outcome=quality_v1,
                request_id=request_id,
                status_code=quality_v1.http_status or 422,
            )
        return error_response(validation_error, status_code=422)
    upload_id = _new_record_id().replace("REC_", "UPLOAD_")
    try:
        quality_v1 = await run_in_threadpool(
            image_quality_runtime.evaluate_for_runtime,
            decoded_image,
            profile="inference",
            metadata={"filename": _safe_filename(file.filename), "content_type": file.content_type, "source": "standalone_upload"},
            file_size_bytes=len(file_bytes),
            safe_to_continue=True,
        )
    finally:
        if decoded_image is not None:
            decoded_image.close()
    if quality_v1.inference_blocked:
        return image_quality_blocked_response(
            outcome=quality_v1,
            request_id=upload_id.replace("UPLOAD_", "QREQ_"),
            status_code=quality_v1.http_status or 422,
        )
    upload_dir = UPLOADS_DIR / upload_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / _safe_filename(file.filename)
    file_path.write_bytes(file_bytes)
    return success_response(
        {
            "upload_id": upload_id,
            "filename": file_path.name,
            "image_url": path_to_url(file_path),
            "quality_v1": quality_v1.payload,
            "quality_shadow": {
                "configured_mode": quality_v1.configured_mode,
                "enforcement_mode": quality_v1.enforcement_mode,
                "enforcement_scope": quality_v1.enforcement_scope,
                "enforcement_applied": quality_v1.enforcement_applied,
                "inference_blocked": quality_v1.inference_blocked,
                "block_recommended": quality_v1.block_recommended,
                "reason": quality_v1.reason,
                "warning_codes": quality_v1.warning_codes,
            },
        },
        "图片上传成功。",
    )
