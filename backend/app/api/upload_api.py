"""Upload API."""

from __future__ import annotations

from fastapi import APIRouter, File, UploadFile

from backend.app.services.inference_service import _new_record_id, _safe_filename
from backend.app.utils.image_upload import MAX_IMAGE_BYTES, validate_image_upload
from backend.app.utils.paths import UPLOADS_DIR, ensure_storage_dirs, path_to_url
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/upload", tags=["upload"])


@router.post("/image")
async def upload_image(file: UploadFile = File(...)) -> dict:
    """Save an image without running inference."""
    ensure_storage_dirs()
    file_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    validation_error = validate_image_upload(file.content_type, file_bytes)
    if validation_error:
        return error_response(validation_error, status_code=422)
    upload_id = _new_record_id().replace("REC_", "UPLOAD_")
    upload_dir = UPLOADS_DIR / upload_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_path = upload_dir / _safe_filename(file.filename)
    file_path.write_bytes(file_bytes)
    return success_response(
        {
            "upload_id": upload_id,
            "filename": file_path.name,
            "image_url": path_to_url(file_path),
        },
        "图片上传成功。",
    )
