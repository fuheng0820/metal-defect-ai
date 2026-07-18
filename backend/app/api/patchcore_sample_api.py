"""PatchCore whole-image sample intake and review API."""

from __future__ import annotations

import json

from fastapi import APIRouter, File, Form, UploadFile

from backend.app.schemas.response import ImageQualityBlockedResponse
from backend.app.schemas.patchcore_sample import (
    ArchivePatchCoreSampleRequest,
    ExcludePatchCoreSampleRequest,
    RequestPatchCoreSampleRereviewRequest,
    SubmitPatchCoreSampleReviewRequest,
)
from backend.app.services import patchcore_sample_service
from backend.app.utils.image_upload import MAX_IMAGE_BYTES
from backend.app.utils.response import error_response, image_quality_blocked_response, success_response


router = APIRouter(prefix="/api/patchcore-samples", tags=["patchcore-samples"])
MAX_BATCH_FILES = 20


@router.post("/upload", responses={413: {"model": ImageQualityBlockedResponse}, 422: {"model": ImageQualityBlockedResponse}})
async def upload_samples(
    files: list[UploadFile] = File(...),
    source_type: str = Form(...), material_type: str = Form(...), process_type: str = Form(...),
    material_grade: str = Form(""), batch_id: str = Form(""), production_line: str = Form(""),
    acquisition_device: str = Form(""), camera_position: str = Form(""), illumination: str = Form(""),
    magnification: str = Form(""), acquisition_time: str = Form(""), source_dataset: str = Form(""),
    source_group: str = Form(""), source_record_id: str = Form(""), source_case_id: str = Form(""),
    asset_role: str = Form("original_image"), license_json: str = Form("{}"), actor_id: str = Form(""),
) -> dict:
    if not files or len(files) > MAX_BATCH_FILES:
        return error_response(f"每次必须上传1至{MAX_BATCH_FILES}张图像。", status_code=422)
    try:
        license_data = json.loads(license_json or "{}")
        if not isinstance(license_data, dict):
            raise ValueError("license_json必须是对象。")
    except (json.JSONDecodeError, ValueError) as exc:
        return error_response(str(exc), status_code=422)
    buffered: list[tuple[UploadFile, bytes]] = []
    for file in files:
        payload = await file.read(MAX_IMAGE_BYTES + 1)
        buffered.append((file, payload))
    preflights = []
    try:
        for file, payload in buffered:
            preflights.append(patchcore_sample_service.preflight_sample_upload(
                file_bytes=payload,
                filename=file.filename or "image.png",
                content_type=file.content_type,
            ))
        items = [
            patchcore_sample_service.upload_sample(
                file_bytes=payload, filename=file.filename or "image.png", content_type=file.content_type,
                source_type=source_type, material_type=material_type, process_type=process_type,
                material_grade=material_grade or None, batch_id=batch_id or None,
                production_line=production_line or None, acquisition_device=acquisition_device or None,
                camera_position=camera_position or None, illumination=illumination or None,
                magnification=magnification or None, acquisition_time=acquisition_time or None,
                source_dataset=source_dataset or None, source_group=source_group or None,
                source_record_id=source_record_id or None, source_case_id=source_case_id or None,
                asset_role=asset_role, license_data=license_data, actor_id=actor_id or None,
                _quality_preflight=preflight,
            )
            for (file, payload), preflight in zip(buffered, preflights, strict=True)
        ]
    except patchcore_sample_service.PatchCoreSampleQualityBlocked as exc:
        for decoded, _legacy, _outcome in preflights:
            if decoded is not None:
                decoded.close()
        return image_quality_blocked_response(
            outcome=exc.outcome,
            request_id=exc.request_id,
            status_code=exc.status_code,
        )
    except patchcore_sample_service.PatchCoreSampleError as exc:
        for decoded, _legacy, _outcome in preflights:
            if decoded is not None:
                decoded.close()
        return error_response(str(exc), status_code=422)
    return success_response({"items": items, "count": len(items)}, "PatchCore样本已上传并完成质量检查；未执行任何模型推理。")


@router.get("")
def list_samples(
    status: str = "", whole_image_label: str = "", source_type: str = "",
    material_type: str = "", process_type: str = "", quality_status: str = "",
    intended_usage: str = "", batch_id: str = "", limit: int = 50, offset: int = 0,
) -> dict:
    try:
        result = patchcore_sample_service.list_samples(
            status=status or None, whole_image_label=whole_image_label or None, source_type=source_type or None,
            material_type=material_type or None, process_type=process_type or None,
            quality_status=quality_status or None, intended_usage=intended_usage or None,
            batch_id=batch_id or None, limit=limit, offset=offset,
        )
    except patchcore_sample_service.PatchCoreSampleError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, "PatchCore样本候选列表。")


@router.get("/summary")
def get_summary() -> dict:
    return success_response(patchcore_sample_service.get_summary(), "PatchCore样本就绪状态。")


@router.get("/{sample_id}/events")
def get_events(sample_id: str) -> dict:
    try:
        events = patchcore_sample_service.list_events(sample_id)
    except patchcore_sample_service.PatchCoreSampleNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    return success_response(events, "PatchCore样本审核事件。")


@router.get("/{sample_id}")
def get_sample(sample_id: str) -> dict:
    try:
        sample = patchcore_sample_service.get_sample(sample_id)
    except patchcore_sample_service.PatchCoreSampleNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    return success_response(sample, "PatchCore样本详情。")


@router.post("/{sample_id}/submit-review")
def submit_review(sample_id: str, payload: SubmitPatchCoreSampleReviewRequest) -> dict:
    return _action(lambda: patchcore_sample_service.submit_review(sample_id, **payload.model_dump()), "整图人工审核已保存。")


@router.post("/{sample_id}/exclude")
def exclude_sample(sample_id: str, payload: ExcludePatchCoreSampleRequest) -> dict:
    return _action(lambda: patchcore_sample_service.exclude_sample(sample_id, **payload.model_dump()), "样本已排除。")


@router.post("/{sample_id}/archive")
def archive_sample(sample_id: str, payload: ArchivePatchCoreSampleRequest) -> dict:
    return _action(lambda: patchcore_sample_service.archive_sample(sample_id, **payload.model_dump()), "样本已归档。")


@router.post("/{sample_id}/request-rereview")
def request_rereview(sample_id: str, payload: RequestPatchCoreSampleRereviewRequest) -> dict:
    return _action(lambda: patchcore_sample_service.request_rereview(sample_id, **payload.model_dump()), "样本已进入重新审核。")


def _action(operation, message: str) -> dict:
    try:
        result = operation()
    except patchcore_sample_service.PatchCoreSampleNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except patchcore_sample_service.PatchCoreSampleConflictError as exc:
        return error_response(str(exc), status_code=409)
    except patchcore_sample_service.PatchCoreSampleError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, message)
