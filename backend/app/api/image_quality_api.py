"""Standalone image-quality preflight API; it never runs inference or persists a record."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, File, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.app.schemas.response import ImageQualityApiResponse, ImageQualityV1ApiResponse
from backend.app.services import image_quality_runtime, image_quality_service
from backend.app.services.image_quality_policy import load_policy_config
from backend.app.utils.image_upload import MAX_IMAGE_BYTES, decode_validated_image_upload
from backend.app.utils.response import error_response, image_quality_blocked_response, success_response


router = APIRouter(prefix="/api/image-quality", tags=["image-quality"])


@router.post("/preflight")
async def preflight_image_quality(file: UploadFile = File(...)) -> dict:
    """Apply the server-owned gate policy without persistence or inference."""
    file_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    decoded, validation_error = await run_in_threadpool(
        decode_validated_image_upload, file.content_type, file_bytes
    )
    try:
        outcome = await run_in_threadpool(
            image_quality_runtime.evaluate_for_runtime,
            decoded if decoded is not None else file_bytes,
            profile="inference",
            metadata={"filename": file.filename, "content_type": file.content_type, "source": "quality_preflight"},
            file_size_bytes=len(file_bytes),
            safe_to_continue=decoded is not None,
        )
    finally:
        if decoded is not None:
            decoded.close()
    if outcome.inference_blocked:
        request_id = f"QREQ_PREFLIGHT_{uuid.uuid4().hex[:12].upper()}"
        return image_quality_blocked_response(
            outcome=outcome,
            request_id=request_id,
            status_code=outcome.http_status or 422,
        )
    if validation_error:
        return error_response(validation_error, status_code=422)
    return success_response({
        "quality": outcome.payload,
        "gate": {
            "gate_mode": outcome.enforcement_mode,
            "enforcement_scope": outcome.enforcement_scope,
            "enforcement_applied": outcome.enforcement_applied,
            "inference_blocked": outcome.inference_blocked,
            "block_recommended": outcome.block_recommended,
            "reason": outcome.reason,
            "warning_codes": outcome.warning_codes,
        },
    }, "图像质量预检完成；正式推理时后端仍会再次校验。")


@router.get("/policy")
def get_image_quality_policy() -> dict:
    """Return a sanitized, immutable policy snapshot for the frontend."""
    config = load_policy_config()
    health = image_quality_runtime.runtime_health()
    profiles = config.get("profiles") if isinstance(config.get("profiles"), dict) else {}
    enforcement = image_quality_runtime.enforcement_policy_snapshot()
    return success_response({
        "read_only": True,
        "gate_mode": health.get("gate_mode"),
        "enforcement_scope": health.get("enforcement_scope"),
        "config_version": config.get("config_version"),
        "evaluator_version": config.get("evaluator_version"),
        "schema_version": config.get("schema_version"),
        "provisional": bool(config.get("provisional", True)),
        "profiles": profiles,
        "technical_hard_block": list(enforcement.get("technical_hard_block") or []),
        "provisional_non_blocking": list(enforcement.get("provisional_non_blocking") or []),
        "statistics": {
            key: health.get(key)
            for key in (
                "technical_block_count", "provisional_not_enforced_count",
                "evaluator_failed_count", "evaluation_count", "statistics_scope",
            )
        },
        "data_domain_note": "经验阈值尚未完成全部生产数据域校准；当前只执行 technical_only 阻断。",
    }, "当前图像质量策略只读快照。")


@router.post("/assess/v1", response_model=ImageQualityV1ApiResponse)
async def assess_image_quality_v1(file: UploadFile = File(...)) -> dict:
    """Return the canonical V1 contract; profile and thresholds are server-controlled."""
    file_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    assessment = await run_in_threadpool(
        image_quality_runtime.evaluate_standalone,
        file_bytes,
        profile="inference",
        metadata={"filename": file.filename, "content_type": file.content_type, "source": "quality_api"},
        file_size_bytes=len(file_bytes),
    )
    return success_response(assessment.model_dump(mode="json"), "ImageQualityAssessmentV1 completed.")


@router.post("/assess", response_model=ImageQualityApiResponse)
async def assess_image_quality(file: UploadFile = File(...)) -> dict:
    file_bytes = await file.read(MAX_IMAGE_BYTES + 1)
    _, assessment = await run_in_threadpool(
        image_quality_service.decode_and_assess_image,
        file_bytes,
        file.content_type,
    )
    data = image_quality_service.structured_quality_payload(assessment)
    if assessment.get("gate_decision") == "reject":
        return error_response(str(assessment.get("recommendation") or "图像未通过基础质量检查。"), data, status_code=422)
    return success_response(data, "基础图像质量评估完成。")
