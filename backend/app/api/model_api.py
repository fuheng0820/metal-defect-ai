"""Model management API."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from backend.app.services import record_service
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/models", tags=["models"])


class PatchCoreRegistrationRequest(BaseModel):
    model_id: str = Field(min_length=3, max_length=80)
    name: str = Field(min_length=1, max_length=120)
    version: str = Field(default="local", min_length=1, max_length=80)
    artifact_path: str = Field(min_length=1, max_length=500)


@router.get("")
def list_models() -> dict:
    return success_response(record_service.list_models(), "模型列表。")


@router.post("/patchcore/register")
def register_patchcore(payload: PatchCoreRegistrationRequest) -> dict:
    try:
        model = record_service.register_patchcore_model(payload.model_dump())
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(model, "PatchCore model validated and registered; explicit activation is required.")


@router.post("/{model_id}/validate")
def validate_model(model_id: str) -> dict:
    try:
        result = record_service.validate_registered_patchcore_model(model_id)
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    if not result:
        return error_response("Model not found.", status_code=404)
    return success_response(result, "PatchCore artifact validation completed.")


@router.post("/{model_id}/activate")
def activate_model(model_id: str) -> dict:
    return error_response(
        "Direct model activation is disabled; use the controlled ModelRelease workflow.",
        {"error_code": "MODEL_ACTIVATION_DISABLED"},
        503,
    )
    try:
        model = record_service.activate_model(model_id)
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    if not model:
        return error_response("模型不存在。", status_code=404)
    return success_response(model, "active_model 已更新。")
