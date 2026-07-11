"""Model management API."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services import record_service
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/models", tags=["models"])


@router.get("")
def list_models() -> dict:
    return success_response(record_service.list_models(), "模型列表。")


@router.post("/{model_id}/activate")
def activate_model(model_id: str) -> dict:
    try:
        model = record_service.activate_model(model_id)
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    if not model:
        return error_response("模型不存在。", status_code=404)
    return success_response(model, "active_model 已更新。")
