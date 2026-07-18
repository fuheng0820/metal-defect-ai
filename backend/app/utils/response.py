"""Uniform API response helpers."""

from __future__ import annotations

from typing import Any

from fastapi.responses import JSONResponse


def success_response(data: Any = None, message: str = "ok") -> dict[str, Any]:
    return {"success": True, "message": message, "data": {} if data is None else data}


def error_response(message: str, data: Any = None, status_code: int = 400) -> JSONResponse:
    """Return every API failure in the shared JSON shape."""
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "message": message, "data": {} if data is None else data},
    )


def image_quality_blocked_response(*, outcome: Any, request_id: str, status_code: int) -> JSONResponse:
    """Return the stable technical-block receipt without fabricating an inspection result."""
    quality = dict(outcome.payload or {})
    blocking_issues = [item.model_dump(mode="json") for item in outcome.blocking_issues]
    actions = list(dict.fromkeys(item.get("recommended_action") for item in blocking_issues if item.get("recommended_action")))
    receipt = {
        "error_code": "IMAGE_QUALITY_BLOCKED",
        "quality": quality,
        "blocking_issues": blocking_issues,
        "recommended_actions": actions,
        "request_id": request_id,
        "provisional": bool(quality.get("provisional", True)),
        "enforcement_scope": outcome.enforcement_scope,
    }
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "message": "图片因技术性输入问题无法安全处理；未执行模型推理，也未创建检测记录。",
            **receipt,
            "data": receipt,
        },
    )
