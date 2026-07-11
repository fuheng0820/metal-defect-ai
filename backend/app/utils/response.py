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
