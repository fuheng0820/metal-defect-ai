"""Shared response shape documentation."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


class ApiResponse(BaseModel):
    success: bool
    message: str
    data: dict[str, Any] | list[Any]

