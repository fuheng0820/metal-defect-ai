"""Shared response shape documentation."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from backend.app.schemas.inspection_result import ImageQuality, InspectionResultV1
from backend.app.schemas.image_quality import ImageQualityAssessmentV1, ImageQualityIssueV1
from backend.app.schemas.agent_context import AgentContextV1


class ApiResponse(BaseModel):
    success: bool
    message: str
    data: dict[str, Any] | list[Any]


class InspectionResultApiResponse(BaseModel):
    success: bool
    message: str
    data: InspectionResultV1


class ImageQualityApiResponse(BaseModel):
    success: bool
    message: str
    data: ImageQuality


class ImageQualityV1ApiResponse(BaseModel):
    success: bool
    message: str
    data: ImageQualityAssessmentV1


class ImageQualityBlockedResponse(BaseModel):
    success: Literal[False] = False
    error_code: Literal["IMAGE_QUALITY_BLOCKED"] = "IMAGE_QUALITY_BLOCKED"
    message: str
    quality: ImageQualityAssessmentV1
    blocking_issues: list[ImageQualityIssueV1]
    recommended_actions: list[str]
    request_id: str
    provisional: bool
    enforcement_scope: Literal["technical_only", "all_configured"]
    data: dict[str, Any]


class AgentContextApiResponse(BaseModel):
    success: bool
    message: str
    data: AgentContextV1
