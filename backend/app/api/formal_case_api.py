"""Formal case-library API."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas.formal_case import (
    ArchiveFormalCaseRequest,
    CreateFormalCaseRequest,
    PublishFormalCaseRequest,
    UpdateFormalCaseRequest,
)
from backend.app.services import formal_case_service
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/cases", tags=["cases"])


@router.get("")
def list_cases(
    status: str = "", case_type: str = "", material_type: str = "", process_type: str = "",
    training_relevance: str = "", evidence_status: str = "", final_class: str = "",
    record_id: str = "", candidate_id: str = "", limit: int = 50, offset: int = 0,
) -> dict:
    try:
        result = formal_case_service.list_cases(
            status=status or None, case_type=case_type or None, material_type=material_type or None,
            process_type=process_type or None, training_relevance=training_relevance or None,
            evidence_status=evidence_status or None, final_class=final_class or None,
            record_id=record_id or None, candidate_id=candidate_id or None, limit=limit, offset=offset,
        )
    except (formal_case_service.FormalCaseValidationError, ValueError) as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, "正式案例列表。")


@router.post("/from-candidate/{candidate_id}")
def create_from_candidate(candidate_id: str, payload: CreateFormalCaseRequest | None = None) -> dict:
    try:
        case, created = formal_case_service.create_case_from_candidate(
            candidate_id, **(payload or CreateFormalCaseRequest()).model_dump(),
        )
    except formal_case_service.FormalCaseCandidateNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except formal_case_service.FormalCaseConflictError as exc:
        return error_response(str(exc), status_code=409)
    except formal_case_service.FormalCaseValidationError as exc:
        return error_response(str(exc), status_code=422)
    return success_response({"case": case, "created": created}, "正式案例草稿已创建。" if created else "正式案例已存在，返回原记录。")


@router.get("/{case_id}/events")
def list_events(case_id: str) -> dict:
    try:
        events = formal_case_service.list_case_events(case_id)
    except formal_case_service.FormalCaseNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    return success_response(events, "正式案例审计事件。")


@router.get("/{case_id}")
def get_case(case_id: str) -> dict:
    try:
        case = formal_case_service.get_case(case_id)
    except formal_case_service.FormalCaseNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    return success_response(case, "正式案例详情。")


@router.patch("/{case_id}")
def update_case(case_id: str, payload: UpdateFormalCaseRequest) -> dict:
    return _action(
        lambda: formal_case_service.update_case(case_id, **payload.model_dump(exclude_unset=True)),
        "正式案例元数据已更新。",
    )


@router.post("/{case_id}/publish")
def publish(case_id: str, payload: PublishFormalCaseRequest) -> dict:
    return _action(lambda: formal_case_service.publish_case(case_id, **payload.model_dump()), "正式案例已发布。")


@router.post("/{case_id}/archive")
def archive(case_id: str, payload: ArchiveFormalCaseRequest) -> dict:
    return _action(lambda: formal_case_service.archive_case(case_id, **payload.model_dump()), "正式案例已归档。")


def _action(operation, message: str) -> dict:
    try:
        case = operation()
    except formal_case_service.FormalCaseNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except formal_case_service.FormalCaseConflictError as exc:
        return error_response(str(exc), status_code=409)
    except formal_case_service.FormalCaseValidationError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(case, message)
