"""Case candidate pool API."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas.case_candidate import (
    ApproveCaseCandidateRequest,
    ArchiveCaseCandidateRequest,
    CreateCaseCandidateRequest,
    RejectCaseCandidateRequest,
)
from backend.app.services import case_candidate_service
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/case-candidates", tags=["case-candidates"])


@router.get("")
def list_candidates(
    status: str = "", candidate_type: str = "", training_eligibility: str = "",
    record_id: str = "", review_id: str = "", limit: int = 50, offset: int = 0,
) -> dict:
    try:
        result = case_candidate_service.list_case_candidates(
            status=status or None, candidate_type=candidate_type or None,
            training_eligibility=training_eligibility or None, record_id=record_id or None,
            review_id=review_id or None, limit=limit, offset=offset,
        )
    except (case_candidate_service.CaseCandidateValidationError, ValueError) as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, "案例候选列表。")


@router.post("/from-review/{review_id}")
def create_from_review(review_id: str, payload: CreateCaseCandidateRequest | None = None) -> dict:
    try:
        candidate, created = case_candidate_service.create_case_candidate_from_review(review_id, **(payload or CreateCaseCandidateRequest()).model_dump())
    except case_candidate_service.CaseCandidateReviewNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except case_candidate_service.CaseCandidateConflictError as exc:
        return error_response(str(exc), status_code=409)
    except case_candidate_service.CaseCandidateValidationError as exc:
        return error_response(str(exc), status_code=422)
    return success_response({"candidate": candidate, "created": created}, "案例候选已创建。" if created else "案例候选已存在，返回原记录。")


@router.get("/{candidate_id}/events")
def list_events(candidate_id: str) -> dict:
    try:
        events = case_candidate_service.list_case_candidate_events(candidate_id)
    except case_candidate_service.CaseCandidateNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    return success_response(events, "案例候选审计事件。")


@router.get("/{candidate_id}")
def get_candidate(candidate_id: str) -> dict:
    try:
        candidate = case_candidate_service.get_case_candidate(candidate_id)
    except case_candidate_service.CaseCandidateNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    return success_response(candidate, "案例候选详情。")


@router.post("/{candidate_id}/approve")
def approve(candidate_id: str, payload: ApproveCaseCandidateRequest) -> dict:
    return _action(lambda: case_candidate_service.approve_case_candidate(candidate_id, **payload.model_dump()), "案例候选已审批。")


@router.post("/{candidate_id}/reject")
def reject(candidate_id: str, payload: RejectCaseCandidateRequest) -> dict:
    return _action(lambda: case_candidate_service.reject_case_candidate(candidate_id, **payload.model_dump()), "案例候选已拒绝。")


@router.post("/{candidate_id}/archive")
def archive(candidate_id: str, payload: ArchiveCaseCandidateRequest) -> dict:
    return _action(lambda: case_candidate_service.archive_case_candidate(candidate_id, **payload.model_dump()), "案例候选已归档。")


def _action(operation, message: str) -> dict:
    try:
        candidate = operation()
    except case_candidate_service.CaseCandidateNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except case_candidate_service.CaseCandidateConflictError as exc:
        return error_response(str(exc), status_code=409)
    except case_candidate_service.CaseCandidateValidationError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(candidate, message)
