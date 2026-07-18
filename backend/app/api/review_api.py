"""Human review task API."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas.review import CancelReviewTaskRequest, CompleteReviewTaskRequest, CreateReviewTaskRequest, ReviewActionRequest
from backend.app.services import review_service
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/reviews", tags=["reviews"])


@router.post("/from-record/{record_id}")
def create_from_record(record_id: str, payload: CreateReviewTaskRequest) -> dict:
    try:
        task, created = review_service.create_review_task_for_record(record_id, **payload.model_dump())
    except review_service.ReviewRecordNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except review_service.ReviewConflictError as exc:
        return error_response(str(exc), status_code=409)
    except review_service.ReviewValidationError as exc:
        return error_response(str(exc), status_code=422)
    return success_response({"task": task, "created": created}, "复核任务已创建。" if created else "复核任务已存在，返回原任务。")


@router.get("")
def list_reviews(status: str = "", priority: str = "", record_id: str = "", limit: int = 50, offset: int = 0) -> dict:
    try:
        result = review_service.list_review_tasks(status=status or None, priority=priority or None, record_id=record_id or None, limit=limit, offset=offset)
    except (review_service.ReviewValidationError, ValueError) as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, "复核任务列表。")


@router.get("/{review_id}/events")
def list_events(review_id: str) -> dict:
    try:
        events = review_service.list_review_events(review_id)
    except review_service.ReviewNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    return success_response(events, "复核审计事件。")


@router.get("/{review_id}")
def get_review(review_id: str) -> dict:
    try:
        detail = review_service.get_review_detail(review_id)
    except review_service.ReviewNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except review_service.ReviewValidationError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(detail, "复核任务详情。")


@router.post("/{review_id}/start")
def start_review(review_id: str, payload: ReviewActionRequest) -> dict:
    return _action(lambda: review_service.start_review_task(review_id, **payload.model_dump()), "复核任务已开始。")


@router.post("/{review_id}/complete")
def complete_review(review_id: str, payload: CompleteReviewTaskRequest) -> dict:
    return _action(lambda: review_service.complete_review_task(review_id, **payload.model_dump()), "复核任务已完成。")


@router.post("/{review_id}/cancel")
def cancel_review(review_id: str, payload: CancelReviewTaskRequest) -> dict:
    return _action(lambda: review_service.cancel_review_task(review_id, **payload.model_dump()), "复核任务已取消。")


def _action(operation, message: str) -> dict:
    try:
        task = operation()
    except review_service.ReviewNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except review_service.ReviewConflictError as exc:
        return error_response(str(exc), status_code=409)
    except review_service.ReviewValidationError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(task, message)
