"""Read-only aggregate API for evidence-grounded agent contexts."""

from __future__ import annotations

from fastapi import APIRouter, Query
from pydantic import ValidationError

from backend.app.schemas.response import AgentContextApiResponse
from backend.app.services import agent_context_service as service
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/agent-contexts", tags=["agent-contexts"])


@router.get("/records/{record_id}", response_model=AgentContextApiResponse)
def record_context(
    record_id: str,
    query: str = Query(default="", max_length=4000),
    request_id: str = Query(default="", max_length=128),
    include_system: bool = False,
) -> dict:
    return _read_action(
        lambda: service.build_record_context(
            record_id,
            query=query or None,
            request_id=request_id or None,
            include_system=include_system,
        ),
        "只读检测上下文已装配。",
    )


@router.get("/reviews/{review_id}", response_model=AgentContextApiResponse)
def review_context(
    review_id: str,
    query: str = Query(default="", max_length=4000),
    request_id: str = Query(default="", max_length=128),
    include_system: bool = False,
) -> dict:
    return _read_action(
        lambda: service.build_review_context(
            review_id,
            query=query or None,
            request_id=request_id or None,
            include_system=include_system,
        ),
        "只读复核上下文已装配。",
    )


@router.get("/cases/{case_id}", response_model=AgentContextApiResponse)
def case_context(
    case_id: str,
    query: str = Query(default="", max_length=4000),
    request_id: str = Query(default="", max_length=128),
    include_system: bool = False,
) -> dict:
    return _read_action(
        lambda: service.build_case_context(
            case_id,
            query=query or None,
            request_id=request_id or None,
            include_system=include_system,
        ),
        "只读案例上下文已装配。",
    )


@router.get("/experiments/{run_id}", response_model=AgentContextApiResponse)
def experiment_context(
    run_id: str,
    query: str = Query(default="", max_length=4000),
    request_id: str = Query(default="", max_length=128),
    include_system: bool = False,
) -> dict:
    return _read_action(
        lambda: service.build_experiment_context(
            run_id,
            query=query or None,
            request_id=request_id or None,
            include_system=include_system,
        ),
        "只读 PatchCore 实验上下文已装配。",
    )


@router.get("/system", response_model=AgentContextApiResponse)
def system_context(
    query: str = Query(default="", max_length=4000),
    request_id: str = Query(default="", max_length=128),
    operation_log_limit: int = Query(default=10, ge=0, le=100),
) -> dict:
    return _read_action(
        lambda: service.build_system_context(
            query=query or None,
            request_id=request_id or None,
            operation_log_limit=operation_log_limit,
        ),
        "只读系统上下文已装配。",
    )


@router.get("/combined", response_model=AgentContextApiResponse)
def combined_context(
    record_id: str = Query(default="", max_length=160),
    review_id: str = Query(default="", max_length=160),
    case_id: str = Query(default="", max_length=160),
    experiment_run_id: str = Query(default="", max_length=160),
    query: str = Query(default="汇总所选实体的只读证据。", min_length=1, max_length=4000),
    request_id: str = Query(default="", max_length=128),
    include_system: bool = False,
    operation_log_limit: int = Query(default=0, ge=0, le=100),
) -> dict:
    return _read_action(
        lambda: service.build_combined_context(
            record_id=record_id or None,
            review_id=review_id or None,
            case_id=case_id or None,
            experiment_run_id=experiment_run_id or None,
            query=query,
            request_id=request_id or None,
            include_system=include_system,
            operation_log_limit=operation_log_limit if include_system else 0,
        ),
        "只读聚合上下文已装配。",
    )


def _read_action(operation, message: str) -> dict:
    try:
        context = operation()
    except service.AgentContextNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except (service.AgentContextSelectionError, service.AgentContextError, ValidationError) as exc:
        return error_response(str(exc), status_code=422)
    return success_response(context.model_dump(mode="json"), message)
