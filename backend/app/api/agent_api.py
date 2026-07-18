"""Evidence-constrained read-only AI analysis API."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.ai.agent import service
from backend.app.schemas.agent_request import AgentAnalyzeRequest, AgentAnswerApiResponse
from backend.app.services import agent_context_service
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/agent", tags=["agent"])


@router.post("/analyze", response_model=AgentAnswerApiResponse)
async def analyze(payload: AgentAnalyzeRequest) -> dict:
    try:
        answer = await service.analyze(payload)
    except agent_context_service.AgentContextNotFoundError as exc:
        return error_response(str(exc), status_code=404)
    except (agent_context_service.AgentContextSelectionError, agent_context_service.AgentContextError) as exc:
        return error_response(str(exc), status_code=422)
    except service.AgentAnalysisUnavailable:
        return error_response("只读 AI 分析服务当前不可用。", status_code=503)
    except RuntimeError:
        return error_response("只读 AI 分析配置当前不可用。", status_code=503)
    return success_response(answer.model_dump(mode="json"), "只读 AI 分析已完成。")


@router.get("/capabilities")
def capabilities() -> dict:
    return success_response(service.capabilities(), "只读 AI 分析能力边界。")


@router.get("/status")
def status() -> dict:
    try:
        data = service.provider_status()
    except RuntimeError:
        return error_response("只读 AI 分析配置当前不可用。", status_code=503)
    return success_response(data, "只读 AI 分析服务状态。")
