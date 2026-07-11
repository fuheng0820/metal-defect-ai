"""System, dashboard, and knowledge-base APIs."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services import record_service
from backend.app.utils.response import success_response
from ai_engine.detection.yolo_detector import get_yolo_status
from src.services.segmentation_service import get_segmentation_model_status


router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/health")
def health() -> dict:
    active_model = record_service.get_active_model()
    detector_status = get_yolo_status(str(active_model.get("id")) if active_model else None)
    segmenter_status = get_segmentation_model_status()
    status = "ok" if detector_status.get("yolo_available") else "degraded"
    return success_response(
        {
            "status": status,
            "database": "available",
            "active_detector": {
                "id": active_model.get("id") if active_model else None,
                "name": active_model.get("name") if active_model else None,
                "available": bool(detector_status.get("yolo_available")),
                "reason": detector_status.get("reason"),
            },
            "fallback_segmenter": {
                "name": segmenter_status.get("model_name"),
                "available": bool(segmenter_status.get("implementation_ready")),
                "reason": segmenter_status.get("reason"),
            },
        },
        "系统健康状态。",
    )


@router.get("/dashboard")
def dashboard() -> dict:
    return success_response(record_service.dashboard_summary(), "Dashboard 汇总。")


@router.get("/knowledge-base")
def knowledge_base() -> dict:
    return success_response(record_service.load_knowledge_base(), "知识库配置。")


@router.get("/users")
def users() -> dict:
    return success_response(record_service.list_users(), "用户列表。")


@router.get("/logs")
def logs(limit: int = 50) -> dict:
    return success_response(record_service.list_operation_logs(limit=limit), "操作日志。")


@router.get("/settings")
def settings() -> dict:
    return success_response(
        {
            "auth_enabled": False,
            "pdf_export_enabled": False,
            "video_detection_enabled": False,
            "realtime_camera_enabled": False,
        },
        "系统设置占位。",
    )
