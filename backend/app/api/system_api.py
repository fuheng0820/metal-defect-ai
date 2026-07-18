"""System, dashboard, and knowledge-base APIs."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import APIRouter

from backend.app.services import anomaly_service, image_quality_runtime, record_service
from backend.app.training import control_plane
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
    weights_configured = bool(detector_status.get("yolo_available")) and bool(
        segmenter_status.get("implementation_ready")
    )
    return success_response(
        {
            "status": status,
            "model_weights_status": "模型权重已配置" if weights_configured else "模型权重未配置",
            "model_weights_configured": weights_configured,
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
            "patchcore": anomaly_service.runtime_health(),
            "image_quality_v1": image_quality_runtime.runtime_health(),
            "training_worker": control_plane.health_summary(),
        },
        "系统健康状态。",
    )


@router.get("/demo-status")
def demo_status() -> dict:
    """Expose read-only local demo state; lifecycle changes stay in the startup script."""
    from scripts.demo_session import status

    state = status()
    assets = state.get("assets") or {}
    public_state = {
        "session_id": state.get("session_id"),
        "status": state.get("status"),
        "started_at": state.get("started_at"),
        "ended_at": state.get("ended_at"),
        "created_counts": state.get("created_counts") or {},
        "demo_images": {key: Path(str(value)).name if value else None for key, value in assets.items()},
        "boundary": state.get("boundary"),
        "cleanup_completed": state.get("status") == "cleaned",
    }
    return success_response(public_state, "比赛演示会话状态。")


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
            "auth_enabled": bool(os.getenv("MATERIALINSPECT_PREVIEW_PASSWORD", "")),
            "pdf_export_enabled": False,
            "video_detection_enabled": False,
            "realtime_camera_enabled": False,
        },
        "系统设置占位。",
    )
