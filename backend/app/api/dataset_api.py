"""Dataset management API."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.services import record_service
from scripts.check_yolo_dataset import DEFAULT_DATASET_DIR, DEFAULT_REPORT_PATH, check_dataset
from backend.app.utils.response import success_response


router = APIRouter(prefix="/api/datasets", tags=["datasets"])


@router.get("")
def list_datasets() -> dict:
    return success_response(record_service.list_datasets(), "数据集列表。")


@router.get("/yolo/status")
def yolo_dataset_status() -> dict:
    report = check_dataset(DEFAULT_DATASET_DIR, DEFAULT_REPORT_PATH)
    return success_response(report, "YOLO 数据集状态。")


@router.post("")
def create_dataset(payload: dict) -> dict:
    return success_response(record_service.create_dataset(payload), "数据集已创建。")
