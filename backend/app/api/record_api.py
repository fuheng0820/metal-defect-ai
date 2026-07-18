"""Inference record API."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.schemas.response import InspectionResultApiResponse
from backend.app.services import record_service
from backend.app.services.result_normalizer import inspection_result_to_public_dict
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/records", tags=["records"])


@router.get("")
def list_records(limit: int = 100, include_legacy: bool = False) -> dict:
    return success_response(record_service.list_records(limit=limit, include_legacy=include_legacy), "识别记录列表。")


@router.get("/search")
def search_records(
    keyword: str = "",
    risk_level: str = "",
    model_id: str = "",
    date_from: str = "",
    date_to: str = "",
    page: int = 1,
    page_size: int = 20,
    include_legacy: bool = False,
) -> dict:
    try:
        result = record_service.search_records(
            keyword=keyword,
            risk_level=risk_level,
            model_id=model_id,
            date_from=date_from,
            date_to=date_to,
            page=page,
            page_size=page_size,
            include_legacy=include_legacy,
        )
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, "识别记录查询完成。")


@router.post("/archive-legacy")
def archive_legacy_records(payload: dict | None = None) -> dict:
    payload = payload or {}
    result = record_service.archive_legacy_records(dry_run=bool(payload.get("dry_run")))
    return success_response(result, "历史记录归档完成。")


@router.get("/batches/{batch_id}")
def get_batch(batch_id: str, include_legacy: bool = False) -> dict:
    try:
        batch = record_service.get_batch(batch_id, include_legacy=include_legacy)
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    if not batch:
        return error_response("批次记录不存在。", status_code=404)
    return success_response(batch, "批次详情。")


@router.post("/batches/{batch_id}/export")
def export_batch(batch_id: str, payload: dict | None = None) -> dict:
    payload = payload or {}
    try:
        result = record_service.export_batch_summary(batch_id, include_legacy=bool(payload.get("include_legacy")))
    except ValueError as exc:
        return error_response(str(exc), status_code=404)
    return success_response(result, "批次汇总已生成。")


@router.get("/hard-cases")
def list_hard_cases(case_type: str = "", limit: int = 100) -> dict:
    try:
        result = record_service.list_hard_cases(case_type=case_type or None, limit=limit)
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, "hard cases 列表。")


@router.post("/hard-cases")
def mark_hard_case(payload: dict) -> dict:
    try:
        result = record_service.mark_hard_case(
            record_id=str(payload.get("record_id") or ""),
            case_type=str(payload.get("case_type") or ""),
            note=str(payload.get("note") or ""),
            corrected_class=str(payload.get("corrected_class") or ""),
        )
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    return success_response(result, "hard case 已回流。")


@router.post("/delete")
def delete_records(payload: dict) -> dict:
    try:
        result = record_service.delete_records(payload.get("record_ids") or [])
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    message = "识别记录已永久删除。" if not result["failed_records"] else "部分识别记录未能删除。"
    return success_response(result, message)


@router.post("/purge")
def purge_records(payload: dict) -> dict:
    if payload.get("confirm") is not True:
        return error_response("请确认永久删除当前筛选结果。", status_code=422)
    filters = payload.get("filters")
    if not isinstance(filters, dict):
        return error_response("筛选条件格式不合法。", status_code=422)
    try:
        result = record_service.purge_records(filters, int(payload.get("expected_count", -1)))
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    message = "筛选结果已永久删除。" if not result["failed_records"] else "部分筛选结果未能删除。"
    return success_response(result, message)


@router.delete("/{record_id}")
def delete_record(record_id: str) -> dict:
    try:
        result = record_service.delete_records([record_id])
    except ValueError as exc:
        return error_response(str(exc), status_code=422)
    if result["missing_record_ids"]:
        return error_response("识别记录不存在。", status_code=404)
    if result["failed_records"]:
        return error_response("识别产物删除失败，数据库记录未移除。", result, status_code=409)
    return success_response(result, "识别记录已永久删除。")


@router.get("/{record_id}/inspection-result", response_model=InspectionResultApiResponse)
def get_inspection_result(record_id: str) -> dict:
    try:
        result = record_service.get_inspection_result_v1(record_id)
    except record_service.InspectionResultReadError as exc:
        return error_response(str(exc), status_code=422)
    if result is None:
        return error_response("识别记录不存在。", status_code=404)
    return success_response(inspection_result_to_public_dict(result), "版本化检测结果。")


@router.get("/{record_id}")
def get_record(record_id: str) -> dict:
    record = record_service.get_record(record_id)
    if not record:
        return error_response("识别记录不存在。", status_code=404)
    return success_response(record, "识别记录详情。")
