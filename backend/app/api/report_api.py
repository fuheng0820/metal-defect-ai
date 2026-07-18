"""Report API."""

from __future__ import annotations

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse

from backend.app.services import record_service, report_service
from backend.app.utils.response import error_response, success_response


router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.get("")
def list_reports(include_legacy: bool = False) -> dict:
    return success_response(record_service.list_reports(include_legacy=include_legacy), "报告列表。")


@router.get("/{record_id}")
def get_report(record_id: str) -> dict:
    record = record_service.get_record(record_id)
    if not record:
        return error_response("报告对应的识别记录不存在。", status_code=404)
    return success_response(
        {
            "record_id": record_id,
            "report_url": record.get("report_url"),
            "record": record,
            "pdf_export_ready": False,
        },
        "报告入口。",
    )


@router.get("/{record_id}/html", response_model=None)
def get_report_html(record_id: str) -> Response:
    html = report_service.read_report_html(record_id)
    if html is None:
        return error_response("报告不存在。", status_code=404)
    return Response(content=html, media_type="text/html; charset=utf-8")


@router.post("/{record_id}/pdf")
def export_report_pdf(record_id: str) -> dict:
    return error_response(
        "PDF 导出尚未启用。当前环境未安装 PDF 渲染依赖，HTML 报告仍是正式追溯报告。",
        {"record_id": record_id, "status": "planned"},
        status_code=501,
    )
