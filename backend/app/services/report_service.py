"""Report generation service."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_engine.report.html_report import generate_report_html
from backend.app.services import record_service
from backend.app.utils.paths import PROJECT_ROOT, REPORTS_DIR, path_to_url


def generate_html_report(
    record_id: str,
    image_name: str,
    model_name: str,
    detector_used: str,
    segmenter_used: str,
    anomaly_detector_used: str | None,
    yolo_available: bool,
    deeplabv3plus_available: bool,
    patchcore_available: bool,
    fallback_used: bool,
    anomaly_used: bool,
    anomaly_score: Any,
    anomaly_level: Any,
    quantification_status: str,
    model_info: dict[str, Any],
    image_url: str,
    result_image_url: str,
    mask_image_url: str,
    heatmap_image_url: str,
    quality: dict[str, Any],
    defects: list[dict[str, Any]],
    is_mock: bool,
    engine_message: str,
) -> dict[str, str]:
    report_dir = REPORTS_DIR / record_id
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "inspection_report.html"
    report_html = generate_report_html(
        record_id=record_id,
        image_name=image_name,
        model_name=model_name,
        detector_used=detector_used,
        segmenter_used=segmenter_used,
        anomaly_detector_used=anomaly_detector_used,
        yolo_available=yolo_available,
        deeplabv3plus_available=deeplabv3plus_available,
        patchcore_available=patchcore_available,
        fallback_used=fallback_used,
        anomaly_used=anomaly_used,
        anomaly_score=anomaly_score,
        anomaly_level=anomaly_level,
        quantification_status=quantification_status,
        model_info=model_info,
        image_url=image_url,
        result_image_url=result_image_url,
        mask_image_url=mask_image_url,
        heatmap_image_url=heatmap_image_url,
        quality=quality,
        defects=defects,
        is_mock=is_mock,
        engine_message=engine_message,
    )
    report_path.write_text(report_html, encoding="utf-8")
    report_url = path_to_url(report_path)
    record_service.save_report_record(record_id, str(report_path), report_url)
    return {"report_path": str(report_path), "report_url": report_url}


def read_report_html(record_id: str) -> str | None:
    report = record_service.get_record(record_id)
    if not report or not report.get("report_url"):
        return None
    path = (PROJECT_ROOT / str(report["report_url"]).lstrip("/")).resolve()
    try:
        path.relative_to(REPORTS_DIR.resolve())
    except ValueError:
        return None
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")
