"""Report generation service."""

from __future__ import annotations

from pathlib import Path
import logging
from typing import Any

from ai_engine.report.html_report import generate_report_html
from backend.app.schemas.inspection_result import InspectionResultV1
from backend.app.services import record_service
from backend.app.services.report_adapter import build_minimal_fallback_view, build_report_view_model
from backend.app.services.result_normalizer import normalize_legacy_result
from backend.app.utils.paths import PROJECT_ROOT, REPORTS_DIR, path_to_url


LOGGER = logging.getLogger(__name__)


def report_url_for_record(record_id: str) -> str:
    return path_to_url(REPORTS_DIR / record_id / "inspection_report.html")


def generate_html_report_from_result(result: InspectionResultV1) -> dict[str, str]:
    """Generate one stable HTML artifact from the versioned domain result."""
    view = build_report_view_model(result)
    return _write_report(result.record_id or "unknown", generate_report_html(view))


def generate_html_report_from_legacy(
    raw: dict[str, Any], record_metadata: dict[str, Any]
) -> dict[str, str]:
    """Compatibility entry for historical data; template still receives only a ViewModel."""
    record_id = str(record_metadata.get("record_id") or raw.get("record_id") or "unknown")
    image_name = str(record_metadata.get("image_name") or raw.get("image_name") or "unknown")
    try:
        result = normalize_legacy_result(raw, record_metadata)
        return generate_html_report_from_result(result)
    except Exception:  # noqa: BLE001 - preserve a minimal report without inventing fields
        LOGGER.warning("V1 report normalization failed record_id=%s; using minimal report view", record_id, exc_info=True)
        view = build_minimal_fallback_view(raw, record_id, image_name)
        return _write_report(record_id, generate_report_html(view))


def _write_report(record_id: str, report_html: str) -> dict[str, str]:
    report_dir = REPORTS_DIR / record_id
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "inspection_report.html"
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
