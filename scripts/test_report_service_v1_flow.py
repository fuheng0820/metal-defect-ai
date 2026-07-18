"""Isolated service/API compatibility checks for V1 HTML report generation."""

from __future__ import annotations

import gc
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from backend.app.database import sqlite as database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services import record_service, report_service  # noqa: E402
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_legacy_result  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def source_result() -> dict:
    connection = sqlite3.connect(PROJECT_ROOT / "storage" / "materialinspect.sqlite3")
    raw = connection.execute("SELECT result_json FROM inference_records WHERE is_mock=0 ORDER BY created_at DESC LIMIT 1").fetchone()[0]
    connection.close()
    return json.loads(raw)


def save_record(record_id: str, batch_id: str, raw: dict, v1: dict | None, report_url: str) -> None:
    record_service.save_inference_record({
        "record_id": record_id, "batch_id": batch_id, "image_id": f"IMG_{record_id[-4:]}", "image_name": "sample.png",
        "defect_type": "none", "risk_level": "low", "model_id": "gc10_yolov8n_baseline", "model_name": "GC10",
        "mode": "fast", "is_mock": False, "result": raw, "schema_version": "1.0" if v1 else None, "result_v1": v1,
        "image_url": raw.get("image_url"), "result_image_url": raw.get("result_image_url"),
        "mask_image_url": raw.get("mask_image_url"), "heatmap_image_url": raw.get("heatmap_image_url"),
        "report_url": report_url, "created_at": "2026-07-12T12:00:00",
    })


def main() -> int:
    original_db = database.DATABASE_PATH
    original_report_dir = report_service.REPORTS_DIR
    original_record_report_dir = record_service.REPORTS_DIR
    reports_parent = PROJECT_ROOT / "storage" / "reports"
    try:
        with tempfile.TemporaryDirectory() as temp_root, tempfile.TemporaryDirectory(dir=reports_parent) as report_root:
            database.DATABASE_PATH = Path(temp_root) / "reports.sqlite3"
            report_service.REPORTS_DIR = Path(report_root)
            record_service.REPORTS_DIR = Path(report_root)
            database.initialize_database()
            raw = source_result()
            batch_id = "BATCH_REPORT_TEST"

            v1_id = "REC_REPORT_V1_TEST"
            v1_raw = {**raw, "record_id": v1_id, "batch_id": batch_id}
            metadata = {"record_id": v1_id, "batch_id": batch_id, "image_id": "IMG_V1", "image_name": "sample.png", "created_at": "2026-07-12T12:00:00"}
            v1 = normalize_legacy_result(v1_raw, metadata)
            expected_url = report_service.report_url_for_record(v1_id)
            save_record(v1_id, batch_id, v1_raw, inspection_result_to_dict(v1), expected_url)
            artifact = report_service.generate_html_report_from_result(v1)
            check(artifact["report_url"] == expected_url and Path(artifact["report_path"]).is_file(), "V1 service writes one report at the stable URL")

            legacy_id = "REC_REPORT_LEGACY_TEST"
            legacy_raw = {**raw, "record_id": legacy_id, "batch_id": batch_id}
            legacy_url = report_service.report_url_for_record(legacy_id)
            save_record(legacy_id, batch_id, legacy_raw, None, legacy_url)
            legacy_artifact = report_service.generate_html_report_from_legacy(legacy_raw, {**metadata, "record_id": legacy_id})
            check(legacy_artifact["report_url"] == legacy_url, "legacy-only result generates through the V1 report adapter")

            with TestClient(create_app()) as client:
                response = client.get(f"/api/reports/{v1_id}/html")
                check(response.status_code == 200 and "InspectionResult" not in response.text, "existing HTML report API remains available")
                batch = client.post(f"/api/records/batches/{batch_id}/export", json={})
                check(batch.status_code == 200, "batch report export remains available")
                batch_url = batch.json()["data"]["html_report_url"]
                check(batch_url.startswith("/storage/reports/"), "batch report keeps a public storage URL")
            gc.collect()
    finally:
        database.DATABASE_PATH = original_db
        report_service.REPORTS_DIR = original_report_dir
        record_service.REPORTS_DIR = original_record_report_dir
    print("REPORT SERVICE V1 FLOW CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
