"""Test V1 dual storage/read compatibility using an isolated SQLite database."""

from __future__ import annotations

import json
import gc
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
from backend.app.services import record_service  # noqa: E402
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def old_schema(path: Path) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            """CREATE TABLE inference_records (
                record_id TEXT PRIMARY KEY, batch_id TEXT, image_id TEXT, image_name TEXT,
                defect_type TEXT, risk_level TEXT, model_id TEXT, model_name TEXT, mode TEXT,
                is_mock INTEGER DEFAULT 0, result_json TEXT, image_url TEXT, result_image_url TEXT,
                mask_image_url TEXT, heatmap_image_url TEXT, report_url TEXT,
                record_status TEXT DEFAULT 'active', legacy_reason TEXT, archived_at TEXT, created_at TEXT
            )"""
        )
        connection.commit()
    finally:
        connection.close()


def table_columns(path: Path, table: str) -> set[str]:
    connection = sqlite3.connect(path)
    try:
        return {item[1] for item in connection.execute(f"PRAGMA table_info({table})").fetchall()}
    finally:
        connection.close()


def raw_result(record_id: str) -> dict:
    return {
        "record_id": record_id,
        "mode": "fast",
        "image_url": f"/storage/uploads/{record_id}/original.png",
        "result_image_url": f"/storage/outputs/{record_id}/result_overlay.png",
        "mask_image_url": f"/storage/outputs/{record_id}/mask.png",
        "heatmap_image_url": f"/storage/outputs/{record_id}/heatmap.png",
        "report_url": f"/storage/reports/{record_id}/inspection_report.html",
        "model": {"id": "gc10_yolov8n_baseline", "name": "GC10 YOLOv8n Baseline", "version": "1", "weights_path": str(PROJECT_ROOT / "storage/models/gc10_yolov8n_best.pt")},
        "model_info": {"detector": "GC10 YOLOv8n Baseline", "detector_id": "gc10_yolov8n_baseline", "segmenter": "UNetFallback", "segmenter_id": "unet"},
        "detector_used": "GC10 YOLOv8n Baseline", "segmenter_used": "UNetFallback",
        "yolo_available": True, "patchcore_available": False, "anomaly_used": False,
        "anomaly_score": None, "quality": {"width": 512, "height": 256, "brightness": 100, "contrast": 30, "sharpness": 50, "quality_level": "good"},
        "defects": [{"defect_id": "D001", "defect_class": "crease", "confidence": 0.8, "bbox": [1, 2, 30, 40], "defect_count": 3, "max_area_px": 120, "area_ratio": 0.02, "length_px": 39, "risk_score": 0.5, "risk_level": "medium", "source": "GC10 YOLOv8n Baseline"}],
    }


def row(record_id: str, raw: dict, v1: dict | None) -> dict:
    return {
        "record_id": record_id, "batch_id": None, "image_id": f"IMG_{record_id[-6:]}", "image_name": "sample.png",
        "defect_type": "crease", "risk_level": "medium", "model_id": "gc10_yolov8n_baseline",
        "model_name": "GC10 YOLOv8n Baseline", "mode": "fast", "is_mock": False, "result": raw,
        "schema_version": "1.0" if v1 is not None else None, "result_v1": v1,
        "image_url": raw["image_url"], "result_image_url": raw["result_image_url"],
        "mask_image_url": raw["mask_image_url"], "heatmap_image_url": raw["heatmap_image_url"],
        "report_url": raw["report_url"], "created_at": "2026-07-12T12:00:00",
    }


def main() -> int:
    original_path = database.DATABASE_PATH
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "compat.sqlite3"
            old_schema(db_path)
            database.DATABASE_PATH = db_path
            database.initialize_database()
            database.initialize_database()
            columns = table_columns(db_path, "inference_records")
            check({"schema_version", "result_v1_json"}.issubset(columns), "old database migration adds V1 columns idempotently")

            record_id = "REC_TEST_DUALWRITE"
            raw = raw_result(record_id)
            normalized = normalize_inspection_result(raw, {"image_id": "IMG_TEST", "image_name": "sample.png", "created_at": "2026-07-12T12:00:00"})
            record_service.save_inference_record(row(record_id, raw, inspection_result_to_dict(normalized)))
            stored = database.fetch_one("SELECT * FROM inference_records WHERE record_id = ?", (record_id,))
            check(stored["schema_version"] == "1.0", "new record stores schema version 1.0")
            check(json.loads(stored["result_json"]) == raw, "legacy result_json is unchanged")
            check(json.loads(stored["result_v1_json"])["record_id"] == record_id, "V1 and legacy use the same record id")
            stored_v1 = record_service.get_inspection_result_v1(record_id)
            check(stored_v1 is not None and stored_v1.schema_version == "1.0", "valid stored V1 is read directly")

            legacy_id = "REC_TEST_LEGACYONLY"
            legacy_raw = raw_result(legacy_id)
            record_service.save_inference_record(row(legacy_id, legacy_raw, None))
            legacy_v1 = record_service.get_inspection_result_v1(legacy_id)
            check(legacy_v1 is not None and legacy_v1.record_id == legacy_id, "legacy-only record normalizes at read time")

            database.execute("UPDATE inference_records SET result_v1_json = ? WHERE record_id = ?", ("{broken", record_id))
            fallback = record_service.get_inspection_result_v1(record_id)
            check(fallback is not None and fallback.record_id == record_id, "corrupt stored V1 falls back to legacy")
            check(fallback.quantification.defect_count == len(raw["defects"]), "image defect_count equals defect instance count")
            check(fallback.defects[0].geometry.connected_component_count == 3, "legacy defect_count maps to connected component count")
            check(fallback.defects[0].geometry.largest_component_area_px == 120, "max_area_px maps to largest component area")
            check(fallback.quantification.total_defect_area_px is None, "max_area_px is not treated as total area")
            check(fallback.artifacts.anomaly_heatmap is None and fallback.artifacts.visualization_heatmap is not None, "visualization and anomaly heatmaps remain distinct")
            check(not fallback.anomaly.executed and fallback.anomaly.anomaly_score is None, "unexecuted PatchCore remains empty")

            with TestClient(create_app()) as client:
                response = client.get(f"/api/records/{record_id}/inspection-result")
                check(response.status_code == 200, "V1 endpoint reads a stored/corrupt-fallback record")
                payload = response.json()["data"]
                check(payload["model_runs"]["detection"]["weights_path"] is None, "public V1 response hides weights path")
                check(str(PROJECT_ROOT) not in response.text, "public V1 response contains no project absolute path")
                legacy_response = client.get(f"/api/records/{legacy_id}/inspection-result")
                check(legacy_response.status_code == 200, "V1 endpoint reads a legacy-only record")
                missing_response = client.get("/api/records/REC_DOES_NOT_EXIST/inspection-result")
                check(missing_response.status_code == 404, "V1 endpoint returns 404 for a missing record")
                old_response = client.get(f"/api/records/{record_id}").json()["data"]
                check("schema_version" not in old_response and "result_v1_json" not in old_response, "old record endpoint shape excludes V1 storage columns")
                openapi = client.get("/openapi.json").json()
                schema = openapi["paths"]["/api/records/{record_id}/inspection-result"]["get"]["responses"]["200"]
                check("InspectionResultApiResponse" in json.dumps(schema), "OpenAPI declares the V1 response model")

            fresh_path = Path(temp_dir) / "fresh.sqlite3"
            database.DATABASE_PATH = fresh_path
            database.initialize_database()
            fresh_columns = table_columns(fresh_path, "inference_records")
            check({"schema_version", "result_v1_json"}.issubset(fresh_columns), "new database includes V1 columns")
            # sqlite3 connection context managers commit but do not close; collect
            # initialize_database's released local connections before Windows cleanup.
            gc.collect()
    finally:
        database.DATABASE_PATH = original_path
    print("INSPECTION RESULT DUAL STORAGE CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
