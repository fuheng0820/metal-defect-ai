"""Lightweight integration checks for confidence persistence and historical reads."""

from __future__ import annotations

import gc
import json
import tempfile
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from backend.app.database import sqlite as database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services import inference_service, record_service  # noqa: E402
from backend.app.services.confidence_service import (  # noqa: E402
    attach_confidence_assessment,
    confidence_config_digest,
    load_confidence_config,
)
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def raw_result(record_id: str, confidence: float = 0.8) -> dict:
    return {
        "record_id": record_id, "mode": "fast", "image_url": "/storage/uploads/x/original.png",
        "result_image_url": "/storage/outputs/x/result.png", "mask_image_url": "/storage/outputs/x/mask.png",
        "heatmap_image_url": "/storage/outputs/x/visualization.png", "report_url": "/storage/reports/x/report.html",
        "model": {"id": "detector", "name": "Detector", "version": "1", "weights_path": "C:\\private\\weights.pt"},
        "model_info": {"detector": "Detector", "detector_id": "detector", "segmenter": "UNet", "segmenter_id": "unet"},
        "detector_used": "Detector", "segmenter_used": "UNet", "yolo_available": True,
        "patchcore_available": False, "anomaly_used": False,
        "quality": {"status": "pass", "gate_decision": "allow", "score": 90, "evaluated": True},
        "defects": [{"defect_id": "D1", "defect_class": "crease", "confidence": confidence,
                     "bbox": [1, 2, 20, 30], "risk_score": 0.4, "risk_level": "medium"}],
    }


def row(record_id: str, raw: dict, v1: dict | None) -> dict:
    return {
        "record_id": record_id, "batch_id": None, "image_id": f"IMG_{record_id[-4:]}", "image_name": "sample.png",
        "defect_type": "crease", "risk_level": "medium", "model_id": "detector", "model_name": "Detector",
        "mode": "fast", "is_mock": False, "result": raw, "schema_version": "1.0" if v1 else None,
        "result_v1": v1, "image_url": raw["image_url"], "result_image_url": raw["result_image_url"],
        "mask_image_url": raw["mask_image_url"], "heatmap_image_url": raw["heatmap_image_url"],
        "report_url": raw["report_url"], "created_at": "2026-07-12T12:00:00",
    }


def main() -> int:
    cfg = load_confidence_config()
    check(confidence_config_digest(cfg) == confidence_config_digest(dict(cfg)), "effective configuration digest is stable")
    base = normalize_inspection_result(raw_result("REC_CONF_BASE"))
    persisted = attach_confidence_assessment(base, assessment_source="persisted")
    check(persisted.confidence is not None and persisted.confidence.assessment_source == "persisted", "new V1 receives a persisted confidence snapshot")
    check(bool(persisted.confidence.assessed_at and persisted.confidence.config_version and persisted.confidence.config_digest), "snapshot contains audit metadata")
    check(not persisted.review.required, "allow/allow_with_warning does not force review")

    severe = base.model_copy(deep=True)
    severe.defects[0].confidence = 0.2
    severe.review.required, severe.review.priority, severe.review.reasons = True, "urgent", ["risk_requires_review"]
    reviewed = attach_confidence_assessment(severe, assessment_source="persisted")
    check(reviewed.review.required and reviewed.review.priority == "urgent", "review merges with existing higher priority")
    check(reviewed.review.reasons[0] == "risk_requires_review" and len(reviewed.review.reasons) == len(set(reviewed.review.reasons)), "review reasons merge, deduplicate and remain stable")

    blocked_base = base.model_copy(deep=True)
    blocked_base.model_runs.detection.status = "failed"
    blocked = attach_confidence_assessment(blocked_base, assessment_source="persisted")
    blocked_json = json.dumps(inspection_result_to_dict(blocked), ensure_ascii=False)
    check(blocked.confidence.decision == "block" and "CONFIDENCE_AUTOMATION_BLOCKED" in blocked.review.reasons, "block marks automatic processing unavailable")
    check("product_nonconforming" not in blocked_json and "产品不合格" not in blocked_json, "block does not assert product nonconformance")

    original_attach = inference_service.attach_confidence_assessment
    try:
        inference_service.attach_confidence_assessment = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("test"))
        degraded = inference_service._attach_persisted_confidence(base, "REC_CONF_FAILURE")
        check(degraded.confidence is None and "CONFIDENCE_ASSESSMENT_FAILED" in degraded.warnings, "assessment failure preserves V1 with an explicit warning")
    finally:
        inference_service.attach_confidence_assessment = original_attach

    original_db = database.DATABASE_PATH
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            database.DATABASE_PATH = Path(temp_dir) / "confidence.sqlite3"
            database.initialize_database()
            persisted_id = "REC_CONF_PERSISTED"
            persisted_raw = raw_result(persisted_id)
            persisted_v1 = attach_confidence_assessment(normalize_inspection_result(persisted_raw), assessment_source="persisted")
            record_service.save_inference_record(row(persisted_id, persisted_raw, inspection_result_to_dict(persisted_v1)))
            before = database.fetch_one("SELECT result_v1_json FROM inference_records WHERE record_id = ?", (persisted_id,))["result_v1_json"]
            loaded = record_service.get_inspection_result_v1(persisted_id)
            after = database.fetch_one("SELECT result_v1_json FROM inference_records WHERE record_id = ?", (persisted_id,))["result_v1_json"]
            check(loaded.confidence.assessment_source == "persisted" and before == after, "persisted confidence is returned without recomputation")

            history_id = "REC_CONF_HISTORY"
            history_raw = raw_result(history_id)
            history_v1 = inspection_result_to_dict(normalize_inspection_result(history_raw))
            record_service.save_inference_record(row(history_id, history_raw, history_v1))
            history_before = database.fetch_one("SELECT result_v1_json FROM inference_records WHERE record_id = ?", (history_id,))["result_v1_json"]
            derived = record_service.get_inspection_result_v1(history_id)
            history_after = database.fetch_one("SELECT result_v1_json FROM inference_records WHERE record_id = ?", (history_id,))["result_v1_json"]
            check(derived.confidence.assessment_source == "runtime_derived" and history_before == history_after, "historical V1 derives confidence without database write-back")

            corrupt = dict(history_v1)
            corrupt["confidence"] = {"broken": True}
            database.execute("UPDATE inference_records SET result_v1_json = ? WHERE record_id = ?", (json.dumps(corrupt), history_id))
            recovered = record_service.get_inspection_result_v1(history_id)
            check(recovered.confidence.assessment_source == "runtime_derived", "corrupt persisted confidence safely derives from preserved V1")

            with TestClient(create_app()) as client:
                response = client.get(f"/api/records/{persisted_id}/inspection-result")
                payload = response.json()["data"]
                check(response.status_code == 200 and payload["confidence"]["assessment_source"] == "persisted", "public V1 API exposes optional confidence")
                check("C:\\private" not in response.text, "public confidence response exposes no internal path")
                old_payload = client.get(f"/api/records/{persisted_id}").json()["data"]
                check("confidence" not in old_payload, "legacy record API response remains unchanged")
            gc.collect()
    finally:
        database.DATABASE_PATH = original_db
    print("CONFIDENCE INTEGRATION V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
