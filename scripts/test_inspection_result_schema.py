"""Lightweight compatibility checks for InspectionResultV1 without inference."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas.inspection_result import BoundingBoxXYXY, InspectionResultV1  # noqa: E402
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def load_real_record() -> tuple[dict, dict]:
    connection = sqlite3.connect(PROJECT_ROOT / "storage" / "materialinspect.sqlite3")
    connection.row_factory = sqlite3.Row
    row = connection.execute(
        """SELECT record_id, batch_id, image_id, image_name, mode, created_at, result_json
           FROM inference_records WHERE is_mock = 0 ORDER BY created_at DESC LIMIT 1"""
    ).fetchone()
    connection.close()
    if row is None:
        raise AssertionError("no real SQLite inference record is available")
    data = dict(row)
    return json.loads(data.pop("result_json")), data


def main() -> int:
    raw, metadata = load_real_record()
    normalized = normalize_inspection_result(raw, metadata)
    check(normalized.schema_version == "1.0", "real result uses schema version 1.0")
    check(normalized.record_id == metadata["record_id"], "SQLite metadata is merged safely")
    check(normalized.model_runs.detection.executed, "real detection is marked executed")
    check(normalized.anomaly.anomaly_score is None, "disabled PatchCore has no fabricated score")
    check(normalized.artifacts.anomaly_heatmap is None, "mask visualization is not an anomaly heatmap")
    check(normalized.quantification.measurement_basis in {"pixel", "normalized", "unknown"}, "measurement basis has no physical unit")
    check("legacy_context" in normalized.extensions, "recognized but unmapped execution context is preserved")
    if normalized.defects and raw["defects"][0].get("quantification_bbox") is not None:
        check("quantification_bbox" in normalized.defects[0].geometry.extensions, "legacy quantification bbox is preserved")

    no_segmentation = dict(raw)
    no_segmentation.update({"mask_image_url": None, "segmenter_used": "Unavailable", "heatmap_image_url": None})
    no_seg = normalize_inspection_result(no_segmentation, metadata)
    check(not no_seg.model_runs.segmentation.executed, "missing segmentation remains not executed")

    legacy = {**raw, "future_legacy_field": {"keep": True}}
    legacy_result = normalize_inspection_result(legacy, metadata)
    check(legacy_result.extensions["future_legacy_field"] == {"keep": True}, "unknown legacy field is preserved")

    invalid = {**raw, "defects": [{"defect_id": "bad", "defect_class": "x", "bbox": [2, 2, 1, 1], "risk_score": float("nan"), "area_ratio": -1}]}
    cleaned = normalize_inspection_result(invalid, metadata)
    check(cleaned.defects[0].bbox_xyxy is None, "invalid bbox is rejected safely")
    check(cleaned.defects[0].risk.score is None, "NaN risk score is removed")
    check(cleaned.defects[0].geometry.area_ratio is None, "negative geometry is removed")
    try:
        BoundingBoxXYXY(coordinates=(2, 2, 1, 1))
    except ValidationError:
        print("[OK] direct bbox schema validation rejects invalid xyxy")
    else:
        raise AssertionError("direct bbox schema validation accepted invalid xyxy")

    dumped = inspection_result_to_dict(normalized)
    reloaded = InspectionResultV1.model_validate_json(json.dumps(dumped, ensure_ascii=False))
    check(reloaded == normalized, "JSON serialization round-trip is stable")
    print("INSPECTION RESULT SCHEMA CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
