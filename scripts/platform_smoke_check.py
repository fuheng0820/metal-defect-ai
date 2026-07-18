"""FastAPI platform smoke checks that do not train or download models."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _assert_response(response: Any, expected_status: int, label: str) -> list[str]:
    if response.status_code != expected_status:
        return [f"{label}: expected HTTP {expected_status}, got {response.status_code}"]
    try:
        payload = response.json()
    except ValueError:
        return [f"{label}: response is not JSON"]
    if payload.get("success") is not (expected_status < 400):
        return [f"{label}: response success flag does not match HTTP status"]
    return []


def main() -> int:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    try:
        from fastapi.testclient import TestClient
        from backend.app.main import create_app
    except ImportError as exc:
        print(f"[FAILED] Platform dependencies are missing: {exc}")
        return 1

    issues: list[str] = []
    with TestClient(create_app()) as client:
        health = client.get("/api/system/health")
        issues.extend(_assert_response(health, 200, "system health"))

        demo_status = client.get("/api/system/demo-status")
        issues.extend(_assert_response(demo_status, 200, "demo status"))

        models = client.get("/api/models")
        issues.extend(_assert_response(models, 200, "model registry"))
        if models.status_code == 200:
            model_rows = models.json().get("data") or []
            active_rows = [row for row in model_rows if row.get("is_active")]
            if len(active_rows) != 1:
                issues.append(f"model registry: expected one active model, got {len(active_rows)}")

        datasets = client.get("/api/datasets")
        issues.extend(_assert_response(datasets, 200, "dataset registry"))

        invalid_upload = client.post(
            "/api/upload/image",
            files={"file": ("not_an_image.txt", b"not an image", "text/plain")},
        )
        issues.extend(_assert_response(invalid_upload, 422, "invalid image upload"))

        missing_report = client.get("/api/reports/DOES_NOT_EXIST/html")
        issues.extend(_assert_response(missing_report, 404, "missing report"))

        pdf_placeholder = client.post("/api/reports/DOES_NOT_EXIST/pdf")
        issues.extend(_assert_response(pdf_placeholder, 501, "pdf placeholder"))

        records_search = client.get("/api/records/search", params={"page": 1, "page_size": 1})
        issues.extend(_assert_response(records_search, 200, "record search"))
        if records_search.status_code == 200:
            record_payload = records_search.json().get("data") or {}
            for key in ("items", "total", "page", "page_size"):
                if key not in record_payload:
                    issues.append(f"record search: missing data.{key}")
            for item in record_payload.get("items") or []:
                if item.get("record_status") == "legacy":
                    issues.append("record search: default query returned a legacy record")

        archive_preview = client.post("/api/records/archive-legacy", json={"dry_run": True})
        issues.extend(_assert_response(archive_preview, 200, "legacy archive dry-run"))

        invalid_batch = client.get("/api/records/batches/not-a-batch")
        issues.extend(_assert_response(invalid_batch, 422, "invalid batch id guard"))

        hard_cases = client.get("/api/records/hard-cases", params={"limit": 1})
        issues.extend(_assert_response(hard_cases, 200, "hard cases list"))

        invalid_hard_case = client.post(
            "/api/records/hard-cases",
            json={"record_id": "REC_INVALID", "case_type": "not_a_case"},
        )
        issues.extend(_assert_response(invalid_hard_case, 422, "invalid hard case guard"))

        empty_delete = client.post("/api/records/delete", json={"record_ids": []})
        issues.extend(_assert_response(empty_delete, 422, "empty record delete guard"))

        unconfirmed_purge = client.post(
            "/api/records/purge",
            json={"filters": {}, "expected_count": 0, "confirm": False},
        )
        issues.extend(_assert_response(unconfirmed_purge, 422, "unconfirmed purge guard"))

        for private_path in [
            "/storage/materialinspect.sqlite3",
            "/storage/models/gc10_yolov8n_best.pt",
            "/storage/datasets/yolo_defect/data.yaml",
            "/runtime/history/inspection_history.jsonl",
        ]:
            response = client.get(private_path)
            issues.extend(_assert_response(response, 404, f"private storage boundary {private_path}"))

    if issues:
        for issue in issues:
            print(f"[FAILED] {issue}")
        return 1

    print("[OK] FastAPI platform smoke checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
