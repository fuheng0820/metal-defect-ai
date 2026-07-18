"""Task 10C-1 acceptance: non-blocking V1 dual-write and consumer reads."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.ai.agent.service import build_rule_analysis  # noqa: E402
from backend.app.database import sqlite as database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services import (  # noqa: E402
    agent_context_service,
    image_quality_runtime,
    inference_service,
)
from backend.app.utils.paths import OUTPUTS_DIR, REPORTS_DIR, UPLOADS_DIR  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def encoded(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def fake_detection(image: Image.Image, detector_id: str | None = None) -> dict:
    return {
        "success": True,
        "overlay_image": image.copy(),
        "pred_mask": Image.new("L", image.size, 0),
        "heatmap_image": Image.new("RGB", image.size, 0),
        "defects": [],
        "detector_used": "10C1ControlledDetector",
        "segmenter_used": "10C1ControlledSegmenter",
        "yolo_available": True,
        "deeplabv3plus_available": True,
        "fallback_used": False,
        "model_info": {"detector_id": detector_id, "detector": "10C1ControlledDetector"},
        "quantification_status": "succeeded",
        "is_mock": False,
        "message": "Task 10C-1 controlled orchestration acceptance",
    }


def fake_anomaly(_image: Image.Image, _output_dir: Path) -> dict:
    return {
        "enabled": False,
        "executed": False,
        "status": "disabled",
        "model_id": None,
        "model_name": None,
        "model_version": None,
        "anomaly_score": None,
        "threshold": None,
        "is_anomalous": None,
        "provisional": True,
        "anomaly_heatmap_url": None,
        "duration_ms": 0.0,
        "warnings": [],
        "message": "disabled for controlled acceptance",
    }


def main() -> int:
    rng = np.random.default_rng(1001)
    cases = {
        "pass": Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)),
        "warning": Image.fromarray(rng.integers(0, 25, (128, 128, 3), dtype=np.uint8)),
        "reject": Image.new("RGB", (128, 128), (128, 128, 128)),
    }
    temporary = Path(tempfile.mkdtemp(prefix="image-quality-shadow-v1-"))
    original_db = database.DATABASE_PATH
    original_detection = inference_service.run_current_detection
    original_anomaly = inference_service.anomaly_service.run_anomaly_inference
    original_route = inference_service._route_review_after_persistence
    original_mode = os.environ.get("MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE")
    generated_ids: list[str] = []
    upload_dirs: list[Path] = []
    try:
        database.DATABASE_PATH = temporary / "acceptance.sqlite3"
        database.initialize_database()
        inference_service.run_current_detection = fake_detection
        inference_service.anomaly_service.run_anomaly_inference = fake_anomaly
        inference_service._route_review_after_persistence = lambda *_args, **_kwargs: None

        os.environ["MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE"] = "shadow"
        image_quality_runtime.reset_runtime_state_for_tests()
        mode = image_quality_runtime.gate_mode()
        check(mode.configured == "shadow" and mode.effective == "shadow", "explicit shadow mode remains available")

        for expected, image in cases.items():
            response = inference_service.run_image_inference(
                encoded(image), f"10c1-{expected}.png", content_type="image/png"
            )
            generated_ids.append(response["record_id"])
            check(response["quality_v1"]["status"] == expected, f"controlled {expected} image receives expected V1 status")
            check(not response["quality_shadow"]["inference_blocked"], f"V1 {expected} does not block inference")
            if expected == "reject":
                check(
                    "IMAGE_QUALITY_SHADOW_BLOCK_RECOMMENDED" in response["quality_shadow"]["warning_codes"],
                    "shadow reject emits the required non-blocking warning code",
                )

            row = database.fetch_one(
                "SELECT result_json, result_v1_json, schema_version FROM inference_records WHERE record_id = ?",
                (response["record_id"],),
            )
            legacy = json.loads(row["result_json"])
            v1 = json.loads(row["result_v1_json"])
            check(row["schema_version"] == "1.0" and legacy["record_id"] == v1["record_id"], "legacy and V1 JSON are atomically present on one record")
            check("assessment_version" in legacy["quality"], "legacy quality object remains present and compatible")
            check(v1["quality"]["quality_assessment_v1"]["status"] == expected, "normalized V1 persists the full assessment")

            report_path = REPORTS_DIR / response["record_id"] / "inspection_report.html"
            report_text = report_path.read_text(encoding="utf-8")
            check("图像质量 V1" in report_text and "shadow" in report_text, "HTML report reads V1 with shadow wording")
            context = agent_context_service.build_record_context(response["record_id"])
            v1_refs = [item for item in context.evidence_refs if item.field_path == "$.quality.quality_assessment_v1"]
            check(bool(v1_refs) and "产品" in "".join(v1_refs[0].limitations), "AgentContext exposes V1 evidence and product-boundary limitation")
            claims, _actions = build_rule_analysis(context)
            check(any(item.claim_id == "CLM_RULE_IMAGE_QUALITY_V1" and "shadow" in item.text for item in claims), "rule Agent reads V1 without converting it to a product conclusion")

        check(len(generated_ids) == 3, "exactly three controlled inference records completed")
        reject_row = database.fetch_one(
            "SELECT result_json FROM inference_records WHERE record_id = ?", (generated_ids[-1],)
        )
        check(json.loads(reject_row["result_json"])["quality_v1"]["decision"] == "block_inference", "V1 reject recommendation is retained as evidence despite successful inference")

        def explode(*_args, **_kwargs):
            raise RuntimeError("synthetic evaluator failure")

        failed = image_quality_runtime.evaluate_for_runtime(cases["pass"], profile="inference", evaluator=explode)
        check(failed.assessment.status == "failed" and "IMAGE_QUALITY_EVALUATION_UNAVAILABLE" in failed.warning_codes, "evaluator failure is truthful and fail-open")

        os.environ["MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE"] = "disabled"
        image_quality_runtime.reset_runtime_state_for_tests()
        disabled = image_quality_runtime.evaluate_for_runtime(cases["pass"], profile="inference", evaluator=explode)
        check(disabled.payload is None and disabled.enforcement_mode == "disabled", "disabled mode skips V1 evaluation")

        os.environ["MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE"] = "enforce"
        image_quality_runtime.reset_runtime_state_for_tests()
        reserved = image_quality_runtime.evaluate_for_runtime(cases["reject"], profile="inference")
        check(reserved.enforcement_mode == "enforce" and reserved.inference_blocked, "enforce mode activates only the configured technical policy")

        os.environ["MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE"] = "shadow"
        image_quality_runtime.reset_runtime_state_for_tests()
        with TestClient(create_app()) as client:
            before_api = database.fetch_one("SELECT COUNT(*) AS count FROM inference_records")["count"]
            v1_api = client.post(
                "/api/image-quality/assess/v1",
                files={"file": ("reject.png", encoded(cases["reject"]), "image/png")},
            )
            check(v1_api.status_code == 200 and v1_api.json()["data"]["status"] == "reject", "independent V1 API returns full reject contract without HTTP blocking")
            after_api = database.fetch_one("SELECT COUNT(*) AS count FROM inference_records")["count"]
            check(before_api == after_api, "independent V1 API creates no inference record")
            health = client.get("/api/system/health").json()["data"]["image_quality_v1"]
            check(health["image_quality_gate_mode"] == "shadow" and health["statistics_scope"] == "current_process_only", "health exposes sanitized process-lifetime V1 status")
            openapi = client.get("/openapi.json").json()
            check("/api/image-quality/assess/v1" in openapi["paths"], "OpenAPI exposes the independent V1 route")
            upload = client.post(
                "/api/upload/image",
                files={"file": ("upload.png", encoded(cases["pass"]), "image/png")},
            )
            upload_data = upload.json()["data"]
            upload_dirs.append(UPLOADS_DIR / upload_data["upload_id"])
            check(
                upload.status_code == 200
                and upload_data["quality_v1"]["status"] == "pass"
                and upload_data["quality_shadow"]["inference_blocked"] is False,
                "standalone upload returns decoded-once, non-blocking V1 evidence",
            )

        print("IMAGE QUALITY SHADOW INTEGRATION V1 ACCEPTANCE PASSED")
        return 0
    finally:
        inference_service.run_current_detection = original_detection
        inference_service.anomaly_service.run_anomaly_inference = original_anomaly
        inference_service._route_review_after_persistence = original_route
        database.DATABASE_PATH = original_db
        if original_mode is None:
            os.environ.pop("MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE", None)
        else:
            os.environ["MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE"] = original_mode
        image_quality_runtime.reset_runtime_state_for_tests()
        for record_id in generated_ids:
            shutil.rmtree(OUTPUTS_DIR / record_id, ignore_errors=True)
            shutil.rmtree(UPLOADS_DIR / record_id, ignore_errors=True)
            shutil.rmtree(REPORTS_DIR / record_id, ignore_errors=True)
        for folder in upload_dirs:
            shutil.rmtree(folder, ignore_errors=True)
        shutil.rmtree(temporary, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
