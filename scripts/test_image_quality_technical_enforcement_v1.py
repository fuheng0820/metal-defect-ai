"""Task 10C-2 acceptance for enforce + technical_only image gating."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient  # noqa: E402

from backend.app.database import sqlite as database  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.services import (  # noqa: E402
    agent_context_service,
    image_quality_runtime,
    inference_service,
    patchcore_sample_service,
)
from backend.app.utils.paths import OUTPUTS_DIR, REPORTS_DIR, UPLOADS_DIR  # noqa: E402


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)
    print(f"[OK] {message}")


def encoded(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def fake_detection(image: Image.Image, detector_id: str | None = None) -> dict:
    return {
        "success": True,
        "overlay_image": image.copy(),
        "pred_mask": Image.new("L", image.size, 0),
        "heatmap_image": Image.new("RGB", image.size, 0),
        "defects": [],
        "detector_used": "10C2ControlledDetector",
        "segmenter_used": "10C2ControlledSegmenter",
        "yolo_available": True,
        "deeplabv3plus_available": True,
        "fallback_used": False,
        "model_info": {"detector_id": detector_id, "detector": "10C2ControlledDetector"},
        "quantification_status": "succeeded",
        "is_mock": False,
        "message": "Task 10C-2 controlled orchestration acceptance",
    }


def fake_anomaly(_image: Image.Image, _output_dir: Path) -> dict:
    return {
        "enabled": False, "executed": False, "status": "disabled", "model_id": None,
        "model_name": None, "model_version": None, "anomaly_score": None, "threshold": None,
        "is_anomalous": None, "provisional": True, "anomaly_heatmap_url": None,
        "duration_ms": 0.0, "warnings": [], "message": "disabled for controlled acceptance",
    }


def counts() -> dict[str, int]:
    return {
        table: int(database.fetch_one(f"SELECT COUNT(*) AS count FROM {table}")["count"])
        for table in ("inference_records", "reports", "review_tasks", "case_candidates", "patchcore_samples")
    }


def real_patchcore_digest() -> str:
    rows = database.fetch_all(
        "SELECT sample_id, quality_status, quality_json, status, whole_image_label, intended_usage, license_json "
        "FROM patchcore_samples ORDER BY sample_id"
    )
    return hashlib.sha256(json.dumps([dict(row) for row in rows], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def patchcore_metadata() -> dict:
    return {
        "source_type": "production_capture", "material_type": "steel", "process_type": "cold_rolling",
        "material_grade": "Q235", "batch_id": "B-10C2", "production_line": "LINE-A",
        "acquisition_device": "CAM-A", "camera_position": "TOP", "illumination": "LED",
        "magnification": "1x", "source_group": "GROUP-10C2", "asset_role": "original_image",
    }


def main() -> int:
    rng = np.random.default_rng(20260717)
    normal = Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8))
    blurred = normal.filter(ImageFilter.GaussianBlur(5))
    low_contrast = Image.fromarray(np.clip(rng.normal(128, 5, (128, 128, 3)), 0, 255).astype(np.uint8))
    dark_warning = Image.fromarray(rng.integers(0, 25, (128, 128, 3), dtype=np.uint8))
    black = Image.new("RGB", (128, 128), "black")
    unsupported = Image.merge("LA", (Image.new("L", (128, 128), 120), Image.new("L", (128, 128), 255)))

    original_db = database.DATABASE_PATH
    real_digest_before = real_patchcore_digest()
    original_detection = inference_service.run_current_detection
    original_anomaly = inference_service.anomaly_service.run_anomaly_inference
    original_route = inference_service._route_review_after_persistence
    original_mode = os.environ.get("MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE")
    original_scope = os.environ.get("MATERIALINSPECT_IMAGE_QUALITY_ENFORCEMENT_SCOPE")
    temporary = Path(tempfile.mkdtemp(prefix="image-quality-technical-v1-"))
    generated_ids: list[str] = []
    uploaded_ids: list[str] = []
    route_calls: list[str] = []
    try:
        database.DATABASE_PATH = temporary / "acceptance.sqlite3"
        database.initialize_database()
        patchcore_sample_service.SAMPLE_ROOT = temporary / "patchcore_samples"
        inference_service.run_current_detection = fake_detection
        inference_service.anomaly_service.run_anomaly_inference = fake_anomaly
        inference_service._route_review_after_persistence = lambda record_id, _result: route_calls.append(record_id)
        os.environ.pop("MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE", None)
        os.environ.pop("MATERIALINSPECT_IMAGE_QUALITY_ENFORCEMENT_SCOPE", None)
        image_quality_runtime.reset_runtime_state_for_tests()

        mode = image_quality_runtime.gate_mode()
        check(mode.effective == "enforce" and mode.enforcement_scope == "technical_only", "default is enforce + technical_only")
        check(mode.enforcement_scope != "all_configured", "all_configured is not the default")
        baseline = counts()

        for label, image, expected_status in (
            ("normal", normal, "pass"),
            ("blurred", blurred, "reject"),
            ("low-contrast", low_contrast, "warning"),
        ):
            result = inference_service.run_image_inference(encoded(image), f"{label}.png", content_type="image/png")
            generated_ids.append(result["record_id"])
            check(result["quality_v1"]["status"] == expected_status, f"{label} keeps its V1 diagnostic status")
            check(not result["quality_shadow"]["inference_blocked"], f"{label} is not technically blocked")
            if label == "blurred":
                check(result["quality_shadow"]["block_recommended"] and result["quality_shadow"]["reason"] == "PROVISIONAL_QUALITY_THRESHOLD_NOT_ENFORCED", "reject without technical issue continues with explicit provisional reason")
            report = REPORTS_DIR / result["record_id"] / "inspection_report.html"
            check(report.is_file() and "technical_only" in report.read_text(encoding="utf-8"), f"{label} receives a normal report with enforcement boundary")

        with TestClient(create_app()) as client:
            preflight_before = counts()
            preflight_ok = client.post(
                "/api/image-quality/preflight",
                files={"file": ("normal.png", encoded(normal), "image/png")},
            )
            preflight_body = preflight_ok.json()["data"]
            check(preflight_ok.status_code == 200, "authoritative frontend preflight accepts a decodable image")
            check(
                preflight_body["quality"]["extensions"]["threshold_profile"] == "inference",
                "frontend preflight uses the server-owned inference profile",
            )
            check(preflight_body["gate"]["enforcement_scope"] == "technical_only", "frontend preflight exposes the effective server gate scope")
            preflight_blocked = client.post(
                "/api/image-quality/preflight",
                files={"file": ("black.png", encoded(black), "image/png")},
            )
            check(
                preflight_blocked.status_code == 422
                and preflight_blocked.json()["error_code"] == "IMAGE_QUALITY_BLOCKED",
                "frontend preflight returns the shared technical block receipt",
            )
            check(counts() == preflight_before, "frontend preflight never persists business records")

            policy_response = client.get("/api/image-quality/policy")
            policy = policy_response.json()["data"]
            check(policy_response.status_code == 200 and policy["read_only"] is True, "policy endpoint is explicitly read-only")
            check(policy["gate_mode"] == "enforce" and policy["enforcement_scope"] == "technical_only", "policy endpoint exposes the effective safe default")
            check("profiles" in policy and "technical_hard_block" in policy, "policy endpoint exposes profiles and rule boundaries")
            policy_text = json.dumps(policy, ensure_ascii=False)
            check(str(PROJECT_ROOT) not in policy_text and "config_path" not in policy_text, "policy endpoint exposes no internal path")

            before_blocks = counts()
            blocked_cases = [
                ("black", encoded(black), "image/png", 422),
                ("empty", b"", "image/png", 422),
                ("not-image", b"not an image", "image/png", 422),
                ("unsupported", encoded(unsupported), "image/png", 422),
                ("too-large", b"x" * (20 * 1024 * 1024 + 1), "image/png", 413),
            ]
            blocked_request_ids = []
            for label, payload, content_type, expected_http in blocked_cases:
                response = client.post("/api/inference/image", files={"file": (f"{label}.png", payload, content_type)})
                body = response.json()
                check(response.status_code == expected_http and body["error_code"] == "IMAGE_QUALITY_BLOCKED", f"{label} returns structured HTTP {expected_http}")
                check(body["enforcement_scope"] == "technical_only" and body["blocking_issues"], f"{label} exposes technical blocking evidence")
                check(not any(key in body for key in ("defects", "risk", "confidence", "report_url")), f"{label} error does not fabricate inspection fields")
                check("Traceback" not in json.dumps(body) and str(PROJECT_ROOT) not in json.dumps(body), f"{label} response leaks no stack or absolute path")
                blocked_request_ids.append(body["request_id"])
            check(counts() == before_blocks, "all blocked inference requests leave every business table unchanged")
            check(len(route_calls) == 3, "blocked requests do not trigger review routing")
            for request_id in blocked_request_ids:
                try:
                    agent_context_service.build_record_context(request_id)
                    raise AssertionError("Agent unexpectedly found a blocked request")
                except agent_context_service.AgentContextNotFoundError:
                    pass
            check(True, "Agent cannot analyze blocked requests as inspection records")

            uploads_before = set(path.name for path in UPLOADS_DIR.iterdir())
            blocked_upload = client.post("/api/upload/image", files={"file": ("black.png", encoded(black), "image/png")})
            check(blocked_upload.status_code == 422 and blocked_upload.json()["error_code"] == "IMAGE_QUALITY_BLOCKED", "general upload blocks before file persistence")
            check(set(path.name for path in UPLOADS_DIR.iterdir()) == uploads_before, "blocked upload leaves no upload directory")

            quality_api = client.post("/api/image-quality/assess/v1", files={"file": ("black.png", encoded(black), "image/png")})
            check(quality_api.status_code == 200 and quality_api.json()["data"]["status"] == "reject", "independent quality API remains assessment-only")
            patchcore_batch_before = counts()["patchcore_samples"]
            patchcore_batch = client.post(
                "/api/patchcore-samples/upload",
                files=[
                    ("files", ("normal.png", encoded(normal), "image/png")),
                    ("files", ("black.png", encoded(black), "image/png")),
                ],
                data=patchcore_metadata(),
            )
            check(patchcore_batch.status_code == 422 and patchcore_batch.json()["error_code"] == "IMAGE_QUALITY_BLOCKED", "PatchCore batch returns the shared technical block receipt")
            check(counts()["patchcore_samples"] == patchcore_batch_before, "PatchCore batch preflight prevents partial sample creation")
            openapi = client.get("/openapi.json").json()
            check("ImageQualityBlockedResponse" in json.dumps(openapi["paths"]["/api/inference/image"]), "OpenAPI documents the blocked response schema")

        patchcore_before = counts()["patchcore_samples"]
        try:
            patchcore_sample_service.upload_sample(
                file_bytes=encoded(black), filename="black.png", content_type="image/png", **patchcore_metadata()
            )
            raise AssertionError("technical PatchCore sample unexpectedly persisted")
        except patchcore_sample_service.PatchCoreSampleQualityBlocked:
            pass
        check(counts()["patchcore_samples"] == patchcore_before, "technical PatchCore input creates no sample or audit row")
        warning_sample = patchcore_sample_service.upload_sample(
            file_bytes=encoded(dark_warning), filename="warning.png", content_type="image/png", **patchcore_metadata()
        )
        check(warning_sample["status"] == "pending_review" and warning_sample["whole_image_label"] == "unreviewed", "PatchCore warning still enters human review without automatic good label")

        def explode(*_args, **_kwargs):
            raise RuntimeError("synthetic evaluator failure")

        failed_safe = image_quality_runtime.evaluate_for_runtime(
            normal, profile="inference", evaluator=explode, safe_to_continue=True
        )
        failed_unsafe = image_quality_runtime.evaluate_for_runtime(
            b"broken", profile="inference", evaluator=explode, safe_to_continue=False
        )
        check(not failed_safe.inference_blocked and failed_unsafe.inference_blocked, "evaluator failure blocks only when no safe decoded image exists")
        health = image_quality_runtime.runtime_health()
        check(health["technical_block_count"] >= 7 and health["provisional_not_enforced_count"] >= 1, "health counts technical blocks and provisional non-enforcement")
        check(health["evaluator_failed_count"] >= 2 and health["statistics_scope"] == "current_process_only", "health counts evaluator failures with explicit process scope")

        os.environ["MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE"] = "disabled"
        image_quality_runtime.reset_runtime_state_for_tests()
        disabled = image_quality_runtime.evaluate_for_runtime(normal, profile="inference")
        check(disabled.payload is None and not disabled.inference_blocked, "disabled mode remains available")
        os.environ["MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE"] = "shadow"
        image_quality_runtime.reset_runtime_state_for_tests()
        shadow = image_quality_runtime.evaluate_for_runtime(black, profile="inference")
        check(shadow.blocking_issues and not shadow.inference_blocked, "shadow mode records technical recommendation without enforcing")

        final_counts = counts()
        check(final_counts["inference_records"] - baseline["inference_records"] == 3, "database contains only the three successful controlled inferences")
        check(final_counts["reports"] - baseline["reports"] == 3, "only successful inferences create reports")
        print(f"10C2_COUNTS baseline={baseline} final={final_counts} blocked_delta=0")
        print("IMAGE QUALITY TECHNICAL ENFORCEMENT V1 ACCEPTANCE PASSED")
        return 0
    finally:
        inference_service.run_current_detection = original_detection
        inference_service.anomaly_service.run_anomaly_inference = original_anomaly
        inference_service._route_review_after_persistence = original_route
        patchcore_sample_service.SAMPLE_ROOT = UPLOADS_DIR / "patchcore_samples"
        database.DATABASE_PATH = original_db
        if original_mode is None:
            os.environ.pop("MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE", None)
        else:
            os.environ["MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE"] = original_mode
        if original_scope is None:
            os.environ.pop("MATERIALINSPECT_IMAGE_QUALITY_ENFORCEMENT_SCOPE", None)
        else:
            os.environ["MATERIALINSPECT_IMAGE_QUALITY_ENFORCEMENT_SCOPE"] = original_scope
        image_quality_runtime.reset_runtime_state_for_tests()
        for record_id in generated_ids:
            shutil.rmtree(OUTPUTS_DIR / record_id, ignore_errors=True)
            shutil.rmtree(UPLOADS_DIR / record_id, ignore_errors=True)
            shutil.rmtree(REPORTS_DIR / record_id, ignore_errors=True)
        for upload_id in uploaded_ids:
            shutil.rmtree(UPLOADS_DIR / upload_id, ignore_errors=True)
        shutil.rmtree(temporary, ignore_errors=True)
        check(real_patchcore_digest() == real_digest_before, "existing PatchCore/KSDD2 rows remain byte-for-byte unchanged")


if __name__ == "__main__":
    raise SystemExit(main())
