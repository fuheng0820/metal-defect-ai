"""Integration checks for PatchCore registration, activation, runtime, and V1."""

from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.anomaly.patchcore_detector import PatchCoreConfig  # noqa: E402
from backend.app.database import sqlite as database  # noqa: E402
from backend.app.services import anomaly_service, inference_service, record_service  # noqa: E402
from backend.app.services.result_normalizer import normalize_inspection_result  # noqa: E402
from backend.app.utils.paths import MODELS_DIR, OUTPUTS_DIR, UPLOADS_DIR  # noqa: E402
from scripts.train_patchcore import audit_training_dataset, build_artifact  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def image_bytes(image: Image.Image) -> bytes:
    value = io.BytesIO()
    image.save(value, format="PNG")
    return value.getvalue()


def main() -> int:
    token = uuid.uuid4().hex[:8]
    temporary = Path(tempfile.mkdtemp(prefix="patchcore-runtime-v1-"))
    model_root = MODELS_DIR / f".patchcore-runtime-test-{token}"
    output_dir = OUTPUTS_DIR / f"REC_PATCHCORE_DIRECT_{token}"
    original_db = database.DATABASE_PATH
    original_detection = inference_service.run_current_detection
    generated_record_id = None
    try:
        database.DATABASE_PATH = temporary / "runtime.sqlite3"
        database.initialize_database()
        dataset = temporary / "dataset"
        good = dataset / "train" / "good"
        good.mkdir(parents=True)
        rng = np.random.default_rng(17)
        for index in range(3):
            texture = np.clip(rng.normal(120 + index, 8, (96, 96, 3)), 0, 255).astype(np.uint8)
            Image.fromarray(texture).save(good / f"normal_{index}.png")
        config = PatchCoreConfig(
            pretrained_weights=None,
            input_size=64,
            batch_size=2,
            coreset_sampling_ratio=0.2,
            gaussian_sigma=1.0,
            minimum_image_size=32,
            distance_chunk_size=64,
        )
        audit = audit_training_dataset(dataset, 32)
        artifact_a = build_artifact(config, audit, model_root, "artifact-a", "cpu")

        no_active = anomaly_service.run_anomaly_inference(Image.open(good / "normal_0.png"), output_dir)
        check(not no_active["executed"] and no_active["status"] == "not_configured", "no active PatchCore is a non-blocking not_configured state")

        registered_a = record_service.register_patchcore_model({
            "model_id": f"patchcore-runtime-a-{token}",
            "name": "Synthetic PatchCore A",
            "version": "test-only",
            "artifact_path": str(artifact_a),
        })
        check(registered_a["validated"] and not registered_a["is_active"], "valid artifact registers as validated without auto-activation")
        check(not Path(registered_a["artifact_path"]).is_absolute(), "registered public artifact path is project-relative")
        artifact_missing = model_root / "artifact-missing-manifest"
        shutil.copytree(artifact_a, artifact_missing)
        (artifact_missing / "manifest.json").unlink()
        missing_id = f"patchcore-runtime-missing-{token}"
        try:
            record_service.register_patchcore_model({
                "model_id": missing_id, "name": "Missing manifest", "version": "test-only", "artifact_path": str(artifact_missing)
            })
            raise AssertionError("artifact without manifest unexpectedly registered")
        except ValueError:
            pass
        check(record_service.get_model(missing_id) is None, "missing manifest cannot create a usable model record")
        detector_before = record_service.get_active_model()["id"]
        record_service.activate_model(registered_a["id"])
        check(record_service.get_active_model()["id"] == detector_before, "PatchCore activation does not alter the active detector")
        check(record_service.get_active_patchcore_model()["id"] == registered_a["id"], "PatchCore activates explicitly in its own model type")

        output_dir.mkdir(parents=True)
        test_image = Image.open(good / "normal_0.png").convert("RGB")
        first = anomaly_service.run_anomaly_inference(test_image, output_dir)
        second = anomaly_service.run_anomaly_inference(test_image, output_dir)
        check(first["executed"] and isinstance(first["anomaly_score"], float), "active PatchCore executes a real raw-distance inference")
        check(first["threshold"] is None and first["is_anomalous"] is None and first["provisional"], "uncalibrated score produces no anomaly conclusion")
        check(str(first["anomaly_heatmap_url"]).startswith("/storage/outputs/") and not Path(first["anomaly_heatmap_url"]).is_absolute(), "anomaly heatmap uses a safe public URL")
        check(second["cache_hit"] and first["anomaly_score"] == second["anomaly_score"], "same active model is cached and stable")
        check(first["duration_ms"] >= 0 and first["device"] in {"cpu", "cuda", "cuda:0"}, "runtime records inference duration and device")

        normalized = normalize_inspection_result({
            "record_id": f"REC_NORMALIZE_{token}",
            "yolo_available": True,
            "detector_used": "test-detector",
            "patchcore_available": True,
            "anomaly_used": True,
            "anomaly_score": first["anomaly_score"],
            "anomaly_threshold": None,
            "is_anomalous": None,
            "anomaly_status": "succeeded",
            "anomaly_message": first["message"],
            "anomaly_provisional": True,
            "anomaly_heatmap_url": first["anomaly_heatmap_url"],
            "anomaly": first,
            "heatmap_image_url": "/storage/outputs/test/heatmap.png",
            "defects": [],
        })
        check(normalized.anomaly.anomaly_score == first["anomaly_score"] and normalized.anomaly.is_anomalous is None, "raw anomaly score and null decision map into InspectionResultV1")
        check(normalized.artifacts.anomaly_heatmap.url != normalized.artifacts.visualization_heatmap.url, "PatchCore and segmentation visualization heatmaps remain distinct")
        check(normalized.model_runs.anomaly.model_id == registered_a["id"] and normalized.model_runs.anomaly.duration_ms is not None, "anomaly model run metadata maps into V1")

        def fake_detection(image: Image.Image, detector_id: str | None = None) -> dict:
            return {
                "success": True,
                "overlay_image": image.copy(),
                "pred_mask": Image.new("L", image.size, 0),
                "heatmap_image": Image.new("RGB", image.size, (0, 0, 0)),
                "defects": [],
                "detector_used": "SyntheticDetector",
                "segmenter_used": "SyntheticSegmenter",
                "yolo_available": True,
                "deeplabv3plus_available": True,
                "fallback_used": False,
                "model_info": {"detector_id": detector_id, "detector": "SyntheticDetector", "segmenter": "SyntheticSegmenter"},
                "quantification_status": "succeeded",
                "is_mock": False,
                "message": "synthetic orchestration test only",
            }

        inference_service.run_current_detection = fake_detection
        api_image = Image.fromarray(np.clip(rng.normal(125, 12, (128, 128, 3)), 0, 255).astype(np.uint8))
        response = inference_service.run_image_inference(image_bytes(api_image), "runtime-test.png", content_type="image/png")
        generated_record_id = response["record_id"]
        stored = database.fetch_one("SELECT result_json, result_v1_json FROM inference_records WHERE record_id = ?", (generated_record_id,))
        legacy = json.loads(stored["result_json"])
        v1 = json.loads(stored["result_v1_json"])
        check(response["anomaly_used"] and response["anomaly_score"] is not None, "main inference response preserves old fields and adds real PatchCore output")
        check(legacy["record_id"] == v1["record_id"] == generated_record_id, "legacy and V1 results persist under one record_id")
        check(v1["anomaly"]["is_anomalous"] is None and v1["artifacts"]["anomaly_heatmap"]["url"].startswith("/storage/outputs/"), "persisted V1 contains null decision and safe anomaly heatmap")
        check(legacy["heatmap_image_url"] != legacy["anomaly_heatmap_url"], "legacy segmentation and anomaly heatmap fields are not confused")

        artifact_b = model_root / "artifact-b"
        shutil.copytree(artifact_a, artifact_b)
        registered_b = record_service.register_patchcore_model({
            "model_id": f"patchcore-runtime-b-{token}", "name": "Synthetic PatchCore B", "version": "test-only", "artifact_path": str(artifact_b)
        })
        record_service.activate_patchcore_model(registered_b["id"])
        switched = anomaly_service.run_anomaly_inference(test_image, output_dir)
        check(switched["model_id"] == registered_b["id"] and not switched["cache_hit"], "model switch safely refreshes the cache")
        original_load = anomaly_service.PatchCoreDetector.load_model
        try:
            def fail_cuda_load(detector, model_dir, device="auto"):
                if str(device).startswith("cuda"):
                    raise RuntimeError("synthetic CUDA load failure")
                return original_load(detector, model_dir, device)

            anomaly_service.PatchCoreDetector.load_model = fail_cuda_load
            anomaly_service.clear_model_cache()
            fallback_runtime = anomaly_service._runtime_config()
            fallback_runtime.update({"device": "cuda", "allow_cpu_fallback": True})
            fallback_detector, _, _, fallback_warnings = anomaly_service._get_or_load(
                record_service.get_active_patchcore_model(), fallback_runtime
            )
            check(fallback_detector.device.type == "cpu" and any("CPU_FALLBACK" in item for item in fallback_warnings), "configured CUDA load failure falls back to CPU with an explicit warning")
        finally:
            anomaly_service.PatchCoreDetector.load_model = original_load
            anomaly_service.clear_model_cache()
        active_before_failure = record_service.get_active_patchcore_model()["id"]

        artifact_bad = model_root / "artifact-bad"
        shutil.copytree(artifact_a, artifact_bad)
        registered_bad = record_service.register_patchcore_model({
            "model_id": f"patchcore-runtime-bad-{token}", "name": "Synthetic PatchCore Bad", "version": "test-only", "artifact_path": str(artifact_bad)
        })
        bank = np.load(artifact_bad / "memory_bank.npy", allow_pickle=False)
        bank[0, 0] += 1
        np.save(artifact_bad / "memory_bank.npy", bank, allow_pickle=False)
        try:
            record_service.activate_patchcore_model(registered_bad["id"])
            raise AssertionError("corrupt model unexpectedly activated")
        except ValueError:
            pass
        check(record_service.get_active_patchcore_model()["id"] == active_before_failure, "failed activation keeps the old PatchCore active")
        logs = record_service.list_operation_logs(100)
        check(any(row["action"] == "activate_patchcore_model" for row in logs), "registration and activation use the existing operation log")
        health = anomaly_service.runtime_health()
        check("active_model_id" in health and "last_load_error" in health and all("path" not in key for key in health), "health reports sanitized PatchCore runtime state")
        print("PATCHCORE RUNTIME V1 TESTS PASSED")
        return 0
    finally:
        inference_service.run_current_detection = original_detection
        anomaly_service.clear_model_cache()
        database.DATABASE_PATH = original_db
        shutil.rmtree(temporary, ignore_errors=True)
        shutil.rmtree(model_root, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
        if generated_record_id:
            shutil.rmtree(OUTPUTS_DIR / generated_record_id, ignore_errors=True)
            shutil.rmtree(UPLOADS_DIR / generated_record_id, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
