"""End-to-end contract checks for the isolated PatchCore experiment lab."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.database.sqlite import fetch_all, fetch_one, get_connection, initialize_database
from backend.app.main import create_app
from backend.app.services import anomaly_service
from backend.app.services import patchcore_experiment_service as service
from backend.app.utils.paths import PROJECT_ROOT


MODEL_ID = "patchcore-experimental-ksdd2-v1-20260715"
DATASET = PROJECT_ROOT / "storage/datasets/patchcore/patchcore-exp-ksdd2-v1-20260715-9a15a323"
FORMAL_TABLES = ("inference_records", "review_tasks", "case_candidates", "cases", "reports")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def counts() -> dict[str, int]:
    return {table: int(fetch_one(f"SELECT COUNT(*) AS count FROM {table}")["count"]) for table in FORMAL_TABLES}


def main() -> None:
    initialize_database()
    before_counts = counts()
    before_experiment_count = int(fetch_one("SELECT COUNT(*) AS count FROM patchcore_experiment_runs")["count"])
    created_run_ids: list[str] = []
    before_active = fetch_all("SELECT id FROM models WHERE is_active=1 ORDER BY id")
    formal_cache_before = anomaly_service.runtime_health()

    models = service.list_experimental_models()
    check(any(item["model_id"] == MODEL_ID for item in models), "usable experimental model is listed")
    check(all(item["model_stage"] == "experimental" and item["activation_blocked"] for item in models), "experiment list excludes non-experimental models")
    model = service.get_experimental_model(MODEL_ID)
    check(model["active"] is False and model["validated"] is False, "experimental model runs without active or production validation")
    check(model["artifact_validated"] is True, "artifact integrity is independently recorded")
    check(model["threshold"] == 1.5178483724594116 and model["provisional"] is True, "provisional threshold is read from the model artifact")

    evaluation = service.get_evaluation(MODEL_ID)
    check(evaluation["available"] is True and evaluation["test_metrics"]["auroc"] == 0.92, "existing evaluation metrics are read without recomputation")
    check(evaluation["split_counts"]["test/good"] == 5 and evaluation["split_counts"]["test/anomaly"] == 5, "small independent test scope is explicit")
    serialized = json.dumps(evaluation, ensure_ascii=False)
    check("C:\\Users" not in serialized and str(PROJECT_ROOT) not in serialized, "evaluation response exposes no absolute user path")
    original_read = service._read_object
    try:
        def fail_metrics(path, required=True):
            if Path(path).name == "evaluation_metrics.json":
                raise ValueError("simulated corrupt metrics")
            return original_read(path, required)
        service._read_object = fail_metrics
        unavailable_evaluation = service.get_evaluation(MODEL_ID)
    finally:
        service._read_object = original_read
    check(unavailable_evaluation["available"] is False, "corrupt evaluation degrades safely without fabricated metrics")
    try:
        service._require_experimental_registration({"task_type": "anomaly_detection", "algorithm_type": "PatchCore", "status": "invalid", "metadata": {"model_purpose": "experimental"}})
        invalid_rejected = False
    except service.ExperimentModelUnavailable:
        invalid_rejected = True
    check(invalid_rejected, "invalid experimental registration cannot run")

    image = next((DATASET / "test/anomaly").glob("*.png"))
    result = service.run_experiment(MODEL_ID, image.read_bytes(), image.name)
    created_run_ids.append(result["run_id"])
    check(result["status"] == "succeeded" and isinstance(result["anomaly_score"], float), "single-image experiment returns a real raw score")
    check(result["threshold"] == model["threshold"] and result["score_semantics"].endswith("not_probability"), "score remains a distance and is never represented as probability")
    check(result["heatmap_ref"].startswith("/storage/outputs/patchcore_experiments/"), "experimental heatmap uses a safe independent URL")
    check(result["overlay_ref"].startswith("/storage/outputs/patchcore_experiments/"), "experimental overlay is generated")
    check(result["experimental"] is True and "record_id" not in result, "run is explicitly experimental and has no formal record_id")

    original_save = service.save_heatmap
    try:
        service.save_heatmap = lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("simulated visualization failure"))
        degraded = service.run_experiment(MODEL_ID, image.read_bytes(), "visualization-failure.png")
        created_run_ids.append(degraded["run_id"])
    finally:
        service.save_heatmap = original_save
    check(degraded["status"] == "succeeded" and degraded["anomaly_score"] is not None, "heatmap failure preserves the real score")
    check(degraded["heatmap_ref"] is None and degraded["warnings"], "heatmap failure is explicit without fabricated visualization")

    history = service.list_runs(model_id=MODEL_ID, limit=10)
    check(any(item["run_id"] == result["run_id"] for item in history["items"]), "experiment run history persists independently")
    check(service.get_run(result["run_id"])["source_image_ref"].startswith("/storage/outputs/"), "run detail exposes only a safe image reference")

    client = TestClient(create_app())
    api_models = client.get("/api/patchcore-experiments/models")
    check(api_models.status_code == 200 and api_models.json()["success"], "experimental model API uses the shared response envelope")
    api_eval = client.get(f"/api/patchcore-experiments/models/{MODEL_ID}/evaluation")
    check(api_eval.status_code == 200 and api_eval.json()["data"]["available"], "evaluation API returns safe existing artifacts")
    with image.open("rb") as handle:
        api_run = client.post(
            "/api/patchcore-experiments/infer",
            data={"model_id": MODEL_ID},
            files={"image": (image.name, handle, "image/png")},
        )
    check(api_run.status_code == 200 and api_run.json()["data"]["status"] == "succeeded", "multipart experiment API runs the selected inactive model")
    api_run_id = api_run.json()["data"]["run_id"]
    created_run_ids.append(api_run_id)
    check(client.get(f"/api/patchcore-experiments/runs/{api_run_id}").status_code == 200, "experiment run detail API is queryable")

    check(counts() == before_counts, "experiments create no inference, review, candidate, case, or formal report records")
    check(fetch_all("SELECT id FROM models WHERE is_active=1 ORDER BY id") == before_active, "experiments do not change any active model")
    formal_cache_after = anomaly_service.runtime_health()
    cache_keys = ("active_model_id", "loaded", "device", "memory_bank_shape")
    check(all(formal_cache_after.get(key) == formal_cache_before.get(key) for key in cache_keys), "experiment cache does not modify the formal PatchCore cache")
    check(fetch_one("SELECT COUNT(*) AS count FROM patchcore_experiment_runs")["count"] >= before_experiment_count + 3, "runs are stored only in the dedicated experiment table")
    with get_connection() as connection:
        connection.executemany("DELETE FROM patchcore_experiment_runs WHERE run_id=?", [(run_id,) for run_id in created_run_ids])
    for run_id in created_run_ids:
        shutil.rmtree(PROJECT_ROOT / "storage/outputs/patchcore_experiments" / run_id, ignore_errors=True)
    check(int(fetch_one("SELECT COUNT(*) AS count FROM patchcore_experiment_runs")["count"]) == before_experiment_count, "test-created experiment runs are cleaned without touching existing history")
    print("PATCHCORE EXPERIMENT LAB V1 CHECK PASSED")


if __name__ == "__main__":
    main()
