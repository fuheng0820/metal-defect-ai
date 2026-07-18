"""Verification checks for the frozen KSDD2 experimental PatchCore run."""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.anomaly.patchcore_detector import PatchCoreDetector, _file_sha256  # noqa: E402
from backend.app.services import record_service  # noqa: E402
from scripts.run_patchcore_experiment import average_precision, binary_metrics, roc_auc  # noqa: E402

DATASET = PROJECT_ROOT / "storage" / "datasets" / "patchcore" / "patchcore-exp-ksdd2-v1-20260715-9a15a323"
MODEL_ID = "patchcore-experimental-ksdd2-v1-20260715"
MODEL = PROJECT_ROOT / "storage" / "models" / "patchcore" / MODEL_ID
REPORT = PROJECT_ROOT / "storage" / "reports" / "patchcore" / MODEL_ID


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def main() -> int:
    manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))
    summary = manifest["summary"]
    samples = manifest["samples"]
    check((DATASET / "FROZEN").is_file(), "experimental dataset has an immutable FROZEN marker")
    check(summary["experimental"] and summary["dataset_status"] == "experimental_only", "dataset is explicitly experimental-only")
    check(not summary["license_verified"] and not summary["commercial_use_allowed"] and not summary["production_use_allowed"], "license and production restrictions are preserved")
    check((DATASET / "LICENSE_LIMITATIONS.md").is_file(), "license limitations are materialized")
    check(Counter(f"{item['split']}/{item['label']}" for item in samples) == Counter({"train/good": 20, "validation/good": 5, "validation/anomaly": 5, "test/good": 5, "test/anomaly": 5}), "split counts match the deterministic experimental contract")
    check(all(item["label"] == "good" for item in samples if item["split"] == "train"), "train contains only whole-image good")
    check(all(item["formal_inclusion_status"] == "excluded" and item["preserved_exclusion_reasons"] == ["PUBLIC_DATASET_LICENSE_UNKNOWN"] for item in samples), "formal license exclusion remains visible in every frozen record")
    check(len({item["image_sha256"] for item in samples}) == 40, "frozen dataset has no exact SHA-256 duplicates")
    check(all(_file_sha256(DATASET / item["image_relative_path"]) == item["image_sha256"] for item in samples), "all frozen image hashes match the manifest")
    check(all((DATASET / item["mask_relative_path"]).is_file() for item in samples if item["label"] == "anomaly"), "every anomaly evaluation sample has a reference GT")
    check(not any(item.get("mask_relative_path") for item in samples if item["label"] == "good"), "good images do not receive anomaly masks")

    detector = PatchCoreDetector().load_model(MODEL, "cpu")
    check(detector.is_loaded, "experimental model reloads successfully")
    detector.unload()
    model_manifest = json.loads((MODEL / "manifest.json").read_text(encoding="utf-8"))
    threshold = json.loads((MODEL / "threshold.json").read_text(encoding="utf-8"))
    check(model_manifest["training_image_count"] == 20 and model_manifest["memory_bank_shape"] == [2048, 384], "model records training and memory-bank sizes")
    check(model_manifest["model_purpose"] == "experimental" and model_manifest["production_use_allowed"] is False, "model artifact is permanently marked experimental")
    check(threshold["provisional"] and not threshold["validated"] and threshold["calibration_status"] == "provisional", "threshold metadata is provisional and unvalidated")
    check(threshold["calibration_dataset_version"] == DATASET.name, "threshold records its calibration dataset")

    metrics = json.loads((REPORT / "evaluation_metrics.json").read_text(encoding="utf-8"))
    scores = list(__import__("csv").DictReader((REPORT / "scores.csv").open(encoding="utf-8-sig")))
    check(len(scores) == 20 and Counter(item["split"] for item in scores) == Counter({"validation": 10, "test": 10}), "scores contain validation and independent test samples only")
    check(metrics["independent_test_available"] and metrics["test_metrics"] is not None, "independent small-sample test metrics are present")
    check(metrics["threshold_method"] == "maximum_f1_validation", "threshold selection method is recorded")
    check(metrics["pixel_metrics"]["evaluation_scope"].startswith("KolektorSDD2"), "pixel metrics are explicitly scoped to KSDD2")
    for name in ("evaluation_report.html", "evaluation_metrics.json", "scores.csv", "score_distribution.png", "roc_pr_curves.png", "confusion_matrices.png"):
        check((REPORT / name).is_file(), f"report artifact exists: {name}")
    public_report = (REPORT / "evaluation_report.html").read_text(encoding="utf-8") + (REPORT / "evaluation_metrics.json").read_text(encoding="utf-8")
    check("C:\\Users\\" not in public_report and "/Users/" not in public_report, "public report does not expose absolute user paths")

    registered = record_service.get_model(MODEL_ID)
    check(registered is not None and registered["status"] == "experimental" and not registered["validated"] and not registered["is_active"], "registry keeps the model experimental, unvalidated for production, and inactive")
    blocked = False
    try:
        record_service.activate_model(MODEL_ID)
    except ValueError:
        blocked = True
    check(blocked and record_service.get_active_patchcore_model() is None, "experimental model activation is blocked server-side")

    connection = sqlite3.connect(PROJECT_ROOT / "storage" / "materialinspect.sqlite3")
    rows = connection.execute("SELECT status, whole_image_label, intended_usage, inclusion_status, exclusion_reasons_json FROM patchcore_samples WHERE status = 'reviewed'").fetchall()
    connection.close()
    check(len(rows) == 40 and Counter(row[1] for row in rows) == Counter({"good": 30, "anomaly": 10}), "original 40 human review conclusions remain unchanged")
    check(Counter(row[2] for row in rows) == Counter({"training_good": 30, "validation_anomaly": 10}), "database intended usages were not silently reassigned")
    check(all(row[3] == "excluded" and json.loads(row[4]) == ["PUBLIC_DATASET_LICENSE_UNKNOWN"] for row in rows), "database license blockers remain unchanged")

    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    values = np.asarray([0.1, 0.4, 0.35, 0.8], dtype=np.float64)
    check(abs(float(roc_auc(labels, values)) - 0.75) < 1e-12, "rank-based AUROC is exact on a known example")
    check(average_precision(labels, values) is not None and binary_metrics(labels, values, 0.3)["tp"] == 2, "metric helpers return finite deterministic results")
    print("PATCHCORE EXPERIMENT V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
