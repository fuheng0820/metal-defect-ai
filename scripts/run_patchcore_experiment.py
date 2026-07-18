"""Freeze, train, calibrate and report an experimental-only PatchCore run.

The workflow is intentionally separate from the formal dataset builder. It may
use reviewed public samples whose license is still unknown for local pipeline
verification, but it never changes PatchCoreSamples rows and never activates a
model.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.anomaly.patchcore_detector import PatchCoreDetector, _file_sha256, load_config  # noqa: E402
from backend.app.services import record_service  # noqa: E402
from scripts.train_patchcore import audit_training_dataset, build_artifact  # noqa: E402

DATABASE_PATH = PROJECT_ROOT / "storage" / "materialinspect.sqlite3"
DEFAULT_BATCH_MANIFEST = Path.home() / "Desktop" / "KolektorSDD2" / "ksdd2_patchcore_first_batch" / "manifests" / "selected_samples.json"
DATASET_ROOT = PROJECT_ROOT / "storage" / "datasets" / "patchcore"
MODEL_ROOT = PROJECT_ROOT / "storage" / "models" / "patchcore"
REPORT_ROOT = PROJECT_ROOT / "storage" / "reports" / "patchcore"
EXPERIMENT_SPLITS = {
    "training_good": ("train", "good"),
    "validation_good": ("validation", "good"),
    "validation_anomaly": ("validation", "anomaly"),
    "test_good": ("test", "good"),
    "test_anomaly": ("test", "anomaly"),
}
REQUIRED_COUNTS = {
    "training_good": 20,
    "validation_good": 5,
    "validation_anomaly": 5,
    "test_good": 5,
    "test_anomaly": 5,
}


class ExperimentError(RuntimeError):
    """Raised when an experimental safety or reproducibility check fails."""


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_relative(path: Path, root: Path = PROJECT_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def load_reviewed_samples(database_path: Path = DATABASE_PATH) -> list[dict[str, Any]]:
    connection = sqlite3.connect(f"{database_path.resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """SELECT * FROM patchcore_samples
               WHERE status = 'reviewed' AND whole_image_label IN ('good', 'anomaly')
               ORDER BY created_at, sample_id"""
        ).fetchall()
    finally:
        connection.close()
    result: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        for source, target, default in (
            ("license_json", "license", {}),
            ("quality_json", "quality", {}),
            ("exclusion_reasons_json", "exclusion_reasons", []),
            ("conflict_reasons_json", "conflict_reasons", []),
        ):
            try:
                item[target] = json.loads(item.pop(source) or json.dumps(default))
            except json.JSONDecodeError as exc:
                raise ExperimentError(f"Invalid {source} for {item.get('sample_id')}") from exc
        result.append(item)
    return result


def build_experiment_records(
    reviewed: list[dict[str, Any]], batch_manifest_path: Path
) -> tuple[list[dict[str, Any]], str]:
    payload = _read_json(batch_manifest_path)
    selected = payload.get("samples") if isinstance(payload, dict) else None
    if not isinstance(selected, list):
        raise ExperimentError("KSDD2 batch manifest must contain samples[]")
    by_sha = {str(item.get("sha256")): item for item in selected if item.get("sha256")}
    if len(by_sha) != len(selected):
        raise ExperimentError("KSDD2 batch manifest contains missing or duplicate SHA-256 values")
    records: list[dict[str, Any]] = []
    for sample in reviewed:
        sample_id = str(sample["sample_id"])
        digest = str(sample.get("image_sha256") or "")
        source = by_sha.get(digest)
        if source is None:
            continue
        license_status = str((sample.get("license") or {}).get("status") or "license_unknown")
        exclusions = sorted(set(sample.get("exclusion_reasons") or []))
        if sample.get("source_type") != "public_dataset" or license_status != "license_unknown":
            raise ExperimentError(f"{sample_id} is not an unknown-license public dataset sample")
        if exclusions != ["PUBLIC_DATASET_LICENSE_UNKNOWN"] or sample.get("inclusion_status") != "excluded":
            raise ExperimentError(f"{sample_id} has blockers other than the preserved license blocker: {exclusions}")
        if sample.get("quality_status") not in {"pass", "warning"}:
            raise ExperimentError(f"{sample_id} has non-experimental quality status {sample.get('quality_status')}")
        if sample.get("conflict_status") != "none" or sample.get("duplicate_group"):
            raise ExperimentError(f"{sample_id} has an unresolved duplicate/conflict state")
        label = str(sample["whole_image_label"])
        if label != str(source.get("dataset_label")):
            raise ExperimentError(f"{sample_id} human label differs from the KSDD2 GT-derived candidate")
        suggested_usage = str(source.get("suggested_intended_usage") or "")
        if suggested_usage not in EXPERIMENT_SPLITS:
            raise ExperimentError(f"{sample_id} has unsupported experimental usage {suggested_usage}")
        split, expected_label = EXPERIMENT_SPLITS[suggested_usage]
        if label != expected_label:
            raise ExperimentError(f"{sample_id} usage {suggested_usage} conflicts with label {label}")
        image_path = Path(str(sample.get("image_path") or ""))
        if not image_path.is_file() or _file_sha256(image_path) != digest:
            raise ExperimentError(f"{sample_id} stored image is missing or its SHA-256 changed")
        gt_path = Path(str(source.get("gt_path") or ""))
        if not gt_path.is_file():
            raise ExperimentError(f"{sample_id} KSDD2 reference GT is missing")
        records.append({
            "sample_id": sample_id,
            "original_filename": sample.get("original_filename"),
            "source_filename": source.get("filename"),
            "source_split": source.get("source_split"),
            "source_type": "public_dataset",
            "source_dataset": "KolektorSDD2",
            "label": label,
            "label_scope": "whole_image",
            "database_intended_usage": sample.get("intended_usage"),
            "experimental_intended_usage": suggested_usage,
            "experimental_reassignment": sample.get("intended_usage") != suggested_usage,
            "split": split,
            "image_path": str(image_path.resolve()),
            "gt_path": str(gt_path.resolve()),
            "image_sha256": digest,
            "perceptual_hash": sample.get("perceptual_hash"),
            "quality_status": sample.get("quality_status"),
            "quality_issues": list((sample.get("quality") or {}).get("issues") or []),
            "license_status": license_status,
            "inclusion_status": "experimental_only",
            "formal_inclusion_status": sample.get("inclusion_status"),
            "preserved_exclusion_reasons": exclusions,
            "batch_id": source.get("batch_id"),
            "gt_nonzero_pixel_count": int(source.get("gt_nonzero_pixel_count") or 0),
            "gt_area_ratio": float(source.get("gt_area_ratio") or 0.0),
            "width": int(source.get("width") or 0),
            "height": int(source.get("height") or 0),
        })
    if len(records) != len(selected):
        missing = sorted(set(by_sha) - {item["image_sha256"] for item in records})
        raise ExperimentError(f"Expected {len(selected)} reviewed batch samples, matched {len(records)}; missing={missing}")
    counts = Counter(item["experimental_intended_usage"] for item in records)
    if counts != Counter(REQUIRED_COUNTS):
        raise ExperimentError(f"Experimental split counts differ from the reviewed batch contract: {dict(counts)}")
    if len({item["image_sha256"] for item in records}) != len(records):
        raise ExperimentError("Exact duplicate SHA-256 detected in experimental records")
    digest_material = [
        {key: item[key] for key in ("sample_id", "image_sha256", "label", "split", "experimental_intended_usage")}
        for item in sorted(records, key=lambda value: value["sample_id"])
    ]
    digest = hashlib.sha256(json.dumps(digest_material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return records, digest


def freeze_experiment_dataset(
    records: list[dict[str, Any]], digest: str, output_root: Path = DATASET_ROOT, version: str | None = None
) -> Path:
    selected_version = version or f"patchcore-exp-ksdd2-v1-{datetime.now().strftime('%Y%m%d')}-{digest[:8]}"
    destination = output_root.resolve() / selected_version
    if destination.exists():
        raise FileExistsError(f"Frozen dataset version already exists: {destination}")
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{selected_version}.building-", dir=output_root))
    frozen_records: list[dict[str, Any]] = []
    try:
        for item in records:
            relative = Path(item["split"]) / item["label"] / f"{item['sample_id']}.png"
            target = temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item["image_path"], target)
            if _file_sha256(target) != item["image_sha256"]:
                raise ExperimentError(f"Frozen image hash mismatch: {item['sample_id']}")
            mask_relative = None
            if item["label"] == "anomaly":
                mask_relative = Path("reference_masks") / item["split"] / f"{item['sample_id']}_GT.png"
                mask_target = temporary / mask_relative
                mask_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item["gt_path"], mask_target)
            public_item = {key: value for key, value in item.items() if key not in {"image_path", "gt_path"}}
            public_item["image_relative_path"] = relative.as_posix()
            public_item["mask_relative_path"] = mask_relative.as_posix() if mask_relative else None
            frozen_records.append(public_item)
        summary = {
            "schema_version": "patchcore-experimental-dataset-v1",
            "dataset_version": selected_version,
            "created_at": _now(),
            "manifest_digest": digest,
            "experimental": True,
            "dataset_status": "experimental_only",
            "license_verified": False,
            "commercial_use_allowed": False,
            "production_use_allowed": False,
            "frozen": True,
            "source_dataset": "KolektorSDD2",
            "sample_count": len(records),
            "split_counts": dict(sorted(Counter(f"{item['split']}/{item['label']}" for item in records).items())),
            "database_records_modified": False,
            "experimental_reassignment_count": sum(bool(item["experimental_reassignment"]) for item in records),
            "independent_test_available": bool(
                any(item["experimental_intended_usage"] == "test_good" for item in records)
                and any(item["experimental_intended_usage"] == "test_anomaly" for item in records)
            ),
            "limitations": [
                "KolektorSDD2 license remains needs_manual_verification.",
                "This local frozen copy is experimental-only and must not be redistributed or used commercially.",
                "KolektorSDD2 is not the target cold-rolled steel production line.",
                "The split is a deterministic small-sample experiment and is not sufficient industrial validation.",
                "Missing production batch/source-group metadata prevents production-grade source independence claims.",
            ],
        }
        _write_json(temporary / "manifest.json", {"summary": summary, "samples": frozen_records})
        _write_json(temporary / "dataset_summary.json", summary)
        csv_fields = sorted({key for item in frozen_records for key in item})
        with (temporary / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_fields)
            writer.writeheader()
            for item in frozen_records:
                writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value for key, value in item.items()})
        (temporary / "LICENSE_LIMITATIONS.md").write_text(
            "# License and use limitations\n\n"
            "- Source: KolektorSDD2 public dataset.\n"
            "- `license_status=needs_manual_verification`; commercial availability is not asserted.\n"
            "- This package is a local experimental review/training artifact and must not be redistributed.\n"
            "- It is not production data and does not establish applicability to a cold-rolled steel line.\n"
            "- Empty GT in KSDD2 does not establish absolute normality in a production scene.\n",
            encoding="utf-8",
        )
        (temporary / "FROZEN").write_text(
            json.dumps({"dataset_version": selected_version, "manifest_digest": digest, "frozen_at": _now()}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.rename(destination)
        return destination
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    truth = labels.astype(bool)
    predicted = scores > float(threshold)
    tp = int(np.sum(predicted & truth))
    tn = int(np.sum(~predicted & ~truth))
    fp = int(np.sum(predicted & ~truth))
    fn = int(np.sum(~predicted & truth))
    safe = lambda numerator, denominator: float(numerator / denominator) if denominator else None  # noqa: E731
    precision = safe(tp, tp + fp)
    recall = safe(tp, tp + fn)
    specificity = safe(tn, tn + fp)
    return {
        "threshold": float(threshold),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": safe(tp + tn, len(labels)),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": safe(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None,
    }


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))
    if not positive_count or not negative_count:
        return None
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    _, starts, counts = np.unique(sorted_scores, return_index=True, return_counts=True)
    ranks = np.empty(len(scores), dtype=np.float64)
    for start, count in zip(starts, counts):
        # Average one-based rank gives ties half credit, matching pairwise AUROC.
        ranks[start : start + count] = start + (count + 1) / 2.0
    positive_rank_sum = float(np.sum(ranks[sorted_labels == 1]))
    return float(
        (positive_rank_sum - positive_count * (positive_count + 1) / 2.0)
        / (positive_count * negative_count)
    )


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(np.sum(labels == 1))
    if not positives:
        return None
    order = np.argsort(-scores, kind="stable")
    ranked = labels[order]
    cumulative = np.cumsum(ranked == 1)
    precision = cumulative / np.arange(1, len(labels) + 1)
    return float(np.sum(precision[ranked == 1]) / positives)


def threshold_candidates(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    values = sorted(set(float(value) for value in scores))
    epsilon = max(1e-9, (max(values) - min(values)) * 1e-9)
    thresholds = [values[0] - epsilon, *values, values[-1] + epsilon]
    evaluated = [binary_metrics(labels, scores, value) for value in thresholds]
    youden = max(evaluated, key=lambda item: ((item["recall"] or 0) + (item["specificity"] or 0) - 1, item["specificity"] or 0))
    maximum_f1 = max(evaluated, key=lambda item: (item["f1"] or -1, item["specificity"] or 0, item["recall"] or 0))
    recall_candidates = [item for item in evaluated if (item["recall"] or 0) >= 0.90]
    constrained = max(recall_candidates, key=lambda item: (item["specificity"] or 0, item["precision"] or 0)) if recall_candidates else None
    good_scores = scores[labels == 0]
    quantile = float(np.quantile(good_scores, 0.95))
    quantile_metrics = binary_metrics(labels, scores, quantile)
    return {
        "youden_j": {**youden, "youden_j": (youden["recall"] or 0) + (youden["specificity"] or 0) - 1},
        "maximum_f1": maximum_f1,
        "minimum_anomaly_recall_0_90": constrained,
        "normal_score_quantile_0_95": quantile_metrics,
        "selected_method": "maximum_f1_validation",
        "selected_threshold": maximum_f1["threshold"],
    }


def _load_frozen_records(dataset_dir: Path) -> list[dict[str, Any]]:
    manifest = _read_json(dataset_dir / "manifest.json")
    return list(manifest["samples"])


def _connected_components(mask: np.ndarray) -> list[np.ndarray]:
    mask = mask.astype(bool)
    seen = np.zeros(mask.shape, dtype=bool)
    components: list[np.ndarray] = []
    height, width = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        queue = deque([(int(y), int(x))])
        seen[y, x] = True
        points: list[tuple[int, int]] = []
        while queue:
            cy, cx = queue.popleft()
            points.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        component = np.zeros(mask.shape, dtype=bool)
        yy, xx = zip(*points)
        component[np.asarray(yy), np.asarray(xx)] = True
        components.append(component)
    return components


def _save_overlay(image_path: Path, anomaly_map: np.ndarray, mask_path: Path, output: Path) -> None:
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    normalized = anomaly_map - float(np.min(anomaly_map))
    maximum = float(np.max(normalized))
    if maximum > 0:
        normalized /= maximum
    heat = np.zeros((*normalized.shape, 4), dtype=np.uint8)
    heat[..., 0] = (normalized * 255).astype(np.uint8)
    heat[..., 1] = ((1 - np.abs(normalized - 0.5) * 2) * 180).clip(0, 180).astype(np.uint8)
    heat[..., 3] = (normalized * 150).astype(np.uint8)
    overlay = Image.alpha_composite(image.convert("RGBA"), Image.fromarray(heat, "RGBA"))
    with Image.open(mask_path) as mask_image:
        mask = np.asarray(mask_image.convert("L")) > 0
    border = np.zeros(mask.shape, dtype=bool)
    border[1:, :] |= mask[1:, :] != mask[:-1, :]
    border[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    data = np.asarray(overlay).copy()
    data[border] = [0, 255, 0, 255]
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(data, "RGBA").convert("RGB").save(output)


def evaluate_model(model_dir: Path, dataset_dir: Path, report_dir: Path, device: str) -> dict[str, Any]:
    records = _load_frozen_records(dataset_dir)
    detector = PatchCoreDetector().load_model(model_dir, device)
    score_rows: list[dict[str, Any]] = []
    pixel_truth_parts: list[np.ndarray] = []
    pixel_score_parts: list[np.ndarray] = []
    region_overlaps: list[float] = []
    anomaly_maps: dict[str, np.ndarray] = {}
    cache_dir = report_dir / ".evaluation_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for item in records:
        if item["split"] == "train":
            continue
        image_path = dataset_dir / item["image_relative_path"]
        cache_path = cache_dir / f"{item['sample_id']}.npz"
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cached:
                score = float(cached["score"].item())
                anomaly_map = np.asarray(cached["anomaly_map"], dtype=np.float32)
        else:
            inference = detector.infer(image_path)
            score = float(inference.anomaly_score)
            anomaly_map = np.asarray(inference.anomaly_map, dtype=np.float32)
            np.savez_compressed(cache_path, score=np.asarray(score), anomaly_map=anomaly_map)
        anomaly_maps[item["sample_id"]] = anomaly_map
        score_rows.append({
            "sample_id": item["sample_id"], "split": item["split"], "label": item["label"],
            "score": score, "image_relative_path": item["image_relative_path"],
            "mask_relative_path": item.get("mask_relative_path") or "",
        })
    validation = [item for item in score_rows if item["split"] == "validation"]
    validation_labels = np.asarray([int(item["label"] == "anomaly") for item in validation], dtype=np.int8)
    validation_scores = np.asarray([item["score"] for item in validation], dtype=np.float64)
    if len(set(validation_labels.tolist())) != 2:
        raise ExperimentError("Validation requires both good and anomaly samples")
    candidates = threshold_candidates(validation_labels, validation_scores)
    threshold = float(candidates["selected_threshold"])
    validation_metrics = binary_metrics(validation_labels, validation_scores, threshold)
    validation_metrics.update({"auroc": roc_auc(validation_labels, validation_scores), "auprc": average_precision(validation_labels, validation_scores)})
    test = [item for item in score_rows if item["split"] == "test"]
    test_labels = np.asarray([int(item["label"] == "anomaly") for item in test], dtype=np.int8)
    test_scores = np.asarray([item["score"] for item in test], dtype=np.float64)
    independent_test_available = bool(len(test) and len(set(test_labels.tolist())) == 2)
    test_metrics = None
    if independent_test_available:
        test_metrics = binary_metrics(test_labels, test_scores, threshold)
        test_metrics.update({"auroc": roc_auc(test_labels, test_scores), "auprc": average_precision(test_labels, test_scores)})
    for item in records:
        if item["label"] != "anomaly" or item["split"] not in {"validation", "test"}:
            continue
        anomaly_map = anomaly_maps[item["sample_id"]]
        mask_path = dataset_dir / str(item["mask_relative_path"])
        with Image.open(mask_path) as opened:
            truth = np.asarray(opened.convert("L")) > 0
        if truth.shape != anomaly_map.shape:
            raise ExperimentError(f"GT/anomaly-map shape mismatch for {item['sample_id']}")
        pixel_truth_parts.append(truth.reshape(-1).astype(np.int8))
        pixel_score_parts.append(anomaly_map.reshape(-1).astype(np.float32))
        predicted = anomaly_map > threshold
        for component in _connected_components(truth):
            region_overlaps.append(float(np.sum(predicted & component) / np.sum(component)))
        _save_overlay(
            dataset_dir / item["image_relative_path"], anomaly_map, mask_path,
            report_dir / "overlays" / f"{item['sample_id']}.png",
        )
    pixel_metrics = None
    if pixel_truth_parts:
        pixel_truth = np.concatenate(pixel_truth_parts)
        pixel_scores = np.concatenate(pixel_score_parts)
        pixel_metrics = {
            "evaluation_scope": "KolektorSDD2 anomaly images with valid GT only",
            "pixel_count": int(len(pixel_truth)),
            "positive_pixel_count": int(np.sum(pixel_truth)),
            "pixel_auroc": roc_auc(pixel_truth, pixel_scores),
            "pixel_auprc": average_precision(pixel_truth, pixel_scores),
            "region_overlap_at_image_threshold": float(np.mean(region_overlaps)) if region_overlaps else None,
            "region_count": len(region_overlaps),
            "limitation": "Experimental KSDD2 localization only; not cold-rolled production localization accuracy.",
        }
    for item in score_rows:
        item["threshold"] = threshold
        item["predicted_label"] = "anomaly" if item["score"] > threshold else "good"
        item["correct"] = item["predicted_label"] == item["label"]
    return {
        "threshold": threshold,
        "threshold_method": candidates["selected_method"],
        "threshold_candidates": candidates,
        "validation_metrics": validation_metrics,
        "independent_test_available": independent_test_available,
        "test_metrics": test_metrics,
        "pixel_metrics": pixel_metrics,
        "scores": score_rows,
        "evaluation_duration_seconds": round(time.perf_counter() - started, 4),
        "device": str(detector.device),
    }


def update_model_artifact(model_dir: Path, dataset_dir: Path, evaluation: dict[str, Any], report_dir: Path) -> None:
    threshold = {
        "threshold": evaluation["threshold"],
        "threshold_value": evaluation["threshold"],
        "threshold_method": evaluation["threshold_method"],
        "provisional": True,
        "validated": False,
        "calibration_status": "provisional",
        "calibration_dataset_version": dataset_dir.name,
        "validation_metrics": evaluation["validation_metrics"],
        "calibration_limitations": [
            "Only 5 validation good and 5 validation anomaly images were used.",
            "KolektorSDD2 is cross-domain and its license remains unverified.",
            "This threshold is not industrially validated and must not drive automatic rejection.",
        ],
    }
    _write_json(model_dir / "threshold.json", threshold)
    metadata = _read_json(model_dir / "model_metadata.json")
    metadata.update({
        "model_purpose": "experimental",
        "dataset_version": dataset_dir.name,
        "threshold_status": "provisional",
        "production_use_allowed": False,
        "commercial_use_allowed": False,
        "license_verified": False,
        "evaluation_report": _safe_relative(report_dir / "evaluation_report.html"),
    })
    _write_json(model_dir / "model_metadata.json", metadata)
    manifest = _read_json(model_dir / "manifest.json")
    manifest.update({
        "model_purpose": "experimental",
        "dataset_version": dataset_dir.name,
        "dataset_status": "experimental_only",
        "threshold_status": "provisional",
        "validated": False,
        "production_use_allowed": False,
        "commercial_use_allowed": False,
        "license_verified": False,
        "evaluation_report": _safe_relative(report_dir / "evaluation_report.html"),
        "limitations": [
            "Small-sample KolektorSDD2 experiment; not the target cold-rolled production line.",
            "License needs manual verification.",
            "Provisional threshold; no industrial validation or automatic rejection use.",
        ],
    })
    checksum_names = ["config.json", "backbone_weights.npz", "memory_bank.npy", "coreset_indices.npy", "model_metadata.json", "training_summary.json", "threshold.json"]
    manifest["artifact_sha256"] = {name: _file_sha256(model_dir / name) for name in checksum_names}
    _write_json(model_dir / "manifest.json", manifest)
    PatchCoreDetector().load_model(model_dir, "cpu").unload()


def _curve_points(labels: np.ndarray, scores: np.ndarray) -> tuple[list[float], list[float], list[float], list[float]]:
    thresholds = [math.inf, *sorted(set(float(value) for value in scores), reverse=True), -math.inf]
    fpr: list[float] = []
    tpr: list[float] = []
    recall: list[float] = []
    precision: list[float] = []
    for threshold in thresholds:
        metrics = binary_metrics(labels, scores, threshold)
        fpr.append(1.0 - float(metrics["specificity"] or 0.0))
        tpr.append(float(metrics["recall"] or 0.0))
        recall.append(float(metrics["recall"] or 0.0))
        precision.append(float(metrics["precision"] if metrics["precision"] is not None else 1.0))
    return fpr, tpr, recall, precision


def _write_evaluation_plots(report_dir: Path, evaluation: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = evaluation["scores"]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    colors = {("validation", "good"): "#2563eb", ("validation", "anomaly"): "#dc2626", ("test", "good"): "#60a5fa", ("test", "anomaly"): "#f97316"}
    for key, color in colors.items():
        values = [item["score"] for item in rows if (item["split"], item["label"]) == key]
        axis.scatter([f"{key[0]}\n{key[1]}"] * len(values), values, color=color, label=f"{key[0]} {key[1]}")
    axis.axhline(evaluation["threshold"], color="#111827", linestyle="--", label="provisional threshold")
    axis.set_ylabel("raw max patch distance")
    axis.set_title("PatchCore score distribution")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(report_dir / "score_distribution.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for split, color in (("validation", "#2563eb"), ("test", "#f97316")):
        selected = [item for item in rows if item["split"] == split]
        labels = np.asarray([int(item["label"] == "anomaly") for item in selected], dtype=np.int8)
        scores = np.asarray([item["score"] for item in selected], dtype=np.float64)
        fpr, tpr, recall, precision = _curve_points(labels, scores)
        axes[0].plot(fpr, tpr, marker="o", label=f"{split} AUROC={roc_auc(labels, scores):.3f}", color=color)
        axes[1].plot(recall, precision, marker="o", label=f"{split} AUPRC={average_precision(labels, scores):.3f}", color=color)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#94a3b8")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curves")
    axes[1].set(xlabel="recall", ylabel="precision", title="PR curves")
    for axis in axes:
        axis.set_xlim(-0.02, 1.02); axis.set_ylim(-0.02, 1.02); axis.grid(alpha=0.2); axis.legend()
    figure.tight_layout()
    figure.savefig(report_dir / "roc_pr_curves.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    for axis, (title, metrics) in zip(axes, (("Validation", evaluation["validation_metrics"]), ("Test", evaluation["test_metrics"]))):
        matrix = np.asarray([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=int)
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, int(matrix.max())))
        for y in range(2):
            for x in range(2):
                axis.text(x, y, str(matrix[y, x]), ha="center", va="center", color="#111827")
        axis.set_xticks([0, 1], ["pred good", "pred anomaly"])
        axis.set_yticks([0, 1], ["true good", "true anomaly"])
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(report_dir / "confusion_matrices.png", dpi=150)
    plt.close(figure)


def write_report(report_dir: Path, dataset_dir: Path, model_dir: Path, evaluation: dict[str, Any]) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest = _read_json(model_dir / "manifest.json")
    training = _read_json(model_dir / "training_summary.json")
    dataset_summary = _read_json(dataset_dir / "dataset_summary.json")
    metrics = {
        "schema_version": "patchcore-experimental-evaluation-v1",
        "model_id": model_dir.name,
        "dataset_version": dataset_dir.name,
        "model_purpose": "experimental",
        "threshold_status": "provisional",
        "validated": False,
        "active": False,
        "dataset_summary": dataset_summary,
        "model_config": {
            key: manifest.get(key) for key in ("backbone", "feature_layers", "input_size", "random_seed", "memory_bank_shape", "coreset_size", "training_image_count")
        },
        "training_summary": training,
        **{key: value for key, value in evaluation.items() if key != "scores"},
        "limitations": [
            "Training and evaluation sample counts are very small.",
            "KolektorSDD2 is not the target cold-rolled steel production line.",
            "License remains needs_manual_verification.",
            "Threshold is provisional and metrics cannot be extrapolated to production.",
            "The model must not be used for automatic rejection or unknown-defect production rules.",
        ],
    }
    _write_json(report_dir / "evaluation_metrics.json", metrics)
    _write_evaluation_plots(report_dir, evaluation)
    with (report_dir / "scores.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evaluation["scores"][0]))
        writer.writeheader()
        writer.writerows(evaluation["scores"])
    validation = evaluation["validation_metrics"]
    test = evaluation["test_metrics"]
    pixel = evaluation["pixel_metrics"]
    errors = [item for item in evaluation["scores"] if not item["correct"]]
    overlay_links = sorted((report_dir / "overlays").glob("*.png"))
    def table_rows(value: dict[str, Any] | None) -> str:
        if not value:
            return "<tr><td colspan='2'>Unavailable</td></tr>"
        return "".join(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>" for k, v in value.items())
    document = f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>PatchCore experimental evaluation</title>
<style>body{{font-family:Arial,sans-serif;max-width:1100px;margin:24px auto;color:#172033}}table{{border-collapse:collapse;width:100%;margin:12px 0}}th,td{{border:1px solid #ccd4e0;padding:7px;text-align:left}}.warning{{background:#fff4df;border-left:4px solid #e38b00;padding:12px}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}}img{{max-width:100%}}</style></head><body>
<h1>PatchCore实验评估报告</h1><div class='warning'><strong>仅限实验：</strong>KolektorSDD2许可证未核实；不是冷轧钢产线数据；阈值为provisional；不得自动判废或用于生产。</div>
<h2>数据与模型</h2><table>{table_rows({'dataset_version': dataset_dir.name, 'model_id': model_dir.name, 'split_counts': dataset_summary['split_counts'], 'device': evaluation['device'], 'training_seconds': training.get('total_duration_seconds'), 'memory_bank_shape': manifest.get('memory_bank_shape'), 'coreset_size': manifest.get('coreset_size')})}</table>
<div class='grid'><section><h2>Validation</h2><table>{table_rows(validation)}</table></section><section><h2>Test</h2><table>{table_rows(test)}</table></section></div>
<h2>暂定阈值</h2><table>{table_rows({'threshold': evaluation['threshold'], 'method': evaluation['threshold_method'], 'provisional': True, 'validated': False})}</table>
<h2>分数分布、ROC/PR与混淆矩阵</h2><div class='grid'><figure><img src='score_distribution.png'><figcaption>分数分布与暂定阈值</figcaption></figure><figure><img src='roc_pr_curves.png'><figcaption>Validation与Test ROC/PR曲线</figcaption></figure></div><figure><img src='confusion_matrices.png'><figcaption>Validation与Test混淆矩阵</figcaption></figure>
<h2>像素级实验评估</h2><table>{table_rows(pixel)}</table>
<h2>错误样本</h2><table><tr><th>sample_id</th><th>split</th><th>label</th><th>score</th><th>predicted</th></tr>{''.join(f"<tr><td>{html.escape(x['sample_id'])}</td><td>{x['split']}</td><td>{x['label']}</td><td>{x['score']:.6f}</td><td>{x['predicted_label']}</td></tr>" for x in errors) or '<tr><td colspan=5>当前小样本划分无错误；不代表生产泛化能力。</td></tr>'}</table>
<h2>异常热图与GT叠加</h2><div class='grid'>{''.join(f"<figure><img src='overlays/{p.name}'><figcaption>{p.stem}</figcaption></figure>" for p in overlay_links)}</div>
<h2>局限性</h2><ul>{''.join(f'<li>{html.escape(item)}</li>' for item in metrics['limitations'])}</ul></body></html>"""
    (report_dir / "evaluation_report.html").write_text(document, encoding="utf-8")


def run_experiment(args: argparse.Namespace) -> dict[str, Any]:
    reviewed = load_reviewed_samples(args.database)
    records, digest = build_experiment_records(reviewed, args.batch_manifest)
    dataset_dir = freeze_experiment_dataset(records, digest, args.dataset_output, args.dataset_version)
    model_id = args.model_id or f"patchcore-experimental-ksdd2-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    try:
        config = load_config(args.config)
        audit = audit_training_dataset(dataset_dir, config.minimum_image_size)
        model_dir = build_artifact(config, audit, args.model_output, model_id, args.device, overwrite=False)
        report_dir = args.report_output / model_id
        evaluation = evaluate_model(model_dir, dataset_dir, report_dir, args.device)
        update_model_artifact(model_dir, dataset_dir, evaluation, report_dir)
        write_report(report_dir, dataset_dir, model_dir, evaluation)
        registered = None
        if args.register:
            registered = record_service.register_patchcore_model({
                "model_id": model_id,
                "name": f"PatchCore experimental KSDD2 {dataset_dir.name}",
                "version": dataset_dir.name,
                "artifact_path": _safe_relative(model_dir),
            })
        return {
            "status": "succeeded",
            "dataset_dir": str(dataset_dir),
            "dataset_version": dataset_dir.name,
            "model_dir": str(model_dir),
            "model_id": model_id,
            "report_dir": str(report_dir),
            "registered": registered,
            "evaluation": {key: value for key, value in evaluation.items() if key != "scores"},
        }
    except Exception:
        # A frozen dataset remains immutable evidence even if later stages fail.
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DATABASE_PATH)
    parser.add_argument("--batch-manifest", type=Path, default=DEFAULT_BATCH_MANIFEST)
    parser.add_argument("--dataset-output", type=Path, default=DATASET_ROOT)
    parser.add_argument("--model-output", type=Path, default=MODEL_ROOT)
    parser.add_argument("--report-output", type=Path, default=REPORT_ROOT)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "patchcore_config.yaml")
    parser.add_argument("--dataset-version")
    parser.add_argument("--model-id")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--register", action="store_true")
    return parser.parse_args()


def main() -> int:
    try:
        result = run_experiment(parse_args())
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    except (ExperimentError, FileExistsError, ValueError, OSError) as exc:
        print(f"PatchCore experimental run failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
