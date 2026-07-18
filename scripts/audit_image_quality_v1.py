"""Read-only shadow comparison of legacy quality and ImageQualityEvaluatorV1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.image_quality_evaluator import evaluate_image_quality  # noqa: E402
from backend.app.services.image_quality_service import decode_and_assess_image  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
METRIC_NAMES = [
    "width_px", "height_px", "aspect_ratio", "file_size_bytes", "mean_brightness",
    "brightness_percentile_low", "brightness_percentile_high", "contrast_std", "dynamic_range",
    "sharpness_laplacian_variance", "entropy", "clipped_dark_ratio", "clipped_bright_ratio",
    "near_uniform_ratio", "edge_density", "grayscale_fraction", "alpha_fraction", "decode_success",
    "channel_count", "bit_depth",
]
NUMERIC_METRICS = [name for name in METRIC_NAMES if name != "decode_success"]
DECISION_MAP = {"allow": "allow_inference", "allow_with_warning": "allow_with_review", "reject": "block_inference", "unknown": "unavailable"}


@dataclass(frozen=True)
class AuditInput:
    source_group: str
    sample_id: str
    profile: str
    payload: bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--gc10-samples", type=int, default=30)
    parser.add_argument("--severstal-samples", type=int, default=20)
    args = parser.parse_args()
    session_id = datetime.now(timezone.utc).strftime("IQA_%Y%m%dT%H%M%SZ")
    output = args.output or PROJECT_ROOT / "runtime" / "image_quality_audit" / session_id
    inputs = synthetic_inputs() if args.synthetic_only else discover_real_inputs(args.gc10_samples, args.severstal_samples) + synthetic_inputs()
    summary = run_audit(inputs, output, session_id=session_id)
    print(json.dumps({"session_id": session_id, "output": output.relative_to(PROJECT_ROOT).as_posix() if output.is_relative_to(PROJECT_ROOT) else output.name, "sample_count": summary["sample_count"], "database_unchanged": summary["database_unchanged"]}, ensure_ascii=False))
    return 0


def discover_real_inputs(gc10_samples: int = 30, severstal_samples: int = 20) -> list[AuditInput]:
    inputs: list[AuditInput] = []
    database = PROJECT_ROOT / "storage" / "materialinspect.sqlite3"
    if database.is_file():
        connection = sqlite3.connect(database)
        try:
            for record_id, image_url in connection.execute("SELECT record_id, image_url FROM inference_records ORDER BY created_at, record_id"):
                path = _public_url_path(str(image_url or ""))
                if path and path.is_file():
                    inputs.append(AuditInput("detection_records", str(record_id), "inference", path.read_bytes()))
        finally:
            connection.close()
    ksdd_root = PROJECT_ROOT / "storage" / "datasets" / "patchcore" / "patchcore-exp-ksdd2-v1-20260715-9a15a323"
    if ksdd_root.is_dir():
        images = sorted(path for path in ksdd_root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and "reference_masks" not in path.parts)
        for path in images:
            inputs.append(AuditInput("ksdd2_reviewed", path.stem, "patchcore_samples", path.read_bytes()))
    gc10_paths: list[Path] = []
    for split in ("train", "val", "test"):
        root = PROJECT_ROOT / "data" / "gc10-det" / split / "images"
        if root.is_dir():
            gc10_paths.extend(_representative(sorted(path for path in root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES), max(1, gc10_samples // 3)))
    for path in gc10_paths[:gc10_samples]:
        inputs.append(AuditInput("gc10_representative", path.stem, "inference", path.read_bytes()))
    severstal_root = PROJECT_ROOT / "data" / "severstal" / "train_images"
    if severstal_root.is_dir():
        paths = sorted(path for path in severstal_root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
        for path in _representative(paths, severstal_samples):
            inputs.append(AuditInput("severstal_representative", path.stem, "inference", path.read_bytes()))
    return inputs


def synthetic_inputs() -> list[AuditInput]:
    rng = np.random.default_rng(20260716)
    texture = np.indices((128, 128)).sum(axis=0) % 32
    normal = np.clip(96 + texture * 3 + rng.normal(0, 8, (128, 128)), 0, 255).astype(np.uint8)
    low_gradient = np.tile(np.linspace(120, 135, 128, dtype=np.uint8), (128, 1))
    noisy = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
    base = Image.fromarray(normal, "L")
    rgba = Image.merge("RGBA", (base, base, base, Image.new("L", base.size, 255)))
    transparent = rgba.copy()
    transparent.putalpha(0)
    sixteen = Image.fromarray(np.tile(np.linspace(0, 65535, 128, dtype=np.uint16), (128, 1)))
    palette = Image.fromarray((normal // 16).astype(np.uint8), mode="P")
    palette.putpalette([value for index in range(256) for value in (index, index, index)])
    cases: list[tuple[str, bytes]] = [
        ("black", _encode(Image.new("RGB", (128, 128), "black"))),
        ("white", _encode(Image.new("RGB", (128, 128), "white"))),
        ("solid_gray", _encode(Image.new("RGB", (128, 128), (128, 128, 128)))),
        ("low_contrast_gradient", _encode(Image.fromarray(low_gradient, "L"))),
        ("high_noise", _encode(Image.fromarray(noisy, "L"))),
        ("blurred", _encode(base.filter(ImageFilter.GaussianBlur(radius=8)))),
        ("overexposed", _encode(Image.fromarray(np.clip(normal.astype(np.int16) + 120, 0, 255).astype(np.uint8), "L"))),
        ("underexposed", _encode(Image.fromarray((normal // 8).astype(np.uint8), "L"))),
        ("tiny", _encode(Image.new("RGB", (8, 8), (100, 120, 140)))),
        ("extreme_aspect", _encode(Image.new("RGB", (1024, 32), (100, 120, 140)))),
        ("rgba", _encode(rgba)),
        ("transparent", _encode(transparent)),
        ("palette", _encode(palette)),
        ("sixteen_bit", _encode(sixteen)),
        ("normal_texture", _encode(base.convert("RGB"))),
        ("empty", b""),
        ("non_image", b"this is not an image"),
    ]
    jpeg = _encode(base.convert("RGB"), "JPEG")
    cases.append(("truncated", jpeg[: max(10, len(jpeg) // 2)]))
    return [AuditInput("synthetic_edge_cases", name, "inference", payload) for name, payload in cases]


def run_audit(inputs: list[AuditInput], output_dir: Path, *, session_id: str = "IQA_TEST") -> dict[str, Any]:
    database = PROJECT_ROOT / "storage" / "materialinspect.sqlite3"
    database_before = _fingerprint(database)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    started = time.perf_counter()
    for item in inputs:
        legacy_started = time.perf_counter()
        _, legacy = decode_and_assess_image(item.payload)
        legacy_ms = (time.perf_counter() - legacy_started) * 1000.0
        assessment = evaluate_image_quality(item.payload, profile=item.profile, metadata={"filename": f"{item.sample_id}.audit", "source": item.source_group})
        alternate_profile = "patchcore_samples" if item.profile == "inference" else "inference"
        alternate = evaluate_image_quality(item.payload, profile=alternate_profile, metadata={"filename": f"{item.sample_id}.audit", "source": item.source_group})
        metrics = assessment.metrics.model_dump()
        legacy_decision = DECISION_MAP.get(str(legacy.get("gate_decision")), "unavailable")
        old_status = str(legacy.get("status") or "unknown")
        issue_codes = [issue.code for issue in assessment.issues]
        conflict_reasons = _conflict_reasons(legacy, assessment.status, assessment.decision, issue_codes)
        row: dict[str, Any] = {
            "source_group": item.source_group,
            "sample_id": item.sample_id,
            "profile": item.profile,
            "config_version": assessment.thresholds.get("config_version"),
            "evaluator_version": assessment.evaluator_version,
            "old_status": old_status,
            "old_decision": legacy_decision,
            "new_status": assessment.status,
            "new_decision": assessment.decision,
            "alternate_profile": alternate_profile,
            "alternate_status": alternate.status,
            "status_diff": old_status != assessment.status,
            "decision_diff": legacy_decision != assessment.decision,
            "profile_diff": assessment.status != alternate.status,
            "old_issues": "|".join(str(value) for value in legacy.get("issues", [])),
            "new_issues": "|".join(issue_codes),
            "conflict_reasons": "|".join(conflict_reasons),
            "legacy_time_ms": round(legacy_ms, 3),
            "new_time_ms": assessment.extensions.get("evaluation_time_ms"),
            "estimated_peak_array_bytes": assessment.extensions.get("estimated_peak_array_bytes"),
        }
        row.update(metrics)
        legacy_metrics = legacy.get("metrics") if isinstance(legacy.get("metrics"), dict) else {}
        for key in ("brightness_mean", "contrast", "sharpness", "dark_pixel_ratio", "bright_pixel_ratio"):
            row[f"old_{key}"] = legacy_metrics.get(key)
        rows.append(row)
        if conflict_reasons:
            conflicts.append({key: row[key] for key in ("source_group", "sample_id", "profile", "old_status", "new_status", "old_decision", "new_decision", "old_issues", "new_issues", "conflict_reasons")})
    _write_csv(output_dir / "metrics.csv", rows)
    _write_csv(output_dir / "conflicts.csv", conflicts, fallback_fields=["source_group", "sample_id", "profile", "old_status", "new_status", "old_decision", "new_decision", "old_issues", "new_issues", "conflict_reasons"])
    database_after = _fingerprint(database)
    summary = _build_summary(rows, session_id, (time.perf_counter() - started) * 1000.0)
    summary["database_unchanged"] = database_before == database_after
    summary["database_fingerprint_recorded"] = database_before is not None
    summary["artifacts"] = ["summary.json", "metrics.csv", "conflicts.csv"]
    summary["limitations"] = [
        "This is a provisional project audit, not an industrial threshold validation.",
        "Representative GC10 and Severstal subsets are deterministic samples, not full population estimates.",
        "Synthetic cases validate algorithm boundaries only.",
        "No threshold was automatically changed by this audit.",
    ]
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def _build_summary(rows: list[dict[str, Any]], session_id: str, total_ms: float) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["source_group"])].append(row)
    sources: dict[str, Any] = {}
    for name, group in grouped.items():
        issue_counts: Counter[str] = Counter()
        for row in group:
            issue_counts.update(value for value in str(row["new_issues"]).split("|") if value)
        quantiles: dict[str, Any] = {}
        extremes: dict[str, Any] = {}
        for metric in NUMERIC_METRICS:
            pairs = [(str(row["sample_id"]), float(row[metric])) for row in group if isinstance(row.get(metric), (int, float))]
            if not pairs:
                continue
            values = np.asarray([value for _, value in pairs], dtype=np.float64)
            quantiles[metric] = {f"p{percent:02d}": round(float(np.percentile(values, percent)), 6) for percent in (1, 5, 25, 50, 75, 95, 99)}
            extremes[metric] = {"min": round(min(value for _, value in pairs), 6), "min_sample_id": min(pairs, key=lambda item: item[1])[0], "max": round(max(value for _, value in pairs), 6), "max_sample_id": max(pairs, key=lambda item: item[1])[0]}
        confusion = Counter(f"{row['old_status']}->{row['new_status']}" for row in group)
        sources[name] = {
            "sample_count": len(group),
            "status_counts": dict(Counter(str(row["new_status"]) for row in group)),
            "status_rates": _rates(Counter(str(row["new_status"]) for row in group), len(group)),
            "issue_counts": dict(sorted(issue_counts.items())),
            "decision_difference_rate": round(sum(bool(row["decision_diff"]) for row in group) / len(group), 6),
            "status_difference_rate": round(sum(bool(row["status_diff"]) for row in group) / len(group), 6),
            "profile_difference_rate": round(sum(bool(row["profile_diff"]) for row in group) / len(group), 6),
            "status_confusion_matrix": dict(sorted(confusion.items())),
            "metric_quantiles": quantiles,
            "extremes": extremes,
        }
    times = [float(row["new_time_ms"]) for row in rows if isinstance(row.get("new_time_ms"), (int, float))]
    memory = [int(row["estimated_peak_array_bytes"]) for row in rows if isinstance(row.get("estimated_peak_array_bytes"), (int, float))]
    size_buckets: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if not all(isinstance(row.get(key), (int, float)) for key in ("width_px", "height_px", "new_time_ms")):
            continue
        pixels = float(row["width_px"]) * float(row["height_px"])
        bucket = "small_le_0_5mp" if pixels <= 500_000 else ("medium_le_2mp" if pixels <= 2_000_000 else "large_gt_2mp")
        size_buckets[bucket].append(float(row["new_time_ms"]))
    return {
        "audit_schema_version": "1.0",
        "session_id": session_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provisional": True,
        "shadow_run": True,
        "config_version": next((row.get("config_version") for row in rows if row.get("config_version")), None),
        "evaluator_version": next((row.get("evaluator_version") for row in rows if row.get("evaluator_version")), None),
        "sample_count": len(rows),
        "sources": sources,
        "overall": {
            "status_counts": dict(Counter(str(row["new_status"]) for row in rows)),
            "status_difference_rate": round(sum(bool(row["status_diff"]) for row in rows) / len(rows), 6) if rows else 0.0,
            "decision_difference_rate": round(sum(bool(row["decision_diff"]) for row in rows) / len(rows), 6) if rows else 0.0,
            "profile_difference_rate": round(sum(bool(row["profile_diff"]) for row in rows) / len(rows), 6) if rows else 0.0,
        },
        "performance": {
            "total_time_ms": round(total_ms, 3),
            "new_evaluator_mean_ms": round(float(np.mean(times)), 3) if times else None,
            "new_evaluator_p95_ms": round(float(np.percentile(times, 95)), 3) if times else None,
            "estimated_peak_array_bytes_max": max(memory) if memory else None,
            "by_size": {
                name: {"sample_count": len(values), "mean_ms": round(float(np.mean(values)), 3), "p95_ms": round(float(np.percentile(values, 95)), 3)}
                for name, values in sorted(size_buckets.items())
            },
            "note": "Peak memory is a conservative sum of major NumPy arrays, not process RSS.",
        },
        "candidate_threshold_observations": {
            "method": "Review per-source p01/p05/p95/p99 against labeled downstream errors before proposing any threshold change.",
            "automatic_change_applied": False,
        },
    }


def _conflict_reasons(legacy: dict[str, Any], new_status: str, new_decision: str, new_issues: list[str]) -> list[str]:
    reasons: list[str] = []
    if str(legacy.get("status") or "unknown") != new_status:
        reasons.append("STATUS_CHANGED")
    if DECISION_MAP.get(str(legacy.get("gate_decision")), "unavailable") != new_decision:
        reasons.append("DECISION_CHANGED")
    if set(str(value) for value in legacy.get("issues", [])) != set(new_issues):
        reasons.append("ISSUES_CHANGED")
    legacy_metrics = legacy.get("metrics") if isinstance(legacy.get("metrics"), dict) else {}
    if legacy_metrics.get("sharpness") is not None:
        reasons.append("SHARPNESS_FORMULA_CHANGED")
    return reasons


def _public_url_path(url: str) -> Path | None:
    normalized = url.replace("\\", "/")
    if not normalized.startswith("/storage/") or ".." in normalized.split("/"):
        return None
    return PROJECT_ROOT / normalized.lstrip("/")


def _representative(paths: list[Path], count: int) -> list[Path]:
    if count <= 0 or not paths:
        return []
    if count >= len(paths):
        return paths
    indices = np.linspace(0, len(paths) - 1, count, dtype=int)
    return [paths[int(index)] for index in indices]


def _encode(image: Image.Image, image_format: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def _write_csv(path: Path, rows: list[dict[str, Any]], fallback_fields: list[str] | None = None) -> None:
    fields = list(rows[0]) if rows else list(fallback_fields or [])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _fingerprint(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rates(counts: Counter[str], total: int) -> dict[str, float]:
    return {name: round(counts.get(name, 0) / total, 6) if total else 0.0 for name in ("pass", "warning", "reject", "unavailable", "failed")}


if __name__ == "__main__":
    raise SystemExit(main())
