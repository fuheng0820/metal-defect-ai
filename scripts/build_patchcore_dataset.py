"""Audit reviewed images and freeze a traceable PatchCore dataset version.

This tool never infers a normal label, trains a model, calibrates a threshold,
or changes the model registry.  The source manifest is the human-controlled
contract; this script validates and materializes that contract.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.image_quality_service import decode_and_assess_image, load_quality_config  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
LABELS = {"good", "anomaly", "uncertain"}
LABEL_SCOPES = {"whole_image", "region", "defect_instance"}
SPLITS = {"train", "validation", "test"}
VERSION_RE = re.compile(r"^patchcore-v\d+-\d{8}-[0-9a-f]{8,64}$")
MANIFEST_FIELDS = [
    "sample_id", "image_id", "case_id", "record_id", "source_type", "source_dataset",
    "source_path", "sha256", "perceptual_hash", "label", "label_scope", "review_status",
    "reviewer_reference", "material_type", "material_grade", "process_type", "acquisition_device",
    "resolution", "image_mode", "quality_status", "quality_metrics", "quality_issues", "split",
    "inclusion_status", "inclusion_reasons", "exclusion_reasons", "warnings", "duplicate_group",
    "leakage_group", "batch_id", "acquisition_sequence", "asset_role", "license", "created_at",
]


class DatasetContractError(ValueError):
    """Raised when a manifest or frozen version violates the data contract."""


class UnionFind:
    def __init__(self, values: Iterable[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def load_dataset_config(path: str | Path) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    required = {"config_version", "manifest_schema_version", "quality_config_version", "readiness", "split", "deduplication", "policy"}
    missing = sorted(required - set(config))
    if missing:
        raise DatasetContractError(f"dataset config missing keys: {', '.join(missing)}")
    if abs(sum(float(config["split"][key]) for key in ("train_ratio", "validation_ratio", "test_ratio")) - 1.0) > 1e-9:
        raise DatasetContractError("split ratios must sum to 1")
    return config


def load_source_manifest(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"source manifest does not exist: {source}")
    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    payload = json.loads(source.read_text(encoding="utf-8"))
    samples = payload.get("samples") if isinstance(payload, dict) else payload
    if not isinstance(samples, list):
        raise DatasetContractError("source manifest must be a JSON list or an object with samples[]")
    if not all(isinstance(item, dict) for item in samples):
        raise DatasetContractError("every source manifest item must be an object")
    return samples


def build_dataset(
    source_manifest: str | Path,
    output_root: str | Path,
    *,
    config_path: str | Path = PROJECT_ROOT / "configs" / "patchcore_dataset.yaml",
    version: str | None = None,
    seed: int | None = None,
    link_mode: str = "reference",
    dry_run: bool = False,
    allow_warnings: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    if link_mode not in {"reference", "copy", "hardlink"}:
        raise DatasetContractError("link_mode must be reference, copy, or hardlink")
    config = load_dataset_config(config_path)
    actual_seed = int(seed if seed is not None else config["split"]["random_seed"])
    source_file = Path(source_manifest).resolve()
    raw_samples = load_source_manifest(source_file)
    created_at = datetime.now(timezone.utc).isoformat()
    records = [_audit_sample(item, index, source_file.parent, config, created_at) for index, item in enumerate(raw_samples, 1)]
    grouping = _group_records(records, config)
    _apply_inclusion_policy(records, config, allow_warnings, link_mode)
    leakage = _assign_splits(records, grouping, config, actual_seed)
    _apply_duplicate_policy(records, grouping)
    summary = _build_summary(records, config, actual_seed, link_mode, leakage)
    manifest_digest = _manifest_digest(records)
    selected_version = version or f"patchcore-v1-{datetime.now().strftime('%Y%m%d')}-{manifest_digest[:8]}"
    if not VERSION_RE.fullmatch(selected_version):
        raise DatasetContractError("version must match patchcore-v<major>-YYYYMMDD-<hex digest>")
    summary.update({
        "version": selected_version,
        "created_at": created_at,
        "manifest_schema_version": str(config["manifest_schema_version"]),
        "manifest_digest": manifest_digest,
        "source_count": len(records),
        "included_count": sum(item["inclusion_status"] == "included" for item in records),
        "excluded_count": sum(item["inclusion_status"] == "excluded" for item in records),
        "split_strategy": "group-isolated deterministic hash assignment; explicit split honored only when group-consistent",
        "random_seed": actual_seed,
        "quality_config_version": str(config["quality_config_version"]),
        "reviewer_policy": str(config["reviewer_policy"]),
        "link_mode": link_mode,
        "frozen": not dry_run,
        "limitations": _limitations(records, summary),
    })
    result = {"version": selected_version, "dry_run": dry_run, "manifest_digest": manifest_digest, "summary": summary, "records": records}
    if dry_run:
        return result
    destination = Path(output_root).resolve() / selected_version
    _publish_frozen_version(destination, Path(output_root).resolve(), records, summary, link_mode, overwrite)
    result["dataset_dir"] = str(destination)
    return result


def _audit_sample(raw: dict[str, Any], index: int, manifest_dir: Path, config: dict[str, Any], created_at: str) -> dict[str, Any]:
    text = lambda key: str(raw.get(key) or "").strip()  # noqa: E731
    source_type = text("source_type") or "legacy_unknown"
    label = text("label").lower() or "uncertain"
    label_scope = text("label_scope").lower() or "region"
    source_value = text("source_path") or text("source_ref")
    path = Path(source_value) if source_value else None
    if path and not path.is_absolute():
        path = (manifest_dir / path).resolve()
    sample_id = text("sample_id") or f"PCS_{index:08d}"
    record: dict[str, Any] = {
        "sample_id": sample_id, "image_id": _nullable(text("image_id")), "case_id": _nullable(text("case_id")),
        "record_id": _nullable(text("record_id")), "source_type": source_type,
        "source_dataset": text("source_dataset") or "unknown", "source_path": _safe_source_ref(path, source_value),
        "_resolved_path": str(path) if path else None, "sha256": None, "perceptual_hash": None,
        "label": label, "label_scope": label_scope, "review_status": text("review_status") or "unreviewed",
        "reviewer_reference": _nullable(text("reviewer_reference")), "material_type": text("material_type") or "unknown",
        "material_grade": _nullable(text("material_grade")), "process_type": text("process_type") or "unknown",
        "acquisition_device": _nullable(text("acquisition_device")), "resolution": None, "image_mode": None,
        "quality_status": "reject", "quality_metrics": {}, "quality_issues": [], "split": _nullable(text("split").lower()),
        "requested_split": _nullable(text("split").lower()), "inclusion_status": "pending", "inclusion_reasons": [],
        "exclusion_reasons": [], "warnings": [], "duplicate_group": None, "leakage_group": None,
        "batch_id": _nullable(text("batch_id")), "acquisition_sequence": _nullable(text("acquisition_sequence")),
        "derivation_group": _nullable(text("derivation_group")), "asset_role": text("asset_role") or "unknown",
        "license": _normalize_license(raw.get("license"), config), "created_at": text("created_at") or created_at,
    }
    if source_type not in set(config["policy"]["accepted_source_types"]):
        record["exclusion_reasons"].append("INVALID_SOURCE_TYPE")
    if label not in LABELS:
        record["exclusion_reasons"].append("INVALID_LABEL")
        record["label"] = "uncertain"
    if label_scope not in LABEL_SCOPES:
        record["exclusion_reasons"].append("INVALID_LABEL_SCOPE")
    if record["requested_split"] and record["requested_split"] not in SPLITS:
        record["exclusion_reasons"].append("INVALID_SPLIT")
        record["split"] = None
    if not path or not path.is_file():
        record["exclusion_reasons"].append("SOURCE_IMAGE_MISSING")
        return record
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        record["exclusion_reasons"].append("UNSUPPORTED_IMAGE_SUFFIX")
        return record
    payload = path.read_bytes()
    record["sha256"] = hashlib.sha256(payload).hexdigest()
    image, assessment = decode_and_assess_image(payload, content_type=f"image/{path.suffix.lstrip('.').lower()}")
    metrics = assessment.get("metrics") or {}
    record["quality_status"] = assessment.get("status") or "reject"
    record["quality_metrics"] = {
        "width": metrics.get("width"), "height": metrics.get("height"),
        "brightness": metrics.get("brightness_mean"), "dark_pixel_ratio": metrics.get("dark_pixel_ratio"),
        "bright_pixel_ratio": metrics.get("bright_pixel_ratio"), "contrast": metrics.get("contrast"),
        "sharpness": metrics.get("sharpness"), "assessment_version": assessment.get("assessment_version"),
    }
    record["quality_issues"] = list(assessment.get("issues") or [])
    if image is not None:
        record["resolution"] = f"{image.width}x{image.height}"
        record["image_mode"] = image.mode
        record["perceptual_hash"] = _average_hash(image, int(config["deduplication"]["perceptual_hash_size"]))
        image.close()
    return record


def _apply_inclusion_policy(records: list[dict[str, Any]], config: dict[str, Any], allow_warnings: bool, link_mode: str) -> None:
    accepted_reviews = set(config["policy"]["accepted_review_statuses"])
    result_roles = set(config["policy"]["result_asset_roles"])
    tokens = tuple(str(item).lower() for item in config["policy"]["suspicious_filename_tokens"])
    for item in records:
        reasons = item["exclusion_reasons"]
        if item["source_type"] == "synthetic_test":
            reasons.append("SYNTHETIC_TEST_NOT_FORMAL_DATA")
        if item["source_type"] in {"production_unreviewed", "legacy_unknown"}:
            reasons.append("SOURCE_NOT_REVIEWED")
        if item["label"] == "uncertain":
            reasons.append("UNCERTAIN_LABEL")
        if item["review_status"] not in accepted_reviews or not item["reviewer_reference"]:
            reasons.append("HUMAN_REVIEW_NOT_TRACEABLE")
        if item["label"] == "good" and not (item["source_type"] == "manually_verified_normal" and item["label_scope"] == "whole_image"):
            reasons.append("GOOD_REQUIRES_WHOLE_IMAGE_MANUAL_CONFIRMATION")
        if item["label"] == "anomaly" and item["label_scope"] not in LABEL_SCOPES:
            reasons.append("ANOMALY_LABEL_SCOPE_INVALID")
        if item["label"] == "anomaly" and item.get("requested_split") == "train":
            reasons.append("ANOMALY_NOT_ALLOWED_IN_TRAIN")
        if item["quality_status"] == "reject":
            reasons.append("QUALITY_REJECT")
        if item["quality_status"] == "warning" and not allow_warnings:
            reasons.append("QUALITY_WARNING_NOT_ALLOWED")
        if item["quality_status"] == "warning":
            item["warnings"].append("QUALITY_WARNING")
        if item["asset_role"] != "original_image" or item["asset_role"] in result_roles:
            reasons.append("NOT_UNCONTAMINATED_ORIGINAL_IMAGE")
        filename = Path(item.get("_resolved_path") or "").name.lower()
        if any(token in filename for token in tokens):
            reasons.append("SUSPECTED_RESULT_ARTIFACT_FILENAME")
        missing = [name for name in ("source_dataset", "material_type", "process_type") if item.get(name) in {None, "", "unknown"}]
        if missing:
            item["warnings"].append("MISSING_METADATA:" + ",".join(missing))
            reasons.append("REQUIRED_CONTEXT_METADATA_MISSING")
        if item["source_type"] == "public_dataset" and item["license"]["status"] == "license_unknown":
            item["warnings"].append("PUBLIC_DATASET_LICENSE_UNKNOWN")
            if link_mode != "reference":
                reasons.append("PUBLIC_DATA_LICENSE_BLOCKS_COPY")
        item["exclusion_reasons"] = sorted(set(reasons))
        item["warnings"] = sorted(set(item["warnings"]))
        item["inclusion_status"] = "excluded" if item["exclusion_reasons"] else "included"
        if item["inclusion_status"] == "included":
            item["inclusion_reasons"] = ["CONTRACT_VALIDATED", "SOURCE_AND_REVIEW_TRACEABLE"]


def _group_records(records: list[dict[str, Any]], config: dict[str, Any]) -> UnionFind:
    union = UnionFind(item["sample_id"] for item in records)
    for field in ("sha256", "batch_id", "acquisition_sequence", "case_id", "derivation_group"):
        first: dict[str, str] = {}
        for item in records:
            value = item.get(field)
            if value:
                if value in first:
                    union.union(first[value], item["sample_id"])
                else:
                    first[value] = item["sample_id"]
    if bool(config["deduplication"].get("perceptual_hash_enabled", True)):
        threshold = int(config["deduplication"]["maximum_hamming_distance"])
        hashed = [(item["sample_id"], item["perceptual_hash"]) for item in records if item.get("perceptual_hash")]
        by_hash: dict[str, list[str]] = defaultdict(list)
        for sample_id, perceptual_hash in hashed:
            by_hash[perceptual_hash].append(sample_id)
        representatives: list[tuple[str, str]] = []
        for perceptual_hash, sample_ids in by_hash.items():
            representative = sample_ids[0]
            representatives.append((representative, perceptual_hash))
            for sample_id in sample_ids[1:]:
                union.union(representative, sample_id)
        for left_id, right_id in _near_duplicate_candidates(representatives, threshold):
            union.union(left_id, right_id)
    return union


def _assign_splits(records: list[dict[str, Any]], union: UnionFind, config: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in records:
        root = union.find(item["sample_id"])
        item["leakage_group"] = root
        groups[root].append(item)
    conflicts: list[dict[str, Any]] = []
    for group_id, members in groups.items():
        explicit = {item["requested_split"] for item in members if item.get("requested_split")}
        if len(explicit) > 1:
            conflict = {"group": group_id, "sample_ids": [item["sample_id"] for item in members], "requested_splits": sorted(explicit)}
            conflicts.append(conflict)
            for item in members:
                item["exclusion_reasons"] = sorted(set(item["exclusion_reasons"] + ["LEAKAGE_GROUP_SPLIT_CONFLICT"]))
                item["inclusion_status"] = "excluded"
                item["split"] = None
            continue
        assigned = next(iter(explicit), None) or _deterministic_split(group_id, members, config, seed)
        if assigned == "train" and any(item["label"] != "good" for item in members):
            assigned = "validation" if _stable_fraction(group_id + ":anomaly", seed) < 0.5 else "test"
        for item in members:
            item["split"] = assigned if item["inclusion_status"] == "included" else None
    return conflicts


def _apply_duplicate_policy(records: list[dict[str, Any]], union: UnionFind) -> None:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in records:
        groups[union.find(item["sample_id"])].append(item)
    duplicate_number = 0
    for members in groups.values():
        exact = len({item.get("sha256") for item in members if item.get("sha256")}) < sum(bool(item.get("sha256")) for item in members)
        if len(members) > 1:
            duplicate_number += 1
            duplicate_id = f"DUP_{duplicate_number:05d}"
            for item in members:
                item["duplicate_group"] = duplicate_id
            included = [item for item in members if item["inclusion_status"] == "included"]
            if exact and len(included) > 1:
                keeper = sorted(included, key=lambda item: item["sample_id"])[0]
                for item in included:
                    if item is keeper:
                        continue
                    item["inclusion_status"] = "excluded"
                    item["split"] = None
                    item["exclusion_reasons"] = sorted(set(item["exclusion_reasons"] + ["EXACT_DUPLICATE_EXCLUDED"]))


def _build_summary(records: list[dict[str, Any]], config: dict[str, Any], seed: int, link_mode: str, leakage: list[dict[str, Any]]) -> dict[str, Any]:
    included = [item for item in records if item["inclusion_status"] == "included"]
    def count(field: str, values: list[dict[str, Any]] = records) -> dict[str, int]:
        return dict(sorted(Counter(str(item.get(field) or "missing") for item in values).items()))
    split_label = Counter((item.get("split"), item["label"]) for item in included)
    minimum = config["readiness"]
    readiness = {
        "ready_for_training": split_label[("train", "good")] >= int(minimum["minimum_train_good"]),
        "ready_for_threshold_calibration": split_label[("validation", "good")] >= int(minimum["minimum_validation_good"]) and split_label[("validation", "anomaly")] >= int(minimum["minimum_validation_anomaly"]),
        "ready_for_independent_test": split_label[("test", "good")] >= int(minimum["minimum_test_good"]) and split_label[("test", "anomaly")] >= int(minimum["minimum_test_anomaly"]),
    }
    if leakage:
        readiness = {key: False for key in readiness}
    missing_metadata = sum(any(value in {None, "", "unknown"} for value in (item.get("source_dataset"), item.get("material_type"), item.get("process_type"))) for item in records)
    duplicate_groups = {item["duplicate_group"] for item in records if item.get("duplicate_group")}
    exact_digests = Counter(item["sha256"] for item in records if item.get("sha256"))
    warnings = []
    if len(count("source_dataset", included)) <= 1 and included:
        warnings.append("SINGLE_SOURCE_DATASET")
    material_distribution = count("material_type", included)
    if len(material_distribution) <= 1 and included:
        warnings.append("SINGLE_MATERIAL_TYPE")
    if not readiness["ready_for_training"]:
        warnings.append("INSUFFICIENT_CONFIRMED_TRAIN_GOOD")
    return {
        "counts": {
            "total": len(records), "included": len(included), "excluded": len(records) - len(included),
            "by_split": count("split", included), "by_label": count("label"), "included_by_label": count("label", included),
            "by_source_type": count("source_type"), "by_source_dataset": count("source_dataset"),
            "by_material_type": material_distribution, "by_process_type": count("process_type", included),
            "by_resolution": count("resolution", included), "by_quality_status": count("quality_status"),
            "by_batch": count("batch_id", included), "exclusion_reasons": dict(sorted(Counter(reason for item in records for reason in item["exclusion_reasons"]).items())),
            "quality_warning_samples": sum(item["quality_status"] == "warning" for item in records),
            "exact_duplicate_digests": sum(value > 1 for value in exact_digests.values()),
            "duplicate_or_near_duplicate_groups": len(duplicate_groups), "missing_metadata_samples": missing_metadata,
        },
        "readiness": readiness, "readiness_minimums": dict(minimum), "leakage_conflicts": leakage,
        "warnings": sorted(set(warnings)), "license_summary": _license_summary(records),
        "random_seed": seed, "link_mode": link_mode,
    }


def _publish_frozen_version(destination: Path, output_root: Path, records: list[dict[str, Any]], summary: dict[str, Any], link_mode: str, overwrite: bool) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (destination / "FROZEN").exists():
            raise FileExistsError(f"frozen dataset version cannot be overwritten: {destination}")
        if not overwrite:
            raise FileExistsError(f"dataset version already exists: {destination}")
        resolved = destination.resolve()
        if output_root != resolved and output_root not in resolved.parents:
            raise DatasetContractError("refusing to replace a directory outside output_root")
        shutil.rmtree(resolved)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.building-", dir=output_root))
    try:
        for split in SPLITS:
            for label in ("good", "anomaly"):
                (temporary / split / label).mkdir(parents=True, exist_ok=True)
        public_records = [_public_record(item) for item in records]
        _write_json(temporary / "manifest.json", {"schema_version": "1.0", "samples": public_records})
        _write_csv(temporary / "manifest.csv", public_records)
        _write_json(temporary / "dataset_summary.json", summary)
        if link_mode != "reference":
            for item in records:
                if item["inclusion_status"] != "included":
                    continue
                source = Path(item["_resolved_path"])
                target = temporary / str(item["split"]) / str(item["label"]) / f"{item['sample_id']}{source.suffix.lower()}"
                if link_mode == "copy":
                    shutil.copy2(source, target)
                else:
                    os.link(source, target)
        (temporary / "FROZEN").write_text(json.dumps({"version": summary["version"], "manifest_digest": summary["manifest_digest"]}, sort_keys=True) + "\n", encoding="utf-8")
        temporary.rename(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _public_record(item: dict[str, Any]) -> dict[str, Any]:
    return {key: item.get(key) for key in MANIFEST_FIELDS}


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for item in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else value for key, value in item.items() if key in MANIFEST_FIELDS})


def _manifest_digest(records: list[dict[str, Any]]) -> str:
    payload = [{key: item.get(key) for key in MANIFEST_FIELDS if key != "created_at"} for item in sorted(records, key=lambda value: value["sample_id"])]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _average_hash(image: Image.Image, size: int) -> str:
    resized = image.convert("L").resize((size, size))
    getter = getattr(resized, "get_flattened_data", None)
    pixels = list(getter() if getter else resized.getdata())
    average = sum(pixels) / len(pixels)
    bits = "".join("1" if value >= average else "0" for value in pixels)
    return f"{int(bits, 2):0{(len(bits) + 3) // 4}x}"


def _hamming(left: str, right: str) -> int:
    if len(left) != len(right):
        return max(len(left), len(right)) * 4
    return (int(left, 16) ^ int(right, 16)).bit_count()


def _near_duplicate_candidates(values: list[tuple[str, str]], threshold: int) -> set[tuple[str, str]]:
    """Return exact Hamming neighbors using a threshold+1 multi-index.

    Two hashes at distance <= d must share at least one of d+1 disjoint bit
    segments. This avoids a quadratic full scan for normal diverse datasets.
    """
    if threshold < 0 or len(values) < 2:
        return set()
    bit_length = len(values[0][1]) * 4
    segment_count = min(bit_length, threshold + 1)
    base, remainder = divmod(bit_length, segment_count)
    segments: list[tuple[int, int]] = []
    start = 0
    for index in range(segment_count):
        width = base + (1 if index < remainder else 0)
        segments.append((start, start + width))
        start += width
    buckets: dict[tuple[int, str], list[tuple[str, str]]] = defaultdict(list)
    candidate_pairs: set[tuple[str, str]] = set()
    for sample_id, value in values:
        bits = f"{int(value, 16):0{bit_length}b}"
        for index, (left, right) in enumerate(segments):
            key = (index, bits[left:right])
            for other_id, other_hash in buckets[key]:
                pair = tuple(sorted((sample_id, other_id)))
                if pair not in candidate_pairs and _hamming(value, other_hash) <= threshold:
                    candidate_pairs.add(pair)
            buckets[key].append((sample_id, value))
    return candidate_pairs


def _deterministic_split(group_id: str, members: list[dict[str, Any]], config: dict[str, Any], seed: int) -> str:
    fraction = _stable_fraction(group_id, seed)
    train = float(config["split"]["train_ratio"])
    validation = float(config["split"]["validation_ratio"])
    if all(item["label"] == "good" for item in members) and fraction < train:
        return "train"
    return "validation" if fraction < train + validation else "test"


def _stable_fraction(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _normalize_license(value: Any, config: dict[str, Any]) -> dict[str, str]:
    defaults = {key: str(item) for key, item in config.get("license_defaults", {}).items()}
    if isinstance(value, str) and value.strip():
        defaults["status"] = value.strip()
    elif isinstance(value, dict):
        for key in ("status", "name", "source_url", "competition_display", "redistribution", "commercial_use"):
            if value.get(key) not in {None, ""}:
                defaults[key] = str(value[key]).strip()
    defaults.setdefault("status", "license_unknown")
    return defaults


def _license_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    public = [item for item in records if item["source_type"] == "public_dataset"]
    return {
        "public_sample_count": len(public),
        "by_status": dict(sorted(Counter(item["license"]["status"] for item in public).items())),
        "unknown_count": sum(item["license"]["status"] == "license_unknown" for item in public),
        "note": "No license_unknown sample may be copied or redistributed by this tool.",
    }


def _limitations(records: list[dict[str, Any]], summary: dict[str, Any]) -> list[str]:
    values = []
    if not any(item["source_type"] == "manually_verified_normal" and item["inclusion_status"] == "included" for item in records):
        values.append("No included whole-image manually verified normal samples.")
    if summary["counts"]["missing_metadata_samples"]:
        values.append("Some source records lack material, process, or source metadata.")
    if summary["license_summary"]["unknown_count"]:
        values.append("Some public-source licenses remain unknown; redistribution is not authorized.")
    if summary["leakage_conflicts"]:
        values.append("Conflicting requested splits were excluded to prevent leakage.")
    values.append("Dataset readiness is an input-governance result, not evidence of model accuracy.")
    return values


def _safe_source_ref(path: Path | None, raw: str) -> str | None:
    if not path:
        return raw or None
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
        return f"external://{digest}/{path.name}"


def _nullable(value: str) -> str | None:
    return value or None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "storage" / "datasets" / "patchcore")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "patchcore_dataset.yaml")
    parser.add_argument("--version")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--link-mode", choices=("reference", "copy", "hardlink"), default="reference")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-warnings", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = build_dataset(
            args.source_manifest, args.output_root, config_path=args.config, version=args.version,
            seed=args.seed, link_mode=args.link_mode, dry_run=args.dry_run,
            allow_warnings=args.allow_warnings, overwrite=args.overwrite,
        )
        printable = {key: value for key, value in result.items() if key != "records"}
        print(json.dumps(printable, ensure_ascii=False, indent=2, sort_keys=True))
        if args.dry_run:
            print("Dry run completed; no dataset version was written.")
        return 0
    except (DatasetContractError, FileNotFoundError, FileExistsError, OSError, json.JSONDecodeError, yaml.YAMLError) as exc:
        print(f"PatchCore dataset build failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
