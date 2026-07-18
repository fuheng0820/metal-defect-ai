"""Build an offline PatchCore artifact from explicitly approved normal images."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.anomaly.patchcore_detector import (  # noqa: E402
    PatchCoreConfig,
    PatchCoreDetector,
    PatchCoreError,
    _ResNetFeatureExtractor,
    _file_sha256,
    _json_digest,
    build_preprocess,
    load_config,
    resolve_device,
    select_coreset,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def audit_training_dataset(dataset_root: str | Path, minimum_size: int) -> dict[str, Any]:
    root = Path(dataset_root).resolve()
    good_dir = root / "train" / "good"
    if not good_dir.is_dir():
        raise ValueError(f"Required approved-normal directory does not exist: {good_dir}")
    images: list[dict[str, Any]] = []
    corrupt: list[dict[str, str]] = []
    skipped: list[str] = []
    too_small: list[dict[str, Any]] = []
    by_digest: dict[str, list[str]] = {}
    for path in sorted(item for item in good_dir.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            skipped.append(relative)
            continue
        digest = _file_sha256(path)
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
        except (OSError, ValueError) as exc:
            corrupt.append({"path": relative, "error": str(exc)})
            continue
        if min(width, height) < minimum_size:
            too_small.append({"path": relative, "width": width, "height": height})
            continue
        by_digest.setdefault(digest, []).append(relative)
        images.append({"path": str(path), "relative_path": relative, "sha256": digest, "width": width, "height": height})
    duplicates = [paths for paths in by_digest.values() if len(paths) > 1]
    if not images:
        raise ValueError(f"No decodable supported images found in {good_dir}")
    if corrupt:
        raise ValueError(f"Corrupt images found in train/good: {json.dumps(corrupt, ensure_ascii=False)}")
    if too_small:
        raise ValueError(f"Images below minimum size {minimum_size}: {json.dumps(too_small, ensure_ascii=False)}")
    if duplicates:
        raise ValueError(f"Duplicate image content found: {json.dumps(duplicates, ensure_ascii=False)}")
    manifest_material = [{"path": x["relative_path"], "sha256": x["sha256"]} for x in images]
    digest = hashlib.sha256(json.dumps(manifest_material, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {
        "dataset_root": str(root),
        "train_good_dir": str(good_dir),
        "training_image_count": len(images),
        "images": images,
        "skipped_non_images": skipped,
        "duplicate_groups": duplicates,
        "corrupt_images": corrupt,
        "too_small_images": too_small,
        "training_data_digest": digest,
        "semantic_review_required": "Files must be explicitly approved normal surfaces; this audit does not infer normality or detect annotation overlays.",
    }


def build_artifact(
    config: PatchCoreConfig,
    audit: dict[str, Any],
    output_dir: str | Path,
    model_id: str,
    device_request: str,
    overwrite: bool = False,
) -> Path:
    output_root = Path(output_dir).resolve()
    final_dir = output_root / model_id
    if final_dir.exists() and not overwrite:
        raise FileExistsError(f"Model directory already exists: {final_dir}")
    output_root.mkdir(parents=True, exist_ok=True)
    random.seed(config.random_seed)
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_seed)
    device = resolve_device(device_request if device_request != "auto" else config.device)
    started = time.perf_counter()
    peak_rss_before = _peak_rss_mb()
    temporary = Path(tempfile.mkdtemp(prefix=f".{model_id}.building-", dir=output_root))
    try:
        extractor = _ResNetFeatureExtractor(config, load_pretrained=True).to(device).eval()
        preprocess = build_preprocess(config)
        all_embeddings: list[np.ndarray] = []
        images = audit["images"]
        with torch.inference_mode():
            for start in range(0, len(images), config.batch_size):
                tensors = []
                for record in images[start : start + config.batch_size]:
                    with Image.open(record["path"]) as image:
                        tensors.append(preprocess(image.convert("RGB")))
                batch = torch.stack(tensors).to(device)
                embeddings, _ = extractor(batch)
                all_embeddings.append(embeddings.cpu().numpy().astype(np.float32))
        embeddings_np = np.concatenate(all_embeddings, axis=0)
        coreset_started = time.perf_counter()
        indices = select_coreset(embeddings_np, config.coreset_sampling_ratio, config.random_seed)
        memory_bank = embeddings_np[indices]
        coreset_duration = time.perf_counter() - coreset_started
        config_json = config.to_dict()
        _write_json(temporary / "config.json", config_json)
        np.savez(
            temporary / "backbone_weights.npz",
            **{name: value.detach().cpu().numpy() for name, value in extractor.network.state_dict().items()},
        )
        np.save(temporary / "memory_bank.npy", memory_bank, allow_pickle=False)
        np.save(temporary / "coreset_indices.npy", indices, allow_pickle=False)
        _write_json(temporary / "threshold.json", {
            "threshold": None,
            "provisional": False,
            "calibration_status": "not_calibrated",
            "reason": "No independent labeled anomaly validation set was used.",
        })
        duration = time.perf_counter() - started
        metadata = {
            "model_id": model_id,
            "artifact_version": config.artifact_version,
            "backbone": config.backbone,
            "pretrained_weights": config.pretrained_weights,
            "feature_layers": list(config.feature_layers),
            "input_size": config.input_size,
            "embedding_dimension": int(memory_bank.shape[1]),
            "score_semantics": "Raw Euclidean nearest-neighbor patch distance; not a probability.",
        }
        summary = {
            "training_image_count": len(images),
            "embedding_count": int(len(embeddings_np)),
            "memory_bank_size": int(len(memory_bank)),
            "coreset_size": int(len(indices)),
            "configured_coreset_sampling_ratio": config.coreset_sampling_ratio,
            "effective_coreset_sampling_ratio": len(indices) / len(embeddings_np),
            "feature_build_duration_seconds": round(duration - coreset_duration, 4),
            "coreset_duration_seconds": round(coreset_duration, 4),
            "total_duration_seconds": round(duration, 4),
            "peak_rss_mb_approx": _peak_rss_mb(),
            "peak_rss_delta_mb_approx": max(0.0, _peak_rss_mb() - peak_rss_before),
            "device": str(device),
            "synthetic_data": False,
            "accuracy_evaluation_performed": False,
        }
        _write_json(temporary / "model_metadata.json", metadata)
        _write_json(temporary / "training_summary.json", summary)
        checksum_names = ["config.json", "backbone_weights.npz", "memory_bank.npy", "coreset_indices.npy", "model_metadata.json", "training_summary.json", "threshold.json"]
        manifest = {
            "model_id": model_id,
            "artifact_version": config.artifact_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "config_digest": _json_digest(config_json),
            "backbone": config.backbone,
            "feature_layers": list(config.feature_layers),
            "input_size": config.input_size,
            "memory_bank_shape": list(memory_bank.shape),
            "coreset_size": int(len(indices)),
            "training_image_count": len(images),
            "training_data_digest": audit["training_data_digest"],
            "training_file_manifest": [{"path": x["relative_path"], "sha256": x["sha256"]} for x in images],
            "torch_version": torch.__version__,
            "torchvision_version": _torchvision_version(),
            "python_version": platform.python_version(),
            "device": str(device),
            "cuda_available": torch.cuda.is_available(),
            "random_seed": config.random_seed,
            "artifact_sha256": {name: _file_sha256(temporary / name) for name in checksum_names},
        }
        _write_json(temporary / "manifest.json", manifest)
        # Load self-check happens before the directory is published.
        PatchCoreDetector().load_model(temporary, str(device))
        if final_dir.exists():
            backup = output_root / f".{model_id}.replaced-{os.getpid()}"
            final_dir.rename(backup)
            try:
                temporary.rename(final_dir)
            except Exception:
                backup.rename(final_dir)
                raise
            shutil.rmtree(backup)
        else:
            temporary.rename(final_dir)
        return final_dir
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _write_json(path: Path, value: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


def _peak_rss_mb() -> float:
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(value / (1024 if sys.platform != "darwin" else 1024 * 1024), 3)
    except (ImportError, AttributeError):
        return 0.0


def _torchvision_version() -> str:
    import torchvision
    return torchvision.__version__


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "patchcore_config.yaml")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "storage" / "models" / "patchcore")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
        audit = audit_training_dataset(args.dataset_root, config.minimum_image_size)
        printable = {key: value for key, value in audit.items() if key != "images"}
        print(json.dumps({"config": config.to_dict(), "dataset_audit": printable}, ensure_ascii=False, indent=2))
        if args.dry_run:
            print("Dry run succeeded; no model artifact was created.")
            return 0
        model_id = args.model_id or datetime.now().strftime("patchcore-%Y%m%d-%H%M%S")
        destination = build_artifact(config, audit, args.output_dir, model_id, args.device, args.overwrite)
        print(json.dumps({"status": "succeeded", "model_dir": str(destination)}, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, FileNotFoundError, FileExistsError, PatchCoreError) as exc:
        print(f"PatchCore training failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
