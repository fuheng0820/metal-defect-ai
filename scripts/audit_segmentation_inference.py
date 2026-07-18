"""Audit whether Severstal segmentation can be safely connected for inference.

This script is read-only. It does not train, save checkpoints, write runtime
artifacts, generate masks, create overlays, or modify results files.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "results" / "severstal_segmentation_baseline" / "train" / "best_model.pt"
SEGMENTATION_DIR = PROJECT_ROOT / "src" / "segmentation"
TRAIN_SCRIPT = SEGMENTATION_DIR / "train_unet_severstal.py"
PREDICT_SCRIPT = SEGMENTATION_DIR / "predict_unet_severstal.py"

TEXT_SUFFIXES = {".py", ".md", ".txt", ".yaml", ".yml"}
SCAN_ROOTS = ["src", "scripts", "docs", "app"]
SCAN_FILES = ["README.md"]
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", "runtime", "results"}

KEYWORD_GROUPS = {
    "model_structure": [
        r"class\s+UNet\b",
        r"class\s+UNetSmall\b",
        r"class\s+DoubleConv\b",
        r"class\s+ConvBlock\b",
        r"ConvTranspose2d",
        r"encoder",
        r"decoder",
        r"upsample",
        r"segmentation model",
        r"best_model\.pt",
    ],
    "training": [
        r"train_unet_severstal",
        r"segmentation_baseline",
        r"severstal",
        r"Dataset",
        r"DataLoader",
        r"mask",
        r"rle",
        r"dice",
        r"iou",
    ],
    "prediction": [
        r"predict",
        r"inference",
        r"generate predictions",
        r"pred_mask",
        r"overlay",
        r"torch\.load",
        r"load_state_dict",
    ],
    "preprocessing": [
        r"resize",
        r"256",
        r"512",
        r"convert\(\"RGB\"\)",
        r"normalization",
        r"mean",
        r"std",
        r"/\s*255\.0",
        r"sigmoid",
        r"softmax",
        r"threshold",
    ],
}


def iter_text_files() -> Iterable[Path]:
    for root_name in SCAN_ROOTS:
        root = PROJECT_ROOT / root_name
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if any(part in EXCLUDED_DIRS for part in path.relative_to(PROJECT_ROOT).parts):
                continue
            yield path

    for file_name in SCAN_FILES:
        path = PROJECT_ROOT / file_name
        if path.exists():
            yield path


def scan_keywords() -> dict[str, list[dict[str, Any]]]:
    compiled = {
        group: [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
        for group, patterns in KEYWORD_GROUPS.items()
    }
    matches: dict[str, list[dict[str, Any]]] = {group: [] for group in KEYWORD_GROUPS}

    for path in iter_text_files():
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()

        rel_path = path.relative_to(PROJECT_ROOT).as_posix()
        for line_no, line in enumerate(lines, start=1):
            for group, patterns in compiled.items():
                if any(pattern.search(line) for pattern in patterns):
                    matches[group].append(
                        {
                            "path": rel_path,
                            "line": line_no,
                            "text": line.strip()[:180],
                        }
                    )
    return matches


def load_checkpoint_metadata(checkpoint_path: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "path": checkpoint_path.relative_to(PROJECT_ROOT).as_posix(),
        "exists": checkpoint_path.exists(),
        "torch_available": False,
        "load_success": False,
        "load_error": None,
        "checkpoint_type": None,
        "top_level_keys": [],
        "has_model_state_dict": False,
        "has_optimizer_state_dict": False,
        "has_epoch": False,
        "has_metrics": False,
        "has_best_dice": False,
        "has_best_iou": False,
        "input_height": None,
        "input_width": None,
        "state_dict_like": False,
        "parameter_samples": [],
        "model_key_match": None,
        "missing_model_keys_count": None,
        "unexpected_checkpoint_keys_count": None,
        "model_import_error": None,
    }
    if not checkpoint_path.exists():
        return metadata

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        metadata["load_error"] = "torch is not installed"
        return metadata

    metadata["torch_available"] = True
    try:
        import torch

        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
    except Exception as exc:  # noqa: BLE001
        metadata["load_error"] = str(exc)
        return metadata

    metadata["load_success"] = True
    metadata["checkpoint_type"] = f"{type(checkpoint).__module__}.{type(checkpoint).__name__}"

    state_dict = None
    if isinstance(checkpoint, dict):
        top_level_keys = [str(key) for key in checkpoint.keys()]
        metadata["top_level_keys"] = top_level_keys
        metadata["has_model_state_dict"] = "model_state_dict" in checkpoint
        metadata["has_optimizer_state_dict"] = "optimizer_state_dict" in checkpoint
        metadata["has_epoch"] = "epoch" in checkpoint
        metadata["has_metrics"] = "metrics" in checkpoint
        metadata["has_best_dice"] = "best_dice" in checkpoint
        metadata["has_best_iou"] = "best_iou" in checkpoint
        metadata["input_height"] = checkpoint.get("input_height")
        metadata["input_width"] = checkpoint.get("input_width")
        if "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], dict):
            state_dict = checkpoint["model_state_dict"]
        elif _looks_like_state_dict(checkpoint):
            state_dict = checkpoint
    elif hasattr(checkpoint, "state_dict"):
        state_dict = checkpoint.state_dict()

    if state_dict is not None:
        metadata["state_dict_like"] = True
        metadata["parameter_samples"] = _parameter_samples(state_dict, limit=10)
        metadata.update(_compare_with_unet_state_dict(state_dict))

    return metadata


def _looks_like_state_dict(value: dict[Any, Any]) -> bool:
    if not value:
        return False
    checked = 0
    for key, item in value.items():
        if not isinstance(key, str):
            return False
        if not hasattr(item, "shape"):
            return False
        checked += 1
        if checked >= 5:
            return True
    return checked > 0


def _parameter_samples(state_dict: dict[Any, Any], limit: int = 10) -> list[dict[str, Any]]:
    samples = []
    for key, value in list(state_dict.items())[:limit]:
        shape = getattr(value, "shape", None)
        samples.append(
            {
                "key": str(key),
                "shape": list(shape) if shape is not None else None,
            }
        )
    return samples


def _compare_with_unet_state_dict(state_dict: dict[Any, Any]) -> dict[str, Any]:
    result = {
        "model_key_match": None,
        "missing_model_keys_count": None,
        "unexpected_checkpoint_keys_count": None,
        "model_import_error": None,
    }
    if not TRAIN_SCRIPT.exists():
        result["model_import_error"] = f"missing {TRAIN_SCRIPT.relative_to(PROJECT_ROOT).as_posix()}"
        return result

    try:
        if str(SEGMENTATION_DIR) not in sys.path:
            sys.path.insert(0, str(SEGMENTATION_DIR))
        spec = importlib.util.spec_from_file_location("audit_train_unet_severstal", TRAIN_SCRIPT)
        if spec is None or spec.loader is None:
            raise ImportError("cannot build import spec for train_unet_severstal.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.UNet()
        model_keys = set(model.state_dict().keys())
        checkpoint_keys = set(str(key) for key in state_dict.keys())
        missing = model_keys - checkpoint_keys
        unexpected = checkpoint_keys - model_keys
        result["model_key_match"] = not missing and not unexpected
        result["missing_model_keys_count"] = len(missing)
        result["unexpected_checkpoint_keys_count"] = len(unexpected)
    except Exception as exc:  # noqa: BLE001
        result["model_import_error"] = str(exc)
    return result


def infer_readiness(
    keyword_matches: dict[str, list[dict[str, Any]]],
    checkpoint_metadata: dict[str, Any],
) -> tuple[bool, list[str]]:
    missing = []
    found_model_structure = bool(keyword_matches["model_structure"]) and checkpoint_metadata.get(
        "model_key_match"
    )
    checkpoint_loadable = bool(checkpoint_metadata.get("load_success"))
    checkpoint_key_match = checkpoint_metadata.get("model_key_match") is True
    preprocessing_ready = _has_evidence(keyword_matches["preprocessing"], ["resize", "/ 255.0", "RGB"])
    postprocessing_ready = _has_evidence(keyword_matches["preprocessing"], ["sigmoid", "threshold"])
    size_ready = bool(checkpoint_metadata.get("input_height")) and bool(
        checkpoint_metadata.get("input_width")
    )

    if not found_model_structure:
        missing.append("未能确认可执行 U-Net 模型结构与 checkpoint 参数 key 完整对应")
    if not checkpoint_loadable:
        missing.append("checkpoint 无法被 torch.load 读取")
    if not checkpoint_key_match:
        missing.append("checkpoint 参数 key 与模型结构未确认匹配")
    if not preprocessing_ready:
        missing.append("未找到完整训练/预测预处理证据：RGB、resize、像素缩放到 0-1")
    if not postprocessing_ready:
        missing.append("未找到输出后处理证据：sigmoid + threshold")
    if not size_ready:
        missing.append("未能从 checkpoint 确认输入尺寸")

    return not missing, missing


def _has_evidence(matches: list[dict[str, Any]], required_terms: list[str]) -> bool:
    evidence_text = "\n".join(match["text"] for match in matches).lower()
    return all(term.lower() in evidence_text for term in required_terms)


def print_keyword_summary(matches: dict[str, list[dict[str, Any]]]) -> None:
    print("## Code scan")
    for group, group_matches in matches.items():
        print(f"- {group}: {len(group_matches)} matches")
        for match in group_matches[:8]:
            print(f"  - {match['path']}:{match['line']} | {match['text']}")
        if len(group_matches) > 8:
            print(f"  - ... {len(group_matches) - 8} more")


def print_checkpoint_summary(metadata: dict[str, Any]) -> None:
    print("\n## Checkpoint")
    print(f"- path: {metadata['path']}")
    print(f"- exists: {metadata['exists']}")
    print(f"- torch_available: {metadata['torch_available']}")
    print(f"- load_success: {metadata['load_success']}")
    print(f"- checkpoint_type: {metadata['checkpoint_type']}")
    if metadata["load_error"]:
        print(f"- load_error: {metadata['load_error']}")
    print(f"- top_level_keys: {metadata['top_level_keys']}")
    print(f"- has_model_state_dict: {metadata['has_model_state_dict']}")
    print(f"- has_optimizer_state_dict: {metadata['has_optimizer_state_dict']}")
    print(f"- has_epoch: {metadata['has_epoch']}")
    print(f"- has_metrics: {metadata['has_metrics']}")
    print(f"- has_best_dice: {metadata['has_best_dice']}")
    print(f"- has_best_iou: {metadata['has_best_iou']}")
    print(f"- input_height: {metadata['input_height']}")
    print(f"- input_width: {metadata['input_width']}")
    print(f"- state_dict_like: {metadata['state_dict_like']}")
    print(f"- model_key_match: {metadata['model_key_match']}")
    print(f"- missing_model_keys_count: {metadata['missing_model_keys_count']}")
    print(f"- unexpected_checkpoint_keys_count: {metadata['unexpected_checkpoint_keys_count']}")
    if metadata["model_import_error"]:
        print(f"- model_import_error: {metadata['model_import_error']}")
    print("- parameter_samples:")
    for sample in metadata["parameter_samples"]:
        print(f"  - {sample['key']}: {sample['shape']}")


def main() -> int:
    try:
        print("# Severstal segmentation inference audit")
        print(f"- audit_time: {datetime.now().isoformat(timespec='seconds')}")
        matches = scan_keywords()
        checkpoint_metadata = load_checkpoint_metadata(CHECKPOINT_PATH)
        inference_ready, missing = infer_readiness(matches, checkpoint_metadata)

        print_keyword_summary(matches)
        print_checkpoint_summary(checkpoint_metadata)
        print("\n## Readiness")
        print(f"- inference_ready: {inference_ready}")
        if missing:
            print("- missing_or_unconfirmed:")
            for item in missing:
                print(f"  - {item}")
        else:
            print("- missing_or_unconfirmed: []")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: audit script failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
