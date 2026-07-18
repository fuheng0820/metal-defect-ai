"""Severstal U-Net segmentation inference service."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from backend.app.utils.paths import MODELS_DIR, PROJECT_ROOT, resolve_project_path
from .quantification_service import normalize_mask

if TYPE_CHECKING:
    from PIL import Image as PILImage


PERSISTENT_SEGMENTATION_CHECKPOINT = MODELS_DIR / "severstal_unet_best_model.pt"
LEGACY_SEGMENTATION_CHECKPOINT = PROJECT_ROOT / "results" / "severstal_segmentation_baseline" / "train" / "best_model.pt"
MODEL_NAME = "Severstal U-Net binary segmentation"
INPUT_SIZE = "512x256"
DEFAULT_INPUT_HEIGHT = 256
DEFAULT_INPUT_WIDTH = 512
DEFAULT_THRESHOLD = 0.5


def get_segmentation_model_status(checkpoint_path: str | Path | None = None) -> dict[str, Any]:
    """Return whether real Severstal segmentation inference is available."""
    resolved_checkpoint = _resolve_checkpoint_path(checkpoint_path)
    if not resolved_checkpoint.exists():
        return _status(
            available=False,
            implementation_ready=False,
            checkpoint_path=resolved_checkpoint,
            reason=f"Severstal checkpoint not found: {resolved_checkpoint}",
        )

    try:
        torch = _import_torch()
        UNet = _import_unet_class()
        checkpoint = _load_checkpoint_metadata(resolved_checkpoint, torch)
        state_dict = checkpoint.get("model_state_dict") if isinstance(checkpoint, dict) else None
        if not isinstance(state_dict, dict):
            return _status(
                available=True,
                implementation_ready=False,
                checkpoint_path=resolved_checkpoint,
                reason="Checkpoint is readable but does not contain model_state_dict.",
            )

        model_keys = set(UNet().state_dict().keys())
        checkpoint_keys = set(str(key) for key in state_dict.keys())
        missing_keys = model_keys - checkpoint_keys
        unexpected_keys = checkpoint_keys - model_keys
        if missing_keys or unexpected_keys:
            return _status(
                available=True,
                implementation_ready=False,
                checkpoint_path=resolved_checkpoint,
                reason=(
                    "Checkpoint key mismatch: "
                    f"missing={len(missing_keys)}, unexpected={len(unexpected_keys)}."
                ),
            )

        input_height = int(checkpoint.get("input_height", DEFAULT_INPUT_HEIGHT))
        input_width = int(checkpoint.get("input_width", DEFAULT_INPUT_WIDTH))
    except Exception as exc:  # noqa: BLE001
        return _status(
            available=resolved_checkpoint.exists(),
            implementation_ready=False,
            checkpoint_path=resolved_checkpoint,
            reason=f"Segmentation model readiness check failed: {exc}",
        )

    return {
        "available": True,
        "checkpoint_path": str(resolved_checkpoint),
        "reason": "Severstal U-Net checkpoint and model implementation are available.",
        "implementation_ready": True,
        "input_height": input_height,
        "input_width": input_width,
        "threshold": DEFAULT_THRESHOLD,
        "model_name": MODEL_NAME,
        "input_size": INPUT_SIZE,
    }


def load_segmentation_model(
    checkpoint_path: str | Path | None = None,
    device: str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load the cached U-Net model for inference without modifying checkpoint files."""
    resolved_checkpoint = _resolve_checkpoint_path(checkpoint_path)
    torch = _import_torch()
    device_name = _resolve_device_name(torch, device)
    return _load_segmentation_model_cached(str(resolved_checkpoint), device_name)


def preprocess_image_for_severstal(
    image: PILImage.Image,
    input_height: int = DEFAULT_INPUT_HEIGHT,
    input_width: int = DEFAULT_INPUT_WIDTH,
) -> Any:
    """Convert a PIL image copy to a [1, 3, H, W] float tensor using baseline preprocessing."""
    torch = _import_torch()
    resized = image.convert("RGB").resize((input_width, input_height), Image.BILINEAR)
    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)


def postprocess_logits_to_mask(logits: Any, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Convert model logits to a binary uint8 mask using sigmoid and threshold."""
    torch = _import_torch()
    with torch.no_grad():
        probability = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
    return (probability > threshold).astype(np.uint8)


def run_segmentation(
    image: PILImage.Image,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run real Severstal U-Net segmentation inference."""
    original_width, original_height = image.size
    resolved_checkpoint = _resolve_checkpoint_path(checkpoint_path)
    status = get_segmentation_model_status(checkpoint_path)
    if not status.get("available") or not status.get("implementation_ready"):
        return _failed_result(
            status="model_unavailable",
            message=str(status.get("reason", "Segmentation model is unavailable.")),
            checkpoint_path=resolved_checkpoint,
        )

    try:
        model, device, metadata = load_segmentation_model(resolved_checkpoint)
        input_height = int(metadata.get("input_height", DEFAULT_INPUT_HEIGHT))
        input_width = int(metadata.get("input_width", DEFAULT_INPUT_WIDTH))
        tensor = preprocess_image_for_severstal(image, input_height=input_height, input_width=input_width)
        tensor = tensor.to(device)

        torch = _import_torch()
        with torch.no_grad():
            logits = model(tensor)
        mask_array = postprocess_logits_to_mask(logits, threshold=DEFAULT_THRESHOLD)
        model_mask = Image.fromarray((mask_array * 255).astype(np.uint8), mode="L")
        # Return the mask in original-image coordinates so every reported
        # pixel measurement and bbox shares the same coordinate system.
        pred_mask = model_mask.resize((original_width, original_height), Image.NEAREST)
        overlay_image = build_overlay_image(image, pred_mask)
        mask_width, mask_height = pred_mask.size
        overlay_width, overlay_height = overlay_image.size
    except Exception as exc:  # noqa: BLE001
        return _failed_result(
            status="segmentation_failed",
            message=f"Severstal U-Net segmentation inference failed: {exc}",
            checkpoint_path=resolved_checkpoint,
        )

    return {
        "success": True,
        "status": "success",
        "message": "Severstal U-Net segmentation inference completed.",
        "pred_mask": pred_mask,
        "overlay_image": overlay_image,
        "model_name": MODEL_NAME,
        "input_size": f"{input_width}x{input_height}",
        "threshold": DEFAULT_THRESHOLD,
        "original_width": original_width,
        "original_height": original_height,
        "model_input_width": input_width,
        "model_input_height": input_height,
        "model_mask_width": input_width,
        "model_mask_height": input_height,
        "mask_width": mask_width,
        "mask_height": mask_height,
        "overlay_width": overlay_width,
        "overlay_height": overlay_height,
        "device": str(device),
        "checkpoint_path": str(resolved_checkpoint),
    }


def build_overlay_image(image: PILImage.Image, mask: Any) -> PILImage.Image:
    """Build an overlay from an existing real mask without running inference."""
    if mask is None:
        raise ValueError("mask is required to build an overlay image")

    base_image = image.convert("RGB")
    binary_mask = normalize_mask(mask)
    if binary_mask.ndim != 2 or binary_mask.size == 0:
        raise ValueError("mask must be a non-empty 2D binary mask")

    mask_image = Image.fromarray((binary_mask * 255).astype(np.uint8), mode="L")
    if mask_image.size != base_image.size:
        mask_image = mask_image.resize(base_image.size, Image.NEAREST)

    base_array = np.asarray(base_image, dtype=np.float32)
    mask_array = np.asarray(mask_image, dtype=np.uint8) > 0
    overlay_color = np.array([255, 64, 64], dtype=np.float32)
    alpha = 0.45
    base_array[mask_array] = (1.0 - alpha) * base_array[mask_array] + alpha * overlay_color
    return Image.fromarray(np.clip(base_array, 0, 255).astype(np.uint8), mode="RGB")


def _resolve_checkpoint_path(checkpoint_path: str | Path | None) -> Path:
    if checkpoint_path is None:
        if os.getenv("MATERIALINSPECT_STORAGE_ROOT", "").strip() or PERSISTENT_SEGMENTATION_CHECKPOINT.exists():
            return PERSISTENT_SEGMENTATION_CHECKPOINT
        return LEGACY_SEGMENTATION_CHECKPOINT
    path = Path(checkpoint_path)
    if path.is_absolute():
        return path
    return resolve_project_path(path)


def _status(
    available: bool,
    implementation_ready: bool,
    checkpoint_path: Path,
    reason: str,
) -> dict[str, Any]:
    return {
        "available": available,
        "checkpoint_path": str(checkpoint_path),
        "reason": reason,
        "implementation_ready": implementation_ready,
        "input_height": DEFAULT_INPUT_HEIGHT,
        "input_width": DEFAULT_INPUT_WIDTH,
        "threshold": DEFAULT_THRESHOLD,
        "model_name": MODEL_NAME,
        "input_size": INPUT_SIZE,
    }


def _failed_result(status: str, message: str, checkpoint_path: Path) -> dict[str, Any]:
    return {
        "success": False,
        "status": status,
        "message": message,
        "pred_mask": None,
        "overlay_image": None,
        "model_name": MODEL_NAME,
        "input_size": INPUT_SIZE,
        "threshold": DEFAULT_THRESHOLD,
        "checkpoint_path": str(checkpoint_path),
    }


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required for Severstal segmentation inference.") from exc
    return torch


def _import_unet_class() -> Any:
    try:
        from src.segmentation.unet_model import UNet
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Unable to import Severstal UNet implementation: {exc}") from exc
    return UNet


def _load_checkpoint_metadata(checkpoint_path: Path, torch: Any) -> dict[str, Any]:
    try:
        return torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(checkpoint_path, map_location="cpu")


def _resolve_device_name(torch: Any, device: str | None = None) -> str:
    if device:
        requested = device
    else:
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


@lru_cache(maxsize=2)
def _load_segmentation_model_cached(checkpoint_path: str, device_name: str) -> tuple[Any, Any, dict[str, Any]]:
    torch = _import_torch()
    UNet = _import_unet_class()
    device = torch.device(device_name)
    checkpoint = _load_checkpoint_metadata(Path(checkpoint_path), torch)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
        raise RuntimeError("Checkpoint does not contain a model_state_dict.")

    model = UNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    metadata = {
        "input_height": int(checkpoint.get("input_height", DEFAULT_INPUT_HEIGHT)),
        "input_width": int(checkpoint.get("input_width", DEFAULT_INPUT_WIDTH)),
        "checkpoint_path": checkpoint_path,
    }
    return model, device, metadata
