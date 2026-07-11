"""DeepLabV3+ ResNet50 segmentation adapter placeholder.

The adapter only checks local weight availability in this stage. It does not
download models, train models, or replace the current U-Net fallback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.yaml"
DEFAULT_WEIGHTS_PATH = PROJECT_ROOT / "storage" / "models" / "deeplabv3plus_resnet50_defect.pth"


def get_deeplabv3plus_status() -> dict[str, Any]:
    """Return DeepLabV3+ availability without loading heavyweight dependencies."""
    config = _get_config()
    weights_path = _resolve_path(config.get("weights_path")) or DEFAULT_WEIGHTS_PATH
    enabled = bool(config.get("enabled", True))
    base = {
        "deeplabv3plus_available": False,
        "segmenter_used": "UNetFallback",
        "backbone": str(config.get("backbone", "resnet50")),
        "weights_path": str(weights_path),
        "mask_path": None,
    }
    if not enabled:
        return {**base, "message": "DeepLabV3+ is disabled in configs/model_config.yaml."}
    if not weights_path.exists():
        return {
            **base,
            "message": (
                "当前未加载 DeepLabV3+ ResNet50 权重，系统使用 U-Net fallback。"
                "U-Net 对细小划痕可能存在漏分割或断裂风险。"
            ),
        }
    return {
        **base,
        "deeplabv3plus_available": True,
        "segmenter_used": "DeepLabV3Plus",
        "message": "DeepLabV3+ ResNet50 weights are available; runtime inference hook is reserved.",
    }


def load_model() -> Any:
    """Reserved future loader for local DeepLabV3+ weights."""
    raise NotImplementedError("DeepLabV3+ runtime loading is reserved for a later stage.")


def infer_mask(image_path: str | Path) -> dict[str, Any]:
    """Reserved future mask inference API."""
    status = get_deeplabv3plus_status()
    if not status.get("deeplabv3plus_available"):
        return status
    return {
        **status,
        "mask_path": None,
        "message": "DeepLabV3+ weights exist, but inference implementation is reserved for a later stage.",
    }


def _get_config() -> dict[str, Any]:
    if not MODEL_CONFIG_PATH.exists():
        return {}
    with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    models = data.get("models") if isinstance(data, dict) else {}
    config = models.get("deeplabv3plus") if isinstance(models, dict) else {}
    return config if isinstance(config, dict) else {}


def _resolve_path(value: Any) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path

