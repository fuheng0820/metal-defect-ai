"""PatchCore anomaly detector adapter placeholder.

This stage only reports local model directory availability and reserves the
future inference API. It does not fabricate anomaly scores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.yaml"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "storage" / "models" / "patchcore_defect"
REQUIRED_MARKERS = ("model.pkl", "memory_bank.npy", "config.json")


def get_patchcore_status() -> dict[str, Any]:
    """Return PatchCore availability without loading optional dependencies."""
    config = _get_config()
    model_dir = _resolve_path(config.get("model_dir")) or DEFAULT_MODEL_DIR
    enabled = bool(config.get("enabled", True))
    base = {
        "patchcore_available": False,
        "anomaly_used": False,
        "anomaly_detector_used": None,
        "anomaly_score": None,
        "anomaly_level": None,
        "heatmap_path": None,
        "model_dir": str(model_dir),
    }
    if not enabled:
        return {**base, "message": "PatchCore is disabled in configs/model_config.yaml."}
    if not model_dir.exists():
        return {
            **base,
            "message": "当前未加载 PatchCore 异常检测模型，系统暂不输出未知异常热力图。",
        }
    missing = [name for name in REQUIRED_MARKERS if not (model_dir / name).exists()]
    if missing:
        return {
            **base,
            "message": f"PatchCore 模型目录存在，但缺少必要文件：{', '.join(missing)}。",
        }
    return {
        **base,
        "patchcore_available": True,
        "message": "PatchCore model files are available; runtime inference hook is reserved.",
    }


def load_model() -> Any:
    """Reserved future loader for PatchCore artifacts."""
    raise NotImplementedError("PatchCore runtime loading is reserved for a later stage.")


def infer_anomaly(image_path: str | Path) -> dict[str, Any]:
    """Reserved future anomaly inference API."""
    status = get_patchcore_status()
    if not status.get("patchcore_available"):
        return status
    return {
        **status,
        "anomaly_used": False,
        "anomaly_detector_used": "PatchCore",
        "message": "PatchCore files exist, but anomaly inference implementation is reserved for a later stage.",
    }


def _get_config() -> dict[str, Any]:
    if not MODEL_CONFIG_PATH.exists():
        return {}
    with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    models = data.get("models") if isinstance(data, dict) else {}
    config = models.get("patchcore") if isinstance(models, dict) else {}
    return config if isinstance(config, dict) else {}


def _resolve_path(value: Any) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path
