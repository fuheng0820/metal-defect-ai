"""Local YOLO detector adapter.

This adapter only loads an explicitly provided local weight file. It never
downloads models and never starts training.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from backend.app.utils.paths import PROJECT_ROOT, resolve_project_path


MODEL_CONFIG_PATH = PROJECT_ROOT / "configs" / "model_config.yaml"
GC10_DET_CLASSES = [
    "punching_hole",
    "welding_line",
    "crescent_gap",
    "water_spot",
    "oil_spot",
    "silk_spot",
    "inclusion",
    "rolled_pit",
    "crease",
    "waist_folding",
]


def get_yolo_config(detector_id: str | None = None) -> dict[str, Any]:
    """Read a registered local Ultralytics detector configuration."""
    if not MODEL_CONFIG_PATH.exists():
        return {}
    with MODEL_CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file) or {}
    models = config.get("models") or {}
    if isinstance(models, dict):
        active_detector = str(config.get("active_detector") or "")
        candidate_keys = [str(detector_id)] if detector_id else [active_detector]
        for key in candidate_keys:
            if key and isinstance(models.get(key), dict) and str(models[key].get("task", "")).lower() in {"detection", "object_detection"}:
                yolo_config = dict(models[key])
                yolo_config["id"] = key
                return yolo_config
        if detector_id:
            return {}
        for key, value in models.items():
            if isinstance(value, dict) and str(value.get("task", "")).lower() in {"detection", "object_detection"}:
                yolo_config = dict(value)
                yolo_config["id"] = str(key)
                return yolo_config
        return {}
    for model in models if isinstance(models, list) else []:
        if str(model.get("id", "")).lower().startswith("yolo"):
            return model
    return {}


def get_yolo_status(detector_id: str | None = None) -> dict[str, Any]:
    """Return local YOLO availability without downloading or training."""
    yolo_config = get_yolo_config(detector_id)
    if not yolo_config:
        return {
            "detector": "Unavailable",
            "detector_id": str(detector_id or ""),
            "primary_weights_path": "",
            "legacy_weights_path": "",
            "weights_path": "",
            "confidence_threshold": 0.25,
            "iou_threshold": 0.45,
            "classes": GC10_DET_CLASSES.copy(),
            "enabled": False,
            "yolo_available": False,
            "fallback_used": True,
            "fallback_to_unet": True,
            "reason": "Requested detector is not a registered object-detection model.",
        }
    primary_weights_path = _resolve_path(yolo_config.get("weights_path") or yolo_config.get("artifact_path"))
    legacy_weights_path = _resolve_path(yolo_config.get("legacy_weights_path"))
    weights_path = _first_existing_path(primary_weights_path, legacy_weights_path)
    enabled = bool(yolo_config.get("enabled", True))
    detector_name = _detector_name(yolo_config)
    base = {
        "detector": detector_name,
        "detector_id": str(yolo_config.get("id") or ""),
        "primary_weights_path": str(primary_weights_path) if primary_weights_path else "",
        "legacy_weights_path": str(legacy_weights_path) if legacy_weights_path else "",
        "weights_path": str(weights_path) if weights_path else "",
        "confidence_threshold": float(yolo_config.get("confidence_threshold", 0.25)),
        "iou_threshold": float(yolo_config.get("iou_threshold", 0.45)),
        "classes": _configured_gc10_classes(yolo_config.get("classes")),
        "enabled": enabled,
    }

    if not enabled:
        return {
            **base,
            "yolo_available": False,
            "fallback_used": True,
            "fallback_to_unet": True,
            "reason": "YOLO detector is disabled in configs/model_config.yaml.",
        }
    if weights_path is None or not weights_path.exists():
        return {
            **base,
            "yolo_available": False,
            "fallback_used": True,
            "fallback_to_unet": True,
            "reason": (
                "Local Ultralytics YOLO weights not found. Checked primary path "
                f"{primary_weights_path} and legacy path {legacy_weights_path}."
            ),
        }

    try:
        _import_ultralytics()
    except RuntimeError as exc:
        return {
            **base,
            "yolo_available": False,
            "fallback_used": True,
            "fallback_to_unet": True,
            "reason": str(exc),
        }

    return {
        **base,
        "yolo_available": True,
        "fallback_used": False,
        "fallback_to_unet": False,
        "reason": "Local Ultralytics YOLO weights and ultralytics runtime are available.",
    }


def run_yolo_detection(image: Image.Image, detector_id: str | None = None) -> dict[str, Any]:
    """Run YOLO on a PIL image and convert boxes to unified DefectObject rows."""
    status = get_yolo_status(detector_id)
    if not status.get("yolo_available"):
        return {
            "success": False,
            **status,
            "defects": [],
        }

    try:
        model = _load_yolo_model(str(status["weights_path"]))
        results = model.predict(
            source=image,
            conf=float(status["confidence_threshold"]),
            iou=float(status["iou_threshold"]),
            verbose=False,
        )
        defects = _convert_results(results, status.get("classes") or [], str(status.get("detector") or "YOLO"))
    except Exception as exc:  # noqa: BLE001
        return {
            "success": False,
            **status,
            "yolo_available": False,
            "fallback_used": True,
            "fallback_to_unet": True,
            "reason": f"YOLO inference failed: {exc}",
            "defects": [],
        }

    return {
        "success": True,
        **status,
        "defects": defects,
    }


def _convert_results(results: Any, configured_classes: list[str], detector_name: str) -> list[dict[str, Any]]:
    defects: list[dict[str, Any]] = []
    if not results:
        return defects

    result = results[0]
    names = getattr(result, "names", None) or {}
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return defects

    xyxy_values = boxes.xyxy.detach().cpu().tolist() if getattr(boxes, "xyxy", None) is not None else []
    conf_values = boxes.conf.detach().cpu().tolist() if getattr(boxes, "conf", None) is not None else []
    cls_values = boxes.cls.detach().cpu().tolist() if getattr(boxes, "cls", None) is not None else []

    defect_index = 0
    for index, bbox in enumerate(xyxy_values):
        class_index = int(cls_values[index]) if index < len(cls_values) else -1
        defect_class = _class_name(class_index, names, configured_classes)
        if defect_class is None:
            continue
        defect_index += 1
        defects.append(
            {
                "defect_id": f"D{defect_index:03d}",
                "defect_class": defect_class,
                "confidence": float(conf_values[index]) if index < len(conf_values) else None,
                "bbox": [int(round(value)) for value in bbox],
                "source": detector_name,
                "area_ratio": None,
                "defect_count": None,
                "max_area_px": None,
                "length_px": None,
                "aspect_ratio": None,
                "risk_score": None,
                "risk_level": None,
                "suggestion": None,
            }
        )
    return defects


def _configured_gc10_classes(raw_classes: Any) -> list[str]:
    """Keep YOLO detectors constrained to the official GC10-DET 10-class taxonomy."""
    if not isinstance(raw_classes, list):
        return GC10_DET_CLASSES.copy()
    classes = [str(item) for item in raw_classes if str(item) in GC10_DET_CLASSES]
    return classes if len(classes) == len(GC10_DET_CLASSES) else GC10_DET_CLASSES.copy()


def _detector_name(yolo_config: dict[str, Any]) -> str:
    raw_name = yolo_config.get("name") or yolo_config.get("algorithm_type") or yolo_config.get("id") or "YOLO"
    return str(raw_name)


def _class_name(class_index: int, names: Any, configured_classes: list[str]) -> str | None:
    if isinstance(names, dict) and class_index in names:
        candidate = str(names[class_index])
        if candidate in GC10_DET_CLASSES:
            return candidate
    if 0 <= class_index < len(configured_classes):
        return str(configured_classes[class_index])
    return None


@lru_cache(maxsize=2)
def _load_yolo_model(weights_path: str) -> Any:
    YOLO = _import_ultralytics()
    return YOLO(weights_path)


def _import_ultralytics() -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is not installed; install it locally to run YOLO weights.") from exc
    return YOLO


def _resolve_path(path_value: Any) -> Path | None:
    if not path_value:
        return None
    path = Path(str(path_value))
    if path.is_absolute():
        return path
    return resolve_project_path(path)


def _first_existing_path(*paths: Path | None) -> Path | None:
    for path in paths:
        if path is not None and path.exists():
            return path
    for path in paths:
        if path is not None:
            return path
    return None
