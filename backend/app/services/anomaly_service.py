"""Thread-safe runtime integration for the explicitly active PatchCore model."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from PIL import Image

from ai_engine.anomaly.patchcore_detector import PatchCoreDetector, PatchCoreError, save_heatmap
from backend.app.database.sqlite import fetch_all, fetch_one
from backend.app.utils.paths import PROJECT_ROOT, path_to_url


LOGGER = logging.getLogger(__name__)
RUNTIME_CONFIG_PATH = PROJECT_ROOT / "configs" / "patchcore_runtime.yaml"
_LOCK = threading.RLock()
_CACHED_DETECTOR: PatchCoreDetector | None = None
_CACHED_MODEL_KEY: tuple[str, str, str] | None = None
_LAST_LOAD_ERROR: str | None = None
_LAST_ERROR_MODEL_ID: str | None = None
_LAST_LOAD_DURATION_MS: float | None = None
_LAST_DEVICE: str | None = None


def run_anomaly_inference(image: Image.Image, output_dir: str | Path) -> dict[str, Any]:
    """Run PatchCore or return an exact fail-open state without fabricated output."""
    runtime = _runtime_config()
    base = {
        "enabled": False,
        "executed": False,
        "status": "not_configured",
        "model_id": None,
        "model_name": None,
        "model_version": None,
        "anomaly_score": None,
        "threshold": None,
        "is_anomalous": None,
        "provisional": True,
        "anomaly_heatmap_url": None,
        "duration_ms": 0.0,
        "load_duration_ms": None,
        "device": None,
        "cache_hit": False,
        "warnings": [],
        "message": "No active PatchCore model is configured.",
    }
    if not runtime["enabled"]:
        return {**base, "status": "disabled", "message": "PatchCore runtime is disabled by configuration."}
    model = _active_model()
    if not model:
        return base
    result = {
        **base,
        "enabled": True,
        "status": "unavailable",
        "model_id": model["id"],
        "model_name": model["name"],
        "model_version": model.get("version"),
        "message": "The active PatchCore model could not be executed.",
    }
    started = time.perf_counter()
    warnings: list[str] = []
    try:
        with _LOCK:
            detector, cache_hit, load_ms, load_warnings = _get_or_load(model, runtime)
            warnings.extend(load_warnings)
            inference = _infer_with_optional_fallback(detector, model, image, runtime, warnings)
        elapsed_ms = (time.perf_counter() - started) * 1000
        heatmap_url = None
        if runtime["save_anomaly_heatmap"]:
            try:
                destination = Path(output_dir) / "anomaly_heatmap.png"
                temporary = destination.with_name(".anomaly_heatmap.tmp.png")
                save_heatmap(inference.anomaly_map, temporary)
                temporary.replace(destination)
                candidate_url = path_to_url(destination)
                if not candidate_url.startswith("/storage/outputs/"):
                    raise ValueError("Anomaly heatmap destination is outside public output storage")
                heatmap_url = candidate_url
            except Exception as exc:  # score remains valid if visualization storage fails
                warnings.append(f"ANOMALY_HEATMAP_SAVE_FAILED: {exc}")
                temporary = Path(output_dir) / ".anomaly_heatmap.tmp.png"
                temporary.unlink(missing_ok=True)
        if elapsed_ms / 1000 > runtime["inference_timeout"]:
            warnings.append("PATCHCORE_INFERENCE_EXCEEDED_CONFIGURED_TIMEOUT")
        no_threshold = inference.threshold is None
        message = (
            "异常分数已计算，但模型尚未完成独立阈值标定，不能据此自动判断异常或正常。"
            if no_threshold
            else "PatchCore anomaly score was computed using the artifact threshold; the score is not a probability."
        )
        return {
            **result,
            "executed": True,
            "status": "succeeded",
            "anomaly_score": inference.anomaly_score,
            "threshold": inference.threshold,
            "is_anomalous": inference.is_anomalous,
            "provisional": True if no_threshold else inference.provisional,
            "anomaly_heatmap_url": heatmap_url,
            "duration_ms": round(elapsed_ms, 3),
            "load_duration_ms": load_ms,
            "device": str(detector.device),
            "cache_hit": cache_hit,
            "warnings": warnings,
            "message": message,
            "score_normalization": inference.score_normalization,
            "memory_bank_size": int(detector.memory_bank.shape[0]) if detector.memory_bank is not None else None,
            "input_size": detector.config.input_size if detector.config else None,
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        warning = f"PATCHCORE_FAILED: {exc}"
        LOGGER.warning("PatchCore fail-open model_id=%s error=%s", model.get("id"), exc, exc_info=True)
        if not runtime["fail_open"]:
            raise
        return {**result, "status": "failed", "duration_ms": elapsed_ms, "warnings": [*warnings, warning], "message": str(exc)}


def runtime_health() -> dict[str, Any]:
    runtime = _runtime_config()
    registered = fetch_all(
        "SELECT id FROM models WHERE task_type = 'anomaly_detection' AND algorithm_type = 'PatchCore' AND validated = 1"
    )
    active = _active_model()
    with _LOCK:
        loaded = bool(_CACHED_DETECTOR and _CACHED_DETECTOR.is_loaded)
        cached_id = _CACHED_MODEL_KEY[0] if _CACHED_MODEL_KEY else None
        bank_shape = (
            list(_CACHED_DETECTOR.memory_bank.shape)
            if loaded and _CACHED_DETECTOR and _CACHED_DETECTOR.memory_bank is not None
            else None
        )
    return {
        "runtime_enabled": runtime["enabled"],
        "registered_model_count": len(registered),
        "active_model_id": active.get("id") if active else None,
        "active_model_validated": bool(active and active.get("validated")),
        "artifact_integrity": (
            "failed"
            if active and _LAST_LOAD_ERROR and _LAST_ERROR_MODEL_ID == active.get("id")
            else ("validated" if active and active.get("validated") else ("not_configured" if not active else "invalid"))
        ),
        "loaded": loaded and cached_id == (active.get("id") if active else None),
        "device": _LAST_DEVICE,
        "memory_bank_shape": bank_shape,
        "threshold_status": (active.get("metadata") or {}).get("threshold_status") if active else None,
        "last_load_duration_ms": _LAST_LOAD_DURATION_MS,
        "last_load_error": _LAST_LOAD_ERROR if active and _LAST_ERROR_MODEL_ID == active.get("id") else None,
        "allow_cpu_fallback": runtime["allow_cpu_fallback"],
    }


def clear_model_cache() -> None:
    global _CACHED_DETECTOR, _CACHED_MODEL_KEY
    with _LOCK:
        if _CACHED_DETECTOR:
            _CACHED_DETECTOR.unload()
        _CACHED_DETECTOR = None
        _CACHED_MODEL_KEY = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _get_or_load(model: dict[str, Any], runtime: dict[str, Any]) -> tuple[PatchCoreDetector, bool, float, list[str]]:
    global _CACHED_DETECTOR, _CACHED_MODEL_KEY, _LAST_LOAD_ERROR, _LAST_ERROR_MODEL_ID, _LAST_LOAD_DURATION_MS, _LAST_DEVICE
    key = (str(model["id"]), str(model.get("config_digest") or ""), str(runtime["device"]))
    if runtime["model_cache_enabled"] and _CACHED_DETECTOR and _CACHED_DETECTOR.is_loaded and _CACHED_MODEL_KEY == key:
        return _CACHED_DETECTOR, True, 0.0, []
    clear_model_cache()
    started = time.perf_counter()
    warnings: list[str] = []
    try:
        detector = PatchCoreDetector().load_model(_artifact_path(model), runtime["device"])
    except Exception as exc:
        if not runtime["allow_cpu_fallback"] or str(runtime["device"]).lower() == "cpu":
            _LAST_LOAD_ERROR = str(exc)
            _LAST_ERROR_MODEL_ID = str(model["id"])
            raise
        warnings.append(f"PATCHCORE_CPU_FALLBACK_AFTER_LOAD_FAILURE: {exc}")
        try:
            detector = PatchCoreDetector().load_model(_artifact_path(model), "cpu")
        except Exception as fallback_exc:
            _LAST_LOAD_ERROR = str(fallback_exc)
            _LAST_ERROR_MODEL_ID = str(model["id"])
            raise
    load_ms = round((time.perf_counter() - started) * 1000, 3)
    _LAST_LOAD_ERROR = None
    _LAST_ERROR_MODEL_ID = None
    _LAST_LOAD_DURATION_MS = load_ms
    _LAST_DEVICE = str(detector.device)
    if runtime["model_cache_enabled"]:
        _CACHED_DETECTOR = detector
        _CACHED_MODEL_KEY = key
    return detector, False, load_ms, warnings


def _infer_with_optional_fallback(
    detector: PatchCoreDetector,
    model: dict[str, Any],
    image: Image.Image,
    runtime: dict[str, Any],
    warnings: list[str],
):
    try:
        return detector.infer(image)
    except (torch.cuda.OutOfMemoryError, PatchCoreError, RuntimeError) as exc:
        if detector.device.type != "cuda" or not runtime["allow_cpu_fallback"]:
            raise
        warnings.append(f"PATCHCORE_CPU_FALLBACK_AFTER_INFERENCE_FAILURE: {exc}")
        clear_model_cache()
        cpu_detector = PatchCoreDetector().load_model(_artifact_path(model), "cpu")
        global _CACHED_DETECTOR, _CACHED_MODEL_KEY, _LAST_DEVICE
        if runtime["model_cache_enabled"]:
            _CACHED_DETECTOR = cpu_detector
            _CACHED_MODEL_KEY = (
                str(model["id"]),
                str(model.get("config_digest") or ""),
                str(runtime["device"]),
            )
        _LAST_DEVICE = "cpu"
        return cpu_detector.infer(image)


def _active_model() -> dict[str, Any] | None:
    row = fetch_one(
        "SELECT * FROM models WHERE is_active = 1 AND validated = 1 AND task_type = 'anomaly_detection' AND algorithm_type = 'PatchCore' LIMIT 1"
    )
    if not row:
        return None
    row["validated"] = bool(row.get("validated"))
    try:
        import json
        row["metadata"] = json.loads(row.get("metadata_json") or "{}")
    except (TypeError, ValueError):
        row["metadata"] = {}
    return row


def _artifact_path(model: dict[str, Any]) -> Path:
    path = Path(str(model.get("artifact_path") or ""))
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def _runtime_config() -> dict[str, Any]:
    defaults = {
        "runtime_version": "1.0",
        "enabled": True,
        "device": "auto",
        "allow_cpu_fallback": True,
        "model_cache_enabled": True,
        "save_anomaly_heatmap": True,
        "inference_timeout": 30.0,
        "fail_open": True,
        "output_format": "png",
    }
    try:
        with RUNTIME_CONFIG_PATH.open("r", encoding="utf-8") as handle:
            value = yaml.safe_load(handle) or {}
    except OSError:
        value = {}
    if isinstance(value, dict):
        defaults.update({key: value[key] for key in defaults if key in value})
    if defaults["output_format"] != "png":
        raise ValueError("PatchCore runtime output_format must be png")
    defaults["inference_timeout"] = max(0.1, float(defaults["inference_timeout"]))
    return defaults
