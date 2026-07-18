"""Configurable, provisional image-quality assessment and basic gate."""

from __future__ import annotations

import io
import logging
import time
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app.utils.paths import PROJECT_ROOT


LOGGER = logging.getLogger(__name__)
CONFIG_PATH = PROJECT_ROOT / "configs" / "image_quality.yaml"
DEFAULT_CONFIG: dict[str, Any] = {
    "config_version": "1.0", "assessment_version": "1.0",
    "supported_formats": ["JPEG", "PNG", "BMP", "TIFF", "WEBP"], "supported_modes": ["L", "RGB", "RGBA"],
    "limits": {"max_file_size_bytes": 20 * 1024 * 1024, "max_pixel_count": 40_000_000, "min_width": 32, "min_height": 32},
    "thresholds": {"brightness_warning_min": 40.0, "brightness_warning_max": 215.0, "dark_pixel_value_max": 20, "bright_pixel_value_min": 235, "dark_pixel_ratio_warning": 0.50, "bright_pixel_ratio_warning": 0.50, "contrast_warning_min": 25.0, "sharpness_warning_min": 30.0},
    "weights": {"brightness": 0.20, "exposure": 0.25, "contrast": 0.25, "sharpness": 0.30},
    "policy": {
        "hard_reject_checks": ["file_size", "dimensions", "pixel_count", "format", "image_mode"],
        "soft_warning_checks": ["brightness", "dark_exposure", "bright_exposure", "contrast", "sharpness"],
    },
}


class ImageQualityDecodeError(ValueError):
    """Raised when bytes cannot be safely decoded as a supported image."""


@lru_cache(maxsize=1)
def load_quality_config() -> dict[str, Any]:
    """Load and validate configuration; invalid files fail explicitly."""
    if not CONFIG_PATH.exists():
        LOGGER.warning("Image quality config missing; using documented safe defaults")
        return _copy_config(DEFAULT_CONFIG)
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
        _validate_config(config)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise RuntimeError(f"Invalid image quality configuration: {exc}") from exc
    return config


def decode_and_assess_image(
    file_bytes: bytes,
    content_type: str | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Decode once, apply EXIF orientation, and return an assessment even on rejection."""
    started = time.perf_counter()
    cfg = config or load_quality_config()
    if not file_bytes:
        return None, _decode_rejection("empty_file", "文件为空，无法进行图像质量评估。", started, cfg)
    if len(file_bytes) > int(cfg["limits"]["max_file_size_bytes"]):
        return None, _decode_rejection("file_size", "文件大小超过安全上限。", started, cfg)
    if content_type and not content_type.startswith("image/"):
        return None, _decode_rejection("content_type", "上传内容不是图像类型。", started, cfg)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            opened = Image.open(io.BytesIO(file_bytes))
            image_format = str(opened.format or "").upper()
            width, height = opened.size
            if width * height > int(cfg["limits"]["max_pixel_count"]):
                opened.close()
                return None, _decode_rejection("pixel_count", "图像像素数量超过安全上限。", started, cfg, width, height, image_format)
            if getattr(opened, "n_frames", 1) != 1:
                opened.close()
                return None, _decode_rejection("multi_frame", "当前不支持多帧图像。", started, cfg, width, height, image_format)
            opened.load()
            image = ImageOps.exif_transpose(opened)
            image.load()
            if image is opened:
                image = opened.copy()
            opened.close()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        LOGGER.info("Image decode rejected reason=%s", type(exc).__name__)
        return None, _decode_rejection("decode", "文件损坏或无法解码为受支持的图像。", started, cfg)
    assessment = assess_image_quality(image, image_format=image_format, file_size_bytes=len(file_bytes), config=cfg)
    assessment["evaluation_time_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return image, assessment


def assess_image_quality(
    image: Image.Image,
    *,
    image_format: str | None = None,
    file_size_bytes: int | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assess deterministic global metrics; soft visual issues never reject by default."""
    started = time.perf_counter()
    cfg = config or load_quality_config()
    width, height = image.size
    original_mode = image.mode
    channel_count = len(image.getbands())
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    brightness = float(np.mean(gray)) if gray.size else None
    contrast = float(np.std(gray)) if gray.size else None
    dark_ratio = float(np.mean(gray <= float(cfg["thresholds"]["dark_pixel_value_max"]))) if gray.size else None
    bright_ratio = float(np.mean(gray >= float(cfg["thresholds"]["bright_pixel_value_min"]))) if gray.size else None
    sharpness = _sharpness(gray)
    checks = [
        _hard_check("file_size", file_size_bytes is None or file_size_bytes <= int(cfg["limits"]["max_file_size_bytes"]), file_size_bytes, {"max": cfg["limits"]["max_file_size_bytes"]}, "文件大小"),
        _hard_check("dimensions", width >= int(cfg["limits"]["min_width"]) and height >= int(cfg["limits"]["min_height"]), {"width": width, "height": height}, {"min_width": cfg["limits"]["min_width"], "min_height": cfg["limits"]["min_height"]}, "图像尺寸"),
        _hard_check("pixel_count", width * height <= int(cfg["limits"]["max_pixel_count"]), width * height, {"max": cfg["limits"]["max_pixel_count"]}, "像素数量"),
        _hard_check("format", not image_format or image_format in cfg["supported_formats"], image_format, cfg["supported_formats"], "图像格式"),
        _hard_check("image_mode", original_mode in cfg["supported_modes"], original_mode, cfg["supported_modes"], "图像模式"),
        _range_warning("brightness", brightness, float(cfg["thresholds"]["brightness_warning_min"]), float(cfg["thresholds"]["brightness_warning_max"]), "平均亮度偏离暂定范围。"),
        _max_warning("dark_exposure", dark_ratio, float(cfg["thresholds"]["dark_pixel_ratio_warning"]), "暗像素比例偏高，可能存在欠曝。"),
        _max_warning("bright_exposure", bright_ratio, float(cfg["thresholds"]["bright_pixel_ratio_warning"]), "亮像素比例偏高，可能存在过曝。"),
        _min_warning("contrast", contrast, float(cfg["thresholds"]["contrast_warning_min"]), "全局灰度对比度偏低。"),
        _min_warning("sharpness", sharpness, float(cfg["thresholds"]["sharpness_warning_min"]), "差分清晰度代理值偏低，图像可能模糊或纹理不足。"),
    ]
    checks = _apply_policy(checks, cfg)
    hard_failed = any(item["status"] == "fail" for item in checks)
    soft_warnings = [item for item in checks if item["status"] == "warning"]
    status = "reject" if hard_failed else ("warning" if soft_warnings else "pass")
    gate = "reject" if hard_failed else ("allow_with_warning" if soft_warnings else "allow")
    issues = [item["name"] for item in checks if item["status"] in {"warning", "fail"}]
    score = _score(checks, cfg)
    metrics = {
        "width": width, "height": height, "pixel_count": width * height,
        "image_mode": original_mode, "channel_count": channel_count,
        "brightness_mean": brightness, "dark_pixel_ratio": dark_ratio, "bright_pixel_ratio": bright_ratio,
        "contrast": contrast, "sharpness": sharpness,
        # Compatibility alias consumed by the current V1 frontend/report adapters.
        "brightness": brightness,
    }
    result = {
        "evaluated": True, "assessment_version": str(cfg["assessment_version"]), "status": status,
        "score": score, "gate_decision": gate, "metrics": metrics, "checks": checks, "issues": issues,
        "recommendation": _recommendation(status), "provisional": True,
        "evaluation_time_ms": round((time.perf_counter() - started) * 1000, 3),
        # Backward-compatible flat fields retained in result_json.
        "width": width, "height": height, "brightness": brightness, "contrast": contrast,
        "sharpness": sharpness, "quality_level": "good" if status == "pass" else ("review" if status == "warning" else "reject"),
    }
    return result


def structured_quality_payload(assessment: dict[str, Any]) -> dict[str, Any]:
    """Remove result_json compatibility aliases for the V1 quality API."""
    keys = (
        "evaluated", "assessment_version", "status", "score", "gate_decision", "metrics",
        "checks", "issues", "recommendation", "provisional", "evaluation_time_ms",
    )
    return {key: assessment.get(key) for key in keys}


def _decode_rejection(name: str, message: str, started: float, config: dict[str, Any], width: int | None = None, height: int | None = None, image_format: str | None = None) -> dict[str, Any]:
    return {
        "evaluated": False, "assessment_version": str(config.get("assessment_version", "1.0")),
        "status": "reject", "score": None, "gate_decision": "reject",
        "metrics": {"width": width, "height": height, "pixel_count": width * height if width and height else None, "image_mode": None, "channel_count": None, "format": image_format},
        "checks": [{"name": name, "status": "fail", "value": None, "threshold": None, "message": message}],
        "issues": [name], "recommendation": "请重新上传可解码且满足安全限制的单帧图像。",
        "provisional": True, "evaluation_time_ms": round((time.perf_counter() - started) * 1000, 3),
    }


def _sharpness(gray: np.ndarray) -> float | None:
    if gray.ndim != 2 or gray.shape[0] < 2 or gray.shape[1] < 2:
        return None
    return float(np.var(np.diff(gray, axis=1)) + np.var(np.diff(gray, axis=0)))


def _hard_check(name: str, passed: bool, value: Any, threshold: Any, label: str) -> dict[str, Any]:
    return {"name": name, "status": "pass" if passed else "fail", "value": value, "threshold": threshold, "message": f"{label}符合配置。" if passed else f"{label}不符合安全限制。"}


def _range_warning(name: str, value: float | None, lower: float, upper: float, message: str) -> dict[str, Any]:
    if value is None:
        return {"name": name, "status": "unavailable", "value": None, "threshold": {"min": lower, "max": upper}, "message": "指标无法计算。"}
    passed = lower <= value <= upper
    return {"name": name, "status": "pass" if passed else "warning", "value": value, "threshold": {"min": lower, "max": upper}, "message": "指标处于暂定范围。" if passed else message}


def _min_warning(name: str, value: float | None, threshold: float, message: str) -> dict[str, Any]:
    if value is None:
        return {"name": name, "status": "unavailable", "value": None, "threshold": {"min": threshold}, "message": "指标无法计算。"}
    return {"name": name, "status": "pass" if value >= threshold else "warning", "value": value, "threshold": {"min": threshold}, "message": "指标处于暂定范围。" if value >= threshold else message}


def _max_warning(name: str, value: float | None, threshold: float, message: str) -> dict[str, Any]:
    if value is None:
        return {"name": name, "status": "unavailable", "value": None, "threshold": {"max": threshold}, "message": "指标无法计算。"}
    return {"name": name, "status": "pass" if value <= threshold else "warning", "value": value, "threshold": {"max": threshold}, "message": "指标处于暂定范围。" if value <= threshold else message}


def _score(checks: list[dict[str, Any]], config: dict[str, Any]) -> float | None:
    by_name = {item["name"]: item for item in checks}
    groups = {
        "brightness": ["brightness"], "exposure": ["dark_exposure", "bright_exposure"],
        "contrast": ["contrast"], "sharpness": ["sharpness"],
    }
    total = 0.0
    used = 0.0
    for group, names in groups.items():
        values = [by_name[name]["status"] for name in names if by_name.get(name, {}).get("status") != "unavailable"]
        if not values:
            continue
        weight = float(config["weights"][group])
        factor = min(1.0 if status == "pass" else 0.5 for status in values)
        total += weight * factor
        used += weight
    return round(100.0 * total / used, 2) if used else None


def _apply_policy(checks: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    hard = set(config.get("policy", {}).get("hard_reject_checks", []))
    soft = set(config.get("policy", {}).get("soft_warning_checks", []))
    for item in checks:
        if item["status"] == "fail" and item["name"] not in hard:
            item["status"] = "warning"
        elif item["status"] == "warning" and item["name"] in hard:
            item["status"] = "fail"
        elif item["status"] == "warning" and item["name"] not in soft:
            item["message"] += "（该检查未列入当前 soft warning policy。）"
    return checks


def _recommendation(status: str) -> str:
    if status == "pass":
        return "基础质量检查通过，可继续模型推理；该结论不代表工业级质量认证。"
    if status == "warning":
        return "存在基础质量警告，允许继续推理，但建议复拍或结合人工复核谨慎解释结果。"
    return "输入不满足基础安全要求，请修正后重新上传。"


def _validate_config(config: dict[str, Any]) -> None:
    required = ("assessment_version", "supported_formats", "supported_modes", "limits", "thresholds", "weights", "policy")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"missing keys: {', '.join(missing)}")
    if sum(float(value) for value in config["weights"].values()) <= 0:
        raise ValueError("quality weights must have a positive sum")
    for key in ("max_file_size_bytes", "max_pixel_count", "min_width", "min_height"):
        if int(config["limits"].get(key, 0)) <= 0:
            raise ValueError(f"limits.{key} must be positive")


def _copy_config(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _copy_config(item) for key, item in value.items()}
    if isinstance(value, list):
        return list(value)
    return value
