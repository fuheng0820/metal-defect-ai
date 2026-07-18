"""Unified CPU-only ImageQualityAssessmentV1 evaluator used by shadow audits."""

from __future__ import annotations

import io
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any, BinaryIO, Mapping

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from backend.app.schemas.image_quality import (
    ImageMetadataV1,
    ImageQualityAssessmentV1,
    ImageQualityIssueV1,
    ImageQualityMetricsV1,
)
from backend.app.services.image_quality_policy import (
    ImageQualityConfigurationError,
    assess_metrics,
    load_policy_config,
    validate_policy_config,
)

ImageSource = bytes | bytearray | io.BytesIO | BinaryIO | Image.Image | Path | os.PathLike[str]
_STARTUP_CONFIG = load_policy_config()


def evaluate_image_quality(
    image_source: ImageSource,
    profile: str = "inference",
    metadata: Mapping[str, Any] | ImageMetadataV1 | None = None,
    *,
    config: Mapping[str, Any] | None = None,
    file_size_bytes: int | None = None,
) -> ImageQualityAssessmentV1:
    """Decode once, compute canonical metrics once, then delegate all decisions to policy."""
    started = time.perf_counter()
    cfg = dict(config) if config is not None else _STARTUP_CONFIG
    validate_policy_config(cfg)
    if profile not in cfg["profiles"]:
        return _evaluation_failure(cfg, profile, "The requested quality profile is unavailable.", started)
    profile_config = cfg["profiles"][profile]
    base_metadata = metadata if isinstance(metadata, ImageMetadataV1) else ImageMetadataV1.model_validate(metadata or {})
    try:
        image, file_size, decoded_metadata, acquisition_warnings = _decode_source(
            image_source, profile_config, base_metadata, file_size_override=file_size_bytes,
        )
    except _DecodeRejected as exc:
        return _decode_rejection(cfg, profile, exc, base_metadata, started)
    except ImageQualityConfigurationError:
        raise
    except Exception:
        return _evaluation_failure(cfg, profile, "Image quality evaluation failed safely.", started)

    try:
        metrics, estimated_peak_bytes = _compute_metrics(image, file_size, cfg["metric_parameters"])
        assessment = assess_metrics(metrics, profile=profile, config=cfg, image_metadata=decoded_metadata)
        extensions = dict(assessment.extensions)
        extensions.update({
            "evaluation_time_ms": round((time.perf_counter() - started) * 1000.0, 3),
            "estimated_peak_array_bytes": estimated_peak_bytes,
            "metric_definition_version": "image-quality-metrics-v1.0.0",
        })
        return assessment.model_copy(update={
            "acquisition_warnings": acquisition_warnings,
            "extensions": extensions,
        })
    except Exception:
        return _evaluation_failure(cfg, profile, "Image metric computation failed safely.", started)
    finally:
        image.close()


class _DecodeRejected(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        action: str,
        *,
        metric: str | None = None,
        observed: Any = None,
        threshold: Any = None,
        operator: str = "invalid",
        partial_metrics: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.action = action
        self.metric = metric
        self.observed = observed
        self.threshold = threshold
        self.operator = operator
        self.partial_metrics = dict(partial_metrics or {})


def _decode_source(
    source: ImageSource,
    profile: Mapping[str, Any],
    metadata: ImageMetadataV1,
    *,
    file_size_override: int | None = None,
) -> tuple[Image.Image, int | None, ImageMetadataV1, list[str]]:
    file_size: int | None = file_size_override
    owned: Image.Image | None = None
    source_label = metadata.source
    filename = metadata.filename
    if isinstance(source, Image.Image):
        opened = source
        source_label = source_label or "pil_image"
        _check_file_size(file_size, profile)
    else:
        payload: bytes
        if isinstance(source, (str, Path, os.PathLike)):
            path = Path(source)
            filename = filename or path.name
            source_label = source_label or "internal_file"
            try:
                file_size = path.stat().st_size
            except OSError as exc:
                raise _DecodeRejected("IMAGE_DECODE_FAILED", "The internal image source could not be read.", "Verify the internal image source.") from exc
            _check_file_size(file_size, profile)
            try:
                payload = path.read_bytes()
            except OSError as exc:
                raise _DecodeRejected("IMAGE_DECODE_FAILED", "The internal image source could not be read.", "Verify the internal image source.") from exc
        elif isinstance(source, (bytes, bytearray)):
            payload = bytes(source)
            file_size = len(payload)
            source_label = source_label or "bytes"
        elif hasattr(source, "read"):
            try:
                current = source.tell() if hasattr(source, "tell") else None
                payload = source.read()
                if current is not None and hasattr(source, "seek"):
                    source.seek(current)
            except (OSError, ValueError, TypeError) as exc:
                raise _DecodeRejected("IMAGE_DECODE_FAILED", "The image stream could not be read.", "Provide a readable binary image stream.") from exc
            if not isinstance(payload, (bytes, bytearray)):
                raise _DecodeRejected("IMAGE_DECODE_FAILED", "The image stream did not return bytes.", "Provide a binary image stream.")
            payload = bytes(payload)
            file_size = len(payload)
            source_label = source_label or "byte_stream"
        else:
            raise TypeError("image_source must be bytes, a binary stream, PIL.Image, or an internal Path")
        if not payload:
            raise _DecodeRejected("IMAGE_EMPTY", "The image payload is empty.", "Upload a non-empty image.", metric="file_size_bytes", observed=0, threshold={"min": 1}, operator="<", partial_metrics={"file_size_bytes": 0, "decode_success": False})
        _check_file_size(file_size, profile)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                owned = Image.open(io.BytesIO(payload))
                opened = owned
                _check_dimensions(opened.size, profile)
                if getattr(opened, "n_frames", 1) != 1:
                    raise _DecodeRejected("IMAGE_UNSUPPORTED_CHANNELS", "Multi-frame images are not supported by V1.", "Export a single-frame image.", metric="frame_count", observed=getattr(opened, "n_frames", None), threshold=1, operator="!=")
                opened.load()
        except _DecodeRejected:
            if owned is not None:
                owned.close()
            raise
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            if owned is not None:
                owned.close()
            code = "IMAGE_TOO_LARGE" if isinstance(exc, (Image.DecompressionBombError, Image.DecompressionBombWarning)) else "IMAGE_DECODE_FAILED"
            message = "The image exceeds safe decompression limits." if code == "IMAGE_TOO_LARGE" else "The payload is not a complete decodable image."
            raise _DecodeRejected(code, message, "Resize or safely re-export the image." if code == "IMAGE_TOO_LARGE" else "Re-export or upload a supported, complete image.", metric="decode_success", observed=False, threshold=True, operator="!=", partial_metrics={"file_size_bytes": file_size, "decode_success": False}) from exc

    try:
        _check_dimensions(opened.size, profile)
        orientation = _exif_orientation(opened)
        transposed = ImageOps.exif_transpose(opened)
        transposed.load()
        image = transposed.copy()
    except _DecodeRejected:
        if owned is not None:
            owned.close()
        raise
    except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        if owned is not None:
            owned.close()
        raise _DecodeRejected("IMAGE_DECODE_FAILED", "The image could not be decoded completely.", "Re-export or upload a complete image.", metric="decode_success", observed=False, threshold=True, operator="!=", partial_metrics={"file_size_bytes": file_size, "decode_success": False}) from exc
    finally:
        if owned is not None:
            owned.close()

    acquisition_warnings: list[str] = []
    if orientation not in (None, 1):
        acquisition_warnings.append(f"EXIF orientation {orientation} was normalized before metric computation.")
    decoded_metadata = ImageMetadataV1(
        filename=filename,
        content_type=metadata.content_type,
        image_format=str(getattr(opened, "format", None) or metadata.image_format or "") or None,
        color_mode=image.mode,
        frame_count=1,
        source=source_label,
    )
    return image, file_size, decoded_metadata, acquisition_warnings


def _check_file_size(file_size: int | None, profile: Mapping[str, Any]) -> None:
    maximum = int(profile["file_size"]["reject_max_bytes"])
    if file_size is not None and file_size > maximum:
        raise _DecodeRejected("IMAGE_FILE_TOO_LARGE", "The image file exceeds the configured safety limit.", "Compress or resize the image.", metric="file_size_bytes", observed=file_size, threshold={"max": maximum}, operator=">", partial_metrics={"file_size_bytes": file_size, "decode_success": False})


def _check_dimensions(size: tuple[int, int], profile: Mapping[str, Any]) -> None:
    width, height = size
    dimensions = profile["dimensions"]
    pixels = width * height
    partial = {"width_px": width, "height_px": height, "aspect_ratio": width / height if height else None, "decode_success": False}
    if width <= 0 or height <= 0:
        raise _DecodeRejected("IMAGE_EMPTY", "The decoded image has no valid pixels.", "Upload a valid non-empty image.", metric="dimensions", observed=[width, height], threshold={"min": 1}, operator="<", partial_metrics=partial)
    if width > dimensions["max_width_px"] or height > dimensions["max_height_px"] or pixels > dimensions["max_pixel_count"]:
        raise _DecodeRejected("IMAGE_TOO_LARGE", "The decoded image dimensions exceed the safety limit.", "Resize the image within configured safety limits.", metric="dimensions", observed=[width, height], threshold=dimensions, operator=">", partial_metrics=partial)


def _compute_metrics(image: Image.Image, file_size: int | None, parameters: Mapping[str, Any]) -> tuple[ImageQualityMetricsV1, int]:
    width, height = image.size
    original_mode = image.mode
    channel_count, bit_depth = _mode_characteristics(image)
    gray, rgb, alpha, cleanup_warning = _normalized_arrays(image, bit_depth)
    if not gray.size:
        raise ValueError("decoded image has no pixels")
    low = _finite_float(np.percentile(gray, float(parameters["percentile_low"])))
    high = _finite_float(np.percentile(gray, float(parameters["percentile_high"])))
    gradient = _gradient_magnitude(gray)
    laplacian = _laplacian(gray)
    histogram = np.bincount(np.asarray(np.rint(gray), dtype=np.uint8).ravel(), minlength=256).astype(np.float64)
    probabilities = histogram[histogram > 0] / gray.size
    entropy = _finite_float(-np.sum(probabilities * np.log2(probabilities)))
    grayscale_fraction: float | None
    if rgb is None:
        grayscale_fraction = 1.0
    else:
        spread = np.max(rgb, axis=2) - np.min(rgb, axis=2)
        grayscale_fraction = _finite_float(np.mean(spread <= float(parameters["grayscale_tolerance"])))
    alpha_fraction = _finite_float(np.mean(alpha < 255.0)) if alpha is not None else None
    values = {
        "width_px": width,
        "height_px": height,
        "aspect_ratio": _finite_float(width / height),
        "file_size_bytes": file_size,
        "mean_brightness": _finite_float(np.mean(gray)),
        "brightness_percentile_low": low,
        "brightness_percentile_high": high,
        "contrast_std": _finite_float(np.std(gray)),
        "dynamic_range": _finite_float(high - low),
        "sharpness_laplacian_variance": _finite_float(np.var(laplacian)) if laplacian.size else 0.0,
        "entropy": entropy,
        "clipped_dark_ratio": _finite_float(np.mean(gray <= float(parameters["clipped_dark_max"]))),
        "clipped_bright_ratio": _finite_float(np.mean(gray >= float(parameters["clipped_bright_min"]))),
        "near_uniform_ratio": _finite_float(np.mean(gradient <= float(parameters["near_uniform_gradient_max"]))),
        "edge_density": _finite_float(np.mean(gradient >= float(parameters["edge_gradient_min"]))),
        "grayscale_fraction": grayscale_fraction,
        "alpha_fraction": alpha_fraction,
        "decode_success": True,
        "channel_count": channel_count,
        "bit_depth": bit_depth,
    }
    if cleanup_warning:
        values = _clean_numeric_mapping(values)
    peak = int(gray.nbytes + gradient.nbytes + laplacian.nbytes + (rgb.nbytes if rgb is not None else 0) + (alpha.nbytes if alpha is not None else 0))
    return ImageQualityMetricsV1.model_validate(values), peak


def _normalized_arrays(image: Image.Image, bit_depth: int) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]:
    cleanup = False
    if image.mode.startswith("I;16") or image.mode == "I":
        raw = np.asarray(image, dtype=np.float64)
        cleanup = not bool(np.all(np.isfinite(raw)))
        raw = np.nan_to_num(raw, nan=0.0, posinf=65535.0, neginf=0.0)
        maximum = 65535.0 if bit_depth == 16 else max(255.0, float(np.max(raw)))
        gray = np.clip(raw, 0.0, maximum) * (255.0 / maximum)
        return np.asarray(gray, dtype=np.float32), None, None, cleanup
    if image.mode == "F":
        raw = np.asarray(image, dtype=np.float64)
        cleanup = not bool(np.all(np.isfinite(raw)))
        raw = np.nan_to_num(raw, nan=0.0, posinf=255.0, neginf=0.0)
        gray = np.asarray(np.clip(raw, 0.0, 255.0), dtype=np.float32)
        return gray, None, None, cleanup
    has_transparency = image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info)
    alpha = np.asarray(image.convert("RGBA"), dtype=np.float32)[:, :, 3] if has_transparency else None
    if image.mode in {"L", "1"}:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        return gray, None, alpha, cleanup
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    return gray, rgb, alpha, cleanup


def _mode_characteristics(image: Image.Image) -> tuple[int, int]:
    if image.mode == "P":
        return (4 if "transparency" in image.info else 3), 8
    if image.mode in {"RGBA", "CMYK"}:
        return 4, 8
    if image.mode in {"RGB", "YCbCr", "LAB", "HSV"}:
        return 3, 8
    if image.mode == "LA":
        return 2, 8
    if image.mode.startswith("I;16"):
        return 1, 16
    if image.mode in {"I", "F"}:
        return 1, 32 if image.mode == "F" else 16
    return len(image.getbands()), 1 if image.mode == "1" else 8


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    gx = np.zeros_like(gray, dtype=np.float32)
    gy = np.zeros_like(gray, dtype=np.float32)
    if gray.shape[1] > 1:
        gx[:, 1:] = np.abs(np.diff(gray, axis=1))
    if gray.shape[0] > 1:
        gy[1:, :] = np.abs(np.diff(gray, axis=0))
    return np.maximum(gx, gy)


def _laplacian(gray: np.ndarray) -> np.ndarray:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return np.empty((0, 0), dtype=np.float32)
    center = gray[1:-1, 1:-1]
    return gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * center


def _exif_orientation(image: Image.Image) -> int | None:
    try:
        value = image.getexif().get(274)
        return int(value) if value is not None else None
    except (AttributeError, TypeError, ValueError):
        return None


def _finite_float(value: Any, digits: int = 6) -> float:
    result = float(value)
    if not math.isfinite(result):
        return 0.0
    return round(result, digits)


def _clean_numeric_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, float) and not math.isfinite(value):
            cleaned[key] = None
        else:
            cleaned[key] = value
    return cleaned


def _decode_rejection(config: Mapping[str, Any], profile: str, error: _DecodeRejected, metadata: ImageMetadataV1, started: float) -> ImageQualityAssessmentV1:
    partial = ImageQualityMetricsV1.model_validate(error.partial_metrics)
    issue = ImageQualityIssueV1(code=error.code, severity="error", metric=error.metric, observed_value=error.observed, threshold=error.threshold, operator=error.operator, message=error.message, blocking=True, recommended_action=error.action)
    return ImageQualityAssessmentV1(
        status="reject",
        decision="block_inference",
        metrics=partial,
        issues=[issue],
        thresholds={"config_version": config["config_version"], "profile": profile},
        image_metadata=metadata,
        recommended_actions=[error.action],
        evaluator_version=str(config["evaluator_version"]),
        provisional=bool(config.get("provisional", True)),
        extensions={"threshold_profile": profile, "evaluation_time_ms": round((time.perf_counter() - started) * 1000.0, 3)},
    )


def _evaluation_failure(config: Mapping[str, Any], profile: str, message: str, started: float) -> ImageQualityAssessmentV1:
    issue = ImageQualityIssueV1(code="IMAGE_QUALITY_EVALUATION_FAILED", severity="warning", metric=None, observed_value=None, threshold=None, operator="unavailable", message=message, blocking=False, recommended_action="Review evaluator configuration and retry quality evaluation.")
    return ImageQualityAssessmentV1(
        status="failed",
        decision="unavailable",
        issues=[issue],
        thresholds={"config_version": config.get("config_version"), "profile": profile},
        evaluator_version=str(config.get("evaluator_version", "unknown")),
        provisional=True,
        extensions={"threshold_profile": profile, "evaluation_time_ms": round((time.perf_counter() - started) * 1000.0, 3)},
    )
