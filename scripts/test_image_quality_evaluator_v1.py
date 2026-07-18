"""Boundary and compatibility tests for the unified V1 evaluator."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.image_quality_evaluator import evaluate_image_quality  # noqa: E402
from backend.app.services.image_quality_legacy_adapter import image_quality_v1_to_legacy_dict, legacy_quality_to_v1  # noqa: E402
from backend.app.services.image_quality_policy import ImageQualityConfigurationError, load_policy_config, validate_policy_config  # noqa: E402
from scripts.audit_image_quality_v1 import run_audit, synthetic_inputs  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def encoded(image: Image.Image, image_format: str = "PNG", *, exif: Image.Exif | None = None) -> bytes:
    buffer = io.BytesIO()
    kwargs = {"exif": exif} if exif is not None else {}
    image.save(buffer, format=image_format, **kwargs)
    return buffer.getvalue()


def texture(size: tuple[int, int] = (128, 128)) -> Image.Image:
    y, x = np.indices((size[1], size[0]))
    values = np.asarray((x * 17 + y * 31 + (x * y) % 47) % 256, dtype=np.uint8)
    return Image.fromarray(values, "L")


def issue_codes(assessment) -> set[str]:
    return {issue.code for issue in assessment.issues}


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expect(exc_type: type[Exception], function, message: str) -> None:
    try:
        function()
    except exc_type:
        print(f"[OK] {message}")
        return
    raise AssertionError(message)


def main() -> int:
    config = load_policy_config()
    check(load_policy_config() is config, "validated evaluator configuration is cached")
    source = texture().convert("RGB")
    payload = encoded(source)
    normal = evaluate_image_quality(payload)
    check(normal.status in {"pass", "warning"} and normal.metrics.decode_success, "normal textured RGB decodes and evaluates")
    check(set(normal.metrics.model_dump()) == {
        "width_px", "height_px", "aspect_ratio", "file_size_bytes", "mean_brightness",
        "brightness_percentile_low", "brightness_percentile_high", "contrast_std", "dynamic_range",
        "sharpness_laplacian_variance", "entropy", "clipped_dark_ratio", "clipped_bright_ratio",
        "near_uniform_ratio", "edge_density", "grayscale_fraction", "alpha_fraction", "decode_success",
        "channel_count", "bit_depth",
    }, "all 20 canonical metrics are present")
    check(normal.metrics.brightness_percentile_low <= normal.metrics.mean_brightness <= normal.metrics.brightness_percentile_high, "brightness and percentiles share the 0-255 grayscale scale")
    check(normal.metrics.dynamic_range == round(normal.metrics.brightness_percentile_high - normal.metrics.brightness_percentile_low, 6), "dynamic range is P99 minus P1")
    check(normal.metrics.sharpness_laplacian_variance is not None and normal.metrics.sharpness_laplacian_variance >= 0, "Laplacian variance is finite and non-negative")
    check(0 <= normal.metrics.entropy <= 8 and 0 <= normal.metrics.edge_density <= 1, "entropy and edge density are bounded")

    for mode in ("RGB", "L", "RGBA"):
        image = texture().convert(mode)
        if mode == "RGBA":
            image.putalpha(255)
        result = evaluate_image_quality(encoded(image))
        check(result.metrics.channel_count == {"RGB": 3, "L": 1, "RGBA": 4}[mode], f"{mode} channel count is canonical")
    palette = texture().quantize(colors=32)
    palette_result = evaluate_image_quality(encoded(palette))
    check(palette_result.metrics.channel_count == 3 and palette_result.image_metadata.color_mode == "P", "palette image is safely materialized without losing source mode")

    sixteen_array = np.tile(np.linspace(0, 65535, 128, dtype=np.uint16), (64, 1))
    sixteen = evaluate_image_quality(encoded(Image.fromarray(sixteen_array)))
    check(sixteen.metrics.bit_depth == 16 and 120 <= sixteen.metrics.mean_brightness <= 135, "16-bit image uses full-range conversion to 0-255")

    exif = Image.Exif()
    exif[274] = 6
    oriented = evaluate_image_quality(encoded(texture((40, 80)).convert("RGB"), "JPEG", exif=exif))
    check((oriented.metrics.width_px, oriented.metrics.height_px) == (80, 40), "EXIF orientation is applied before metrics")
    check(any("EXIF orientation" in warning for warning in oriented.acquisition_warnings), "EXIF normalization is auditable")

    empty = evaluate_image_quality(b"")
    non_image = evaluate_image_quality(b"not an image")
    jpeg = encoded(source, "JPEG")
    truncated = evaluate_image_quality(jpeg[: len(jpeg) // 2])
    check(empty.status == "reject" and "IMAGE_EMPTY" in issue_codes(empty), "empty payload rejects")
    check(non_image.status == "reject" and "IMAGE_DECODE_FAILED" in issue_codes(non_image), "non-image payload rejects")
    check(truncated.status == "reject" and "IMAGE_DECODE_FAILED" in issue_codes(truncated), "truncated payload rejects")

    old_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 100
        bomb = evaluate_image_quality(encoded(texture((20, 20))))
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit
    check(bomb.status == "reject" and "IMAGE_TOO_LARGE" in issue_codes(bomb), "Pillow decompression-bomb warning is converted to a safe rejection")

    too_large_config = copy.deepcopy(config)
    too_large_config["profiles"]["inference"]["dimensions"]["max_width_px"] = 100
    too_large_config["profiles"]["inference"]["dimensions"]["max_height_px"] = 100
    too_large_config["profiles"]["inference"]["dimensions"]["max_pixel_count"] = 10_000
    oversized = evaluate_image_quality(payload, config=too_large_config)
    check(oversized.status == "reject" and "IMAGE_TOO_LARGE" in issue_codes(oversized), "configured dimensions reject before pixel materialization")
    tiny = evaluate_image_quality(encoded(texture((8, 8))))
    aspect = evaluate_image_quality(encoded(texture((1024, 32))))
    check(tiny.status == "reject" and "IMAGE_TOO_SMALL" in issue_codes(tiny), "extremely small image rejects through policy")
    check(aspect.status == "reject" and "IMAGE_ASPECT_RATIO_OUT_OF_RANGE" in issue_codes(aspect), "extreme aspect ratio rejects")

    black = evaluate_image_quality(encoded(Image.new("RGB", (64, 64), "black")))
    white = evaluate_image_quality(encoded(Image.new("RGB", (64, 64), "white")))
    gray = evaluate_image_quality(encoded(Image.new("RGB", (64, 64), (128, 128, 128))))
    low_contrast = evaluate_image_quality(encoded(Image.fromarray(np.tile(np.arange(120, 136, dtype=np.uint8), (64, 4)), "L")))
    blurred = evaluate_image_quality(encoded(texture().filter(ImageFilter.GaussianBlur(radius=10))))
    noise = evaluate_image_quality(encoded(Image.fromarray(np.random.default_rng(42).integers(0, 256, (128, 128), dtype=np.uint8), "L")))
    check("IMAGE_LOW_BRIGHTNESS" in issue_codes(black) and "IMAGE_HIGH_BRIGHTNESS" in issue_codes(white), "black and white trigger directional brightness issues")
    check("IMAGE_LOW_INFORMATION" in issue_codes(gray) and "IMAGE_NEAR_UNIFORM" in issue_codes(gray), "near-uniform solid gray is identified")
    check("IMAGE_LOW_CONTRAST" in issue_codes(low_contrast), "low contrast is identified")
    check("IMAGE_BLURRED" in issue_codes(blurred) or "IMAGE_LOW_INFORMATION" in issue_codes(blurred), "blurred texture is identified")
    check(noise.metrics.edge_density > normal.metrics.edge_density and noise.metrics.entropy > 7, "high noise has high edge density and entropy")

    transparent_image = source.convert("RGBA")
    transparent_image.putalpha(0)
    transparent = evaluate_image_quality(encoded(transparent_image))
    check(transparent.metrics.alpha_fraction == 1.0 and "IMAGE_ALPHA_EXCESSIVE" in issue_codes(transparent), "excessive alpha is measured and rejected")
    unsupported = evaluate_image_quality(encoded(texture().convert("LA")))
    check(unsupported.status == "reject" and "IMAGE_UNSUPPORTED_CHANNELS" in issue_codes(unsupported), "unsupported two-channel image rejects")

    boundary_metrics = normal.metrics.model_copy(update={"mean_brightness": 40.0})
    from backend.app.services.image_quality_policy import assess_metrics  # local import keeps test setup readable
    boundary = assess_metrics(boundary_metrics, config=config)
    warning = assess_metrics(boundary_metrics.model_copy(update={"mean_brightness": 39.999}), config=config)
    rejected = assess_metrics(boundary_metrics.model_copy(update={"mean_brightness": 4.999}), config=config)
    check("IMAGE_LOW_BRIGHTNESS" not in issue_codes(boundary), "warning boundary itself is inclusive")
    check(warning.status == "warning" and rejected.status == "reject", "warning and reject boundaries remain ordered")

    profile_image = encoded(texture((48, 48)).convert("RGB"))
    inference = evaluate_image_quality(profile_image, profile="inference")
    patchcore = evaluate_image_quality(profile_image, profile="patchcore_samples")
    check(inference.status != "reject" and patchcore.status == "reject", "inference and PatchCore profiles are isolated")

    float_array = np.full((64, 64), 128.0, dtype=np.float32)
    float_array[0, 0] = np.nan
    float_array[0, 1] = np.inf
    float_result = evaluate_image_quality(Image.fromarray(float_array))
    json.dumps(float_result.model_dump(mode="json"), allow_nan=False)
    check(float_result.metrics.decode_success is True, "NaN and Inf input pixels are cleaned without non-finite output")

    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "controlled.png"
        path.write_bytes(payload)
        path_result = evaluate_image_quality(path)
        stream_result = evaluate_image_quality(io.BytesIO(payload))
        check(path_result.metrics.mean_brightness == stream_result.metrics.mean_brightness == normal.metrics.mean_brightness, "bytes, BytesIO, and controlled Path inputs agree")

    legacy = image_quality_v1_to_legacy_dict(normal)
    check(legacy["metrics"]["sharpness_semantics"].startswith("laplacian_variance"), "V1-to-legacy adapter labels changed sharpness semantics")
    restored = legacy_quality_to_v1({"quality_level": "good", "width": 128, "height": 128, "sharpness": 20})
    check(restored.metrics.sharpness_laplacian_variance is None and "legacy_sharpness_first_difference_variance" in restored.extensions, "legacy sharpness is never silently copied into Laplacian variance")
    check(json.loads(normal.model_dump_json())["thresholds"]["config_version"] == config["config_version"], "V1 serialization records config version")

    invalid = copy.deepcopy(config)
    invalid["metric_parameters"]["percentile_low"] = 99
    invalid["metric_parameters"]["percentile_high"] = 1
    expect(ImageQualityConfigurationError, lambda: validate_policy_config(invalid), "invalid evaluator configuration fails safely")
    check("NaN" not in float_result.model_dump_json() and "Infinity" not in float_result.model_dump_json(), "evaluator output contains no NaN or Infinity tokens")

    database = PROJECT_ROOT / "storage" / "materialinspect.sqlite3"
    before = fingerprint(database)
    with tempfile.TemporaryDirectory() as temp:
        summary = run_audit(synthetic_inputs()[:4], Path(temp), session_id="IQA_TEST")
        check(summary["shadow_run"] and summary["database_unchanged"], "shadow audit is explicitly read-only")
        check({"summary.json", "metrics.csv", "conflicts.csv"}.issubset({path.name for path in Path(temp).iterdir()}), "shadow audit emits only tabular and summary artifacts")
        artifact_text = "\n".join(path.read_text(encoding="utf-8-sig") for path in Path(temp).iterdir())
        check(str(PROJECT_ROOT) not in artifact_text, "audit artifacts contain no absolute server path")
    check(before == fingerprint(database), "shadow-run does not write the database")

    check(isinstance(normal.extensions.get("evaluation_time_ms"), float) and normal.extensions["evaluation_time_ms"] >= 0, "single-image runtime is recorded")
    check(int(normal.extensions.get("estimated_peak_array_bytes", 0)) > 0, "rough array-memory estimate is recorded")
    print("IMAGE QUALITY EVALUATOR V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
