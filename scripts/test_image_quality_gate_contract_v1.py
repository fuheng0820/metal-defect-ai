"""Contract-only acceptance checks for Task 10A; no API or inference calls."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas.image_quality import ImageQualityAssessmentV1, ImageQualityIssueV1, ImageQualityMetricsV1  # noqa: E402
from backend.app.services.image_quality_policy import (  # noqa: E402
    ImageQualityConfigurationError,
    aggregate_issues,
    assess_metrics,
    failed_assessment,
    legacy_quality_mapping,
    load_policy_config,
    validate_policy_config,
)
from backend.app.services.result_normalizer import normalize_inspection_result  # noqa: E402


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"[OK] {message}")


def metrics(**updates: object) -> ImageQualityMetricsV1:
    values = {
        "width_px": 512,
        "height_px": 256,
        "aspect_ratio": 2.0,
        "file_size_bytes": 100_000,
        "mean_brightness": 128.0,
        "brightness_percentile_low": 30.0,
        "brightness_percentile_high": 220.0,
        "contrast_std": 40.0,
        "dynamic_range": 190.0,
        "sharpness_laplacian_variance": 80.0,
        "entropy": 6.0,
        "clipped_dark_ratio": 0.01,
        "clipped_bright_ratio": 0.01,
        "near_uniform_ratio": 0.05,
        "edge_density": 0.20,
        "grayscale_fraction": 0.0,
        "alpha_fraction": 0.0,
        "decode_success": True,
        "channel_count": 3,
        "bit_depth": 8,
    }
    values.update(updates)
    return ImageQualityMetricsV1.model_validate(values)


def expect(exc_type: type[Exception], function, message: str) -> None:
    try:
        function()
    except exc_type:
        print(f"[OK] {message}")
        return
    raise AssertionError(message)


def main() -> int:
    config = load_policy_config()
    check(config["config_version"] == "1.0.0-provisional", "versioned policy configuration loads")

    passed = assess_metrics(metrics(), config=config)
    check((passed.status, passed.decision) == ("pass", "allow_inference"), "pass aggregation is centralized")

    low = assess_metrics(metrics(mean_brightness=20.0), config=config)
    check((low.status, low.decision) == ("warning", "allow_with_review"), "low brightness warning does not block")
    check(low.issues[0].code == "IMAGE_LOW_BRIGHTNESS", "low brightness uses stable issue code")

    high = assess_metrics(metrics(mean_brightness=230.0), config=config)
    check((high.status, high.decision) == ("warning", "allow_with_review"), "high brightness warning does not block")
    check(high.issues[0].code == "IMAGE_HIGH_BRIGHTNESS", "high brightness uses stable issue code")

    very_low = assess_metrics(metrics(mean_brightness=1.0), config=config)
    check((very_low.status, very_low.decision) == ("reject", "block_inference"), "extreme low brightness can reject by configuration")
    very_high = assess_metrics(metrics(mean_brightness=254.0), config=config)
    check((very_high.status, very_high.decision) == ("reject", "block_inference"), "extreme high brightness can reject by configuration")

    blurred = assess_metrics(metrics(sharpness_laplacian_variance=10.0), config=config)
    check(blurred.status == "warning" and blurred.issues[0].code == "IMAGE_BLURRED", "blur produces a non-blocking warning by default")
    strict_blur = copy.deepcopy(config)
    strict_blur["profiles"]["inference"]["metrics"]["sharpness_laplacian_variance"]["reject_blocking"] = True
    severe_blur = assess_metrics(metrics(sharpness_laplacian_variance=0.1), config=strict_blur)
    check(severe_blur.status == "reject", "severe blur rejection is explicitly profile-controlled")

    contrast = assess_metrics(metrics(contrast_std=10.0), config=config)
    check(contrast.status == "warning" and contrast.issues[0].code == "IMAGE_LOW_CONTRAST", "low contrast produces a warning")
    uniform = assess_metrics(metrics(near_uniform_ratio=0.999, entropy=0.01), config=config)
    check(uniform.status == "reject" and all(issue.blocking for issue in uniform.issues), "near-solid and information-free image rejects")

    tiny = assess_metrics(metrics(width_px=8, height_px=8, aspect_ratio=1.0), config=config)
    check(tiny.status == "reject" and tiny.issues[0].code == "IMAGE_TOO_SMALL", "tiny image rejects")
    empty = assess_metrics(metrics(file_size_bytes=0, decode_success=False), config=config)
    check(empty.status == "reject" and {item.code for item in empty.issues} == {"IMAGE_EMPTY", "IMAGE_DECODE_FAILED"}, "empty undecodable input rejects")
    unsupported = assess_metrics(metrics(channel_count=2), config=config)
    check(unsupported.status == "reject" and unsupported.issues[0].code == "IMAGE_UNSUPPORTED_CHANNELS", "unsupported channels reject")

    info = ImageQualityIssueV1(code="IMAGE_METADATA_INCOMPLETE", severity="info", metric=None, operator="unavailable", message="metadata absent", recommended_action="review metadata")
    warning = ImageQualityIssueV1(code="IMAGE_BLURRED", severity="warning", metric="sharpness_laplacian_variance", observed_value=10, threshold={"min": 30}, operator="<", message="blur", recommended_action="retake")
    blocking = ImageQualityIssueV1(code="IMAGE_EMPTY", severity="error", metric="file_size_bytes", observed_value=0, threshold={"min": 1}, operator="<", message="empty", blocking=True, recommended_action="upload")
    check(aggregate_issues([info]) == ("pass", "allow_inference"), "info-only issues preserve pass")
    check(aggregate_issues([warning]) == ("warning", "allow_with_review"), "warning aggregation works")
    check(aggregate_issues([warning, blocking]) == ("reject", "block_inference"), "blocking issue has priority")
    check(set(blocking.model_dump()) == {"code", "severity", "metric", "observed_value", "threshold", "operator", "message", "blocking", "recommended_action"}, "issue fields are complete")

    expect(ValidationError, lambda: ImageQualityAssessmentV1(status="pass", decision="block_inference", evaluator_version="test"), "status and decision cannot diverge")
    expect(ValidationError, lambda: ImageQualityAssessmentV1(status="pass", decision="allow_inference", evaluator_version="test", issues=[warning]), "pass cannot hide warning/error issues")
    expect(ValidationError, lambda: ImageQualityAssessmentV1(status="reject", decision="block_inference", evaluator_version="test"), "reject requires an explicit blocking issue")
    check(failed_assessment(config, "test failure").decision == "unavailable", "evaluation failure never masquerades as pass")

    invalid = copy.deepcopy(config)
    invalid["profiles"]["inference"]["metrics"]["contrast_std"]["reject"] = {"min": 30.0}
    expect(ImageQualityConfigurationError, lambda: validate_policy_config(invalid), "invalid threshold direction fails safely")
    missing = Path(tempfile.gettempdir()) / "missing-image-quality-contract.yaml"
    expect(ImageQualityConfigurationError, lambda: load_policy_config(missing), "missing configuration fails safely")

    patchcore = assess_metrics(metrics(width_px=48, height_px=48, aspect_ratio=1.0), profile="patchcore_samples", config=config)
    inference = assess_metrics(metrics(width_px=48, height_px=48, aspect_ratio=1.0), profile="inference", config=config)
    check(patchcore.status == "reject" and inference.status == "pass", "PatchCore and inference profiles are independent")

    serialized = passed.model_dump_json()
    check(ImageQualityAssessmentV1.model_validate_json(serialized) == passed, "schema JSON round-trip succeeds")
    payload = legacy_quality_mapping(passed)
    normalized = normalize_inspection_result({"record_id": "legacy", "quality": payload})
    check(normalized.quality.status == "pass" and normalized.quality.quality_assessment_v1 == passed, "InspectionResultV1 supports additive dual-write mapping")

    legacy = normalize_inspection_result({"record_id": "old", "quality": {"quality_level": "good", "brightness": 100, "contrast": 30, "sharpness": 50}})
    check(legacy.quality.status == "pass" and legacy.quality.quality_assessment_v1 is None, "historical quality fields remain readable without fabrication")
    check(json.loads(serialized)["thresholds"]["config_version"] == config["config_version"], "result records applied config version")

    print("IMAGE QUALITY GATE CONTRACT V1 CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
