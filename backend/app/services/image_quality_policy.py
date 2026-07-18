"""Pure V1 quality policy; deliberately not wired into upload or inference routes."""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache
from typing import Any, Mapping

import yaml

from backend.app.schemas.image_quality import (
    ImageMetadataV1,
    ImageQualityAssessmentV1,
    ImageQualityIssueV1,
    ImageQualityMetricsV1,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "image_quality.yaml"


class ImageQualityConfigurationError(ValueError):
    """Raised when policy configuration is absent or unsafe."""


@lru_cache(maxsize=1)
def load_policy_config(path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    if not path.is_file():
        raise ImageQualityConfigurationError(f"quality configuration is missing: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ImageQualityConfigurationError(f"quality configuration cannot be read: {exc}") from exc
    if not isinstance(raw, dict):
        raise ImageQualityConfigurationError("quality configuration root must be an object")
    contract = raw.get("quality_gate_v1")
    if not isinstance(contract, dict):
        raise ImageQualityConfigurationError("quality_gate_v1 is required")
    validate_policy_config(contract)
    return contract


def validate_policy_config(config: Mapping[str, Any]) -> None:
    required = {"config_version", "schema_version", "enabled", "evaluator_version", "metric_parameters", "decision_mapping", "profiles"}
    missing = sorted(required.difference(config))
    if missing:
        raise ImageQualityConfigurationError(f"missing quality_gate_v1 keys: {', '.join(missing)}")
    if str(config["schema_version"]) != "1.0":
        raise ImageQualityConfigurationError("only image-quality schema_version 1.0 is supported")
    mapping = config.get("decision_mapping")
    expected = {
        "pass": "allow_inference",
        "warning": "allow_with_review",
        "reject": "block_inference",
        "unavailable": "unavailable",
        "failed": "unavailable",
    }
    if mapping != expected:
        raise ImageQualityConfigurationError("decision_mapping must match the V1 contract")
    parameters = config.get("metric_parameters")
    if not isinstance(parameters, dict):
        raise ImageQualityConfigurationError("metric_parameters must be an object")
    parameter_keys = {
        "percentile_low", "percentile_high", "clipped_dark_max", "clipped_bright_min",
        "near_uniform_gradient_max", "edge_gradient_min", "grayscale_tolerance",
    }
    missing_parameters = sorted(parameter_keys.difference(parameters))
    if missing_parameters:
        raise ImageQualityConfigurationError(f"missing metric_parameters: {', '.join(missing_parameters)}")
    if not (0 <= parameters["percentile_low"] < parameters["percentile_high"] <= 100):
        raise ImageQualityConfigurationError("metric percentiles must be ordered within [0, 100]")
    if not (0 <= parameters["clipped_dark_max"] < parameters["clipped_bright_min"] <= 255):
        raise ImageQualityConfigurationError("clipping values must be ordered within [0, 255]")
    for key in ("near_uniform_gradient_max", "edge_gradient_min", "grayscale_tolerance"):
        if not _number(parameters[key]) or parameters[key] < 0:
            raise ImageQualityConfigurationError(f"metric_parameters.{key} must be non-negative")
    profiles = config.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        raise ImageQualityConfigurationError("at least one threshold profile is required")
    for profile_name, profile in profiles.items():
        if not isinstance(profile, dict):
            raise ImageQualityConfigurationError(f"profile {profile_name} must be an object")
        _validate_profile(str(profile_name), profile)


def _validate_profile(name: str, profile: Mapping[str, Any]) -> None:
    for key in ("dimensions", "aspect_ratio", "file_size", "channels", "metrics"):
        if not isinstance(profile.get(key), dict):
            raise ImageQualityConfigurationError(f"profiles.{name}.{key} must be an object")
    dimensions = profile["dimensions"]
    for key in ("min_width_px", "min_height_px", "max_width_px", "max_height_px", "max_pixel_count"):
        if not _positive_number(dimensions.get(key)):
            raise ImageQualityConfigurationError(f"profiles.{name}.dimensions.{key} must be positive")
    if dimensions["min_width_px"] > dimensions["max_width_px"] or dimensions["min_height_px"] > dimensions["max_height_px"]:
        raise ImageQualityConfigurationError(f"profiles.{name} has inverted dimension bounds")
    _validate_range(name, "aspect_ratio", profile["aspect_ratio"].get("reject"))
    if not _positive_number(profile["file_size"].get("reject_max_bytes")):
        raise ImageQualityConfigurationError(f"profiles.{name}.file_size.reject_max_bytes must be positive")
    supported = profile["channels"].get("supported")
    if not isinstance(supported, list) or not supported or any(not isinstance(value, int) or value <= 0 for value in supported):
        raise ImageQualityConfigurationError(f"profiles.{name}.channels.supported must contain positive integers")
    for metric_name, rule in profile["metrics"].items():
        if not isinstance(rule, dict) or rule.get("direction") not in {"min", "max", "range"}:
            raise ImageQualityConfigurationError(f"profiles.{name}.metrics.{metric_name} has invalid direction")
        warning, reject = rule.get("warning"), rule.get("reject")
        if not isinstance(warning, dict) or not isinstance(reject, dict) or warning == reject:
            raise ImageQualityConfigurationError(f"profiles.{name}.metrics.{metric_name} requires distinct warning/reject thresholds")
        _validate_threshold_pair(name, str(metric_name), str(rule["direction"]), warning, reject)


def _validate_range(profile: str, key: str, value: Any) -> None:
    if not isinstance(value, dict) or not _number(value.get("min")) or not _number(value.get("max")) or value["min"] >= value["max"]:
        raise ImageQualityConfigurationError(f"profiles.{profile}.{key}.reject must be an increasing numeric range")


def _validate_threshold_pair(profile: str, metric: str, direction: str, warning: Mapping[str, Any], reject: Mapping[str, Any]) -> None:
    prefix = f"profiles.{profile}.metrics.{metric}"
    if direction == "min":
        if not _number(warning.get("min")) or not _number(reject.get("min")) or reject["min"] >= warning["min"]:
            raise ImageQualityConfigurationError(f"{prefix}: reject.min must be lower than warning.min")
    elif direction == "max":
        if not _number(warning.get("max")) or not _number(reject.get("max")) or reject["max"] <= warning["max"]:
            raise ImageQualityConfigurationError(f"{prefix}: reject.max must be higher than warning.max")
    else:
        for value in (warning.get("min"), warning.get("max"), reject.get("min"), reject.get("max")):
            if not _number(value):
                raise ImageQualityConfigurationError(f"{prefix}: range bounds must be numeric")
        if not (reject["min"] < warning["min"] < warning["max"] < reject["max"]):
            raise ImageQualityConfigurationError(f"{prefix}: reject range must strictly contain warning range")


def aggregate_issues(issues: list[ImageQualityIssueV1]) -> tuple[str, str]:
    if any(issue.blocking for issue in issues):
        return "reject", "block_inference"
    if any(issue.severity in {"warning", "error"} for issue in issues):
        return "warning", "allow_with_review"
    return "pass", "allow_inference"


def assess_metrics(
    metrics: ImageQualityMetricsV1 | Mapping[str, Any],
    *,
    profile: str = "inference",
    config: Mapping[str, Any] | None = None,
    image_metadata: ImageMetadataV1 | Mapping[str, Any] | None = None,
) -> ImageQualityAssessmentV1:
    """Apply V1 policy to precomputed metrics; this function performs no image decoding."""
    cfg = dict(config) if config is not None else load_policy_config()
    validate_policy_config(cfg)
    if not bool(cfg["enabled"]):
        return unavailable_assessment(cfg, "Image quality policy is disabled.")
    profiles = cfg["profiles"]
    if profile not in profiles:
        return failed_assessment(cfg, f"Unknown quality threshold profile: {profile}")
    values = metrics if isinstance(metrics, ImageQualityMetricsV1) else ImageQualityMetricsV1.model_validate(metrics)
    metadata = image_metadata if isinstance(image_metadata, ImageMetadataV1) else ImageMetadataV1.model_validate(image_metadata or {})
    rules = profiles[profile]
    issues = _technical_issues(values, rules)
    if not any(issue.blocking for issue in issues):
        issues.extend(_metric_issues(values, rules.get("metrics", {})))
    status, decision = aggregate_issues(issues)
    actions = list(dict.fromkeys(issue.recommended_action for issue in issues))
    return ImageQualityAssessmentV1(
        status=status,
        decision=decision,
        metrics=values,
        issues=issues,
        thresholds={"config_version": cfg["config_version"], "profile": profile, "rules": rules},
        image_metadata=metadata,
        recommended_actions=actions,
        evaluator_version=str(cfg["evaluator_version"]),
        provisional=bool(cfg.get("provisional", True)),
        extensions={"threshold_profile": profile},
    )


def _technical_issues(metrics: ImageQualityMetricsV1, profile: Mapping[str, Any]) -> list[ImageQualityIssueV1]:
    issues: list[ImageQualityIssueV1] = []
    if metrics.file_size_bytes == 0:
        issues.append(_issue("IMAGE_EMPTY", "file_size_bytes", 0, {"min": 1}, "<=", True, "The image payload is empty.", "Upload a non-empty image."))
    if metrics.decode_success is False:
        issues.append(_issue("IMAGE_DECODE_FAILED", "decode_success", False, True, "!=", True, "The image could not be decoded.", "Re-export or upload a supported image."))
    dimensions = profile["dimensions"]
    if metrics.width_px is not None and metrics.height_px is not None:
        if metrics.width_px < dimensions["min_width_px"] or metrics.height_px < dimensions["min_height_px"]:
            issues.append(_issue("IMAGE_TOO_SMALL", "dimensions", [metrics.width_px, metrics.height_px], dimensions, "<", True, "Image dimensions are below the technical safeguard.", "Upload a larger source image."))
        pixel_count = metrics.width_px * metrics.height_px
        if metrics.width_px > dimensions["max_width_px"] or metrics.height_px > dimensions["max_height_px"] or pixel_count > dimensions["max_pixel_count"]:
            issues.append(_issue("IMAGE_TOO_LARGE", "dimensions", [metrics.width_px, metrics.height_px], dimensions, ">", True, "Image dimensions exceed the safety limit.", "Resize the image within the configured safety limits."))
    if metrics.aspect_ratio is not None:
        bounds = profile["aspect_ratio"]["reject"]
        if not bounds["min"] <= metrics.aspect_ratio <= bounds["max"]:
            issues.append(_issue("IMAGE_ASPECT_RATIO_OUT_OF_RANGE", "aspect_ratio", metrics.aspect_ratio, bounds, "outside", True, "Image aspect ratio is outside the supported range.", "Check cropping and acquisition orientation."))
    if metrics.file_size_bytes is not None and metrics.file_size_bytes > profile["file_size"]["reject_max_bytes"]:
        issues.append(_issue("IMAGE_FILE_TOO_LARGE", "file_size_bytes", metrics.file_size_bytes, profile["file_size"]["reject_max_bytes"], ">", True, "Image file exceeds the safety limit.", "Compress or resize the image."))
    if metrics.channel_count is not None and metrics.channel_count not in profile["channels"]["supported"]:
        issues.append(_issue("IMAGE_UNSUPPORTED_CHANNELS", "channel_count", metrics.channel_count, profile["channels"]["supported"], "invalid", True, "Channel count is unsupported.", "Convert the image to a supported grayscale, RGB, or RGBA format."))
    return issues


def _metric_issues(metrics: ImageQualityMetricsV1, rules: Mapping[str, Any]) -> list[ImageQualityIssueV1]:
    issues: list[ImageQualityIssueV1] = []
    for metric, rule in rules.items():
        value = getattr(metrics, metric, None)
        if value is None:
            continue
        level, operator, threshold = _threshold_level(float(value), rule)
        if level is None:
            continue
        side = "low" if rule["direction"] == "range" and value < threshold["min"] else "high"
        code = rule.get(f"{level}_{side}_issue") or rule[f"{level}_issue"]
        blocking = level == "reject" and bool(rule.get("reject_blocking", False))
        severity = "error" if blocking else "warning"
        issues.append(ImageQualityIssueV1(
            code=code,
            severity=severity,
            metric=metric,
            observed_value=value,
            threshold=threshold,
            operator=operator,
            message=str(rule.get(f"{level}_{side}_message") or rule.get(f"{level}_message") or f"{metric} crossed the {level} threshold."),
            blocking=blocking,
            recommended_action=str(rule.get("recommended_action") or "Review image acquisition and retake if necessary."),
        ))
    return issues


def _threshold_level(value: float, rule: Mapping[str, Any]) -> tuple[str | None, str, Any]:
    direction = rule["direction"]
    warning, reject = rule["warning"], rule["reject"]
    if direction == "min":
        if value < reject["min"]:
            return "reject", "<", reject
        if value < warning["min"]:
            return "warning", "<", warning
    elif direction == "max":
        if value > reject["max"]:
            return "reject", ">", reject
        if value > warning["max"]:
            return "warning", ">", warning
    else:
        if value < reject["min"] or value > reject["max"]:
            return "reject", "outside", reject
        if value < warning["min"] or value > warning["max"]:
            return "warning", "outside", warning
    return None, "==", None


def failed_assessment(config: Mapping[str, Any], message: str) -> ImageQualityAssessmentV1:
    issue = _issue("IMAGE_QUALITY_EVALUATION_FAILED", None, None, None, "unavailable", False, message, "Retry evaluation after correcting the policy configuration or evaluator.")
    return ImageQualityAssessmentV1(status="failed", decision="unavailable", issues=[issue], evaluator_version=str(config.get("evaluator_version", "unknown")), provisional=True)


def unavailable_assessment(config: Mapping[str, Any], message: str) -> ImageQualityAssessmentV1:
    return ImageQualityAssessmentV1(status="unavailable", decision="unavailable", acquisition_warnings=[message], evaluator_version=str(config.get("evaluator_version", "unknown")), provisional=True)


def legacy_quality_mapping(assessment: ImageQualityAssessmentV1) -> dict[str, Any]:
    """Backward-compatible alias; mapping logic lives in the dedicated adapter."""
    from backend.app.services.image_quality_legacy_adapter import image_quality_v1_to_legacy_dict

    return image_quality_v1_to_legacy_dict(assessment)


def _issue(code: str, metric: str | None, observed: Any, threshold: Any, operator: str, blocking: bool, message: str, action: str) -> ImageQualityIssueV1:
    return ImageQualityIssueV1(code=code, severity="error" if blocking else "warning", metric=metric, observed_value=observed, threshold=threshold, operator=operator, message=message, blocking=blocking, recommended_action=action)


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive_number(value: Any) -> bool:
    return _number(value) and value > 0
