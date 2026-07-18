"""Central, explicit mapping between V1 quality and the pre-10A quality shape."""

from __future__ import annotations

from typing import Any, Mapping

from backend.app.schemas.image_quality import ImageQualityAssessmentV1, ImageQualityIssueV1, ImageQualityMetricsV1

STATUS_TO_LEGACY = {"pass": "pass", "warning": "warning", "reject": "reject", "unavailable": "unknown", "failed": "unknown"}
DECISION_TO_LEGACY = {"allow_inference": "allow", "allow_with_review": "allow_with_warning", "block_inference": "reject", "unavailable": "unknown"}
QUALITY_LEVEL_TO_STATUS = {"good": "pass", "review": "warning", "reject": "reject"}
LEGACY_ISSUE_CODES = {
    "empty_file": "IMAGE_EMPTY",
    "decode": "IMAGE_DECODE_FAILED",
    "file_size": "IMAGE_FILE_TOO_LARGE",
    "dimensions": "IMAGE_TOO_SMALL",
    "pixel_count": "IMAGE_TOO_LARGE",
    "image_mode": "IMAGE_UNSUPPORTED_CHANNELS",
    "brightness": "IMAGE_LOW_BRIGHTNESS",
    "dark_exposure": "IMAGE_DARK_CLIPPING",
    "bright_exposure": "IMAGE_BRIGHT_CLIPPING",
    "contrast": "IMAGE_LOW_CONTRAST",
    "sharpness": "IMAGE_BLURRED",
}


def image_quality_v1_to_legacy_dict(assessment: ImageQualityAssessmentV1) -> dict[str, Any]:
    metrics = assessment.metrics
    legacy_metrics = {
        "width": metrics.width_px,
        "height": metrics.height_px,
        "pixel_count": metrics.width_px * metrics.height_px if metrics.width_px is not None and metrics.height_px is not None else None,
        "image_mode": assessment.image_metadata.color_mode,
        "channel_count": metrics.channel_count,
        "format": assessment.image_metadata.image_format,
        "file_size_bytes": metrics.file_size_bytes,
        "brightness_mean": metrics.mean_brightness,
        "dark_pixel_ratio": metrics.clipped_dark_ratio,
        "bright_pixel_ratio": metrics.clipped_bright_ratio,
        "contrast": metrics.contrast_std,
        "sharpness": metrics.sharpness_laplacian_variance,
        "sharpness_semantics": "laplacian_variance_v1_not_legacy_first_difference",
        "brightness": metrics.mean_brightness,
    }
    status = STATUS_TO_LEGACY[assessment.status]
    result = {
        "evaluated": assessment.status not in {"failed", "unavailable"},
        "assessment_version": assessment.schema_version,
        "status": status,
        "score": None,
        "gate_decision": DECISION_TO_LEGACY[assessment.decision],
        "metrics": legacy_metrics,
        "checks": [_issue_to_check(issue) for issue in assessment.issues],
        "issues": [issue.code for issue in assessment.issues],
        "recommendation": " ".join(assessment.recommended_actions) or None,
        "provisional": assessment.provisional,
        "width": metrics.width_px,
        "height": metrics.height_px,
        "brightness": metrics.mean_brightness,
        "contrast": metrics.contrast_std,
        "sharpness": metrics.sharpness_laplacian_variance,
        "sharpness_semantics": "laplacian_variance_v1_not_legacy_first_difference",
        "quality_level": {"pass": "good", "warning": "review", "reject": "reject"}.get(status, "unknown"),
        "quality_assessment_v1": assessment.model_dump(mode="json"),
    }
    return result


def legacy_quality_to_v1(legacy: Mapping[str, Any], *, evaluator_version: str = "legacy-quality-adapter-v1.0.0") -> ImageQualityAssessmentV1:
    source_metrics = legacy.get("metrics") if isinstance(legacy.get("metrics"), Mapping) else {}
    status = str(legacy.get("status") or QUALITY_LEVEL_TO_STATUS.get(str(legacy.get("quality_level")), "unavailable"))
    if status not in {"pass", "warning", "reject"}:
        status = "unavailable"
    decision = {"pass": "allow_inference", "warning": "allow_with_review", "reject": "block_inference", "unavailable": "unavailable"}[status]
    raw_issues = legacy.get("issues") if isinstance(legacy.get("issues"), list) else []
    issues = [_legacy_issue(str(item), blocking=status == "reject") for item in raw_issues]
    if status == "pass" and issues:
        status = "warning"
        decision = "allow_with_review"
    if status == "warning" and not issues:
        issues = [_legacy_issue("legacy_warning", blocking=False)]
    if status == "reject" and not any(issue.blocking for issue in issues):
        issues = [_legacy_issue("legacy_reject", blocking=True)]
    metrics = ImageQualityMetricsV1(
        width_px=_integer(source_metrics.get("width", legacy.get("width"))),
        height_px=_integer(source_metrics.get("height", legacy.get("height"))),
        file_size_bytes=_integer(source_metrics.get("file_size_bytes")),
        mean_brightness=_number(source_metrics.get("brightness_mean", legacy.get("brightness"))),
        contrast_std=_number(source_metrics.get("contrast", legacy.get("contrast"))),
        clipped_dark_ratio=_ratio(source_metrics.get("dark_pixel_ratio")),
        clipped_bright_ratio=_ratio(source_metrics.get("bright_pixel_ratio")),
        decode_success=bool(legacy.get("evaluated", status != "reject")),
        channel_count=_integer(source_metrics.get("channel_count")),
    )
    if metrics.width_px and metrics.height_px:
        metrics = metrics.model_copy(update={"aspect_ratio": round(metrics.width_px / metrics.height_px, 6)})
    warning = "Legacy sharpness used first-difference variance and was not copied into sharpness_laplacian_variance."
    legacy_sharpness = source_metrics.get("sharpness", legacy.get("sharpness"))
    return ImageQualityAssessmentV1(
        status=status,
        decision=decision,
        metrics=metrics,
        issues=issues,
        thresholds={"source": "legacy_unknown_or_v1"},
        acquisition_warnings=[warning] if legacy_sharpness is not None else [],
        recommended_actions=list(dict.fromkeys(issue.recommended_action for issue in issues)),
        evaluator_version=evaluator_version,
        provisional=True,
        extensions={"legacy_sharpness_first_difference_variance": _number(legacy_sharpness)},
    )


def _issue_to_check(issue: ImageQualityIssueV1) -> dict[str, Any]:
    return {
        "name": issue.code,
        "status": "fail" if issue.blocking else ("warning" if issue.severity in {"warning", "error"} else "pass"),
        "value": issue.observed_value,
        "threshold": issue.threshold,
        "message": issue.message,
    }


def _legacy_issue(name: str, *, blocking: bool) -> ImageQualityIssueV1:
    code = LEGACY_ISSUE_CODES.get(name, "IMAGE_QUALITY_EVALUATION_FAILED")
    return ImageQualityIssueV1(
        code=code,
        severity="error" if blocking else "warning",
        metric=name,
        observed_value=None,
        threshold=None,
        operator="unavailable",
        message=f"Mapped from legacy quality issue: {name}.",
        blocking=blocking,
        recommended_action="Review the original image and legacy quality evidence.",
    )


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result and result not in {float("inf"), float("-inf")} else None


def _ratio(value: Any) -> float | None:
    result = _number(value)
    return result if result is not None and 0 <= result <= 1 else None


def _integer(value: Any) -> int | None:
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None
