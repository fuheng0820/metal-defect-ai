"""Runtime evaluation plus centralized, scope-aware V1 enforcement policy."""

from __future__ import annotations

import logging
import os
import threading
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping

import yaml
from PIL import Image

from backend.app.schemas.image_quality import ImageQualityAssessmentV1, ImageQualityIssueV1
from backend.app.utils.paths import PROJECT_ROOT

LOGGER = logging.getLogger(__name__)
CONFIG_PATH = PROJECT_ROOT / "configs" / "image_quality.yaml"
VALID_MODES = {"disabled", "shadow", "enforce"}
VALID_SCOPES = {"none", "technical_only", "all_configured"}
SHADOW_BLOCK_CODE = "IMAGE_QUALITY_SHADOW_BLOCK_RECOMMENDED"
UNAVAILABLE_CODE = "IMAGE_QUALITY_EVALUATION_UNAVAILABLE"
WARNING_CODE = "IMAGE_QUALITY_SHADOW_WARNING"
BLOCKED_CODE = "IMAGE_QUALITY_BLOCKED"
PROVISIONAL_NOT_ENFORCED_CODE = "PROVISIONAL_QUALITY_THRESHOLD_NOT_ENFORCED"


@dataclass(frozen=True)
class GateMode:
    configured: str
    effective: str
    enforcement_scope: str
    warning_code: str | None = None


@dataclass(frozen=True)
class QualityRuntimeOutcome:
    assessment: ImageQualityAssessmentV1 | None
    payload: dict[str, Any] | None
    warning_codes: list[str]
    configured_mode: str
    enforcement_mode: str
    enforcement_scope: str
    enforcement_applied: bool = False
    inference_blocked: bool = False
    block_recommended: bool = False
    reason: str | None = None
    blocking_issues: tuple[ImageQualityIssueV1, ...] = ()
    http_status: int | None = None


_STATS_LOCK = threading.Lock()
_STATUS_COUNTS: Counter[str] = Counter()
_ENFORCEMENT_APPLIED_COUNT = 0
_SHADOW_BLOCK_RECOMMENDED_COUNT = 0
_EVALUATION_COUNT = 0
_SKIPPED_COUNT = 0
_TECHNICAL_BLOCK_COUNT = 0
_PROVISIONAL_NOT_ENFORCED_COUNT = 0
_EVALUATOR_FAILED_COUNT = 0


@lru_cache(maxsize=1)
def gate_mode() -> GateMode:
    override = os.getenv("MATERIALINSPECT_IMAGE_QUALITY_GATE_MODE")
    scope_override = os.getenv("MATERIALINSPECT_IMAGE_QUALITY_ENFORCEMENT_SCOPE")
    configured = str(override or "").strip().lower()
    scope = str(scope_override or "").strip().lower()
    warning_code: str | None = None
    if not configured or not scope:
        try:
            config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
            configured = str(configured or config.get("image_quality_gate_mode") or "shadow").strip().lower()
            scope = str(scope or config.get("enforcement_scope") or "technical_only").strip().lower()
        except (OSError, yaml.YAMLError):
            LOGGER.warning("Image quality gate mode configuration unavailable; using fail-open shadow mode")
            configured = "shadow"
            scope = "technical_only"
            warning_code = UNAVAILABLE_CODE
    if scope not in VALID_SCOPES:
        LOGGER.warning("Invalid image quality enforcement scope; using technical_only")
        scope = "technical_only"
        warning_code = UNAVAILABLE_CODE
    if configured not in VALID_MODES:
        LOGGER.warning("Invalid image quality gate mode; using fail-open shadow mode")
        return GateMode(configured="invalid", effective="shadow", enforcement_scope=scope, warning_code=UNAVAILABLE_CODE)
    return GateMode(configured=configured, effective=configured, enforcement_scope=scope, warning_code=warning_code)


def evaluate_for_runtime(
    image_source: bytes | Image.Image | Path,
    *,
    profile: str,
    metadata: Mapping[str, Any] | None = None,
    file_size_bytes: int | None = None,
    evaluator: Callable[..., Any] | None = None,
    safe_to_continue: bool = True,
) -> QualityRuntimeOutcome:
    mode = gate_mode()
    if mode.effective == "disabled":
        _record_skip()
        return QualityRuntimeOutcome(None, None, [], mode.configured, mode.effective, mode.enforcement_scope)
    warning_codes = [mode.warning_code] if mode.warning_code else []
    try:
        if evaluator is None:
            # Lazy import isolates invalid/missing V1 configuration from legacy inference startup.
            from backend.app.services.image_quality_evaluator import evaluate_image_quality

            evaluator = evaluate_image_quality
        value = evaluator(
            image_source,
            profile=profile,
            metadata=metadata,
            file_size_bytes=file_size_bytes,
        )
        assessment = value if isinstance(value, ImageQualityAssessmentV1) else ImageQualityAssessmentV1.model_validate(value)
    except Exception:  # noqa: BLE001 - V1 shadow evidence must never break legacy inference
        LOGGER.warning("Image quality V1 evaluation failed in non-blocking mode profile=%s", profile, exc_info=True)
        assessment = _failed_assessment(profile)
    blocking_issues = _enforced_issues(
        assessment,
        mode.enforcement_scope,
        safe_to_continue=safe_to_continue,
    )
    block_recommended = assessment.status == "reject" or bool(blocking_issues)
    enforcement_applied = bool(
        mode.effective == "enforce"
        and mode.enforcement_scope != "none"
        and blocking_issues
    )
    reason: str | None = None
    if enforcement_applied:
        warning_codes.append(BLOCKED_CODE)
        reason = BLOCKED_CODE
    elif blocking_issues:
        warning_codes.append(SHADOW_BLOCK_CODE)
        reason = "TECHNICAL_BLOCK_SHADOW_ONLY"
    elif assessment.status == "reject":
        warning_codes.append(PROVISIONAL_NOT_ENFORCED_CODE)
        reason = PROVISIONAL_NOT_ENFORCED_CODE
    elif assessment.status in {"failed", "unavailable"}:
        warning_codes.append(UNAVAILABLE_CODE)
    elif assessment.status == "warning":
        warning_codes.append(WARNING_CODE)
    warning_codes = list(dict.fromkeys(warning_codes))
    extensions = dict(assessment.extensions)
    extensions.update({
        "configured_gate_mode": mode.configured,
        "enforcement_mode": mode.effective,
        "enforcement_scope": mode.enforcement_scope,
        "enforcement_applied": enforcement_applied,
        "inference_blocked": enforcement_applied,
        "block_recommended": block_recommended,
        "enforcement_reason": reason,
        "technical_blocking_issue_codes": [item.code for item in blocking_issues],
        "shadow_warning_codes": warning_codes,
        "threshold_profile": profile,
    })
    assessment = assessment.model_copy(update={"extensions": extensions}, deep=True)
    try:
        payload = assessment.model_dump(mode="json")
    except Exception:  # noqa: BLE001 - serialization failure is represented, never hidden as pass
        LOGGER.warning("Image quality V1 serialization failed in non-blocking mode profile=%s", profile, exc_info=True)
        assessment = _failed_assessment(profile)
        warning_codes = list(dict.fromkeys([*warning_codes, UNAVAILABLE_CODE]))
        assessment = assessment.model_copy(update={"extensions": {
            **assessment.extensions,
            "configured_gate_mode": mode.configured,
            "enforcement_mode": mode.effective,
            "enforcement_scope": mode.enforcement_scope,
            "enforcement_applied": False,
            "inference_blocked": False,
            "shadow_warning_codes": warning_codes,
            "threshold_profile": profile,
        }})
        payload = assessment.model_dump(mode="json")
    _record_assessment(
        assessment.status,
        SHADOW_BLOCK_CODE in warning_codes,
        technical_block=enforcement_applied,
        provisional_not_enforced=reason == PROVISIONAL_NOT_ENFORCED_CODE,
    )
    LOGGER.info(
        "Image quality V1 shadow result profile=%s status=%s decision=%s enforcement_mode=%s "
        "scope=%s enforcement_applied=%s inference_blocked=%s warning_codes=%s",
        profile, assessment.status, assessment.decision, mode.effective, mode.enforcement_scope,
        enforcement_applied, enforcement_applied, ",".join(warning_codes),
    )
    return QualityRuntimeOutcome(
        assessment=assessment,
        payload=payload,
        warning_codes=warning_codes,
        configured_mode=mode.configured,
        enforcement_mode=mode.effective,
        enforcement_scope=mode.enforcement_scope,
        enforcement_applied=enforcement_applied,
        inference_blocked=enforcement_applied,
        block_recommended=block_recommended,
        reason=reason,
        blocking_issues=tuple(blocking_issues),
        http_status=_blocking_http_status(blocking_issues) if enforcement_applied else None,
    )


def evaluate_standalone(
    image_source: bytes | Image.Image | Path,
    *,
    profile: str = "inference",
    metadata: Mapping[str, Any] | None = None,
    file_size_bytes: int | None = None,
) -> ImageQualityAssessmentV1:
    """Evaluate for the explicit V1 API regardless of the integration gate mode."""
    try:
        from backend.app.services.image_quality_evaluator import evaluate_image_quality

        return evaluate_image_quality(
            image_source, profile=profile, metadata=metadata, file_size_bytes=file_size_bytes,
        )
    except Exception:  # noqa: BLE001
        LOGGER.warning("Standalone image quality V1 evaluation failed profile=%s", profile, exc_info=True)
        return _failed_assessment(profile)


def runtime_health() -> dict[str, Any]:
    mode = gate_mode()
    config_version = None
    evaluator_version = None
    try:
        from backend.app.services.image_quality_policy import load_policy_config

        config = load_policy_config()
        config_version = config.get("config_version")
        evaluator_version = config.get("evaluator_version")
    except Exception:  # noqa: BLE001
        pass
    with _STATS_LOCK:
        return {
            "gate_mode": mode.effective,
            "image_quality_gate_mode": mode.effective,
            "configured_gate_mode": mode.configured,
            "enforcement_scope": mode.enforcement_scope,
            "evaluator_version": evaluator_version,
            "config_version": config_version,
            "process_lifetime_counts": {name: int(_STATUS_COUNTS.get(name, 0)) for name in ("pass", "warning", "reject", "failed", "unavailable")},
            "evaluation_count": _EVALUATION_COUNT,
            "skipped_count": _SKIPPED_COUNT,
            "enforcement_applied_count": _ENFORCEMENT_APPLIED_COUNT,
            "shadow_block_recommended_count": _SHADOW_BLOCK_RECOMMENDED_COUNT,
            "technical_block_count": _TECHNICAL_BLOCK_COUNT,
            "provisional_not_enforced_count": _PROVISIONAL_NOT_ENFORCED_COUNT,
            "evaluator_failed_count": _EVALUATOR_FAILED_COUNT,
            "statistics_scope": "current_process_only",
        }


def enforcement_policy_snapshot() -> dict[str, list[str]]:
    """Return only the public issue groupings; never expose config paths."""
    policy = _enforcement_policy()
    return {
        "technical_hard_block": [str(item) for item in policy.get("technical_hard_block") or []],
        "provisional_non_blocking": [str(item) for item in policy.get("provisional_non_blocking") or []],
    }


def reset_runtime_state_for_tests() -> None:
    global _ENFORCEMENT_APPLIED_COUNT, _SHADOW_BLOCK_RECOMMENDED_COUNT, _EVALUATION_COUNT, _SKIPPED_COUNT
    global _TECHNICAL_BLOCK_COUNT, _PROVISIONAL_NOT_ENFORCED_COUNT, _EVALUATOR_FAILED_COUNT
    gate_mode.cache_clear()
    _enforcement_policy.cache_clear()
    with _STATS_LOCK:
        _STATUS_COUNTS.clear()
        _ENFORCEMENT_APPLIED_COUNT = 0
        _SHADOW_BLOCK_RECOMMENDED_COUNT = 0
        _EVALUATION_COUNT = 0
        _SKIPPED_COUNT = 0
        _TECHNICAL_BLOCK_COUNT = 0
        _PROVISIONAL_NOT_ENFORCED_COUNT = 0
        _EVALUATOR_FAILED_COUNT = 0


def _failed_assessment(profile: str) -> ImageQualityAssessmentV1:
    issue = ImageQualityIssueV1(
        code="IMAGE_QUALITY_EVALUATION_FAILED",
        severity="warning",
        metric=None,
        observed_value=None,
        threshold=None,
        operator="unavailable",
        message="Image quality V1 evaluation is unavailable; legacy processing continues.",
        blocking=False,
        recommended_action="Review evaluator configuration and runtime logs.",
    )
    return ImageQualityAssessmentV1(
        status="failed",
        decision="unavailable",
        issues=[issue],
        thresholds={"profile": profile},
        recommended_actions=[issue.recommended_action],
        evaluator_version="unavailable",
        provisional=True,
        extensions={"threshold_profile": profile},
    )


def _record_assessment(status: str, shadow_block: bool, *, technical_block: bool, provisional_not_enforced: bool) -> None:
    global _EVALUATION_COUNT, _SHADOW_BLOCK_RECOMMENDED_COUNT, _ENFORCEMENT_APPLIED_COUNT
    global _TECHNICAL_BLOCK_COUNT, _PROVISIONAL_NOT_ENFORCED_COUNT, _EVALUATOR_FAILED_COUNT
    with _STATS_LOCK:
        _STATUS_COUNTS[status] += 1
        _EVALUATION_COUNT += 1
        if shadow_block:
            _SHADOW_BLOCK_RECOMMENDED_COUNT += 1
        if technical_block:
            _TECHNICAL_BLOCK_COUNT += 1
            _ENFORCEMENT_APPLIED_COUNT += 1
        if provisional_not_enforced:
            _PROVISIONAL_NOT_ENFORCED_COUNT += 1
        if status in {"failed", "unavailable"}:
            _EVALUATOR_FAILED_COUNT += 1


def _record_skip() -> None:
    global _SKIPPED_COUNT
    with _STATS_LOCK:
        _SKIPPED_COUNT += 1


def _enforced_issues(
    assessment: ImageQualityAssessmentV1,
    scope: str,
    *,
    safe_to_continue: bool,
) -> list[ImageQualityIssueV1]:
    if scope == "none":
        return []
    configured = [item for item in assessment.issues if item.blocking]
    if assessment.status in {"failed", "unavailable"} and not safe_to_continue:
        for item in assessment.issues:
            if item.code == "IMAGE_QUALITY_EVALUATION_FAILED":
                configured.append(item.model_copy(update={"severity": "error", "blocking": True}))
    if scope == "all_configured":
        return configured
    policy = _enforcement_policy()
    technical_codes = set(policy.get("technical_hard_block") or [])
    blocking_codes = {item.code for item in configured}
    result = []
    for issue in configured:
        if issue.code not in technical_codes:
            continue
        if issue.code == "IMAGE_QUALITY_EVALUATION_FAILED" and safe_to_continue:
            continue
        # A blurred but decodable texture can cross the provisional
        # near-uniform ratio. Require independent extreme low-information
        # corroboration before treating near-uniform as technical unusability.
        if issue.code == "IMAGE_NEAR_UNIFORM" and "IMAGE_LOW_INFORMATION" not in blocking_codes:
            continue
        result.append(issue)
    return result


@lru_cache(maxsize=1)
def _enforcement_policy() -> dict[str, Any]:
    try:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
        value = config.get("enforcement_policy") or {}
        return value if isinstance(value, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


def _blocking_http_status(issues: list[ImageQualityIssueV1]) -> int:
    codes = {item.code for item in issues}
    if codes.intersection({"IMAGE_FILE_TOO_LARGE", "IMAGE_TOO_LARGE"}):
        return 413
    return 422
