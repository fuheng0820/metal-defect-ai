"""Post-persistence routing from immutable V1 review summaries to ReviewTask."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from backend.app.schemas.inspection_result import InspectionResultV1
from backend.app.services import record_service, review_service
from backend.app.utils.paths import PROJECT_ROOT


LOGGER = logging.getLogger(__name__)
CONFIG_PATH = PROJECT_ROOT / "configs" / "review_routing.yaml"
VALID_PRIORITIES = {"low", "medium", "high", "urgent"}


@dataclass(frozen=True)
class ReviewRoutingResult:
    evaluated: bool
    required: bool | None
    created: bool = False
    existing: bool = False
    review_id: str | None = None
    source: str | None = None
    priority: str | None = None
    reasons: list[str] = field(default_factory=list)
    status: str = "unknown"
    error_code: str | None = None
    warnings: list[str] = field(default_factory=list)
    routing_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RoutingConfigurationError(ValueError):
    pass


def route_review_for_record(record_id: str, inspection_result: InspectionResultV1 | dict[str, Any] | None) -> ReviewRoutingResult:
    try:
        config = _load_config()
    except Exception as exc:  # noqa: BLE001 - routing must never break inference
        result = ReviewRoutingResult(evaluated=False, required=None, status="disabled", error_code="REVIEW_ROUTING_CONFIG_INVALID")
        _log_failure(record_id, result, None, exc, failure_logging_enabled=True)
        return result

    version = config["routing_version"]
    if not config["enabled"]:
        return ReviewRoutingResult(evaluated=False, required=None, status="disabled", routing_version=version)
    result = _coerce_result(inspection_result)
    if result is None:
        routing = ReviewRoutingResult(evaluated=False, required=None, status="unknown", error_code="REVIEW_SUMMARY_UNAVAILABLE", routing_version=version, warnings=["REVIEW_SUMMARY_UNAVAILABLE"])
        _log_failure(record_id, routing, None, None, config["failure_logging_enabled"])
        return routing

    summary = result.review
    reasons = list(dict.fromkeys(str(item) for item in summary.reasons if str(item).strip()))
    if not summary.required:
        return ReviewRoutingResult(evaluated=True, required=False, reasons=reasons, status="not_required", routing_version=version)
    if not config["create_when_required"]:
        return ReviewRoutingResult(evaluated=True, required=True, reasons=reasons, status="disabled", routing_version=version)

    warnings: list[str] = []
    priority = summary.priority
    if priority not in VALID_PRIORITIES:
        priority = config["default_priority"]
        warnings.append("REVIEW_PRIORITY_DEFAULTED")
    source, incomplete = _classify_source(result, reasons, config["source_reason_codes"])
    if incomplete:
        warnings.append("REVIEW_TRIGGER_SOURCE_INCOMPLETE")
    event_payload = {
        "automatic": True,
        "routing_version": version,
        "trigger_source": source,
        "trigger_reasons": reasons,
        "confidence_status": result.confidence.status if result.confidence else None,
        "confidence_decision": result.confidence.decision if result.confidence else None,
        "risk_level": result.risk.level,
        "schema_version": result.schema_version,
        "routing_warnings": warnings,
    }
    try:
        task, created = review_service.create_review_task_for_record(
            record_id, priority=priority, reasons=reasons, actor_id=None,
            source_override=source, created_event_payload=event_payload,
        )
        return ReviewRoutingResult(
            evaluated=True, required=True, created=created, existing=not created,
            review_id=task["review_id"], source=task["source"], priority=task["priority"],
            reasons=task["reasons"], status="created" if created else "existing",
            warnings=warnings, routing_version=version,
        )
    except Exception as exc:  # noqa: BLE001 - persisted inference remains authoritative
        routing = ReviewRoutingResult(
            evaluated=True, required=True, source=source, priority=priority, reasons=reasons,
            status="failed", error_code=_error_code(exc), warnings=warnings, routing_version=version,
        )
        _log_failure(record_id, routing, summary, exc, config["failure_logging_enabled"])
        return routing


def _classify_source(result: InspectionResultV1, reasons: list[str], groups: dict[str, set[str]]) -> tuple[str, bool]:
    confidence_trigger = bool(result.confidence and result.confidence.decision in {"review", "block"})
    risk_trigger = result.risk.review_required is True
    if not confidence_trigger:
        confidence_trigger = any(code in groups["confidence"] for code in reasons)
    if not risk_trigger:
        risk_trigger = any(code in groups["risk"] for code in reasons)
    if confidence_trigger and risk_trigger:
        return "combined", False
    if confidence_trigger:
        return "confidence", False
    if risk_trigger:
        return "risk", False
    return "combined", True


def _load_config(path: Path | None = None) -> dict[str, Any]:
    path = path or CONFIG_PATH
    try:
        with path.open("r", encoding="utf-8") as file:
            raw = yaml.safe_load(file)
    except OSError as exc:
        raise RoutingConfigurationError("review routing config is unavailable") from exc
    if not isinstance(raw, dict):
        raise RoutingConfigurationError("review routing config must be an object")
    required = {"enabled", "routing_version", "create_when_required", "default_priority", "source_reason_codes", "failure_logging_enabled"}
    if not required.issubset(raw):
        raise RoutingConfigurationError("review routing config is incomplete")
    if not isinstance(raw["enabled"], bool) or not isinstance(raw["create_when_required"], bool) or not isinstance(raw["failure_logging_enabled"], bool):
        raise RoutingConfigurationError("review routing flags must be boolean")
    if not str(raw["routing_version"]).strip() or raw["default_priority"] not in VALID_PRIORITIES:
        raise RoutingConfigurationError("review routing version or default priority is invalid")
    groups = raw["source_reason_codes"]
    if not isinstance(groups, dict) or not all(isinstance(groups.get(key), list) for key in ("confidence", "risk")):
        raise RoutingConfigurationError("review source reason-code groups are invalid")
    return {
        **raw,
        "routing_version": str(raw["routing_version"]),
        "source_reason_codes": {key: {str(item) for item in groups[key]} for key in ("confidence", "risk")},
    }


def _coerce_result(value: InspectionResultV1 | dict[str, Any] | None) -> InspectionResultV1 | None:
    if isinstance(value, InspectionResultV1):
        return value
    if isinstance(value, dict) and "review" in value:
        try:
            return InspectionResultV1.model_validate(value)
        except Exception:  # noqa: BLE001 - invalid snapshots are unknown, not not-required
            return None
    return None


def _error_code(exc: Exception) -> str:
    if isinstance(exc, review_service.ReviewRecordNotFoundError):
        return "REVIEW_RECORD_NOT_FOUND"
    if isinstance(exc, review_service.ReviewValidationError):
        return "REVIEW_TASK_VALIDATION_FAILED"
    if isinstance(exc, review_service.ReviewConflictError):
        return "REVIEW_TASK_CONFLICT"
    return "REVIEW_TASK_CREATE_FAILED"


def _log_failure(record_id: str, routing: ReviewRoutingResult, summary: Any, exc: Exception | None, failure_logging_enabled: bool) -> None:
    detail = {
        "record_id": record_id,
        "routing_version": routing.routing_version,
        "error_code": routing.error_code,
        "review_required": routing.required if summary is None else summary.required,
        "priority": routing.priority if summary is None else summary.priority,
        "reasons": routing.reasons[:20],
    }
    LOGGER.warning("Automatic review routing failed detail=%s", json.dumps(detail, ensure_ascii=False), exc_info=exc is not None)
    if failure_logging_enabled:
        try:
            record_service.log_operation("AUTO_REVIEW_ROUTING_FAILED", "", json.dumps(detail, ensure_ascii=False, separators=(",", ":")))
        except Exception:  # noqa: BLE001 - logging failure must not affect inference
            LOGGER.warning("Automatic review routing failure log could not be persisted record_id=%s", record_id, exc_info=True)
