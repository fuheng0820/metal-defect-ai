"""Compatibility conversion from current and historical result dictionaries."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any

from backend.app.schemas.inspection_result import (
    AnomalyResult,
    ArtifactReference,
    ArtifactSet,
    BoundingBoxXYXY,
    DefectInstance,
    Geometry,
    ImageInfo,
    ImageQuality,
    InspectionResultV1,
    ModelRun,
    ModelRuns,
    QuantificationSummary,
    ReviewReservation,
    RiskResult,
    SegmentationReference,
)

KNOWN_TOP_LEVEL = {
    "schema_version", "record_id", "request_id", "batch_id", "created_at", "status", "mode", "processing_mode",
    "image_id", "image_name", "filename", "image_url", "image_path", "quality", "quality_v1", "quality_shadow", "model", "model_info",
    "requested_model_id", "detector_used", "segmenter_used", "anomaly_detector_used", "yolo_available",
    "deeplabv3plus_available", "patchcore_available", "fallback_used", "anomaly_used", "anomaly_score",
    "anomaly_level", "anomaly", "anomaly_threshold", "is_anomalous", "anomaly_status", "anomaly_message",
    "anomaly_provisional", "anomaly_heatmap_url", "defects", "report_url", "result_image_url", "mask_image_url", "heatmap_image_url",
    "quantification_status", "is_mock", "engine_message", "success", "message",
}


def normalize_inspection_result(raw: dict[str, Any], record_metadata: dict[str, Any] | None = None) -> InspectionResultV1:  # noqa: F405
    """Normalize a current inference response or parsed SQLite result_json."""
    if not isinstance(raw, dict):
        raise TypeError("inspection result must be a dictionary")
    metadata = record_metadata or {}
    quality_raw = dict(raw.get("quality")) if isinstance(raw.get("quality"), dict) else {}
    if isinstance(raw.get("quality_v1"), dict):
        quality_raw["quality_assessment_v1"] = raw["quality_v1"]
    model_raw = raw.get("model") if isinstance(raw.get("model"), dict) else {}
    model_info = raw.get("model_info") if isinstance(raw.get("model_info"), dict) else {}
    defects = [_defect(item, raw.get("mask_image_url")) for item in raw.get("defects", []) if isinstance(item, dict)]
    detection_executed = bool(raw.get("yolo_available")) or str(raw.get("detector_used") or "") not in {"", "Unavailable"}
    segmentation_executed = bool(raw.get("mask_image_url")) and str(raw.get("segmenter_used") or "") not in {"", "Unavailable"}
    anomaly_executed = bool(raw.get("anomaly_used"))
    anomaly_enabled = bool(raw.get("patchcore_available"))
    anomaly_raw = raw.get("anomaly") if isinstance(raw.get("anomaly"), dict) else {}
    anomaly_status = _text(anomaly_raw.get("status") or raw.get("anomaly_status"))
    if anomaly_status not in {"not_executed", "succeeded", "failed", "unavailable", "unknown"}:
        anomaly_status = "succeeded" if anomaly_executed else ("unavailable" if not anomaly_enabled else "not_executed")
    anomaly = AnomalyResult(  # noqa: F405
        enabled=anomaly_enabled, executed=anomaly_executed,
        anomaly_score=_nonnegative(anomaly_raw.get("anomaly_score", raw.get("anomaly_score"))) if anomaly_executed else None,
        threshold=_nonnegative(anomaly_raw.get("threshold", raw.get("anomaly_threshold"))) if anomaly_executed else None,
        is_anomalous=anomaly_raw.get("is_anomalous", raw.get("is_anomalous")) if anomaly_executed else None,
        heatmap_artifact=_artifact(anomaly_raw.get("anomaly_heatmap_url", raw.get("anomaly_heatmap_url")), "patchcore_anomaly_heatmap") if anomaly_executed else None,
        status=anomaly_status,
        message=_text(anomaly_raw.get("message") or raw.get("anomaly_message")) or (None if anomaly_executed else "PatchCore anomaly inference was not executed."),
        provisional=bool(anomaly_raw.get("provisional", raw.get("anomaly_provisional", True))),
    )
    warnings = []
    if raw.get("is_mock"):
        warnings.append("Source record is explicitly marked as mock.")
    if str(raw.get("quantification_status") or "").startswith("provisional"):
        warnings.append("Segmentation geometry is provisional cross-dataset evidence.")
    shadow = raw.get("quality_shadow") if isinstance(raw.get("quality_shadow"), dict) else {}
    warnings.extend(str(code) for code in shadow.get("warning_codes", []) if isinstance(code, str))
    return InspectionResultV1(  # noqa: F405
        record_id=_text(raw.get("record_id") or metadata.get("record_id")),
        request_id=_text(raw.get("request_id") or metadata.get("request_id")),
        batch_id=_text(raw.get("batch_id") or metadata.get("batch_id")),
        created_at=_date(raw.get("created_at") or metadata.get("created_at")),
        status="failed" if raw.get("success") is False else ("succeeded" if detection_executed else "unknown"),
        processing_mode=_text(raw.get("processing_mode") or raw.get("mode") or metadata.get("mode")),
        image=ImageInfo(  # noqa: F405
            image_id=_text(raw.get("image_id") or metadata.get("image_id")),
            filename=_text(raw.get("filename") or raw.get("image_name") or metadata.get("image_name")),
            width=_positive_int(quality_raw.get("width") or metadata.get("width")),
            height=_positive_int(quality_raw.get("height") or metadata.get("height")),
            image_mode=_text(metadata.get("image_mode")), source_path=_text(raw.get("image_path") or metadata.get("image_path")),
            source_url=_text(raw.get("image_url") or metadata.get("image_url")),
        ),
        quality=_quality(quality_raw),
        model_runs=ModelRuns(  # noqa: F405
            detection=_model_run(model_raw, model_info, raw, "detection", detection_executed),
            segmentation=_model_run(model_raw, model_info, raw, "segmentation", segmentation_executed),
            anomaly=_model_run(model_raw, model_info, raw, "anomaly", anomaly_executed),
        ),
        defects=defects, quantification=_summary(defects, detection_executed), anomaly=anomaly,
        risk=_aggregate_risk(defects), review=_review(defects, detection_executed),
        artifacts=ArtifactSet(  # noqa: F405
            original_image=_artifact(raw.get("image_url"), "original_image"),
            result_overlay=_artifact(raw.get("result_image_url"), "result_overlay"),
            segmentation_mask=_artifact(raw.get("mask_image_url"), "segmentation_mask"),
            anomaly_heatmap=_artifact(raw.get("anomaly_heatmap_url"), "patchcore_anomaly_heatmap"),
            visualization_heatmap=_artifact(raw.get("heatmap_image_url"), "mask_visualization"),
            html_report=_artifact(raw.get("report_url"), "html_report"),
        ),
        warnings=warnings,
        errors=[] if raw.get("success", True) is not False else [_text(raw.get("message")) or "Inference failed."],
        extensions=_top_extensions(raw),
    )


def normalize_legacy_result(raw: dict[str, Any], record_metadata: dict[str, Any] | None = None) -> InspectionResultV1:  # noqa: F405
    return normalize_inspection_result(raw, record_metadata)


def inspection_result_to_dict(result: InspectionResultV1) -> dict[str, Any]:  # noqa: F405
    return result.model_dump(mode="json", exclude_none=False)


def inspection_result_to_public_dict(result: InspectionResultV1) -> dict[str, Any]:
    """Return a public V1 representation without server filesystem paths."""
    public = inspection_result_to_dict(result)
    public["image"]["source_path"] = None
    for run in public["model_runs"].values():
        run["weights_path"] = None
    for artifact in public["artifacts"].values():
        if isinstance(artifact, dict):
            artifact["path"] = None
    for defect in public["defects"]:
        segmentation = defect.get("segmentation")
        if isinstance(segmentation, dict) and isinstance(segmentation.get("mask_artifact"), dict):
            segmentation["mask_artifact"]["path"] = None
        defect["extensions"] = _sanitize_public_extensions(defect.get("extensions"))
        defect["geometry"]["extensions"] = _sanitize_public_extensions(defect["geometry"].get("extensions"))
    public["extensions"] = _sanitize_public_extensions(public.get("extensions"))
    return public


def _defect(raw: dict[str, Any], mask_url: Any) -> DefectInstance:  # noqa: F405
    known = {"defect_id", "class_id", "defect_class", "class_name", "confidence", "bbox", "bbox_xyxy", "source", "source_model", "area_px", "area_ratio", "length_px", "width_px", "aspect_ratio", "defect_count", "connected_component_count", "max_area_px", "largest_component_area_px", "mask_evidence", "quantification_bbox", "risk_score", "risk_level", "risk_factors", "suggestion"}
    basis = "pixel" if any(raw.get(k) is not None for k in ("length_px", "width_px", "max_area_px", "area_px")) else ("normalized" if raw.get("area_ratio") is not None else "unknown")
    level = _text(raw.get("risk_level"))
    return DefectInstance(  # noqa: F405
        defect_id=_text(raw.get("defect_id")) or "unknown", class_id=_nonnegative_int(raw.get("class_id")),
        class_name=_text(raw.get("class_name") or raw.get("defect_class")) or "unknown",
        confidence=_ratio(raw.get("confidence")), bbox_xyxy=_bbox(raw.get("bbox_xyxy") or raw.get("bbox")),
        segmentation=SegmentationReference(mask_artifact=_artifact(mask_url, "segmentation_mask"), evidence=raw.get("mask_evidence")) if mask_url or "mask_evidence" in raw else None,  # noqa: F405
        geometry=Geometry(  # noqa: F405
            area_px=_nonnegative(raw.get("area_px")), area_ratio=_ratio(raw.get("area_ratio")),
            length_px=_nonnegative(raw.get("length_px")), width_px=_nonnegative(raw.get("width_px")),
            aspect_ratio=_nonnegative(raw.get("aspect_ratio")),
            connected_component_count=_nonnegative_int(raw.get("connected_component_count", raw.get("defect_count"))),
            largest_component_area_px=_nonnegative(raw.get("largest_component_area_px", raw.get("max_area_px"))),
            measurement_basis=basis,
            extensions={"quantification_bbox": raw["quantification_bbox"]} if raw.get("quantification_bbox") is not None else {},
        ),
        risk=RiskResult(  # noqa: F405
            score=_ratio(raw.get("risk_score")), level=level,
            factors=raw.get("risk_factors") if isinstance(raw.get("risk_factors"), dict) else {},
            suggestion=_text(raw.get("suggestion")), provisional=True,
            review_required=level == "review_required" or raw.get("risk_score") is None,
        ),
        source_model=_text(raw.get("source_model") or raw.get("source")),
        extensions={key: value for key, value in raw.items() if key not in known},
    )


def _bbox(value: Any) -> BoundingBoxXYXY | None:  # noqa: F405
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    values = tuple(_finite(item) for item in value)
    if any(item is None for item in values):
        return None
    try:
        return BoundingBoxXYXY(coordinates=values)  # type: ignore[arg-type]  # noqa: F405
    except ValueError:
        return None


def _quality(raw: dict[str, Any]) -> ImageQuality:  # noqa: F405
    if not raw:
        return ImageQuality()
    structured_metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
    metrics = dict(structured_metrics)
    for key in ("brightness", "contrast", "sharpness", "width", "height"):
        if key not in metrics and (value := _finite(raw.get(key))) is not None:
            metrics[key] = value
    if "brightness" not in metrics and metrics.get("brightness_mean") is not None:
        metrics["brightness"] = metrics["brightness_mean"]
    raw_status = _text(raw.get("status") or raw.get("quality_level")) or "unknown"
    status = {"good": "pass", "review": "warning", "evaluated": "unknown"}.get(raw_status, raw_status)
    if status not in {"pass", "warning", "reject", "unknown", "not_evaluated"}:
        status = "unknown"
    gate = _text(raw.get("gate_decision"))
    if gate not in {"allow", "allow_with_warning", "reject", "unknown"}:
        gate = {"pass": "allow", "warning": "allow_with_warning", "reject": "reject"}.get(status, "unknown")
    score = _nonnegative(raw.get("score"))
    if score is not None and score > 100:
        score = None
    return ImageQuality(
        assessment_version=_text(raw.get("assessment_version")),
        status=status,
        score=score,
        gate_decision=gate,
        metrics=metrics,
        checks=raw.get("checks") if isinstance(raw.get("checks"), list) else [],
        issues=[str(item) for item in raw.get("issues", [])] if isinstance(raw.get("issues"), list) else [],
        recommendation=_text(raw.get("recommendation")),
        evaluated=bool(raw.get("evaluated", True)),
        provisional=bool(raw.get("provisional", True)),
        evaluation_time_ms=_nonnegative(raw.get("evaluation_time_ms")),
        quality_assessment_v1=raw.get("quality_assessment_v1") if isinstance(raw.get("quality_assessment_v1"), dict) else None,
    )


def _model_run(model: dict[str, Any], info: dict[str, Any], raw: dict[str, Any], role: str, executed: bool) -> ModelRun:  # noqa: F405
    if role == "detection":
        name, model_id, enabled = raw.get("detector_used") or info.get("detector"), info.get("detector_id") or model.get("id"), model.get("is_active")
    elif role == "segmentation":
        name, model_id, enabled = raw.get("segmenter_used") or info.get("segmenter"), info.get("segmenter_id"), raw.get("segmenter_used") not in {None, "Unavailable"}
    else:
        anomaly_raw = raw.get("anomaly") if isinstance(raw.get("anomaly"), dict) else {}
        name = anomaly_raw.get("model_name") or raw.get("anomaly_detector_used") or info.get("anomaly_detector")
        model_id = anomaly_raw.get("model_id")
        enabled = raw.get("patchcore_available")
        status = _text(anomaly_raw.get("status"))
        if status not in {"not_executed", "succeeded", "failed", "unavailable", "unknown"}:
            status = "succeeded" if executed else ("unavailable" if enabled is False else "not_executed")
        return ModelRun(
            enabled=enabled,
            executed=executed,
            model_id=_text(model_id),
            model_name=_text(name),
            model_version=_text(anomaly_raw.get("model_version")),
            status=status,
            duration_ms=_nonnegative(anomaly_raw.get("duration_ms")),
            warnings=[str(item) for item in anomaly_raw.get("warnings", [])] if isinstance(anomaly_raw.get("warnings"), list) else [],
        )
    return ModelRun(enabled=enabled, executed=executed, model_id=_text(model_id), model_name=_text(name), model_version=_text(model.get("version")) if role == "detection" else None, weights_path=_text(model.get("weights_path") or model.get("artifact_path")) if role == "detection" else None, status="succeeded" if executed else ("unavailable" if enabled is False else "not_executed"))


def _summary(defects: list[DefectInstance], executed: bool) -> QuantificationSummary:  # noqa: F405
    areas = [d.geometry.largest_component_area_px for d in defects if d.geometry.largest_component_area_px is not None]
    lengths = [d.geometry.length_px for d in defects if d.geometry.length_px is not None]
    bases = {d.geometry.measurement_basis for d in defects}
    basis = "pixel" if "pixel" in bases else ("normalized" if "normalized" in bases else "unknown")
    return QuantificationSummary(defect_count=len(defects) if executed else None, largest_defect_area_px=max(areas) if areas else None, max_length_px=max(lengths) if lengths else None, measurement_basis=basis)


def _aggregate_risk(defects: list[DefectInstance]) -> RiskResult:  # noqa: F405
    if not defects:
        return RiskResult(score=None, level=None, provisional=True, review_required=False)
    rank = {"low": 0, "medium": 1, "high": 2, "review_required": 3}
    selected = max(defects, key=lambda d: (rank.get(d.risk.level or "", -1), d.risk.score if d.risk.score is not None else -1))
    return selected.risk.model_copy(deep=True)


def _review(defects: list[DefectInstance], executed: bool) -> ReviewReservation:  # noqa: F405
    required = any(d.risk.review_required for d in defects)
    return ReviewReservation(required=required, reasons=["risk_requires_review"] if required else [], status="pending" if required else ("not_required" if executed else "unknown"))


def _artifact(value: Any, kind: str) -> ArtifactReference | None:  # noqa: F405
    value = _text(value)
    if not value:
        return None
    public = value.startswith(("/", "http://", "https://"))
    return ArtifactReference(url=value if public else None, path=None if public else value, kind=kind)


def _top_extensions(raw: dict[str, Any]) -> dict[str, Any]:
    extensions = {key: value for key, value in raw.items() if key not in KNOWN_TOP_LEVEL}
    context_keys = (
        "requested_model_id", "fallback_used", "deeplabv3plus_available", "quantification_status",
        "engine_message", "anomaly_level", "is_mock",
    )
    context = {key: raw[key] for key in context_keys if key in raw and raw[key] is not None}
    if context:
        extensions["legacy_context"] = context
    return extensions


def _finite(value: Any) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _ratio(value: Any) -> float | None:
    value = _finite(value)
    return value if value is not None and 0 <= value <= 1 else None


def _nonnegative(value: Any) -> float | None:
    value = _finite(value)
    return value if value is not None and value >= 0 else None


def _positive_int(value: Any) -> int | None:
    value = _finite(value)
    return int(value) if value is not None and value >= 1 else None


def _nonnegative_int(value: Any) -> int | None:
    value = _finite(value)
    return int(value) if value is not None and value >= 0 else None


def _text(value: Any) -> str | None:
    return str(value).strip() if value is not None and str(value).strip() else None


def _date(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value)) if value else None
    except ValueError:
        return None


def _sanitize_public_extensions(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        return {item_key: _sanitize_public_extensions(item, item_key) for item_key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_public_extensions(item, key) for item in value]
    sensitive_key = any(token in key.lower() for token in ("path", "directory", "weights", "dataset_root", "temp"))
    if sensitive_key:
        return None
    if isinstance(value, str) and _looks_like_absolute_path(value):
        return None
    return value


def _looks_like_absolute_path(value: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[\\/]", value)) or value.startswith(("\\\\", "/home/", "/tmp/", "/var/", "/Users/"))
