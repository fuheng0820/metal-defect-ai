"""Image inference orchestration for the FastAPI backend."""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from ai_engine.detection import run_current_detection, run_mock_detection
from backend.app.schemas.inspection_result import InspectionResultV1
from backend.app.services import anomaly_service, image_quality_runtime, image_quality_service, record_service, report_service, review_routing_service
from backend.app.model_release import runtime as release_runtime
from backend.app.services import model_release_service
from backend.app.services.confidence_service import attach_confidence_assessment
from backend.app.services.result_normalizer import inspection_result_to_dict, normalize_inspection_result
from backend.app.utils.paths import OUTPUTS_DIR, PROJECT_ROOT, UPLOADS_DIR, ensure_storage_dirs, path_to_url


SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
BATCH_ID_PATTERN = re.compile(r"^BATCH_[A-Za-z0-9_-]{4,72}$")
INFERENCE_LOCK = threading.Lock()
LOGGER = logging.getLogger(__name__)


class InferenceUnavailableError(RuntimeError):
    """Raised when formal mode refuses to generate a mock inference result."""


class QualityGateRejected(ValueError):
    """Raised before persistence/model execution when basic quality hard checks fail."""

    def __init__(
        self,
        assessment: dict[str, Any],
        *,
        quality_v1: image_quality_runtime.QualityRuntimeOutcome | None = None,
        request_id: str | None = None,
    ):
        message = "图片因技术性输入问题无法安全处理。" if quality_v1 and quality_v1.inference_blocked else str(
            assessment.get("recommendation") or "图像未通过基础质量门控。"
        )
        super().__init__(message)
        self.assessment = assessment
        self.quality_v1 = quality_v1
        self.request_id = request_id or f"QREQ_{uuid.uuid4().hex[:16].upper()}"
        self.status_code = quality_v1.http_status if quality_v1 and quality_v1.http_status else 422


def run_image_inference(
    file_bytes: bytes,
    filename: str | None,
    mode: str = "fast",
    model_id: str | None = None,
    batch_id: str | None = None,
    content_type: str | None = None,
) -> dict[str, Any]:
    """Run real fast inference when possible and persist an auditable record."""
    ensure_storage_dirs()
    record_id = _new_record_id()
    normalized_batch_id = _normalize_batch_id(batch_id)
    decoded_image, quality = image_quality_service.decode_and_assess_image(file_bytes, content_type=content_type)
    LOGGER.info(
        "Image quality assessed record_id=%s assessment_version=%s status=%s gate_decision=%s issues=%s blocked=%s duration_ms=%s",
        record_id,
        quality.get("assessment_version"),
        quality.get("status"),
        quality.get("gate_decision"),
        ",".join(str(item) for item in quality.get("issues", [])),
        quality.get("gate_decision") == "reject",
        quality.get("evaluation_time_ms"),
    )
    image_name = _safe_filename(filename or "uploaded_image.png")
    quality_v1_outcome = image_quality_runtime.evaluate_for_runtime(
        decoded_image if decoded_image is not None else file_bytes,
        profile="inference",
        metadata={
            "filename": image_name,
            "content_type": content_type,
            "source": "inference_upload",
        },
        file_size_bytes=len(file_bytes),
        safe_to_continue=decoded_image is not None,
    )
    if quality_v1_outcome.inference_blocked:
        if decoded_image is not None:
            decoded_image.close()
        raise QualityGateRejected(
            quality,
            quality_v1=quality_v1_outcome,
            request_id=f"QREQ_{record_id.removeprefix('REC_')}",
        )
    if decoded_image is None or quality.get("gate_decision") == "reject":
        if decoded_image is not None:
            decoded_image.close()
        raise QualityGateRejected(quality, request_id=f"QREQ_{record_id.removeprefix('REC_')}")
    image = decoded_image.convert("RGB")
    requested_model = record_service.get_model(model_id) if model_id else record_service.get_active_model()
    if model_id and not requested_model:
        raise ValueError(f"模型不存在：{model_id}")
    if requested_model and str(requested_model.get("task_type")) not in {"detection", "object_detection"}:
        raise ValueError("检测中心只能选择已注册的目标检测模型。")
    if not requested_model:
        raise ValueError("未配置可用的目标检测模型。")

    upload_dir = UPLOADS_DIR / record_id
    output_dir = OUTPUTS_DIR / record_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = upload_dir / "original.png"
    image.save(image_path, format="PNG")
    image_url = path_to_url(image_path)

    normalized_mode = str(mode or "fast").lower()
    release_identity: dict[str, Any] = {}
    if normalized_mode == "fast":
        # The local GPU is shared by YOLO and U-Net; serialize requests to
        # prevent concurrent model execution from exhausting VRAM.
        with release_runtime.acquire("detector") as loaded_release:
            with INFERENCE_LOCK:
                engine_result = run_current_detection(image, detector_id=str(requested_model["id"]))
            if loaded_release and loaded_release.model_id == str(requested_model["id"]):
                assignment=model_release_service.get_assignment("detector")
                release_identity={"model_version":loaded_release.version,"release_id":loaded_release.release_id,"model_manifest_sha256":loaded_release.manifest_sha256,"active_assignment_version":assignment.get("assignment_version")}
                engine_result.setdefault("model_info",{}).update(release_identity)
        if not engine_result.get("success"):
            if _allow_mock_fallback():
                engine_result = run_mock_detection(
                    image=image,
                    reason=str(engine_result.get("message", "real inference failed")),
                    mode=normalized_mode,
                )
            else:
                _remove_incomplete_artifacts(upload_dir, output_dir)
                raise InferenceUnavailableError(
                    "模型权重未配置或真实推理不可用；系统不会生成 mock 结果。"
                    f"原因：{engine_result.get('message', 'real inference failed')}"
                )
    else:
        _remove_incomplete_artifacts(upload_dir, output_dir)
        raise ValueError("正式模式当前只支持快速检测，不再为预留模式生成 mock 结果。")

    result_image_path = output_dir / "result_overlay.png"
    mask_image_path = output_dir / "mask.png"
    heatmap_image_path = output_dir / "heatmap.png"
    engine_result["overlay_image"].save(result_image_path, format="PNG")
    engine_result["pred_mask"].save(mask_image_path, format="PNG")
    engine_result["heatmap_image"].save(heatmap_image_path, format="PNG")

    # PatchCore shares the decoded PIL image and output directory. Its own
    # fail-open result is always preserved without changing YOLO/risk outputs.
    try:
        with INFERENCE_LOCK:
            anomaly_result = anomaly_service.run_anomaly_inference(image, output_dir)
    except Exception as exc:  # only reachable when runtime fail_open=false
        LOGGER.warning("PatchCore orchestration failed open record_id=%s", record_id, exc_info=True)
        anomaly_result = {
            "enabled": True,
            "executed": False,
            "status": "failed",
            "model_id": None,
            "model_name": None,
            "model_version": None,
            "anomaly_score": None,
            "threshold": None,
            "is_anomalous": None,
            "provisional": True,
            "anomaly_heatmap_url": None,
            "duration_ms": 0.0,
            "warnings": [f"PATCHCORE_ORCHESTRATION_FAILED: {exc}"],
            "message": str(exc),
        }

    result_image_url = path_to_url(result_image_path)
    mask_image_url = path_to_url(mask_image_path)
    heatmap_image_url = path_to_url(heatmap_image_path)
    defects = _jsonable_defects(engine_result.get("defects") or [])
    primary_defect = defects[0] if defects else {}
    executed_model_id = str((engine_result.get("model_info") or {}).get("detector_id") or requested_model["id"])
    executed_model = record_service.get_model(executed_model_id) or requested_model
    planned_report_url = report_service.report_url_for_record(record_id)

    data = {
        "record_id": record_id,
        "batch_id": normalized_batch_id,
        "image_url": image_url,
        "result_image_url": result_image_url,
        "mask_image_url": mask_image_url,
        "heatmap_image_url": heatmap_image_url,
        "defects": defects,
        "report_url": planned_report_url,
        "mode": normalized_mode,
        "model": executed_model,
        "requested_model_id": str(requested_model["id"]),
        "detector_used": str(engine_result.get("detector_used", "Unknown")),
        "segmenter_used": str(engine_result.get("segmenter_used", "Unknown")),
        "anomaly_detector_used": anomaly_result.get("model_name"),
        "yolo_available": bool(engine_result.get("yolo_available")),
        "deeplabv3plus_available": bool(engine_result.get("deeplabv3plus_available")),
        "patchcore_available": bool(anomaly_result.get("enabled")),
        "fallback_used": bool(engine_result.get("fallback_used")),
        "anomaly_used": bool(anomaly_result.get("executed")),
        "anomaly_score": anomaly_result.get("anomaly_score"),
        "anomaly_level": engine_result.get("anomaly_level"),
        "anomaly_threshold": anomaly_result.get("threshold"),
        "is_anomalous": anomaly_result.get("is_anomalous"),
        "anomaly_status": anomaly_result.get("status"),
        "anomaly_message": anomaly_result.get("message"),
        "anomaly_provisional": anomaly_result.get("provisional", True),
        "anomaly_heatmap_url": anomaly_result.get("anomaly_heatmap_url"),
        "anomaly": anomaly_result,
        "model_info": engine_result.get("model_info") or {},
        "release_identity": release_identity,
        "quality": quality,
        "quality_shadow": {
            "configured_mode": quality_v1_outcome.configured_mode,
            "enforcement_mode": quality_v1_outcome.enforcement_mode,
            "enforcement_scope": quality_v1_outcome.enforcement_scope,
            "enforcement_applied": quality_v1_outcome.enforcement_applied,
            "inference_blocked": quality_v1_outcome.inference_blocked,
            "block_recommended": quality_v1_outcome.block_recommended,
            "reason": quality_v1_outcome.reason,
            "warning_codes": quality_v1_outcome.warning_codes,
        },
        "quantification_status": str(engine_result.get("quantification_status", "unknown")),
        "is_mock": bool(engine_result.get("is_mock")),
        "engine_message": str(engine_result.get("message", "")),
    }
    if quality_v1_outcome.payload is not None:
        data["quality_v1"] = quality_v1_outcome.payload

    image_id = f"IMG_{uuid.uuid4().hex[:10].upper()}"
    created_at = datetime.now().isoformat(timespec="seconds")
    result_v1 = None
    normalized_result = None
    try:
        normalized_result = normalize_inspection_result(
            data,
            {
                "record_id": record_id,
                "batch_id": normalized_batch_id,
                "image_id": image_id,
                "image_name": image_name,
                "created_at": created_at,
                "mode": normalized_mode,
                "width": image.width,
                "height": image.height,
                "image_path": str(image_path),
            },
        )
        normalized_result = _attach_persisted_confidence(normalized_result, record_id)
        result_v1 = inspection_result_to_dict(normalized_result)
        LOGGER.info(
            "Inspection result normalized record_id=%s schema_version=%s warnings=%d",
            record_id,
            normalized_result.schema_version,
            len(normalized_result.warnings),
        )
    except Exception:  # noqa: BLE001 - legacy persistence must survive V1 conversion failure
        LOGGER.warning("Inspection result V1 normalization failed record_id=%s", record_id, exc_info=True)
    report_metadata = {
        "record_id": record_id,
        "batch_id": normalized_batch_id,
        "image_id": image_id,
        "image_name": image_name,
        "created_at": created_at,
        "mode": normalized_mode,
        "width": image.width,
        "height": image.height,
        "image_path": str(image_path),
    }
    report_artifact = (
        report_service.generate_html_report_from_result(normalized_result)
        if normalized_result is not None
        else report_service.generate_html_report_from_legacy(data, report_metadata)
    )
    record_service.save_image_record(
        {
            "id": image_id,
            "record_id": record_id,
            "batch_id": normalized_batch_id,
            "filename": image_name,
            "path": str(image_path),
            "url": image_url,
            "width": image.width,
            "height": image.height,
            "created_at": created_at,
        }
    )
    record_service.save_inference_record(
        {
            "record_id": record_id,
            "batch_id": normalized_batch_id,
            "image_id": image_id,
            "image_name": image_name,
            "defect_type": str(primary_defect.get("defect_class") or "none"),
            "risk_level": str(primary_defect.get("risk_level") or "low"),
            "model_id": executed_model.get("id"),
            "model_name": executed_model.get("name"),
            "mode": normalized_mode,
            "is_mock": bool(engine_result.get("is_mock")),
            "result": data,
            "schema_version": "1.0" if result_v1 is not None else None,
            "result_v1": result_v1,
            "image_url": image_url,
            "result_image_url": result_image_url,
            "mask_image_url": mask_image_url,
            "heatmap_image_url": heatmap_image_url,
            "report_url": report_artifact["report_url"],
            "created_at": created_at,
            **release_identity,
        }
    )
    if normalized_result is not None:
        _route_review_after_persistence(record_id, normalized_result)
    return data


def _route_review_after_persistence(record_id: str, result: InspectionResultV1) -> None:
    """Keep all routing failures outside the successful inference transaction."""
    try:
        routing = review_routing_service.route_review_for_record(record_id, result)
        LOGGER.info(
            "Automatic review routing record_id=%s evaluated=%s required=%s status=%s review_id=%s error_code=%s",
            record_id, routing.evaluated, routing.required, routing.status, routing.review_id, routing.error_code,
        )
    except Exception:  # noqa: BLE001 - even unexpected router defects cannot change inference success
        LOGGER.warning("Unexpected automatic review routing failure record_id=%s", record_id, exc_info=True)


def _jsonable_defects(defects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    jsonable = []
    for defect in defects:
        clean = {}
        for key, value in defect.items():
            if isinstance(value, Path):
                clean[key] = str(value)
            else:
                clean[key] = value
        jsonable.append(clean)
    return jsonable


def _attach_persisted_confidence(result: InspectionResultV1, record_id: str) -> InspectionResultV1:
    """Attach a snapshot without allowing assessment failure to break inference."""
    confidence_started = time.perf_counter()
    try:
        enriched = attach_confidence_assessment(result, assessment_source="persisted")
        confidence = enriched.confidence
        LOGGER.info(
            "Confidence assessed record_id=%s assessment_version=%s assessment_source=%s config_digest=%s "
            "status=%s decision=%s review_priority=%s reason_codes=%s duration_ms=%.2f persisted=true runtime_derived=false",
            record_id, confidence.assessment_version, confidence.assessment_source, confidence.config_digest,
            confidence.status, confidence.decision, confidence.review_priority,
            ",".join(item.code for item in confidence.reasons),
            (time.perf_counter() - confidence_started) * 1000,
        )
        return enriched
    except Exception:  # noqa: BLE001 - confidence must not break successful inference persistence
        LOGGER.warning(
            "Confidence assessment failed record_id=%s persisted=false runtime_derived=false duration_ms=%.2f",
            record_id,
            (time.perf_counter() - confidence_started) * 1000,
            exc_info=True,
        )
        return result.model_copy(
            update={"confidence": None, "warnings": list(dict.fromkeys([*result.warnings, "CONFIDENCE_ASSESSMENT_FAILED"]))},
            deep=True,
        )


def _safe_filename(filename: str) -> str:
    safe = SAFE_FILENAME_PATTERN.sub("_", str(filename).replace("\\", "/").split("/")[-1]).strip("._-")
    return safe or "uploaded_image.png"


def _normalize_batch_id(batch_id: str | None) -> str | None:
    """Accept only frontend-generated batch identifiers for lightweight grouping."""
    if batch_id is None or not str(batch_id).strip():
        return None
    normalized = str(batch_id).strip()
    if not BATCH_ID_PATTERN.fullmatch(normalized):
        raise ValueError("batch_id 格式不合法。")
    return normalized


def _allow_mock_fallback() -> bool:
    override = os.getenv("MATERIALINSPECT_ALLOW_MOCK_FALLBACK")
    if override is not None:
        return override.strip().lower() in {"1", "true", "yes", "on"}
    config_path = PROJECT_ROOT / "configs" / "model_config.yaml"
    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}
    except OSError:
        return False
    policy = config.get("runtime_policy") if isinstance(config, dict) else {}
    return bool((policy or {}).get("allow_mock_fallback"))


def _remove_incomplete_artifacts(*paths: Path) -> None:
    for path in paths:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)


def _new_record_id() -> str:
    return f"REC_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6].upper()}"
