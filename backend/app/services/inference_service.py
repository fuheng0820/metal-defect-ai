"""Image inference orchestration for the FastAPI backend."""

from __future__ import annotations

import io
import os
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageOps

from ai_engine.detection import run_current_detection, run_mock_detection
from backend.app.services import image_quality_service, record_service, report_service
from backend.app.utils.paths import OUTPUTS_DIR, PROJECT_ROOT, UPLOADS_DIR, ensure_storage_dirs, path_to_url


SAFE_FILENAME_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
BATCH_ID_PATTERN = re.compile(r"^BATCH_[A-Za-z0-9_-]{4,72}$")
INFERENCE_LOCK = threading.Lock()


class InferenceUnavailableError(RuntimeError):
    """Raised when formal mode refuses to generate a mock inference result."""


def run_image_inference(
    file_bytes: bytes,
    filename: str | None,
    mode: str = "fast",
    model_id: str | None = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Run real fast inference when possible and persist an auditable record."""
    ensure_storage_dirs()
    record_id = _new_record_id()
    normalized_batch_id = _normalize_batch_id(batch_id)
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
    image_name = _safe_filename(filename or "uploaded_image.png")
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

    quality = image_quality_service.assess_image_quality(image)

    normalized_mode = str(mode or "fast").lower()
    if normalized_mode == "fast":
        # The local GPU is shared by YOLO and U-Net; serialize requests to
        # prevent concurrent model execution from exhausting VRAM.
        with INFERENCE_LOCK:
            engine_result = run_current_detection(image, detector_id=str(requested_model["id"]))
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
                    f"真实快速检测不可用，正式模式已禁止生成 mock 结果。原因：{engine_result.get('message', 'real inference failed')}"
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

    result_image_url = path_to_url(result_image_path)
    mask_image_url = path_to_url(mask_image_path)
    heatmap_image_url = path_to_url(heatmap_image_path)
    defects = _jsonable_defects(engine_result.get("defects") or [])
    primary_defect = defects[0] if defects else {}
    executed_model_id = str((engine_result.get("model_info") or {}).get("detector_id") or requested_model["id"])
    executed_model = record_service.get_model(executed_model_id) or requested_model
    report_artifact = report_service.generate_html_report(
        record_id=record_id,
        image_name=image_name,
        model_name=str(executed_model.get("name", "unknown")),
        detector_used=str(engine_result.get("detector_used", "Unknown")),
        segmenter_used=str(engine_result.get("segmenter_used", "Unknown")),
        anomaly_detector_used=engine_result.get("anomaly_detector_used"),
        yolo_available=bool(engine_result.get("yolo_available")),
        deeplabv3plus_available=bool(engine_result.get("deeplabv3plus_available")),
        patchcore_available=bool(engine_result.get("patchcore_available")),
        fallback_used=bool(engine_result.get("fallback_used")),
        anomaly_used=bool(engine_result.get("anomaly_used")),
        anomaly_score=engine_result.get("anomaly_score"),
        anomaly_level=engine_result.get("anomaly_level"),
        quantification_status=str(engine_result.get("quantification_status", "unknown")),
        model_info=engine_result.get("model_info") or {},
        image_url=image_url,
        result_image_url=result_image_url,
        mask_image_url=mask_image_url,
        heatmap_image_url=heatmap_image_url,
        quality=quality,
        defects=defects,
        is_mock=bool(engine_result.get("is_mock")),
        engine_message=str(engine_result.get("message", "")),
    )

    data = {
        "record_id": record_id,
        "batch_id": normalized_batch_id,
        "image_url": image_url,
        "result_image_url": result_image_url,
        "mask_image_url": mask_image_url,
        "heatmap_image_url": heatmap_image_url,
        "defects": defects,
        "report_url": report_artifact["report_url"],
        "mode": normalized_mode,
        "model": executed_model,
        "requested_model_id": str(requested_model["id"]),
        "detector_used": str(engine_result.get("detector_used", "Unknown")),
        "segmenter_used": str(engine_result.get("segmenter_used", "Unknown")),
        "anomaly_detector_used": engine_result.get("anomaly_detector_used"),
        "yolo_available": bool(engine_result.get("yolo_available")),
        "deeplabv3plus_available": bool(engine_result.get("deeplabv3plus_available")),
        "patchcore_available": bool(engine_result.get("patchcore_available")),
        "fallback_used": bool(engine_result.get("fallback_used")),
        "anomaly_used": bool(engine_result.get("anomaly_used")),
        "anomaly_score": engine_result.get("anomaly_score"),
        "anomaly_level": engine_result.get("anomaly_level"),
        "model_info": engine_result.get("model_info") or {},
        "quality": quality,
        "quantification_status": str(engine_result.get("quantification_status", "unknown")),
        "is_mock": bool(engine_result.get("is_mock")),
        "engine_message": str(engine_result.get("message", "")),
    }

    image_id = f"IMG_{uuid.uuid4().hex[:10].upper()}"
    created_at = datetime.now().isoformat(timespec="seconds")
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
            "image_url": image_url,
            "result_image_url": result_image_url,
            "mask_image_url": mask_image_url,
            "heatmap_image_url": heatmap_image_url,
            "report_url": report_artifact["report_url"],
            "created_at": created_at,
        }
    )
    return data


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
