"""Inference readiness checks and safe realtime inspection entrypoints."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import (
    quantification_service,
    report_service,
    risk_service,
    segmentation_service,
    storage_service,
)

if TYPE_CHECKING:
    from PIL import Image


GC10_DETECTOR_PATH = Path("results/gc10_yolo_baseline/train/weights/best.pt")
SEVERSTAL_SEGMENTER_PATH = Path("results/severstal_segmentation_baseline/train/best_model.pt")


def check_model_availability() -> dict[str, bool | str]:
    """Return local checkpoint availability for future inference integration."""
    gc10_available = GC10_DETECTOR_PATH.exists()
    severstal_available = SEVERSTAL_SEGMENTER_PATH.exists()
    ready_for_full_pipeline = gc10_available and severstal_available

    if ready_for_full_pipeline:
        message = (
            "已检测到检测与分割模型权重。当前版本已具备接入实时推理的本地条件；"
            "当前仅完成推理条件检查，实时推理流程尚未启用。下一阶段可实现真实推理流程。"
        )
    elif gc10_available:
        message = (
            "已检测到 GC10 目标检测权重，可用于后续接入缺陷类别识别与粗定位；"
            "当前仍不生成实时报告，因为分割权重缺失。"
        )
    elif severstal_available:
        message = (
            "已检测到 Severstal 分割权重，可用于后续接入像素级分割；"
            "当前仍不生成完整实时报告，因为检测权重缺失。"
        )
    else:
        message = (
            "当前仓库未包含模型权重。该页面暂不生成实时检测结果。请使用 Sample Gallery "
            "和 Inspection Report 查看完整的“检测—分割—量化—风险报告”样例流程；"
            "如在本地放置模型权重，后续可扩展为实时推理模式。"
        )

    return {
        "gc10_detector_available": gc10_available,
        "severstal_segmenter_available": severstal_available,
        "gc10_detector_path": GC10_DETECTOR_PATH.as_posix(),
        "severstal_segmenter_path": SEVERSTAL_SEGMENTER_PATH.as_posix(),
        "ready_for_full_pipeline": ready_for_full_pipeline,
        "message": message,
    }


def validate_realtime_dependencies() -> dict[str, Any]:
    """Return lightweight realtime dependency readiness without writing files."""
    runtime_dirs = [
        storage_service.UPLOADS_DIR,
        storage_service.PREDICTIONS_DIR,
        storage_service.REPORTS_DIR,
        storage_service.HISTORY_DIR,
    ]
    storage_ready = all(directory.exists() for directory in runtime_dirs)
    segmentation_status = segmentation_service.get_segmentation_model_status(SEVERSTAL_SEGMENTER_PATH)
    quantification_ready = all(
        callable(getattr(quantification_service, function_name, None))
        for function_name in ("normalize_mask", "quantify_mask", "summarize_quantification")
    )
    risk_ready = all(
        callable(getattr(risk_service, function_name, None))
        for function_name in ("calculate_risk", "risk_level_to_zh", "explain_risk_result")
    )
    report_ready = all(
        callable(getattr(report_service, function_name, None))
        for function_name in ("build_realtime_report", "build_realtime_markdown_report")
    )

    ready_for_realtime = (
        storage_ready
        and bool(segmentation_status.get("available"))
        and bool(segmentation_status.get("implementation_ready"))
        and quantification_ready
        and risk_ready
        and report_ready
    )
    if ready_for_realtime:
        message = "实时分析依赖已就绪，可以执行真实分割、量化、风险评分和报告生成。"
    else:
        message = (
            "实时分析入口已建立，但分割模型 adapter 当前不可用或未实现；"
            "系统不会伪造 mask、风险等级或报告。"
        )

    return {
        "storage_ready": storage_ready,
        "segmentation_status": segmentation_status,
        "quantification_ready": quantification_ready,
        "risk_ready": risk_ready,
        "report_ready": report_ready,
        "ready_for_realtime": ready_for_realtime,
        "message": message,
    }


def run_realtime_inspection(
    image: Image.Image,
    original_filename: str | None = None,
    sample_id: str | None = None,
) -> dict[str, Any]:
    """Run the realtime inspection pipeline when real segmentation is available."""
    inspection_id = (
        storage_service.sanitize_filename(sample_id)
        if sample_id
        else storage_service.create_inspection_id()
    )
    storage_service.ensure_runtime_dirs()
    image_metadata = storage_service.save_uploaded_image(
        image=image,
        inspection_id=inspection_id,
        original_filename=original_filename,
    )

    segmentation_status = segmentation_service.get_segmentation_model_status(SEVERSTAL_SEGMENTER_PATH)
    segmentation_result = segmentation_service.run_segmentation(
        image=image,
        checkpoint_path=SEVERSTAL_SEGMENTER_PATH,
    )
    if not segmentation_result.get("success"):
        return {
            "success": False,
            "status": "segmentation_unavailable",
            "inspection_id": inspection_id,
            "image_metadata": image_metadata,
            "model_status": segmentation_status,
            "segmentation_result": segmentation_result,
            "message": segmentation_result.get(
                "message",
                "当前分割模型不可用，因此不能生成实时分析结果。",
            ),
            "artifacts": {
                "uploaded_image": image_metadata.get("image_path"),
                "pred_mask": None,
                "overlay": None,
                "report": None,
            },
            "features": None,
            "risk_result": None,
            "report": None,
            "markdown_report": None,
        }

    pred_mask = segmentation_result.get("pred_mask")
    overlay_image = segmentation_result.get("overlay_image")
    if pred_mask is None:
        return {
            "success": False,
            "status": "segmentation_unavailable",
            "inspection_id": inspection_id,
            "image_metadata": image_metadata,
            "model_status": segmentation_status,
            "segmentation_result": segmentation_result,
            "message": "分割流程未返回真实 pred_mask，因此不能继续量化、风险评分或报告生成。",
            "artifacts": {
                "uploaded_image": image_metadata.get("image_path"),
                "pred_mask": None,
                "overlay": None,
                "report": None,
            },
            "features": None,
            "risk_result": None,
            "report": None,
            "markdown_report": None,
        }

    if overlay_image is None:
        overlay_image = segmentation_service.build_overlay_image(image, pred_mask)
        segmentation_result["overlay_image"] = overlay_image
        segmentation_result["overlay_width"], segmentation_result["overlay_height"] = overlay_image.size

    prediction_artifacts = storage_service.save_prediction_artifacts(
        inspection_id=inspection_id,
        pred_mask=pred_mask,
        overlay_image=overlay_image,
    )
    features = quantification_service.quantify_mask(pred_mask)
    risk_result = risk_service.calculate_risk(features)
    report = report_service.build_realtime_report(
        inspection_id=inspection_id,
        image_metadata=image_metadata,
        features=features,
        risk_result=risk_result,
    )
    markdown_report = report_service.build_realtime_markdown_report(report)
    report_artifact = storage_service.save_report_text(
        inspection_id=inspection_id,
        report_text=markdown_report,
        suffix="md",
    )
    storage_service.append_history_record(
        {
            "inspection_id": inspection_id,
            "status": "success",
            "original_filename": image_metadata.get("original_filename"),
            "image_path": image_metadata.get("image_path"),
            "pred_mask_path": prediction_artifacts.get("pred_mask_path"),
            "overlay_path": prediction_artifacts.get("overlay_path"),
            "report_path": report_artifact.get("report_path"),
            "risk_score": risk_result.get("risk_score"),
            "risk_level": risk_result.get("risk_level"),
            "predicted_area_ratio": features.get("predicted_area_ratio"),
            "connected_component_count": features.get("connected_component_count"),
            "original_width": segmentation_result.get("original_width"),
            "original_height": segmentation_result.get("original_height"),
            "model_input_width": segmentation_result.get("model_input_width"),
            "model_input_height": segmentation_result.get("model_input_height"),
            "mask_width": segmentation_result.get("mask_width"),
            "mask_height": segmentation_result.get("mask_height"),
            "overlay_width": segmentation_result.get("overlay_width"),
            "overlay_height": segmentation_result.get("overlay_height"),
        }
    )

    return {
        "success": True,
        "status": "success",
        "inspection_id": inspection_id,
        "image_metadata": image_metadata,
        "model_status": segmentation_status,
        "segmentation_result": segmentation_result,
        "message": "实时分析完成。",
        "artifacts": {
            "uploaded_image": image_metadata.get("image_path"),
            "pred_mask": prediction_artifacts.get("pred_mask_path"),
            "overlay": prediction_artifacts.get("overlay_path"),
            "report": report_artifact.get("report_path"),
        },
        "features": features,
        "risk_result": risk_result,
        "report": report,
        "markdown_report": markdown_report,
    }
