"""Inference readiness checks for the Streamlit MVP.

This module intentionally does not load model weights or run inference. It only
checks whether local checkpoint files exist so the UI can report readiness for a
future real-time inference phase.
"""

from __future__ import annotations

from pathlib import Path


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
