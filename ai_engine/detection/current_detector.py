"""Detection orchestration for the active local YOLOv8n and U-Net models."""

from __future__ import annotations

from typing import Any

from PIL import Image, ImageDraw

from ai_engine.anomaly.patchcore_detector import get_patchcore_status
from ai_engine.detection.yolo_detector import GC10_DET_CLASSES, get_yolo_status, run_yolo_detection
from ai_engine.quantification.geometry import quantify_mask, quantify_mask_in_bbox
from ai_engine.risk.rule_engine import calculate_rule_risk
from ai_engine.segmentation.deeplabv3plus_segmenter import get_deeplabv3plus_status
from src.services import segmentation_service


def run_current_detection(image: Image.Image, detector_id: str | None = None) -> dict[str, Any]:
    """Run the requested YOLO detector and optional U-Net geometry companion."""
    yolo_status = get_yolo_status(detector_id)
    deeplab_status = get_deeplabv3plus_status()
    patchcore_status = get_patchcore_status()
    unet_status = segmentation_service.get_segmentation_model_status()

    segmentation_result: dict[str, Any] | None = None
    pred_mask: Image.Image | None = None
    overlay_image = image.convert("RGB")
    if unet_status.get("available") and unet_status.get("implementation_ready"):
        segmentation_result = segmentation_service.run_segmentation(image)
        if segmentation_result.get("success"):
            pred_mask = segmentation_result.get("pred_mask")
            overlay_image = segmentation_result.get("overlay_image") or overlay_image

    yolo_result = run_yolo_detection(image, detector_id=detector_id) if yolo_status.get("yolo_available") else {
        "success": False,
        **yolo_status,
        "defects": [],
    }
    anomaly_score = patchcore_status.get("anomaly_score")

    if yolo_result.get("success"):
        detector_used = str(yolo_result.get("detector") or yolo_status.get("detector") or "YOLO")
        if pred_mask is not None:
            defects = _merge_yolo_defects_with_mask(
                yolo_defects=yolo_result.get("defects") or [],
                mask=pred_mask,
                anomaly_score=anomaly_score,
                detector_used=detector_used,
            )
            quantification_status = "provisional_unet_cross_dataset"
            segmenter_used = "UNetFallback"
        else:
            defects = _build_yolo_only_defects(yolo_result.get("defects") or [], detector_used)
            quantification_status = "unavailable"
            segmenter_used = "Unavailable"
        return _result(
            image=image,
            pred_mask=pred_mask,
            overlay_image=_draw_yolo_boxes(overlay_image, defects),
            defects=defects,
            detector_used=detector_used,
            segmenter_used=segmenter_used,
            yolo_result=yolo_result,
            unet_status=unet_status,
            segmentation_result=segmentation_result,
            deeplab_status=deeplab_status,
            patchcore_status=patchcore_status,
            fallback_used=False,
            quantification_status=quantification_status,
            message=(
                f"{detector_used} completed GC10-DET detection. "
                "U-Net geometry is provisional because its Severstal checkpoint has not been validated on GC10-DET."
                if pred_mask is not None
                else f"{detector_used} completed detection without an available segmentation companion."
            ),
        )

    if pred_mask is not None:
        features = quantify_mask(pred_mask)
        risk_result = calculate_rule_risk(features, defect_class="surface_defect", anomaly_score=anomaly_score)
        defects = _build_unet_fallback_defects(features, risk_result)
        return _result(
            image=image,
            pred_mask=pred_mask,
            overlay_image=overlay_image,
            defects=defects,
            detector_used="UNetFallback",
            segmenter_used="UNetFallback",
            yolo_result=yolo_result,
            unet_status=unet_status,
            segmentation_result=segmentation_result,
            deeplab_status=deeplab_status,
            patchcore_status=patchcore_status,
            fallback_used=True,
            quantification_status="unet_fallback",
            message="YOLO is unavailable. U-Net fallback only locates generic suspected defect regions.",
        )

    return {
        "success": False,
        "message": "Neither the requested YOLO detector nor the U-Net fallback is available.",
        "detector_used": "Unavailable",
        "segmenter_used": "Unavailable",
        "yolo_available": False,
        "deeplabv3plus_available": bool(deeplab_status.get("deeplabv3plus_available")),
        "patchcore_available": bool(patchcore_status.get("patchcore_available")),
        "fallback_used": True,
    }


def _merge_yolo_defects_with_mask(
    yolo_defects: list[dict[str, Any]],
    mask: Image.Image,
    anomaly_score: Any,
    detector_used: str,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for index, defect in enumerate(yolo_defects, start=1):
        defect_class = str(defect.get("defect_class") or "")
        if defect_class not in GC10_DET_CLASSES:
            continue
        features = quantify_mask_in_bbox(mask, defect.get("bbox") or [])
        if features.get("mask_evidence"):
            risk_result = calculate_rule_risk(features, defect_class=defect_class, anomaly_score=anomaly_score)
        else:
            risk_result = {
                "risk_score": None,
                "risk_level": "review_required",
                "risk_factors": None,
                "suggestion": "YOLO 已定位疑似缺陷，但辅助 mask 未在该检测框内提供像素证据，建议人工复检。",
            }
        merged.append(
            {
                **defect,
                "defect_id": str(defect.get("defect_id") or f"D{index:03d}"),
                "source": detector_used,
                "area_ratio": features.get("area_ratio"),
                "defect_count": features.get("defect_count"),
                "max_area_px": features.get("max_area_px"),
                "length_px": features.get("length_px"),
                "aspect_ratio": features.get("aspect_ratio"),
                "mask_evidence": features.get("mask_evidence"),
                "quantification_bbox": features.get("quantification_bbox"),
                "risk_score": risk_result.get("risk_score"),
                "risk_level": risk_result.get("risk_level"),
                "risk_factors": risk_result.get("risk_factors"),
                "suggestion": risk_result.get("suggestion"),
            }
        )
    return merged


def _build_yolo_only_defects(yolo_defects: list[dict[str, Any]], detector_used: str) -> list[dict[str, Any]]:
    """Avoid inventing pixel geometry or risk when no segmentation evidence exists."""
    return [
        {
            **defect,
            "source": detector_used,
            "area_ratio": None,
            "defect_count": None,
            "max_area_px": None,
            "length_px": None,
            "aspect_ratio": None,
            "mask_evidence": False,
            "risk_score": None,
            "risk_level": "review_required",
            "suggestion": "建议人工复检；当前没有可用的像素级量化证据。",
        }
        for defect in yolo_defects
    ]


def _build_unet_fallback_defects(features: dict[str, Any], risk_result: dict[str, Any]) -> list[dict[str, Any]]:
    if int(features.get("defect_count", 0)) <= 0:
        return []
    return [
        {
            "defect_id": "D001",
            "defect_class": "surface_defect",
            "confidence": None,
            "bbox": features.get("bbox", [0, 0, 0, 0]),
            "source": "UNetFallback",
            "area_ratio": features.get("area_ratio"),
            "defect_count": features.get("defect_count"),
            "max_area_px": features.get("max_area_px"),
            "length_px": features.get("length_px"),
            "aspect_ratio": features.get("aspect_ratio"),
            "mask_evidence": True,
            "risk_score": risk_result.get("risk_score"),
            "risk_level": risk_result.get("risk_level"),
            "risk_factors": risk_result.get("risk_factors"),
            "suggestion": risk_result.get("suggestion"),
        }
    ]


def _result(
    image: Image.Image,
    pred_mask: Image.Image | None,
    overlay_image: Image.Image,
    defects: list[dict[str, Any]],
    detector_used: str,
    segmenter_used: str,
    yolo_result: dict[str, Any],
    unet_status: dict[str, Any],
    segmentation_result: dict[str, Any] | None,
    deeplab_status: dict[str, Any],
    patchcore_status: dict[str, Any],
    fallback_used: bool,
    quantification_status: str,
    message: str,
) -> dict[str, Any]:
    return {
        "success": True,
        "is_mock": False,
        "message": message,
        "detector_used": detector_used,
        "segmenter_used": segmenter_used,
        "anomaly_detector_used": None,
        "yolo_available": bool(yolo_result.get("success")),
        "deeplabv3plus_available": bool(deeplab_status.get("deeplabv3plus_available")),
        "patchcore_available": bool(patchcore_status.get("patchcore_available")),
        "fallback_used": fallback_used,
        "anomaly_used": False,
        "anomaly_score": None,
        "anomaly_level": None,
        "quantification_status": quantification_status,
        "model_info": {
            "detector": detector_used,
            "detector_id": yolo_result.get("detector_id"),
            "segmenter": segmenter_used,
            "segmenter_id": "unet" if pred_mask is not None else None,
            "anomaly_detector": None,
        },
        "model_status": unet_status,
        "segmentation_result": _drop_images(segmentation_result or {}),
        "pred_mask": pred_mask or Image.new("L", image.size, 0),
        "overlay_image": overlay_image,
        "heatmap_image": _build_heatmap_from_mask(image, pred_mask),
        "defects": defects,
    }


def _draw_yolo_boxes(image: Image.Image, defects: list[dict[str, Any]]) -> Image.Image:
    boxed = image.convert("RGB").copy()
    draw = ImageDraw.Draw(boxed)
    for defect in defects:
        bbox = defect.get("bbox") or []
        if len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(value) for value in bbox]
        confidence = defect.get("confidence")
        confidence_text = "N/A" if confidence is None else f"{float(confidence):.2f}"
        label = f"{defect.get('defect_class', 'defect')} {confidence_text}"
        draw.rectangle([x1, y1, x2, y2], outline=(32, 112, 255), width=3)
        draw.rectangle([x1, max(0, y1 - 20), x1 + max(80, len(label) * 8), y1], fill=(32, 112, 255))
        draw.text((x1 + 4, max(0, y1 - 17)), label, fill=(255, 255, 255))
    return boxed


def _build_heatmap_from_mask(image: Image.Image, mask: Image.Image | None) -> Image.Image:
    base = image.convert("RGB")
    if mask is None:
        return base
    mask_image = mask.convert("L")
    if mask_image.size != base.size:
        mask_image = mask_image.resize(base.size, Image.NEAREST)
    heatmap = Image.new("RGB", base.size, (24, 28, 36))
    heat_pixels = heatmap.load()
    mask_pixels = mask_image.load()
    for y in range(base.height):
        for x in range(base.width):
            if mask_pixels[x, y] > 0:
                heat_pixels[x, y] = (255, 64, 64)
    return Image.blend(base, heatmap, 0.45)


def _drop_images(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key not in {"pred_mask", "overlay_image"}}
