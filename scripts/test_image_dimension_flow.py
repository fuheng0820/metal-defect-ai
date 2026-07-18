"""Check the realtime segmentation image dimension flow without writing files."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = PROJECT_ROOT / "results" / "severstal_segmentation_baseline" / "predictions"
EXPECTED_MASK_SIZE = (512, 256)
REQUIRED_DIMENSION_FIELDS = [
    "original_width",
    "original_height",
    "model_input_width",
    "model_input_height",
    "mask_width",
    "mask_height",
    "overlay_width",
    "overlay_height",
]


def fail(message: str) -> int:
    print(f"[FAILED] {message}", file=sys.stderr)
    return 1


def load_sample_image() -> tuple[Image.Image, Path]:
    sample_paths = sorted(PREDICTION_DIR.glob("*_original.jpg"))
    if not sample_paths:
        raise FileNotFoundError(f"No *_original.jpg sample found under {PREDICTION_DIR}")

    sample_path = sample_paths[0]
    with Image.open(sample_path) as image:
        return image.convert("RGB"), sample_path


def main() -> int:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    try:
        from src.services.segmentation_service import run_segmentation

        image, sample_path = load_sample_image()
        original_size = image.size
        result = run_segmentation(image)
    except Exception as exc:  # noqa: BLE001
        return fail(f"dimension flow test crashed: {exc}")

    print(f"image_source: {sample_path.relative_to(PROJECT_ROOT).as_posix()}")
    print(f"original_size: {original_size[0]} x {original_size[1]}")
    print(f"success: {result.get('success')}")
    print(f"status: {result.get('status')}")
    print(f"message: {result.get('message')}")

    if not result.get("success"):
        return fail("run_segmentation did not succeed")

    pred_mask = result.get("pred_mask")
    overlay_image = result.get("overlay_image")
    if pred_mask is None:
        return fail("run_segmentation did not return pred_mask")
    if overlay_image is None:
        return fail("run_segmentation did not return overlay_image")

    mask_size = pred_mask.size
    overlay_size = overlay_image.size
    print(f"model_input_size: {result.get('model_input_width')} x {result.get('model_input_height')}")
    print(f"mask_size: {mask_size[0]} x {mask_size[1]}")
    print(f"overlay_size: {overlay_size[0]} x {overlay_size[1]}")

    missing_fields = [field for field in REQUIRED_DIMENSION_FIELDS if field not in result]
    if missing_fields:
        return fail(f"missing dimension fields: {', '.join(missing_fields)}")

    checks = {
        "original_width matches": result.get("original_width") == original_size[0],
        "original_height matches": result.get("original_height") == original_size[1],
        "model_input_width is 512": result.get("model_input_width") == EXPECTED_MASK_SIZE[0],
        "model_input_height is 256": result.get("model_input_height") == EXPECTED_MASK_SIZE[1],
        "pred_mask size is 512x256": mask_size == EXPECTED_MASK_SIZE,
        "mask_width matches pred_mask": result.get("mask_width") == mask_size[0],
        "mask_height matches pred_mask": result.get("mask_height") == mask_size[1],
        "overlay size equals original": overlay_size == original_size,
        "overlay_width matches overlay": result.get("overlay_width") == overlay_size[0],
        "overlay_height matches overlay": result.get("overlay_height") == overlay_size[1],
    }
    failed_checks = [name for name, passed in checks.items() if not passed]
    for name, passed in checks.items():
        print(f"[{'OK' if passed else 'FAILED'}] {name}")

    if failed_checks:
        return fail("dimension checks failed: " + "; ".join(failed_checks))

    print("IMAGE DIMENSION FLOW CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
