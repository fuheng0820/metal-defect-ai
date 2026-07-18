"""Run one manual Severstal realtime segmentation smoke test.

By default this script does not save outputs. Use --save to write pred_mask.png
and overlay.png under runtime/predictions/manual_test/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = PROJECT_ROOT / "results" / "severstal_segmentation_baseline" / "predictions"
SAVE_DIR = PROJECT_ROOT / "runtime" / "predictions" / "manual_test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one realtime segmentation smoke test.")
    parser.add_argument("--save", action="store_true", help="Save pred_mask.png and overlay.png to runtime.")
    return parser.parse_args()


def load_test_image() -> tuple[Image.Image, str]:
    sample_paths = sorted(PREDICTION_DIR.glob("*_original.jpg"))
    if sample_paths:
        sample_path = sample_paths[0]
        with Image.open(sample_path) as image:
            return image.convert("RGB"), sample_path.relative_to(PROJECT_ROOT).as_posix()
    return Image.new("RGB", (512, 256), color=(128, 128, 128)), "generated_gray_image"


def main() -> int:
    args = parse_args()
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    try:
        from src.services.segmentation_service import run_segmentation

        image, source = load_test_image()
        result = run_segmentation(image)
        print(f"image_source: {source}")
        print(f"success: {result.get('success')}")
        print(f"status: {result.get('status')}")
        print(f"message: {result.get('message')}")

        if not result.get("success"):
            return 0

        pred_mask = result["pred_mask"]
        overlay_image = result["overlay_image"]
        mask_array = np.asarray(pred_mask, dtype=np.uint8) > 0
        print(f"input_size: {result.get('input_size')}")
        print(f"mask_size: {pred_mask.size}")
        print(f"defect_pixel_count: {int(mask_array.sum())}")
        print(f"has_defect_pixels: {bool(mask_array.any())}")
        print(f"device: {result.get('device')}")

        if args.save:
            SAVE_DIR.mkdir(parents=True, exist_ok=True)
            pred_mask.save(SAVE_DIR / "pred_mask.png")
            overlay_image.save(SAVE_DIR / "overlay.png")
            print(f"saved_pred_mask: {(SAVE_DIR / 'pred_mask.png').as_posix()}")
            print(f"saved_overlay: {(SAVE_DIR / 'overlay.png').as_posix()}")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: realtime segmentation smoke test failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
