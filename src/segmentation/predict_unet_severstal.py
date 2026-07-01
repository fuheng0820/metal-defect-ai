"""Predict validation masks with the Severstal binary U-Net baseline."""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from severstal_utils import (
    build_binary_mask_for_image,
    get_rows_for_image,
    group_rows_by_image,
    overlay_image_mask,
    read_train_csv,
)
from train_unet_severstal import UNet, choose_device, load_split_image_files, validate_dataset


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(
        description="Predict Severstal validation masks.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, default=root / "data" / "severstal")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "train" / "best_model.pt",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "predictions",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Square input size override.")
    parser.add_argument("--height", type=int, default=None, help="Rectangular input height override.")
    parser.add_argument("--width", type=int, default=None, help="Rectangular input width override.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    argv = sys.argv[1:]
    args.imgsz_explicit = any(token == "--imgsz" or token.startswith("--imgsz=") for token in argv)
    args.rect_size_explicit = any(
        token == "--height"
        or token.startswith("--height=")
        or token == "--width"
        or token.startswith("--width=")
        for token in argv
    )
    return args


def resolve_prediction_size(args: argparse.Namespace, checkpoint: dict) -> tuple[int, int]:
    """Return prediction input size as (height, width)."""
    if args.rect_size_explicit:
        input_height = args.height if args.height is not None else int(checkpoint.get("input_height", 256))
        input_width = args.width if args.width is not None else int(checkpoint.get("input_width", 512))
    elif args.imgsz_explicit and args.imgsz is not None:
        input_height = input_width = args.imgsz
    else:
        input_height = int(checkpoint.get("input_height", checkpoint.get("imgsz", 256)))
        input_width = int(checkpoint.get("input_width", checkpoint.get("imgsz", 256)))

    if input_height <= 0 or input_width <= 0:
        raise ValueError("Input height and width must be positive.")
    if input_height % 8 != 0 or input_width % 8 != 0:
        raise ValueError("Input height and width must be divisible by 8 for this U-Net.")
    return input_height, input_width


def prepare_image_and_mask(
    image_path: Path,
    rows_by_image: dict[str, list[dict[str, str]]],
    input_height: int,
    input_width: int,
) -> tuple[Image.Image, torch.Tensor, np.ndarray]:
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        width, height = image.size
        resized = image.resize((input_width, input_height), Image.BILINEAR)

    rows = get_rows_for_image(rows_by_image, image_path.name)
    binary_mask = build_binary_mask_for_image(rows, shape=(height, width))
    true_mask = Image.fromarray((binary_mask * 255).astype(np.uint8)).resize(
        (input_width, input_height),
        Image.NEAREST,
    )
    true_mask_array = (np.asarray(true_mask, dtype=np.uint8) > 0).astype(np.uint8)
    image_array = np.asarray(resized, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    return resized, image_tensor, true_mask_array


def main() -> int:
    args = parse_args()
    if not args.model_path.exists():
        print(
            "ERROR: best model was not found. Train first with:\n"
            "  python src/segmentation/train_unet_severstal.py\n"
            f"Expected model path: {args.model_path}"
        )
        return 1

    try:
        images_dir, csv_path, _ = validate_dataset(args.data_root)
        _, val_files = load_split_image_files(args.data_root, images_dir)
        rows = read_train_csv(csv_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    device = choose_device(args.device)
    checkpoint = torch.load(args.model_path, map_location=device)
    try:
        input_height, input_width = resolve_prediction_size(args, checkpoint)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    model = UNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    rows_by_image = group_rows_by_image(rows)
    if not val_files:
        print("ERROR: Validation split is empty.")
        return 1

    rng = random.Random(args.seed)
    samples = rng.sample(val_files, k=min(args.samples, len(val_files)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Input resize: height={input_height}, width={input_width}")

    for index, image_path in enumerate(samples, start=1):
        resized, image_tensor, true_mask = prepare_image_and_mask(
            image_path,
            rows_by_image,
            input_height,
            input_width,
        )
        with torch.no_grad():
            logits = model(image_tensor.to(device))
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        pred_mask = (prob > args.threshold).astype(np.uint8)

        stem = image_path.stem
        prefix = f"{index:02d}_{stem}"
        resized.save(args.output_dir / f"{prefix}_original.jpg", quality=92)
        Image.fromarray((true_mask * 255).astype(np.uint8)).save(args.output_dir / f"{prefix}_true_mask.png")
        Image.fromarray((pred_mask * 255).astype(np.uint8)).save(args.output_dir / f"{prefix}_pred_mask.png")
        overlay = overlay_image_mask(resized, pred_mask)
        overlay.save(args.output_dir / f"{prefix}_overlay.jpg", quality=92)

        area_ratio = float(pred_mask.sum() / max(pred_mask.size, 1))
        print(f"{image_path.name}: predicted_area_ratio={area_ratio:.6f}")

    print(f"Saved {len(samples)} prediction samples to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
