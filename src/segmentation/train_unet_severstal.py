"""Train a binary U-Net baseline for Severstal defect segmentation."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from severstal_utils import (
    build_binary_mask_for_image,
    get_rows_for_image,
    group_rows_by_image,
    read_split_csv,
    read_train_csv,
    validate_no_split_leakage,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(
        description="Train Severstal binary U-Net baseline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-root", type=Path, default=root / "data" / "severstal")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "severstal_segmentation_baseline" / "train",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--imgsz",
        type=int,
        default=256,
        help="Square input size for quick smoke tests; used when explicitly passed without --height/--width.",
    )
    parser.add_argument("--height", type=int, default=256, help="Rectangular input height.")
    parser.add_argument("--width", type=int, default=512, help="Rectangular input width.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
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


def resolve_input_size(args: argparse.Namespace) -> tuple[int, int]:
    """Return input size as (height, width)."""
    if args.rect_size_explicit or not args.imgsz_explicit:
        input_height, input_width = args.height, args.width
    else:
        input_height = input_width = args.imgsz

    if input_height <= 0 or input_width <= 0:
        raise ValueError("Input height and width must be positive.")
    if input_height % 8 != 0 or input_width % 8 != 0:
        raise ValueError("Input height and width must be divisible by 8 for this U-Net.")
    return input_height, input_width


def list_image_files(images_dir: Path) -> list[Path]:
    return sorted(path for path in images_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def validate_dataset(data_root: Path) -> tuple[Path, Path, list[Path]]:
    images_dir = data_root / "train_images"
    csv_path = data_root / "train.csv"
    missing = []
    if not images_dir.exists():
        missing.append(str(images_dir))
    if not csv_path.exists():
        missing.append(str(csv_path))
    if missing:
        raise FileNotFoundError(
            "Severstal dataset is not ready. Expected:\n"
            "  data/severstal/train_images/\n"
            "  data/severstal/train.csv\n"
            "Missing:\n  " + "\n  ".join(missing)
        )

    image_files = list_image_files(images_dir)
    if not image_files:
        raise FileNotFoundError(f"No image files found in {images_dir}")
    return images_dir, csv_path, image_files


def resolve_image_path(images_dir: Path, image_id: str) -> Path | None:
    exact_path = images_dir / image_id
    if exact_path.exists():
        return exact_path

    image_stem = Path(image_id).stem
    for suffix in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{image_stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


def load_split_image_files(data_root: Path, images_dir: Path) -> tuple[list[Path], list[Path]]:
    train_split_path = data_root / "splits" / "train_split.csv"
    val_split_path = data_root / "splits" / "val_split.csv"
    if not train_split_path.exists() or not val_split_path.exists():
        raise FileNotFoundError(
            "Fixed train/val split files were not found. Run first:\n"
            "  python src/segmentation/check_severstal_dataset.py\n"
            f"Expected:\n  {train_split_path}\n  {val_split_path}"
        )

    train_records = read_split_csv(train_split_path)
    val_records = read_split_csv(val_split_path)
    leakage = validate_no_split_leakage(train_records, val_records)
    if leakage:
        raise ValueError(f"Train/val ImageId leakage detected: {sorted(leakage)[:10]}")

    train_files = []
    val_files = []
    missing = []
    for record in train_records:
        path = resolve_image_path(images_dir, record["ImageId"])
        if path is None:
            missing.append(record["ImageId"])
        else:
            train_files.append(path)
    for record in val_records:
        path = resolve_image_path(images_dir, record["ImageId"])
        if path is None:
            missing.append(record["ImageId"])
        else:
            val_files.append(path)

    if missing:
        raise FileNotFoundError(f"Images listed in split CSV were not found: {missing[:10]}")
    if not train_files or not val_files:
        raise ValueError("Fixed split is invalid because train or val is empty.")
    return train_files, val_files


class SeverstalSegmentationDataset(Dataset):
    def __init__(
        self,
        image_files: list[Path],
        rows_by_image: dict[str, list[dict[str, str]]],
        input_height: int,
        input_width: int,
    ) -> None:
        self.image_files = image_files
        self.rows_by_image = rows_by_image
        self.input_height = input_height
        self.input_width = input_width

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_files[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            original_size = image.size
            image_resized = image.resize((self.input_width, self.input_height), Image.BILINEAR)

        width, height = original_size
        rows = get_rows_for_image(self.rows_by_image, image_path.name)
        binary_mask = build_binary_mask_for_image(rows, shape=(height, width))
        mask_image = Image.fromarray((binary_mask * 255).astype(np.uint8))
        mask_resized = mask_image.resize((self.input_width, self.input_height), Image.NEAREST)

        image_array = np.asarray(image_resized, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask_resized, dtype=np.float32) > 0).astype(np.float32)
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, mask_tensor


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.bottleneck = ConvBlock(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base_channels * 2, base_channels)
        self.out = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        bottleneck = self.bottleneck(self.pool(enc3))
        dec3 = self.dec3(torch.cat([self.up3(bottleneck), enc3], dim=1))
        dec2 = self.dec2(torch.cat([self.up2(dec3), enc2], dim=1))
        dec1 = self.dec1(torch.cat([self.up1(dec2), enc1], dim=1))
        return self.out(dec1)


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = (probs * targets).sum(dim=dims)
    denominator = probs.sum(dim=dims) + targets.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def compute_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    preds = (torch.sigmoid(logits) > 0.5).float()
    targets = (targets > 0.5).float()
    tp = (preds * targets).sum().item()
    fp = (preds * (1.0 - targets)).sum().item()
    fn = ((1.0 - preds) * targets).sum().item()
    eps = 1e-7
    return {
        "dice": (2.0 * tp) / (2.0 * tp + fp + fn + eps),
        "iou": tp / (tp + fp + fn + eps),
        "pixel_precision": tp / (tp + fp + eps),
        "pixel_recall": tp / (tp + fn + eps),
    }


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        device_arg = "cuda" if torch.cuda.is_available() else "cpu"
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
    device = torch.device(device_arg)
    if device.type == "cpu":
        print("Warning: training on CPU will be slow. Use --device cuda if a CUDA GPU is available.")
    return device


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    metric_sums = {"dice": 0.0, "iou": 0.0, "pixel_precision": 0.0, "pixel_recall": 0.0}
    batches = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, masks) + dice_loss(logits, masks)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        metrics = compute_metrics(logits.detach(), masks)
        total_loss += loss.item()
        for key, value in metrics.items():
            metric_sums[key] += value
        batches += 1

    average_loss = total_loss / max(batches, 1)
    average_metrics = {key: value / max(batches, 1) for key, value in metric_sums.items()}
    return average_loss, average_metrics


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    try:
        input_height, input_width = resolve_input_size(args)
        images_dir, csv_path, _ = validate_dataset(args.data_root)
        rows = read_train_csv(csv_path)
        train_files, val_files = load_split_image_files(args.data_root, images_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 1

    rows_by_image = group_rows_by_image(rows)
    device = choose_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Input resize: height={input_height}, width={input_width}")

    train_dataset = SeverstalSegmentationDataset(train_files, rows_by_image, input_height, input_width)
    val_dataset = SeverstalSegmentationDataset(val_files, rows_by_image, input_height, input_width)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = UNet().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_dice = -1.0
    metrics_path = args.output_dir / "metrics.csv"

    with metrics_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "val_loss",
                "dice",
                "iou",
                "pixel_precision",
                "pixel_recall",
            ]
        )

        for epoch in range(1, args.epochs + 1):
            train_loss, _ = run_epoch(model, train_loader, criterion, device, optimizer)
            val_loss, val_metrics = run_epoch(model, val_loader, criterion, device)
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_metrics['dice']:.6f}",
                    f"{val_metrics['iou']:.6f}",
                    f"{val_metrics['pixel_precision']:.6f}",
                    f"{val_metrics['pixel_recall']:.6f}",
                ]
            )
            f.flush()

            print(
                f"Epoch {epoch}/{args.epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"Dice={val_metrics['dice']:.4f} IoU={val_metrics['iou']:.4f} "
                f"Precision={val_metrics['pixel_precision']:.4f} "
                f"Recall={val_metrics['pixel_recall']:.4f}"
            )

            checkpoint = {
                "epoch": epoch,
                "imgsz": args.imgsz,
                "input_height": input_height,
                "input_width": input_width,
                "model_state_dict": model.state_dict(),
                "metrics": val_metrics,
            }
            torch.save(checkpoint, args.output_dir / "last_model.pt")
            if val_metrics["dice"] > best_dice:
                best_dice = val_metrics["dice"]
                torch.save(checkpoint, args.output_dir / "best_model.pt")

    print(f"Training complete. Best model: {args.output_dir / 'best_model.pt'}")
    print(f"Metrics CSV: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
