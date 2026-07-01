"""Analyze the trained GC10-DET YOLOv8 baseline without retraining."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IOU_THRESHOLD = 0.50
BASELINE_METRICS = {
    "mAP@0.5": 0.6966,
    "mAP@0.5:0.95": 0.3530,
    "Precision": 0.6741,
    "Recall": 0.6608,
}


@dataclass
class BoxItem:
    image_path: Path
    class_id: int
    class_name: str
    bbox: tuple[float, float, float, float]
    conf: float | None = None
    index: int = 0


@dataclass
class MatchItem:
    image_path: Path
    pred: BoxItem | None
    gt: BoxItem | None
    iou: float
    kind: str


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Analyze GC10-DET YOLOv8 baseline errors.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=root / "results" / "gc10_yolo_baseline" / "train" / "weights" / "best.pt",
    )
    parser.add_argument("--data", type=Path, default=root / "configs" / "gc10_yolo.yaml")
    parser.add_argument("--images", type=Path, default=root / "data" / "gc10-det" / "test" / "images")
    parser.add_argument("--labels", type=Path, default=root / "data" / "gc10-det" / "test" / "labels")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=root / "results" / "gc10_yolo_baseline" / "analysis",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD)
    parser.add_argument("--examples-per-type", type=int, default=10)
    parser.add_argument("--device", default=None, help="CUDA device id, 'cpu', or None for auto.")
    return parser.parse_args()


def load_names(data_yaml: Path) -> list[str]:
    with data_yaml.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data.get("names", {})
    if isinstance(names, dict):
        return [str(names[i]) for i in sorted(names)]
    return [str(name) for name in names]


def list_images(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def yolo_to_xyxy(values: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x, y, w, h = values
    x1 = (x - w / 2) * width
    y1 = (y - h / 2) * height
    x2 = (x + w / 2) * width
    y2 = (y + h / 2) * height
    return (
        max(0.0, min(float(width), x1)),
        max(0.0, min(float(height), y1)),
        max(0.0, min(float(width), x2)),
        max(0.0, min(float(height), y2)),
    )


def read_yolo_labels(label_path: Path, image_path: Path, names: list[str]) -> list[BoxItem]:
    with Image.open(image_path) as im:
        width, height = im.size
    boxes: list[BoxItem] = []
    if not label_path.exists():
        return boxes
    for idx, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines()):
        parts = raw.strip().split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        boxes.append(
            BoxItem(
                image_path=image_path,
                class_id=class_id,
                class_name=names[class_id] if 0 <= class_id < len(names) else str(class_id),
                bbox=yolo_to_xyxy(coords, width, height),
                index=idx,
            )
        )
    return boxes


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def safe_float_list(value) -> list[float]:
    if value is None:
        return []
    try:
        return [float(v) for v in value]
    except TypeError:
        return []


def read_existing_ultralytics_metrics(path: Path, names: list[str]) -> dict[int, dict[str, float]]:
    if not path.exists():
        return {}
    metrics: dict[int, dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            class_id = int(row["class_id"])
            if 0 <= class_id < len(names):
                metrics[class_id] = {
                    "ultralytics_precision": float(row.get("ultralytics_precision", "nan")),
                    "ultralytics_recall": float(row.get("ultralytics_recall", "nan")),
                    "ap50": float(row.get("ap50", "nan")),
                    "ap50_95": float(row.get("ap50_95", "nan")),
                }
    return metrics


def run_ultralytics_val(
    model: YOLO,
    data_yaml: Path,
    output_dir: Path,
    names: list[str],
    imgsz: int,
    device,
) -> dict[int, dict[str, float]]:
    metrics_csv = output_dir / "ultralytics_class_metrics.csv"
    cached = read_existing_ultralytics_metrics(metrics_csv, names)
    if cached:
        return cached

    val_dir = output_dir / "ultralytics_test_val"
    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=imgsz,
        device=device,
        project=str(output_dir),
        name="ultralytics_test_val",
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    box = getattr(metrics, "box", None)
    raw_class_indices = getattr(box, "ap_class_index", None)
    if raw_class_indices is None or len(raw_class_indices) == 0:
        class_indices = list(range(len(names)))
    else:
        class_indices = list(raw_class_indices)
    per_class: dict[int, dict[str, float]] = {}
    for local_idx, class_id in enumerate(class_indices):
        class_id = int(class_id)
        p = r = ap50 = ap = math.nan
        if hasattr(box, "class_result"):
            try:
                p, r, ap50, ap = [float(v) for v in box.class_result(local_idx)]
            except Exception:
                p = r = ap50 = ap = math.nan
        else:
            p_values = safe_float_list(getattr(box, "p", None))
            r_values = safe_float_list(getattr(box, "r", None))
            ap50_values = safe_float_list(getattr(box, "ap50", None))
            ap_values = safe_float_list(getattr(box, "ap", None))
            if local_idx < len(p_values):
                p = p_values[local_idx]
            if local_idx < len(r_values):
                r = r_values[local_idx]
            if local_idx < len(ap50_values):
                ap50 = ap50_values[local_idx]
            if local_idx < len(ap_values):
                ap = ap_values[local_idx]
        per_class[class_id] = {
            "ultralytics_precision": p,
            "ultralytics_recall": r,
            "ap50": ap50,
            "ap50_95": ap,
        }

    write_ultralytics_metrics_csv(metrics_csv, names, per_class)

    for filename in ["confusion_matrix.png", "confusion_matrix_normalized.png", "BoxPR_curve.png"]:
        src = val_dir / filename
        if src.exists():
            shutil.copy2(src, output_dir / f"ultralytics_{filename}")
    return per_class


def write_ultralytics_metrics_csv(path: Path, names: list[str], metrics: dict[int, dict[str, float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "ultralytics_precision", "ultralytics_recall", "ap50", "ap50_95"])
        for class_id, name in enumerate(names):
            row = metrics.get(class_id, {})
            writer.writerow(
                [
                    class_id,
                    name,
                    fmt_float(row.get("ultralytics_precision")),
                    fmt_float(row.get("ultralytics_recall")),
                    fmt_float(row.get("ap50")),
                    fmt_float(row.get("ap50_95")),
                ]
            )


def fmt_float(value) -> str:
    if value is None:
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if math.isnan(value) else f"{value:.6f}"


def predictions_from_result(result, image_path: Path, names: list[str]) -> list[BoxItem]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    xyxy = result.boxes.xyxy.cpu().tolist()
    confs = result.boxes.conf.cpu().tolist()
    classes = result.boxes.cls.cpu().tolist()
    preds: list[BoxItem] = []
    for idx, (bbox, conf, cls) in enumerate(zip(xyxy, confs, classes)):
        class_id = int(cls)
        preds.append(
            BoxItem(
                image_path=image_path,
                class_id=class_id,
                class_name=names[class_id] if 0 <= class_id < len(names) else str(class_id),
                bbox=tuple(float(v) for v in bbox),
                conf=float(conf),
                index=idx,
            )
        )
    return preds


def match_predictions(
    image_path: Path,
    preds: list[BoxItem],
    gts: list[BoxItem],
    iou_threshold: float,
) -> tuple[list[MatchItem], list[MatchItem], list[MatchItem]]:
    matched_gts: set[int] = set()
    true_positives: list[MatchItem] = []
    false_positives: list[MatchItem] = []

    for pred in sorted(preds, key=lambda item: item.conf or 0.0, reverse=True):
        best_gt_idx = -1
        best_iou = 0.0
        for gt_idx, gt in enumerate(gts):
            if gt_idx in matched_gts or gt.class_id != pred.class_id:
                continue
            iou = box_iou(pred.bbox, gt.bbox)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            matched_gts.add(best_gt_idx)
            true_positives.append(MatchItem(image_path, pred, gts[best_gt_idx], best_iou, "tp"))
        else:
            false_positives.append(MatchItem(image_path, pred, None, best_iou, "fp"))

    false_negatives = [
        MatchItem(image_path, None, gt, 0.0, "fn")
        for gt_idx, gt in enumerate(gts)
        if gt_idx not in matched_gts
    ]
    return true_positives, false_positives, false_negatives


def update_confusion_matrix(
    matrix: np.ndarray,
    preds: list[BoxItem],
    gts: list[BoxItem],
    iou_threshold: float,
    background_idx: int,
) -> None:
    pairs: list[tuple[float, int, int]] = []
    for gt_idx, gt in enumerate(gts):
        for pred_idx, pred in enumerate(preds):
            iou = box_iou(gt.bbox, pred.bbox)
            if iou >= iou_threshold:
                pairs.append((iou, gt_idx, pred_idx))
    pairs.sort(reverse=True)

    used_gts: set[int] = set()
    used_preds: set[int] = set()
    for _iou, gt_idx, pred_idx in pairs:
        if gt_idx in used_gts or pred_idx in used_preds:
            continue
        gt = gts[gt_idx]
        pred = preds[pred_idx]
        matrix[gt.class_id, pred.class_id] += 1
        used_gts.add(gt_idx)
        used_preds.add(pred_idx)

    for gt_idx, gt in enumerate(gts):
        if gt_idx not in used_gts:
            matrix[gt.class_id, background_idx] += 1
    for pred_idx, pred in enumerate(preds):
        if pred_idx not in used_preds:
            matrix[background_idx, pred.class_id] += 1


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    color: tuple[int, int, int],
    text: str,
    width: int = 3,
) -> None:
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    label_y = max(0, y1 - 12)
    draw.rectangle([x1, label_y, min(x1 + max(60, 7 * len(text)), x2 + 80), label_y + 12], fill=color)
    draw.text((x1 + 2, label_y), text, fill=(255, 255, 255), font=font)


def save_example_images(
    examples: list[MatchItem],
    output_dir: Path,
    limit: int,
    all_gts: dict[Path, list[BoxItem]],
    all_preds: dict[Path, list[BoxItem]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = examples[:limit] if len(examples) > limit else examples
    for idx, item in enumerate(selected, start=1):
        with Image.open(item.image_path).convert("RGB") as im:
            draw = ImageDraw.Draw(im)
            for gt in all_gts.get(item.image_path, []):
                draw_box(draw, gt.bbox, (210, 180, 30), f"GT {gt.class_name}", width=1)
            for pred in all_preds.get(item.image_path, []):
                conf = pred.conf if pred.conf is not None else 0.0
                draw_box(draw, pred.bbox, (50, 130, 220), f"P {pred.class_name} {conf:.2f}", width=1)

            if item.kind == "tp" and item.pred and item.gt:
                draw_box(draw, item.gt.bbox, (40, 180, 80), f"TP GT {item.gt.class_name}", width=4)
                draw_box(draw, item.pred.bbox, (0, 220, 80), f"TP {item.pred.class_name} {item.iou:.2f}", width=4)
                suffix = item.pred.class_name
            elif item.kind == "fp" and item.pred:
                conf = item.pred.conf if item.pred.conf is not None else 0.0
                draw_box(draw, item.pred.bbox, (220, 40, 40), f"FP {item.pred.class_name} {conf:.2f}", width=4)
                suffix = item.pred.class_name
            elif item.kind == "fn" and item.gt:
                draw_box(draw, item.gt.bbox, (240, 140, 0), f"FN {item.gt.class_name}", width=4)
                suffix = item.gt.class_name
            else:
                suffix = "unknown"

            out_name = f"{idx:02d}_{item.image_path.stem}_{suffix}.jpg"
            im.save(output_dir / out_name, quality=92)


def write_class_metrics(
    output_dir: Path,
    names: list[str],
    true_counts: np.ndarray,
    pred_counts: np.ndarray,
    tp_counts: np.ndarray,
    fp_counts: np.ndarray,
    fn_counts: np.ndarray,
    ultralytics_metrics: dict[int, dict[str, float]],
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for class_id, name in enumerate(names):
        precision = tp_counts[class_id] / max(1, tp_counts[class_id] + fp_counts[class_id])
        recall = tp_counts[class_id] / max(1, true_counts[class_id])
        row = {
            "class_id": str(class_id),
            "class_name": name,
            "true_count": str(int(true_counts[class_id])),
            "predicted_count": str(int(pred_counts[class_id])),
            "tp": str(int(tp_counts[class_id])),
            "fp": str(int(fp_counts[class_id])),
            "fn": str(int(fn_counts[class_id])),
            "precision_at_conf": f"{precision:.6f}",
            "recall_at_conf": f"{recall:.6f}",
            "ultralytics_precision": fmt_float(ultralytics_metrics.get(class_id, {}).get("ultralytics_precision")),
            "ultralytics_recall": fmt_float(ultralytics_metrics.get(class_id, {}).get("ultralytics_recall")),
            "ap50": fmt_float(ultralytics_metrics.get(class_id, {}).get("ap50")),
            "ap50_95": fmt_float(ultralytics_metrics.get(class_id, {}).get("ap50_95")),
        }
        rows.append(row)

    path = output_dir / "class_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_match_records(path: Path, rows: Iterable[dict[str, str]]) -> None:
    fieldnames = [
        "kind",
        "image",
        "class_id",
        "class_name",
        "confidence",
        "iou",
        "bbox_xyxy",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mean_metric(rows: list[dict[str, str]], key: str) -> float:
    values = [float(row[key]) for row in rows if row.get(key)]
    return float(sum(values) / len(values)) if values else math.nan


def write_overall_metrics(output_dir: Path, class_rows: list[dict[str, str]]) -> dict[str, float]:
    metrics = {
        "test_ultralytics_precision_macro": mean_metric(class_rows, "ultralytics_precision"),
        "test_ultralytics_recall_macro": mean_metric(class_rows, "ultralytics_recall"),
        "test_ultralytics_mAP50_macro": mean_metric(class_rows, "ap50"),
        "test_ultralytics_mAP50_95_macro": mean_metric(class_rows, "ap50_95"),
    }
    with (output_dir / "overall_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for key, value in metrics.items():
            writer.writerow([key, fmt_float(value)])
    return metrics


def matrix_to_confusions(matrix: np.ndarray, names: list[str], background_idx: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for gt_idx in range(matrix.shape[0]):
        for pred_idx in range(matrix.shape[1]):
            if gt_idx == pred_idx or matrix[gt_idx, pred_idx] == 0:
                continue
            gt_name = "background" if gt_idx == background_idx else names[gt_idx]
            pred_name = "background" if pred_idx == background_idx else names[pred_idx]
            rows.append({"actual": gt_name, "predicted": pred_name, "count": str(int(matrix[gt_idx, pred_idx]))})
    rows.sort(key=lambda row: int(row["count"]), reverse=True)
    return rows


def save_confusion_matrix(output_dir: Path, matrix: np.ndarray, names: list[str]) -> list[dict[str, str]]:
    labels = names + ["background"]
    csv_path = output_dir / "confusion_matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual\\predicted", *labels])
        for label, row in zip(labels, matrix.tolist()):
            writer.writerow([label, *[int(v) for v in row]])

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("GC10-DET baseline confusion matrix (IoU >= 0.50)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = int(matrix[i, j])
            if value:
                ax.text(j, i, str(value), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    rows = matrix_to_confusions(matrix, names, len(names))
    with (output_dir / "confusion_pairs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["actual", "predicted", "count"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_report(
    docs_report: Path,
    analysis_report: Path,
    class_rows: list[dict[str, str]],
    overall_metrics: dict[str, float],
    confusion_rows: list[dict[str, str]],
    example_counts: dict[str, int],
    output_dir: Path,
) -> None:
    weak_by_ap = sorted(
        class_rows,
        key=lambda row: float(row["ap50"]) if row["ap50"] else -1.0,
    )[:4]
    weak_by_recall = sorted(class_rows, key=lambda row: float(row["recall_at_conf"]))[:4]
    top_confusions = confusion_rows[:8]

    def metric_table(rows: list[dict[str, str]]) -> str:
        lines = [
            "| 类别 | 真实框数 | 预测框数 | TP | FP | FN | P@0.25 | R@0.25 | AP50 | AP50-95 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            lines.append(
                f"| {row['class_name']} | {row['true_count']} | {row['predicted_count']} | "
                f"{row['tp']} | {row['fp']} | {row['fn']} | {row['precision_at_conf']} | "
                f"{row['recall_at_conf']} | {row['ap50']} | {row['ap50_95']} |"
            )
        return "\n".join(lines)

    confusion_text = "\n".join(
        f"- 真实 `{row['actual']}` 被预测为 `{row['predicted']}`：{row['count']}"
        for row in top_confusions
    ) or "- 在 IoU >= 0.50 条件下未发现明显的类别间混淆。"
    weak_ap_text = ", ".join(f"`{row['class_name']}` AP50={row['ap50']}" for row in weak_by_ap)
    weak_recall_text = ", ".join(f"`{row['class_name']}` R={row['recall_at_conf']}" for row in weak_by_recall)

    text = f"""# GC10-DET YOLOv8n Baseline 诊断分析

## 当前 baseline 指标

以下是 50 epochs baseline 完成后记录的主指标。本次诊断只读取已有 `best.pt`，没有重新训练，也没有修改模型权重。

| 指标 | 数值 |
|---|---:|
| mAP@0.5 | {BASELINE_METRICS['mAP@0.5']:.4f} |
| mAP@0.5:0.95 | {BASELINE_METRICS['mAP@0.5:0.95']:.4f} |
| Precision | {BASELINE_METRICS['Precision']:.4f} |
| Recall | {BASELINE_METRICS['Recall']:.4f} |

本次诊断重新加载 `results/gc10_yolo_baseline/train/weights/best.pt`，并在 `data/gc10-det/test/images/` 上进行预测与误差归因。

## 本次 test split 诊断指标

以下指标来自 `split=test` 的 Ultralytics 评估输出，作为本次诊断参考；它不替代上面的已完成 baseline 主指标。

| 指标 | 数值 |
|---|---:|
| test Precision macro | {overall_metrics['test_ultralytics_precision_macro']:.4f} |
| test Recall macro | {overall_metrics['test_ultralytics_recall_macro']:.4f} |
| test mAP@0.5 macro | {overall_metrics['test_ultralytics_mAP50_macro']:.4f} |
| test mAP@0.5:0.95 macro | {overall_metrics['test_ultralytics_mAP50_95_macro']:.4f} |

## 每个类别表现

{metric_table(class_rows)}

## 容易混淆或漏检的类别

以下统计来自 `results/gc10_yolo_baseline/analysis/confusion_pairs.csv`，其中 `background` 表示漏检或无对应真实框的误检：

{confusion_text}

AP50 最弱的类别：{weak_ap_text}。

按当前置信度阈值统计，Recall 较弱的类别：{weak_recall_text}。

从类别表现看，`punching_hole`、`welding_line`、`crescent_gap` 等结构明显的缺陷较容易检测；`inclusion`、`rolled_pit` 等小目标、稀疏样本或纹理不稳定类别更容易漏检，也更容易被相近表面缺陷吸收。

## 典型误检样例

已保存样例：

- 目录：`results/gc10_yolo_baseline/analysis/false_positive_examples/`
- 图片数量：{example_counts.get('fp', 0)}

这些图片展示了模型预测了缺陷框，但在 IoU >= 0.50 条件下没有匹配到同类真实框的情况，可用于分析误检来源。

## 典型漏检样例

已保存样例：

- 目录：`results/gc10_yolo_baseline/analysis/false_negative_examples/`
- 图片数量：{example_counts.get('fn', 0)}

这些图片展示了真实存在但未被模型正确匹配的缺陷，是后续改进 recall 和弱类别表现的重点依据。

## 检测正确样例

已保存样例：

- 目录：`results/gc10_yolo_baseline/analysis/true_positive_examples/`
- 图片数量：{example_counts.get('tp', 0)}

这些样例可作为 PPT 或 demo 中展示 baseline 可行性的证据。

## 对项目后续的影响

当前 baseline 已经能证明 GC10-DET 数据转换、YOLOv8 训练、GPU 环境、评估和预测链路是可行的，可以作为第一阶段技术验证结果。但类别级诊断显示，10 类缺陷的表现并不均衡：强类别适合用于早期展示，弱类别需要在申报材料中作为当前局限与后续优化方向说明。

在扩大任务范围之前，建议仍围绕 GC10 检测做以下工作：

- 重点复核 `inclusion` 和 `rolled_pit` 的漏检样例。
- 针对低频、小目标类别考虑类别均衡采样或定向增强。
- 若要继续提升检测性能，应另开 GC10-only 对照实验，不覆盖当前 baseline。
- demo 展示时可以单独调置信度阈值，但 baseline 指标应保持不变。

## 是否建议进入 Severstal 分割模块

暂不建议现在进入 Severstal 分割模块。当前结果足以证明 GC10 检测 baseline 可行，但弱类别和漏检模式还需要先诊断清楚并固化到报告中。下一步应继续围绕 GC10 检测做误差分析或一次受控改进实验；Severstal 分割应等当前 detection baseline 冻结后再作为独立模块讨论，不能和本阶段 GC10 检测混在一起。

## 输出文件

- 分析目录：`results/gc10_yolo_baseline/analysis/`
- 整体 test 指标：`results/gc10_yolo_baseline/analysis/overall_metrics.csv`
- 类别指标：`results/gc10_yolo_baseline/analysis/class_metrics.csv`
- 混淆矩阵图片：`results/gc10_yolo_baseline/analysis/confusion_matrix.png`
- 混淆矩阵 CSV：`results/gc10_yolo_baseline/analysis/confusion_matrix.csv`
- Ultralytics test 评估输出：`results/gc10_yolo_baseline/analysis/ultralytics_test_val/`
"""
    docs_report.parent.mkdir(parents=True, exist_ok=True)
    docs_report.write_text(text, encoding="utf-8")
    analysis_report.write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = project_root()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.weights.exists():
        print(f"ERROR: weights not found: {args.weights}")
        return 1
    if not args.data.exists():
        print(f"ERROR: data config not found: {args.data}")
        return 1
    if not args.images.exists() or not args.labels.exists():
        print("ERROR: expected test images and labels under data/gc10-det/test/.")
        return 1

    names = load_names(args.data)
    device = args.device if args.device is not None else (0 if torch.cuda.is_available() else "cpu")
    if device == "cpu" or not torch.cuda.is_available():
        print("WARNING: GPU not detected or CPU selected. Analysis will run on CPU.")

    model = YOLO(str(args.weights))
    labels_cache = args.labels.parent / f"{args.labels.name}.cache"
    labels_cache_existed = labels_cache.exists()
    ultralytics_metrics = run_ultralytics_val(model, args.data, output_dir, names, args.imgsz, device)
    if not labels_cache_existed and labels_cache.exists():
        labels_cache.unlink()

    images = list_images(args.images)
    if not images:
        print(f"ERROR: no test images found under {args.images}")
        return 1

    results = model.predict(
        source=[str(path) for path in images],
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=device,
        save=False,
        verbose=False,
        stream=False,
    )

    n = len(names)
    background_idx = n
    confusion = np.zeros((n + 1, n + 1), dtype=int)
    true_counts = np.zeros(n, dtype=int)
    pred_counts = np.zeros(n, dtype=int)
    tp_counts = np.zeros(n, dtype=int)
    fp_counts = np.zeros(n, dtype=int)
    fn_counts = np.zeros(n, dtype=int)
    all_gts: dict[Path, list[BoxItem]] = {}
    all_preds: dict[Path, list[BoxItem]] = {}
    tp_examples: list[MatchItem] = []
    fp_examples: list[MatchItem] = []
    fn_examples: list[MatchItem] = []
    record_rows: list[dict[str, str]] = []

    for image_path, result in zip(images, results):
        label_path = args.labels / f"{image_path.stem}.txt"
        gts = read_yolo_labels(label_path, image_path, names)
        preds = predictions_from_result(result, image_path, names)
        all_gts[image_path] = gts
        all_preds[image_path] = preds

        for gt in gts:
            true_counts[gt.class_id] += 1
        for pred in preds:
            pred_counts[pred.class_id] += 1

        tps, fps, fns = match_predictions(image_path, preds, gts, args.iou)
        for item in tps:
            tp_counts[item.pred.class_id] += 1  # type: ignore[union-attr]
        for item in fps:
            fp_counts[item.pred.class_id] += 1  # type: ignore[union-attr]
        for item in fns:
            fn_counts[item.gt.class_id] += 1  # type: ignore[union-attr]

        tp_examples.extend(tps)
        fp_examples.extend(fps)
        fn_examples.extend(fns)
        update_confusion_matrix(confusion, preds, gts, args.iou, background_idx)

        for item in [*tps, *fps, *fns]:
            box = item.pred or item.gt
            conf = "" if item.pred is None or item.pred.conf is None else f"{item.pred.conf:.6f}"
            record_rows.append(
                {
                    "kind": item.kind,
                    "image": str(image_path.relative_to(root)),
                    "class_id": str(box.class_id if box else ""),
                    "class_name": box.class_name if box else "",
                    "confidence": conf,
                    "iou": f"{item.iou:.6f}",
                    "bbox_xyxy": ",".join(f"{v:.1f}" for v in box.bbox) if box else "",
                }
            )

    tp_examples.sort(key=lambda item: item.pred.conf if item.pred and item.pred.conf is not None else 0.0, reverse=True)
    fp_examples.sort(key=lambda item: item.pred.conf if item.pred and item.pred.conf is not None else 0.0, reverse=True)
    fn_examples.sort(key=lambda item: item.gt.class_name if item.gt else "")

    class_rows = write_class_metrics(
        output_dir,
        names,
        true_counts,
        pred_counts,
        tp_counts,
        fp_counts,
        fn_counts,
        ultralytics_metrics,
    )
    overall_metrics = write_overall_metrics(output_dir, class_rows)
    write_match_records(output_dir / "match_records.csv", record_rows)
    confusion_rows = save_confusion_matrix(output_dir, confusion, names)

    save_example_images(
        tp_examples,
        output_dir / "true_positive_examples",
        args.examples_per_type,
        all_gts,
        all_preds,
    )
    save_example_images(
        fp_examples,
        output_dir / "false_positive_examples",
        args.examples_per_type,
        all_gts,
        all_preds,
    )
    save_example_images(
        fn_examples,
        output_dir / "false_negative_examples",
        args.examples_per_type,
        all_gts,
        all_preds,
    )

    example_counts = {
        "tp": min(len(tp_examples), args.examples_per_type),
        "fp": min(len(fp_examples), args.examples_per_type),
        "fn": min(len(fn_examples), args.examples_per_type),
    }
    make_report(
        root / "docs" / "gc10_baseline_analysis.md",
        output_dir / "gc10_baseline_analysis.md",
        class_rows,
        overall_metrics,
        confusion_rows,
        example_counts,
        output_dir,
    )

    print(f"Images analyzed: {len(images)}")
    print(f"Analysis saved to: {output_dir}")
    print(f"Class metrics: {output_dir / 'class_metrics.csv'}")
    print(f"Confusion matrix: {output_dir / 'confusion_matrix.png'}")
    print(f"Report: {root / 'docs' / 'gc10_baseline_analysis.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
