"""Train YOLOv8n with the GC10 industrial-trial policy.

This script follows the current project decision:
- run 640 first with seed 20260706;
- train 768 only after the 640 candidate reaches mAP50 > 0.80;
- do not run 896 or multi-seed;
- do not auto-download weights.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts.build_yolov8n_industrial_aug_dataset import build_augmented_dataset
    from scripts.check_yolo_dataset import check_dataset
except ModuleNotFoundError:  # pragma: no cover
    from build_yolov8n_industrial_aug_dataset import build_augmented_dataset
    from check_yolo_dataset import check_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATASET = PROJECT_ROOT / "storage" / "datasets" / "yolo_defect"
AUG_DATASET = PROJECT_ROOT / "storage" / "datasets" / "yolo_defect_industrial_aug"
DEFAULT_DATA = AUG_DATASET / "data.yaml"
DEFAULT_WEIGHTS = PROJECT_ROOT / "storage" / "models" / "gc10_yolov8n_best.pt"
DEPLOY_TARGET = PROJECT_ROOT / "storage" / "models" / "gc10_yolov8n_best.pt"
DEFAULT_OUTPUT = PROJECT_ROOT / "storage" / "models" / "training_runs"
BASELINE = {
    "precision": 0.81685,
    "recall": 0.75709,
    "map50": 0.82548,
    "map50_95": 0.51670,
    "avg_inference_time_ms": 3.42,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLOv8n under the industrial trial policy.")
    parser.add_argument("--imgsz", type=int, default=640, choices=[640, 768])
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--source-data", default=str(SOURCE_DATASET))
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--device", default="0")
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--close-mosaic", type=int, default=15)
    parser.add_argument("--mosaic", type=float, default=0.0)
    parser.add_argument("--fliplr", type=float, default=0.5)
    parser.add_argument("--hsv-h", type=float, default=0.015)
    parser.add_argument("--hsv-s", type=float, default=0.7)
    parser.add_argument("--hsv-v", type=float, default=0.4)
    parser.add_argument("--deterministic", dest="deterministic", action="store_true", default=False)
    parser.add_argument("--non-deterministic", dest="deterministic", action="store_false")
    parser.add_argument("--optimizer", default="SGD", choices=["SGD", "AdamW", "Adam", "auto"])
    parser.add_argument("--lr0", type=float, default=0.0025)
    parser.add_argument("--lrf", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.937)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--warmup-epochs", type=float, default=3.0)
    parser.add_argument("--amp", dest="amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--build-aug", action="store_true", default=True)
    parser.add_argument("--reuse-aug", dest="build_aug", action="store_false")
    parser.add_argument("--overwrite-aug", action="store_true")
    parser.add_argument("--cos-lr", dest="cos_lr", action="store_true", default=True)
    parser.add_argument("--no-cos-lr", dest="cos_lr", action="store_false")
    parser.add_argument("--allow-768-without-gate", action="store_true")
    parser.add_argument("--no-deploy", action="store_true")
    parser.add_argument("--name", default="")
    args = parser.parse_args()

    result = train_yolov8n_industrial(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") in {"completed", "completed_not_deployed"} else 1


def train_yolov8n_industrial(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    source_data = _resolve_path(args.source_data)
    data_yaml = _resolve_path(args.data)
    weights = _resolve_path(args.weights)
    output = _resolve_path(args.output)
    run_name = args.name or f"yolov8n_industrial_{args.imgsz}_seed{args.seed}"
    run_dir = output / run_name
    summary_path = run_dir / "industrial_training_summary.json"
    output.mkdir(parents=True, exist_ok=True)

    base = {
        "status": "not_started",
        "model_name": "GC10 YOLOv8n Industrial Candidate",
        "imgsz": int(args.imgsz),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch": int(args.batch),
        "cos_lr": bool(args.cos_lr),
        "optimizer": str(args.optimizer),
        "lr0": float(args.lr0),
        "lrf": float(args.lrf),
        "momentum": float(args.momentum),
        "weight_decay": float(args.weight_decay),
        "warmup_epochs": float(args.warmup_epochs),
        "amp": bool(args.amp),
        "close_mosaic": int(args.close_mosaic),
        "mosaic": float(args.mosaic),
        "fliplr": float(args.fliplr),
        "hsv_h": float(args.hsv_h),
        "hsv_s": float(args.hsv_s),
        "hsv_v": float(args.hsv_v),
        "deterministic": bool(args.deterministic),
        "workers": 0,
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "output_dir": str(output),
        "run_name": run_name,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "baseline": BASELINE,
    }

    if int(args.imgsz) == 768 and not args.allow_768_without_gate:
        gate = _load_640_gate(output)
        if not gate.get("allowed"):
            result = {
                **base,
                "status": "blocked_by_640_gate",
                "message": "imgsz=768 is allowed only after the 640 candidate reaches mAP50 > 0.80.",
                "gate": gate,
            }
            _write_summary(summary_path, result)
            return result

    if not weights.exists():
        result = {
            **base,
            "status": "missing_weights",
            "message": f"Missing local YOLOv8n weights: {weights}. No auto-download is performed.",
        }
        _write_summary(summary_path, result)
        return result

    source_report = check_dataset(source_data)
    if source_report.get("status") != "ok":
        result = {
            **base,
            "status": "invalid_source_dataset",
            "message": "Source GC10 YOLO dataset check failed.",
            "source_report": source_report,
        }
        _write_summary(summary_path, result)
        return result

    augmentation_summary: dict[str, Any] | None = None
    if bool(args.build_aug) or not data_yaml.exists():
        augmentation_summary = build_augmented_dataset(
            source_dir=source_data,
            output_dir=data_yaml.parent,
            seed=int(args.seed),
            normal_copies=1,
            rare_extra_copies=2,
            overwrite=bool(args.overwrite_aug),
        )
        if augmentation_summary.get("status") != "completed":
            result = {
                **base,
                "status": "augmentation_failed",
                "message": "Failed to build industrial augmentation dataset.",
                "augmentation_summary": augmentation_summary,
            }
            _write_summary(summary_path, result)
            return result

    augmented_report = check_dataset(data_yaml.parent)
    if augmented_report.get("status") != "ok":
        result = {
            **base,
            "status": "invalid_augmented_dataset",
            "message": "Augmented dataset check failed.",
            "augmented_report": augmented_report,
            "augmentation_summary": augmentation_summary,
        }
        _write_summary(summary_path, result)
        return result

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        result = {**base, "status": "missing_dependency", "message": f"ultralytics is missing: {exc}"}
        _write_summary(summary_path, result)
        return result

    try:
        model = YOLO(str(weights))
        model.train(
            data=str(data_yaml),
            epochs=int(args.epochs),
            imgsz=int(args.imgsz),
            batch=int(args.batch),
            device=str(args.device),
            workers=0,
            patience=int(args.patience),
            project=str(output),
            name=run_name,
            exist_ok=True,
            seed=int(args.seed),
            deterministic=bool(args.deterministic),
            optimizer=str(args.optimizer),
            lr0=float(args.lr0),
            lrf=float(args.lrf),
            momentum=float(args.momentum),
            weight_decay=float(args.weight_decay),
            warmup_epochs=float(args.warmup_epochs),
            amp=bool(args.amp),
            cos_lr=bool(args.cos_lr),
            close_mosaic=int(args.close_mosaic),
            degrees=0.0,
            translate=0.0,
            scale=0.0,
            shear=0.0,
            perspective=0.0,
            hsv_h=float(args.hsv_h),
            hsv_s=float(args.hsv_s),
            hsv_v=float(args.hsv_v),
            mosaic=float(args.mosaic),
            fliplr=float(args.fliplr),
            mixup=0.0,
            copy_paste=0.0,
            erasing=0.0,
            plots=True,
            val=True,
        )

        best_pt = run_dir / "weights" / "best.pt"
        last_pt = run_dir / "weights" / "last.pt"
        if not best_pt.exists():
            result = {
                **base,
                "status": "completed_no_best_pt",
                "message": "Training ended but best.pt was not found.",
                "last_pt": str(last_pt) if last_pt.exists() else "",
                "augmentation_summary": augmentation_summary,
            }
            _write_summary(summary_path, result)
            return result

        val_metrics = _evaluate_model(YOLO(str(best_pt)), data_yaml, output / f"{run_name}_eval_val", "val", int(args.imgsz), int(args.batch), args.device)
        test_metrics = _evaluate_model(YOLO(str(best_pt)), data_yaml, output / f"{run_name}_eval_test", "test", int(args.imgsz), int(args.batch), args.device)
        gate = _deployment_gate(val_metrics, test_metrics)
        copied_to = ""
        status = "completed_not_deployed"
        if gate["deploy"] and not bool(args.no_deploy):
            DEPLOY_TARGET.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_pt, DEPLOY_TARGET)
            copied_to = str(DEPLOY_TARGET)
            status = "completed"

        result = {
            **base,
            "status": status,
            "message": "Training completed. Candidate deployed." if copied_to else "Training completed. Candidate did not pass deployment gate.",
            "best_pt": str(best_pt),
            "last_pt": str(last_pt) if last_pt.exists() else "",
            "copied_to": copied_to,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "deployment_gate": gate,
            "no_deploy": bool(args.no_deploy),
            "augmentation_summary": augmentation_summary,
            "elapsed_seconds": round(time.time() - started, 3),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
    except Exception as exc:  # noqa: BLE001
        result = {
            **base,
            "status": "failed",
            "message": f"YOLOv8n industrial training failed: {exc}",
            "elapsed_seconds": round(time.time() - started, 3),
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }

    _write_summary(summary_path, result)
    return result


def _evaluate_model(model: Any, data_yaml: Path, output_dir: Path, split: str, imgsz: int, batch: int, device: str) -> dict[str, Any]:
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        project=str(output_dir.parent),
        name=output_dir.name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    result = _extract_metrics(metrics)
    result["split"] = split
    result["output_dir"] = str(output_dir)
    return result


def _extract_metrics(metrics: Any) -> dict[str, Any]:
    box = getattr(metrics, "box", None)
    speed = getattr(metrics, "speed", None) or {}
    names = getattr(metrics, "names", None) or {}
    result = {
        "precision": float(getattr(box, "mp", 0.0) or 0.0),
        "recall": float(getattr(box, "mr", 0.0) or 0.0),
        "map50": float(getattr(box, "map50", 0.0) or 0.0),
        "map50_95": float(getattr(box, "map", 0.0) or 0.0),
        "avg_inference_time_ms": float(speed.get("inference", 0.0) or 0.0) if isinstance(speed, dict) else 0.0,
        "per_class": [],
    }
    if box is None:
        return result
    class_precision = _array(getattr(box, "p", []))
    class_recall = _array(getattr(box, "r", []))
    class_map50 = _array(getattr(box, "ap50", []))
    class_map = _array(getattr(box, "maps", []))
    class_count = max(len(class_precision), len(class_recall), len(class_map50), len(class_map))
    for idx in range(class_count):
        result["per_class"].append(
            {
                "class_id": idx,
                "class_name": str(names.get(idx, idx)) if isinstance(names, dict) else str(idx),
                "precision": _array_value(class_precision, idx),
                "recall": _array_value(class_recall, idx),
                "map50": _array_value(class_map50, idx),
                "map50_95": _array_value(class_map, idx),
            }
        )
    return result


def _deployment_gate(val_metrics: dict[str, Any], test_metrics: dict[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if val_metrics["map50"] <= 0.80:
        reasons.append("val mAP50 is not above 0.80")
    if val_metrics["recall"] < BASELINE["recall"]:
        reasons.append("val recall is below current baseline")
    if val_metrics["precision"] < 0.70:
        reasons.append("val precision is below 0.70 low-miss guardrail")
    if val_metrics["map50_95"] < BASELINE["map50_95"] - 0.03:
        reasons.append("val mAP50-95 regressed by more than 0.03")
    if test_metrics["map50"] <= 0.80:
        reasons.append("test mAP50 is not above 0.80")
    if test_metrics["recall"] < BASELINE["recall"] - 0.03:
        reasons.append("test recall regressed by more than 0.03")
    return {"deploy": not reasons, "reasons": reasons}


def _load_640_gate(output: Path) -> dict[str, Any]:
    candidates = sorted(
        output.glob("yolov8n_industrial_640_seed*/industrial_training_summary.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return {"allowed": False, "reason": "No 640 summary found."}
    errors: list[str] = []
    for latest in candidates:
        try:
            data = json.loads(latest.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            errors.append(f"Could not parse {latest}.")
            continue
        val_metrics = data.get("val_metrics") or {}
        if "map50" not in val_metrics:
            errors.append(f"No val mAP50 in {latest}.")
            continue
        map50 = float(val_metrics.get("map50") or 0.0)
        return {"allowed": map50 > 0.80, "map50": map50, "summary_path": str(latest)}
    return {"allowed": False, "reason": "No usable 640 summary found.", "errors": errors[:5]}


def _array(value: Any) -> list[float]:
    if value is None:
        return []
    try:
        return [float(item) for item in np.asarray(value).reshape(-1).tolist()]
    except Exception:  # noqa: BLE001
        return []


def _array_value(values: list[float], index: int) -> float:
    return float(values[index]) if index < len(values) else 0.0


def _resolve_path(value: str | Path) -> Path:
    path = Path(str(value))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _write_summary(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
