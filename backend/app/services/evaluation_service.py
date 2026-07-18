"""YOLO evaluation service used by API and scripts."""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from backend.app.database.sqlite import execute
from backend.app.utils.paths import PROJECT_ROOT, resolve_project_path


DEFAULT_MODEL_PATH = PROJECT_ROOT / "storage" / "models" / "gc10_yolov8n_best.pt"
DEFAULT_DATASET_YAML = PROJECT_ROOT / "storage" / "datasets" / "yolo_defect" / "data.yaml"
DEFAULT_EVAL_OUTPUT = PROJECT_ROOT / "storage" / "models" / "evaluation_runs"


def evaluate_yolo_model(
    model_path: str | Path | None = None,
    dataset_yaml: str | Path | None = None,
    output_dir: str | Path | None = None,
    model_id: str | None = None,
    dataset_id: str | None = None,
    write_db: bool = True,
) -> dict[str, Any]:
    """Evaluate a local YOLO model if weights, dataset, and ultralytics are available."""
    resolved_model = _resolve_path(model_path, DEFAULT_MODEL_PATH)
    resolved_dataset = _resolve_path(dataset_yaml, DEFAULT_DATASET_YAML)
    resolved_output = _resolve_path(output_dir, DEFAULT_EVAL_OUTPUT)
    resolved_output.mkdir(parents=True, exist_ok=True)

    base = {
        "model_path": str(resolved_model),
        "dataset_yaml": str(resolved_dataset),
        "precision": 0.0,
        "recall": 0.0,
        "map50": 0.0,
        "map50_95": 0.0,
        "avg_inference_time_ms": 0.0,
    }

    weights_missing = not resolved_model.exists()
    dataset_missing = not resolved_dataset.exists()

    if weights_missing and dataset_missing:
        result = {
            **base,
            "success": False,
            "status": "missing_weights_and_dataset",
            "message": (
                f"当前未检测到 YOLO 权重，请先训练或放置权重文件 {resolved_model}；"
                f"当前未检测到 YOLO 数据集，请按 storage/datasets/yolo_defect/ 结构准备数据：{resolved_dataset}"
            ),
        }
        _write_summary(resolved_output, result)
        if write_db:
            _write_evaluation_record(result, model_id=model_id, dataset_id=dataset_id)
        return result

    if weights_missing:
        result = {
            **base,
            "success": False,
            "status": "missing_weights",
            "message": f"当前未检测到 YOLO 权重，请先训练或放置权重文件 {resolved_model}",
        }
        _write_summary(resolved_output, result)
        if write_db:
            _write_evaluation_record(result, model_id=model_id, dataset_id=dataset_id)
        return result

    if dataset_missing:
        result = {
            **base,
            "success": False,
            "status": "missing_dataset",
            "message": f"当前未检测到 YOLO 数据集，请按 storage/datasets/yolo_defect/ 结构准备数据：{resolved_dataset}",
        }
        _write_summary(resolved_output, result)
        if write_db:
            _write_evaluation_record(result, model_id=model_id, dataset_id=dataset_id)
        return result

    try:
        from ultralytics import YOLO
    except ImportError:
        result = {
            **base,
            "success": False,
            "status": "missing_dependency",
            "message": "未安装 ultralytics，无法运行 YOLO 评估。请在本地安装：pip install ultralytics",
        }
        _write_summary(resolved_output, result)
        if write_db:
            _write_evaluation_record(result, model_id=model_id, dataset_id=dataset_id)
        return result

    started = time.time()
    try:
        model = YOLO(str(resolved_model))
        metrics = model.val(data=str(resolved_dataset), verbose=False, project=str(resolved_output), name="val", exist_ok=True)
        result = {
            **base,
            **_extract_metrics(metrics),
            "success": True,
            "status": "completed",
            "message": "YOLO 评估完成。",
            "elapsed_seconds": round(time.time() - started, 3),
        }
    except Exception as exc:  # noqa: BLE001
        result = {
            **base,
            "success": False,
            "status": "failed",
            "message": f"YOLO 评估失败：{exc}",
            "elapsed_seconds": round(time.time() - started, 3),
        }

    _write_summary(resolved_output, result)
    if write_db:
        _write_evaluation_record(result, model_id=model_id, dataset_id=dataset_id)
    return result


def _extract_metrics(metrics: Any) -> dict[str, float]:
    box = getattr(metrics, "box", None)
    speed = getattr(metrics, "speed", None) or {}
    return {
        "precision": float(getattr(box, "mp", 0.0) or 0.0),
        "recall": float(getattr(box, "mr", 0.0) or 0.0),
        "map50": float(getattr(box, "map50", 0.0) or 0.0),
        "map50_95": float(getattr(box, "map", 0.0) or 0.0),
        "avg_inference_time_ms": float(speed.get("inference", 0.0) or 0.0) if isinstance(speed, dict) else 0.0,
    }


def _write_summary(output_dir: Path, result: dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def _write_evaluation_record(
    result: dict[str, Any],
    model_id: str | None = None,
    dataset_id: str | None = None,
) -> None:
    metrics = {
        "precision": result.get("precision", 0.0),
        "recall": result.get("recall", 0.0),
        "map50": result.get("map50", 0.0),
        "map50_95": result.get("map50_95", 0.0),
        "avg_inference_time_ms": result.get("avg_inference_time_ms", 0.0),
        "status": result.get("status"),
        "message": result.get("message"),
    }
    execute(
        "INSERT INTO evaluation_records (eval_id, model_id, dataset_id, metrics_json, created_at) VALUES (?, ?, ?, ?, ?)",
        (
            f"EVAL_{uuid.uuid4().hex[:8].upper()}",
            str(model_id or result.get("model_path")),
            str(dataset_id or result.get("dataset_yaml")),
            json.dumps(metrics, ensure_ascii=False),
            datetime.now().isoformat(timespec="seconds"),
        ),
    )


def _resolve_path(value: str | Path | None, default: Path) -> Path:
    if value is None or str(value).strip() == "":
        return default
    path = Path(str(value))
    if path.is_absolute():
        return path
    return resolve_project_path(path)
