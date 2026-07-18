"""Isolated PatchCore experiment lab; never enters the production inference workflow."""

from __future__ import annotations

import hashlib
import io
import json
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from ai_engine.anomaly.patchcore_detector import PatchCoreDetector, save_heatmap
from backend.app.database.sqlite import fetch_all, fetch_one, get_connection
from backend.app.services import record_service
from backend.app.utils.paths import MODELS_DIR, OUTPUTS_DIR, PROJECT_ROOT, REPORTS_DIR, path_to_url


EXPERIMENT_OUTPUT_ROOT = OUTPUTS_DIR / "patchcore_experiments"
_CACHE_LOCK = threading.RLock()
_EXPERIMENT_CACHE: dict[tuple[str, str, str], PatchCoreDetector] = {}


class PatchCoreExperimentError(RuntimeError):
    pass


class ExperimentModelNotFound(PatchCoreExperimentError):
    pass


class ExperimentModelUnavailable(PatchCoreExperimentError):
    pass


def list_experimental_models() -> list[dict[str, Any]]:
    rows = fetch_all(
        "SELECT id FROM models WHERE task_type = 'anomaly_detection' AND lower(algorithm_type) = 'patchcore' ORDER BY created_at DESC"
    )
    models: list[dict[str, Any]] = []
    for row in rows:
        try:
            models.append(get_experimental_model(str(row["id"])))
        except (ExperimentModelNotFound, ExperimentModelUnavailable):
            continue
    return models


def get_experimental_model(model_id: str) -> dict[str, Any]:
    model = record_service.get_model(model_id)
    if not model:
        raise ExperimentModelNotFound("实验模型不存在。")
    _require_experimental_registration(model)
    artifact = _artifact_path(model)
    manifest = _verified_manifest(artifact)
    config = _read_object(artifact / "config.json")
    threshold_data = _read_object(artifact / "threshold.json", required=False)
    metadata = model.get("metadata") or {}
    threshold = threshold_data.get("threshold")
    return {
        "model_id": str(model["id"]),
        "name": str(model.get("name") or model["id"]),
        "version": str(model.get("version") or ""),
        "model_stage": "experimental",
        "artifact_validated": True,
        "validated": bool(model.get("validated")),
        "active": bool(model.get("is_active")),
        "activation_blocked": True,
        "dataset_version": metadata.get("dataset_version") or manifest.get("dataset_version"),
        "dataset_status": metadata.get("dataset_status") or manifest.get("dataset_status"),
        "backbone": manifest.get("backbone") or config.get("backbone"),
        "feature_layers": manifest.get("feature_layers") or config.get("feature_layers") or [],
        "input_size": manifest.get("input_size") or config.get("input_size"),
        "memory_bank_shape": manifest.get("memory_bank_shape") or [],
        "coreset_size": manifest.get("coreset_size"),
        "training_image_count": manifest.get("training_image_count"),
        "threshold": float(threshold) if threshold is not None else None,
        "threshold_status": "provisional" if threshold_data.get("provisional", True) else "validated",
        "provisional": bool(threshold_data.get("provisional", True)),
        "source_dataset": "KolektorSDD2",
        "license_verified": manifest.get("license_verified") is True,
        "production_use_allowed": manifest.get("production_use_allowed") is True,
        "commercial_use_allowed": manifest.get("commercial_use_allowed") is True,
        "limitations": _string_list(manifest.get("limitations")),
        "created_at": model.get("created_at"),
    }


def get_evaluation(model_id: str) -> dict[str, Any]:
    model = get_experimental_model(model_id)
    registered = record_service.get_model(model_id) or {}
    metadata = registered.get("metadata") or {}
    report_value = str(metadata.get("evaluation_report") or "").strip()
    if not report_value:
        return {"available": False, "model_id": model_id, "message": "该实验模型没有登记评估报告。"}
    report_path = _safe_report_path(report_value)
    metrics_path = report_path.parent / "evaluation_metrics.json"
    try:
        metrics = _read_object(metrics_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return {"available": False, "model_id": model_id, "message": "评估文件不可用或已损坏。"}
    dataset = metrics.get("dataset_summary") if isinstance(metrics.get("dataset_summary"), dict) else {}
    plots = {}
    for key, filename in {
        "score_distribution_url": "score_distribution.png",
        "roc_pr_curves_url": "roc_pr_curves.png",
        "confusion_matrices_url": "confusion_matrices.png",
    }.items():
        path = report_path.parent / filename
        if path.is_file():
            plots[key] = path_to_url(path)
    return {
        "available": True,
        "model_id": model_id,
        "dataset_version": metrics.get("dataset_version") or model.get("dataset_version"),
        "source_dataset": dataset.get("source_dataset") or "KolektorSDD2",
        "sample_count": dataset.get("sample_count"),
        "split_counts": dataset.get("split_counts") or {},
        "model_config": metrics.get("model_config") or {},
        "validation_metrics": metrics.get("validation_metrics") or {},
        "test_metrics": metrics.get("test_metrics") or {},
        "independent_test_available": metrics.get("independent_test_available") is True,
        "threshold": metrics.get("threshold"),
        "threshold_status": metrics.get("threshold_status") or "provisional",
        "threshold_method": metrics.get("threshold_method"),
        "pixel_metrics": metrics.get("pixel_metrics") or {},
        "limitations": _string_list(metrics.get("limitations")) + _string_list(dataset.get("limitations")),
        "license_verified": dataset.get("license_verified") is True,
        "production_use_allowed": dataset.get("production_use_allowed") is True,
        "commercial_use_allowed": dataset.get("commercial_use_allowed") is True,
        "report_url": path_to_url(report_path) if report_path.is_file() else None,
        "generated_at": datetime.fromtimestamp(metrics_path.stat().st_mtime).isoformat(timespec="seconds"),
        **plots,
    }


def run_experiment(model_id: str, file_bytes: bytes, filename: str) -> dict[str, Any]:
    model = get_experimental_model(model_id)
    try:
        with Image.open(io.BytesIO(file_bytes)) as opened:
            opened.load()
            source = opened.convert("RGB")
    except (OSError, ValueError) as exc:
        raise PatchCoreExperimentError("上传文件不是可解析的图片。") from exc
    run_id = f"PCX_{uuid.uuid4().hex[:16].upper()}"
    created_at = _now()
    safe_name = Path(filename or "image.png").name[:255] or "image.png"
    digest = hashlib.sha256(file_bytes).hexdigest()
    run_dir = EXPERIMENT_OUTPUT_ROOT / run_id
    source_path = run_dir / "source.png"
    heatmap_path = run_dir / "heatmap.png"
    overlay_path = run_dir / "overlay.png"
    run_dir.mkdir(parents=True, exist_ok=False)
    source.save(source_path, format="PNG")
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO patchcore_experiment_runs (
                run_id, model_id, dataset_version, source_image_name, source_image_sha256,
                source_image_ref, status, provisional, warnings_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'running', 1, '[]', ?)""",
            (run_id, model_id, model.get("dataset_version"), safe_name, digest, path_to_url(source_path), created_at),
        )
    started = time.perf_counter()
    warnings: list[str] = []
    try:
        detector, device, cache_hit = _get_or_load_detector(model_id)
        inference = detector.infer(source)
        heatmap_ref = None
        overlay_ref = None
        try:
            save_heatmap(inference.anomaly_map, heatmap_path)
            heatmap_ref = path_to_url(heatmap_path)
            heatmap = Image.open(heatmap_path).convert("RGB").resize(source.size)
            Image.blend(source, heatmap, 0.42).save(overlay_path, format="PNG")
            overlay_ref = path_to_url(overlay_path)
        except Exception as exc:
            warnings.append(f"EXPERIMENT_VISUALIZATION_UNAVAILABLE: {_safe_error(exc)}")
            heatmap_path.unlink(missing_ok=True)
            overlay_path.unlink(missing_ok=True)
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        warnings.extend(inference.warnings)
        if cache_hit:
            warnings.append("EXPERIMENT_MODEL_CACHE_HIT")
        with get_connection() as connection:
            connection.execute(
                """UPDATE patchcore_experiment_runs SET status='succeeded', anomaly_score=?, threshold=?,
                    is_anomalous=?, provisional=?, heatmap_ref=?, overlay_ref=?, duration_ms=?, device=?,
                    warnings_json=?, completed_at=? WHERE run_id=?""",
                (
                    inference.anomaly_score,
                    inference.threshold,
                    None if inference.is_anomalous is None else int(inference.is_anomalous),
                    int(inference.provisional),
                    heatmap_ref,
                    overlay_ref,
                    duration_ms,
                    device,
                    json.dumps(warnings, ensure_ascii=False),
                    _now(),
                    run_id,
                ),
            )
    except Exception as exc:
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        with get_connection() as connection:
            connection.execute(
                """UPDATE patchcore_experiment_runs SET status='failed', duration_ms=?, warnings_json=?,
                    error_code='EXPERIMENT_INFERENCE_FAILED', error_message=?, completed_at=? WHERE run_id=?""",
                (duration_ms, json.dumps(warnings, ensure_ascii=False), _safe_error(exc), _now(), run_id),
            )
        raise ExperimentModelUnavailable("实验推理失败；正式检测链路未受影响。") from exc
    return get_run(run_id)


def list_runs(model_id: str | None = None, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    where = " WHERE model_id = ?" if model_id else ""
    params: tuple[Any, ...] = (model_id,) if model_id else ()
    total = int(fetch_one(f"SELECT COUNT(*) AS count FROM patchcore_experiment_runs{where}", params)["count"])
    rows = fetch_all(
        f"SELECT * FROM patchcore_experiment_runs{where} ORDER BY created_at DESC, run_id DESC LIMIT ? OFFSET ?",
        (*params, limit, offset),
    )
    return {"items": [_serialize_run(row) for row in rows], "total": total, "limit": limit, "offset": offset}


def get_run(run_id: str) -> dict[str, Any]:
    row = fetch_one("SELECT * FROM patchcore_experiment_runs WHERE run_id = ?", (run_id,))
    if not row:
        raise ExperimentModelNotFound("实验运行记录不存在。")
    return _serialize_run(row)


def experiment_cache_state() -> dict[str, Any]:
    with _CACHE_LOCK:
        return {"keys": [key[0] for key in _EXPERIMENT_CACHE], "count": len(_EXPERIMENT_CACHE)}


def _get_or_load_detector(model_id: str) -> tuple[PatchCoreDetector, str, bool]:
    registered = record_service.get_model(model_id)
    if not registered:
        raise ExperimentModelNotFound("实验模型不存在。")
    _require_experimental_registration(registered)
    artifact = _artifact_path(registered)
    key = (model_id, str(registered.get("config_digest") or ""), "auto")
    with _CACHE_LOCK:
        detector = _EXPERIMENT_CACHE.get(key)
        if detector and detector.is_loaded:
            return detector, str(detector.device), True
        try:
            detector = PatchCoreDetector().load_model(artifact, "auto")
        except Exception:
            if not torch.cuda.is_available():
                raise
            detector = PatchCoreDetector().load_model(artifact, "cpu")
        for stale_key, stale in list(_EXPERIMENT_CACHE.items()):
            if stale_key != key:
                stale.unload()
                del _EXPERIMENT_CACHE[stale_key]
        _EXPERIMENT_CACHE[key] = detector
        return detector, str(detector.device), False


def _require_experimental_registration(model: dict[str, Any]) -> None:
    metadata = model.get("metadata") or {}
    if str(model.get("task_type")) != "anomaly_detection" or str(model.get("algorithm_type")).lower() != "patchcore":
        raise ExperimentModelUnavailable("该模型不是PatchCore异常检测模型。")
    if str(model.get("status")) == "invalid" or model.get("validation_error"):
        raise ExperimentModelUnavailable("该实验模型当前无法运行，请检查模型产物完整性。")
    if str(model.get("status")) != "experimental" or metadata.get("model_purpose") != "experimental":
        raise ExperimentModelUnavailable("只允许显式选择已注册的experimental模型。")
    if metadata.get("artifact_validated") is not True:
        raise ExperimentModelUnavailable("实验模型产物尚未通过完整性验证。")
    if metadata.get("production_use_allowed") is not False or metadata.get("license_verified") is not False:
        raise ExperimentModelUnavailable("实验模型缺少必要的生产与许可证阻断标记。")


def _artifact_path(model: dict[str, Any]) -> Path:
    raw = Path(str(model.get("artifact_path") or ""))
    resolved = (raw if raw.is_absolute() else PROJECT_ROOT / raw).resolve()
    try:
        resolved.relative_to(MODELS_DIR.resolve())
    except ValueError as exc:
        raise ExperimentModelUnavailable("实验模型产物路径不安全。") from exc
    if not resolved.is_dir():
        raise ExperimentModelUnavailable("该实验模型当前无法运行，请检查模型产物完整性。")
    return resolved


def _verified_manifest(artifact: Path) -> dict[str, Any]:
    manifest = _read_object(artifact / "manifest.json")
    checksums = manifest.get("artifact_sha256")
    if not isinstance(checksums, dict) or not checksums:
        raise ExperimentModelUnavailable("实验模型清单缺少校验信息。")
    for filename, expected in checksums.items():
        path = (artifact / str(filename)).resolve()
        try:
            path.relative_to(artifact)
        except ValueError as exc:
            raise ExperimentModelUnavailable("实验模型清单包含不安全路径。") from exc
        if not path.is_file() or _sha256_file(path) != str(expected):
            raise ExperimentModelUnavailable("该实验模型当前无法运行，请检查模型产物完整性。")
    return manifest


def _safe_report_path(value: str) -> Path:
    raw = Path(value)
    resolved = (raw if raw.is_absolute() else PROJECT_ROOT / raw).resolve()
    try:
        resolved.relative_to(REPORTS_DIR.resolve())
    except ValueError as exc:
        raise ExperimentModelUnavailable("实验评估报告路径不安全。") from exc
    return resolved


def _serialize_run(row: dict[str, Any]) -> dict[str, Any]:
    value = dict(row)
    value["is_anomalous"] = None if value.get("is_anomalous") is None else bool(value["is_anomalous"])
    value["provisional"] = bool(value.get("provisional"))
    value["warnings"] = _loads_list(value.pop("warnings_json", "[]"))
    value["experimental"] = True
    value["score_semantics"] = "raw_euclidean_patch_distance_not_probability"
    return value


def _read_object(path: Path, required: bool = True) -> dict[str, Any]:
    if not path.is_file():
        if required:
            raise OSError(f"Missing file: {path.name}")
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _string_list(value: Any) -> list[str]:
    return [str(item) for item in value] if isinstance(value, list) else []


def _loads_list(value: Any) -> list[Any]:
    try:
        parsed = json.loads(value or "[]")
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _safe_error(error: Exception) -> str:
    message = str(error).replace(str(PROJECT_ROOT), "<project>")
    message = re.sub(r"[A-Za-z]:\\Users\\[^\\\s]+", "<user>", message)
    return message[:500]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
