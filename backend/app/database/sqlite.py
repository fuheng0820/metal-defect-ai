"""SQLite initialization and small query helpers."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from backend.app.utils.paths import DATABASE_PATH, PROJECT_ROOT, ensure_storage_dirs


def get_connection() -> sqlite3.Connection:
    ensure_storage_dirs()
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    """Create MVP tables and seed baseline datasets/models if needed."""
    ensure_storage_dirs()
    with get_connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY,
                record_id TEXT,
                filename TEXT,
                path TEXT,
                url TEXT,
                width INTEGER,
                height INTEGER,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                algorithm_type TEXT,
                task_type TEXT,
                version TEXT,
                status TEXT,
                metrics_json TEXT,
                artifact_path TEXT,
                is_active INTEGER DEFAULT 0,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS datasets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                task_type TEXT,
                dataset_path TEXT,
                image_count INTEGER DEFAULT 0,
                class_count INTEGER DEFAULT 0,
                annotation_status TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS inference_records (
                record_id TEXT PRIMARY KEY,
                batch_id TEXT,
                image_id TEXT,
                image_name TEXT,
                defect_type TEXT,
                risk_level TEXT,
                model_id TEXT,
                model_name TEXT,
                mode TEXT,
                is_mock INTEGER DEFAULT 0,
                result_json TEXT,
                image_url TEXT,
                result_image_url TEXT,
                mask_image_url TEXT,
                heatmap_image_url TEXT,
                report_url TEXT,
                record_status TEXT DEFAULT 'active',
                legacy_reason TEXT,
                archived_at TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS evaluation_records (
                eval_id TEXT PRIMARY KEY,
                model_id TEXT,
                dataset_id TEXT,
                metrics_json TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS reports (
                report_id TEXT PRIMARY KEY,
                record_id TEXT,
                report_path TEXT,
                report_url TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                username TEXT,
                role TEXT,
                status TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS operation_logs (
                log_id TEXT PRIMARY KEY,
                action TEXT,
                operator TEXT,
                detail TEXT,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS hard_cases (
                case_id TEXT PRIMARY KEY,
                record_id TEXT,
                case_type TEXT,
                note TEXT,
                corrected_class TEXT,
                artifact_dir TEXT,
                created_at TEXT
            );
            """
        )
        _apply_schema_migrations(connection)
        _seed_models(connection)
        _seed_datasets(connection)
        _seed_users(connection)


def fetch_all(query: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    with get_connection() as connection:
        rows = connection.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def fetch_one(query: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    with get_connection() as connection:
        row = connection.execute(query, params).fetchone()
    return dict(row) if row else None


def execute(query: str, params: tuple[Any, ...] = ()) -> None:
    with get_connection() as connection:
        connection.execute(query, params)


def _seed_models(connection: sqlite3.Connection) -> None:
    config_path = PROJECT_ROOT / "configs" / "model_config.yaml"
    config = _read_yaml(config_path)
    active_model = str(config.get("active_model") or "")
    created_at = _now()
    model_rows = _model_rows_from_config(config)
    # Retire obsolete detector and placeholder records left by earlier MVP seeds.
    connection.executemany(
        "DELETE FROM models WHERE id = ?",
        [(model_id,) for model_id in _retired_model_ids()],
    )
    if active_model:
        connection.execute("UPDATE models SET is_active = 0")

    for model in model_rows:
        model_id = str(model.get("id"))
        status = _status_for_config_model(model)
        connection.execute(
            """
            INSERT INTO models (
                id, name, algorithm_type, task_type, version, status,
                metrics_json, artifact_path, is_active, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                algorithm_type = excluded.algorithm_type,
                task_type = excluded.task_type,
                version = excluded.version,
                status = excluded.status,
                metrics_json = excluded.metrics_json,
                artifact_path = excluded.artifact_path,
                is_active = excluded.is_active
            """,
            (
                model_id,
                model.get("name"),
                model.get("algorithm_type"),
                model.get("task_type"),
                model.get("version"),
                status,
                json.dumps(model.get("metrics") or {}, ensure_ascii=False),
                model.get("artifact_path") or model.get("weights_path"),
                1 if model_id == active_model else 0,
                created_at,
            ),
        )


def _model_rows_from_config(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    models = config.get("models") or []
    if isinstance(models, dict):
        for key, model in models.items():
            if isinstance(model, dict):
                rows.append(
                    {
                        "id": model.get("id") or key,
                        "name": model.get("name") or _display_name_for_model(key),
                        "algorithm_type": model.get("algorithm_type") or _algorithm_type_for_model(key, model),
                        "task_type": model.get("task_type") or model.get("task") or model.get("type"),
                        "version": model.get("version") or "local",
                        "status": model.get("status") or "enabled",
                        "metrics": model.get("metrics") or {},
                        "artifact_path": model.get("artifact_path") or model.get("weights_path") or model.get("model_dir"),
                        "legacy_weights_path": model.get("legacy_weights_path"),
                    }
                )
    elif isinstance(models, list):
        rows.extend(model for model in models if isinstance(model, dict))

    planned_models = config.get("planned_models") or []
    if isinstance(planned_models, list):
        rows.extend(model for model in planned_models if isinstance(model, dict))
    return rows


def _status_for_config_model(model: dict[str, Any]) -> str:
    model_id = str(model.get("id") or "")
    artifact_path = str(model.get("artifact_path") or model.get("weights_path") or "")
    resolved = _resolve_project_path(artifact_path)
    if model_id == "gc10_yolov8n_baseline":
        return "权重已加载" if resolved and resolved.exists() else "未加载权重"
    if model_id == "deeplabv3plus":
        return "权重已加载" if resolved and resolved.exists() else "未加载权重"
    if model_id == "patchcore":
        return "模型目录已加载" if resolved and resolved.exists() else "未加载模型目录"
    if model_id == "unet":
        return "已启用 fallback" if resolved and resolved.exists() else "权重缺失"
    if model_id == "severstal_unet_current":
        return "已启用 fallback" if resolved and resolved.exists() else "权重缺失"
    return str(model.get("status") or "planned")


def _display_name_for_model(key: str) -> str:
    return {
        "gc10_yolov8n_baseline": "GC10 YOLOv8n Baseline",
        "deeplabv3plus": "DeepLabV3+ ResNet50",
        "patchcore": "PatchCore",
        "unet": "U-Net fallback",
    }.get(key, key)


def _algorithm_type_for_model(key: str, model: dict[str, Any]) -> str:
    if key == "deeplabv3plus":
        return "DeepLabV3+ ResNet50"
    if key == "gc10_yolov8n_baseline":
        return "YOLOv8n"
    if key == "patchcore":
        return "PatchCore"
    if key == "unet":
        return "U-Net"
    return str(model.get("type") or model.get("task") or key)


def _resolve_project_path(path_value: str) -> Path | None:
    if not path_value:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _seed_datasets(connection: sqlite3.Connection) -> None:
    created_at = _now()
    rows = [
        (
            "DATASET_GC10_DET",
            "GC10-DET 10 类检测集",
            "object_detection",
            "storage/datasets/yolo_defect/data.yaml",
            2292,
            10,
            "labeled",
            created_at,
        ),
        (
            "DATASET_SEVERSTAL",
            "Severstal 二分类分割集",
            "binary_segmentation",
            "",
            12568,
            4,
            "labeled",
            created_at,
        ),
    ]
    connection.executemany(
        """
        INSERT INTO datasets (
            id, name, task_type, dataset_path, image_count, class_count, annotation_status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(id) DO UPDATE SET
            name = excluded.name,
            task_type = excluded.task_type,
            dataset_path = excluded.dataset_path,
            image_count = excluded.image_count,
            class_count = excluded.class_count,
            annotation_status = excluded.annotation_status
        """,
        rows,
    )


def _seed_users(connection: sqlite3.Connection) -> None:
    count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if count:
        return
    connection.execute(
        "INSERT INTO users (user_id, username, role, status, created_at) VALUES (?, ?, ?, ?, ?)",
        ("USER_ADMIN", "admin", "system_admin", "active", _now()),
    )


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    return data if isinstance(data, dict) else {}


def _apply_schema_migrations(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(datasets)").fetchall()}
    if "dataset_path" not in columns:
        connection.execute("ALTER TABLE datasets ADD COLUMN dataset_path TEXT")

    inference_columns = {row[1] for row in connection.execute("PRAGMA table_info(inference_records)").fetchall()}
    if "batch_id" not in inference_columns:
        connection.execute("ALTER TABLE inference_records ADD COLUMN batch_id TEXT")
    if "record_status" not in inference_columns:
        connection.execute("ALTER TABLE inference_records ADD COLUMN record_status TEXT DEFAULT 'active'")
    if "legacy_reason" not in inference_columns:
        connection.execute("ALTER TABLE inference_records ADD COLUMN legacy_reason TEXT")
    if "archived_at" not in inference_columns:
        connection.execute("ALTER TABLE inference_records ADD COLUMN archived_at TEXT")

    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_inference_records_created_at ON inference_records(created_at DESC)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_inference_records_batch_id ON inference_records(batch_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_inference_records_risk_model ON inference_records(risk_level, model_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_inference_records_status_created ON inference_records(record_status, created_at DESC)"
    )
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_hard_cases_record_type ON hard_cases(record_id, case_type)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_hard_cases_type_created ON hard_cases(case_type, created_at DESC)"
    )


def _retired_model_ids() -> tuple[str, ...]:
    return (
        "severstal_unet_current",
        "severstal_unet_baseline",
        "patchcore_placeholder",
        "segformer_placeholder",
    )


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
