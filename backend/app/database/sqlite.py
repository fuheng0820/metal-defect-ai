"""SQLite initialization and small query helpers."""

from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from backend.app.database.dataset_center_migration import apply_dataset_center_migration
from backend.app.database.training_center_migration import apply_training_center_migration
from backend.app.database.evaluation_platform_migration import apply_evaluation_platform_migration
from backend.app.database.model_release_migration import apply_model_release_migration
from backend.app.utils.paths import DATABASE_PATH, PROJECT_ROOT, ensure_storage_dirs, resolve_project_path


LOGGER = logging.getLogger(__name__)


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
                artifact_version TEXT,
                config_digest TEXT,
                metadata_json TEXT,
                validated INTEGER DEFAULT 0,
                validation_error TEXT,
                validated_at TEXT,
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
                schema_version TEXT,
                result_v1_json TEXT,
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
        connection.execute(
            "UPDATE models SET is_active = 0 WHERE task_type IN ('detection', 'object_detection')"
        )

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
    return resolve_project_path(path)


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
    apply_dataset_center_migration(connection)
    apply_training_center_migration(connection)
    apply_evaluation_platform_migration(connection)
    apply_model_release_migration(connection)
    model_columns = {row[1] for row in connection.execute("PRAGMA table_info(models)").fetchall()}
    _add_column_if_missing(connection, "models", model_columns, "artifact_version", "TEXT")
    _add_column_if_missing(connection, "models", model_columns, "config_digest", "TEXT")
    _add_column_if_missing(connection, "models", model_columns, "metadata_json", "TEXT")
    _add_column_if_missing(connection, "models", model_columns, "validated", "INTEGER DEFAULT 0")
    _add_column_if_missing(connection, "models", model_columns, "validation_error", "TEXT")
    _add_column_if_missing(connection, "models", model_columns, "validated_at", "TEXT")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_models_task_active ON models(task_type, is_active)")
    connection.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_one_active_patchcore ON models(task_type) WHERE is_active = 1 AND task_type = 'anomaly_detection'"
    )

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
    _add_column_if_missing(connection, "inference_records", inference_columns, "schema_version", "TEXT")
    _add_column_if_missing(connection, "inference_records", inference_columns, "result_v1_json", "TEXT")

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
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS review_tasks (
            review_id TEXT PRIMARY KEY,
            record_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK (status IN ('pending', 'in_review', 'completed', 'cancelled')),
            priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'urgent')),
            reasons_json TEXT NOT NULL DEFAULT '[]',
            source TEXT NOT NULL CHECK (source IN ('confidence', 'risk', 'manual', 'combined')),
            assigned_to TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            started_at TEXT,
            completed_at TEXT,
            outcome TEXT CHECK (outcome IS NULL OR outcome IN ('confirmed', 'corrected', 'unresolved', 'rejected')),
            final_label TEXT,
            review_note TEXT,
            conclusion_json TEXT,
            cancel_reason TEXT,
            row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
            FOREIGN KEY(record_id) REFERENCES inference_records(record_id)
        );

        CREATE TABLE IF NOT EXISTS review_events (
            event_id TEXT PRIMARY KEY,
            review_id TEXT NOT NULL,
            event_type TEXT NOT NULL CHECK (event_type IN ('CREATED', 'STARTED', 'COMPLETED', 'CANCELLED')),
            from_status TEXT,
            to_status TEXT,
            actor_id TEXT,
            payload_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY(review_id) REFERENCES review_tasks(review_id)
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_review_tasks_record_id ON review_tasks(record_id);
        CREATE INDEX IF NOT EXISTS idx_review_tasks_status_priority ON review_tasks(status, priority, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_review_events_review_created ON review_events(review_id, created_at, event_id);
        """
    )
    review_columns = {row[1] for row in connection.execute("PRAGMA table_info(review_tasks)").fetchall()}
    _add_column_if_missing(connection, "review_tasks", review_columns, "conclusion_json", "TEXT")
    _add_column_if_missing(connection, "review_tasks", review_columns, "cancel_reason", "TEXT")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS case_candidates (
            candidate_id TEXT PRIMARY KEY,
            record_id TEXT NOT NULL,
            review_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK (status IN ('pending_review', 'approved', 'rejected', 'archived')),
            candidate_type TEXT NOT NULL CHECK (candidate_type IN ('confirmed_case', 'corrected_case', 'false_positive_case', 'unresolved_case', 'rejected_sample', 'mixed_case')),
            material_type TEXT,
            process_type TEXT,
            source_model_id TEXT,
            source_model_version TEXT,
            image_id TEXT,
            image_url TEXT,
            original_prediction_json TEXT NOT NULL,
            review_conclusion_json TEXT NOT NULL,
            training_eligibility TEXT NOT NULL CHECK (training_eligibility IN ('eligible', 'conditionally_eligible', 'not_eligible', 'unknown')),
            task_eligibility_json TEXT NOT NULL,
            eligibility_reasons_json TEXT NOT NULL DEFAULT '[]',
            class_summary_json TEXT NOT NULL,
            normalized_class TEXT,
            normalized_class_json TEXT,
            class_validation_status TEXT NOT NULL CHECK (class_validation_status IN ('validated', 'unvalidated', 'unknown', 'invalid')),
            class_validation_message TEXT,
            approval_note TEXT,
            rejection_reason TEXT,
            archive_note TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            approved_at TEXT,
            rejected_at TEXT,
            archived_at TEXT,
            row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
            FOREIGN KEY(record_id) REFERENCES inference_records(record_id),
            FOREIGN KEY(review_id) REFERENCES review_tasks(review_id)
        );

        CREATE TABLE IF NOT EXISTS case_candidate_events (
            event_id TEXT PRIMARY KEY,
            candidate_id TEXT NOT NULL,
            event_type TEXT NOT NULL CHECK (event_type IN ('CREATED', 'APPROVED', 'REJECTED', 'ARCHIVED')),
            from_status TEXT,
            to_status TEXT,
            actor_id TEXT,
            payload_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY(candidate_id) REFERENCES case_candidates(candidate_id)
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_case_candidates_review_id ON case_candidates(review_id);
        CREATE INDEX IF NOT EXISTS idx_case_candidates_filters ON case_candidates(status, candidate_type, training_eligibility, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_case_candidates_record_id ON case_candidates(record_id);
        CREATE INDEX IF NOT EXISTS idx_case_candidate_events_candidate_created ON case_candidate_events(candidate_id, created_at, event_id);
        """
    )
    candidate_columns = {row[1] for row in connection.execute("PRAGMA table_info(case_candidates)").fetchall()}
    _add_column_if_missing(connection, "case_candidates", candidate_columns, "normalized_class", "TEXT")
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS cases (
            case_id TEXT PRIMARY KEY,
            candidate_id TEXT NOT NULL UNIQUE,
            record_id TEXT NOT NULL,
            review_id TEXT NOT NULL,
            case_version INTEGER NOT NULL DEFAULT 1 CHECK (case_version >= 1),
            status TEXT NOT NULL CHECK (status IN ('draft', 'published', 'archived')),
            case_type TEXT NOT NULL CHECK (case_type IN ('confirmed_case', 'corrected_case', 'false_positive_case', 'unresolved_case', 'rejected_sample', 'mixed_case')),
            title TEXT,
            material_type TEXT,
            material_grade TEXT,
            process_type TEXT,
            batch_id TEXT,
            equipment_info TEXT,
            final_class_summary_json TEXT NOT NULL,
            defect_summary_json TEXT NOT NULL,
            geometry_summary_json TEXT NOT NULL,
            quality_summary_json TEXT NOT NULL,
            risk_summary_json TEXT NOT NULL,
            confidence_summary_json TEXT NOT NULL,
            model_summary_json TEXT NOT NULL,
            source_image_ref TEXT,
            artifact_refs_json TEXT NOT NULL,
            review_conclusion_json TEXT NOT NULL,
            candidate_summary_json TEXT NOT NULL,
            task_eligibility_json TEXT NOT NULL,
            evidence_status TEXT NOT NULL CHECK (evidence_status IN ('sufficient', 'partial', 'insufficient', 'unknown')),
            training_relevance TEXT NOT NULL CHECK (training_relevance IN ('recommended', 'conditional', 'not_recommended', 'unknown')),
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            published_at TEXT,
            archived_at TEXT,
            row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
            FOREIGN KEY(candidate_id) REFERENCES case_candidates(candidate_id),
            FOREIGN KEY(record_id) REFERENCES inference_records(record_id),
            FOREIGN KEY(review_id) REFERENCES review_tasks(review_id)
        );

        CREATE TABLE IF NOT EXISTS case_versions (
            version_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            case_version INTEGER NOT NULL CHECK (case_version >= 1),
            snapshot_json TEXT NOT NULL,
            change_note TEXT NOT NULL,
            actor_id TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(case_id) REFERENCES cases(case_id),
            UNIQUE(case_id, case_version)
        );

        CREATE TABLE IF NOT EXISTS case_events (
            event_id TEXT PRIMARY KEY,
            case_id TEXT NOT NULL,
            event_type TEXT NOT NULL CHECK (event_type IN ('CASE_CREATED', 'CASE_UPDATED', 'CASE_PUBLISHED', 'CASE_ARCHIVED')),
            from_status TEXT,
            to_status TEXT,
            case_version INTEGER NOT NULL CHECK (case_version >= 1),
            actor_id TEXT,
            payload_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY(case_id) REFERENCES cases(case_id)
        );

        CREATE UNIQUE INDEX IF NOT EXISTS idx_cases_candidate_id ON cases(candidate_id);
        CREATE INDEX IF NOT EXISTS idx_cases_filters ON cases(status, case_type, training_relevance, evidence_status, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_cases_material_process ON cases(material_type, process_type);
        CREATE INDEX IF NOT EXISTS idx_cases_record_id ON cases(record_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_case_versions_case_version ON case_versions(case_id, case_version);
        CREATE INDEX IF NOT EXISTS idx_case_events_case_created ON case_events(case_id, created_at, event_id);
        """
    )
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS patchcore_samples (
            sample_id TEXT PRIMARY KEY,
            image_id TEXT,
            source_record_id TEXT,
            source_case_id TEXT,
            source_type TEXT NOT NULL CHECK (source_type IN ('production_capture', 'laboratory_capture', 'formal_case', 'public_dataset', 'legacy_upload', 'synthetic_test')),
            source_dataset TEXT,
            source_group TEXT,
            license_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL CHECK (status IN ('uploaded', 'quality_checked', 'pending_review', 'reviewed', 'excluded', 'archived')),
            whole_image_label TEXT NOT NULL CHECK (whole_image_label IN ('good', 'anomaly', 'uncertain', 'unreviewed')),
            label_scope TEXT NOT NULL DEFAULT 'whole_image' CHECK (label_scope = 'whole_image'),
            material_type TEXT NOT NULL,
            material_grade TEXT,
            process_type TEXT NOT NULL,
            batch_id TEXT,
            production_line TEXT,
            acquisition_device TEXT,
            camera_position TEXT,
            illumination TEXT,
            magnification TEXT,
            acquisition_time TEXT,
            image_path TEXT NOT NULL,
            image_url TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            asset_role TEXT NOT NULL,
            image_sha256 TEXT NOT NULL,
            perceptual_hash TEXT,
            duplicate_group TEXT,
            quality_status TEXT NOT NULL,
            quality_json TEXT NOT NULL,
            inclusion_status TEXT NOT NULL,
            exclusion_reasons_json TEXT NOT NULL DEFAULT '[]',
            conflict_status TEXT NOT NULL DEFAULT 'none' CHECK (conflict_status IN ('none', 'potential', 'confirmed')),
            conflict_reasons_json TEXT NOT NULL DEFAULT '[]',
            intended_usage TEXT NOT NULL CHECK (intended_usage IN ('training_good', 'validation_good', 'validation_anomaly', 'test_good', 'test_anomaly', 'holdout', 'excluded', 'unassigned')),
            known_anomaly_class TEXT,
            anomaly_is_local INTEGER,
            review_note TEXT,
            reviewed_at TEXT,
            archived_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1)
        );

        CREATE TABLE IF NOT EXISTS patchcore_sample_events (
            event_id TEXT PRIMARY KEY,
            sample_id TEXT NOT NULL,
            event_type TEXT NOT NULL CHECK (event_type IN ('SAMPLE_UPLOADED', 'QUALITY_CHECKED', 'REVIEW_STARTED', 'LABELED_GOOD', 'LABELED_ANOMALY', 'LABELED_UNCERTAIN', 'SAMPLE_EXCLUDED', 'SAMPLE_ARCHIVED', 'SAMPLE_RESTORED_AFTER_ROUTING_FIX', 'REREVIEW_REQUESTED')),
            from_status TEXT,
            to_status TEXT,
            actor_id TEXT,
            payload_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY(sample_id) REFERENCES patchcore_samples(sample_id)
        );

        CREATE INDEX IF NOT EXISTS idx_patchcore_samples_filters
            ON patchcore_samples(status, whole_image_label, source_type, quality_status, intended_usage, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_patchcore_samples_material_process
            ON patchcore_samples(material_type, process_type, batch_id);
        CREATE INDEX IF NOT EXISTS idx_patchcore_samples_sha256 ON patchcore_samples(image_sha256);
        CREATE INDEX IF NOT EXISTS idx_patchcore_samples_duplicate_group ON patchcore_samples(duplicate_group);
        CREATE INDEX IF NOT EXISTS idx_patchcore_sample_events_created
            ON patchcore_sample_events(sample_id, created_at, event_id);
        """
    )
    _migrate_patchcore_sample_event_types(connection)
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS patchcore_experiment_runs (
            run_id TEXT PRIMARY KEY,
            model_id TEXT NOT NULL,
            dataset_version TEXT,
            source_image_name TEXT NOT NULL,
            source_image_sha256 TEXT NOT NULL,
            source_image_ref TEXT,
            status TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed')),
            anomaly_score REAL,
            threshold REAL,
            is_anomalous INTEGER,
            provisional INTEGER NOT NULL DEFAULT 1,
            heatmap_ref TEXT,
            overlay_ref TEXT,
            duration_ms REAL,
            device TEXT,
            warnings_json TEXT NOT NULL DEFAULT '[]',
            error_code TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            completed_at TEXT,
            FOREIGN KEY(model_id) REFERENCES models(id)
        );
        CREATE INDEX IF NOT EXISTS idx_patchcore_experiment_runs_created
            ON patchcore_experiment_runs(created_at DESC, run_id DESC);
        CREATE INDEX IF NOT EXISTS idx_patchcore_experiment_runs_model_created
            ON patchcore_experiment_runs(model_id, created_at DESC);
        """
    )


def _migrate_patchcore_sample_event_types(connection: sqlite3.Connection) -> None:
    """Expand the audit event constraint while preserving existing event rows."""
    row = connection.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='patchcore_sample_events'"
    ).fetchone()
    if not row or all(event in str(row[0] or "") for event in ("SAMPLE_RESTORED_AFTER_ROUTING_FIX", "REREVIEW_REQUESTED")):
        return
    connection.executescript(
        """
        DROP INDEX IF EXISTS idx_patchcore_sample_events_created;
        ALTER TABLE patchcore_sample_events RENAME TO patchcore_sample_events_legacy;
        CREATE TABLE patchcore_sample_events (
            event_id TEXT PRIMARY KEY,
            sample_id TEXT NOT NULL,
            event_type TEXT NOT NULL CHECK (event_type IN ('SAMPLE_UPLOADED', 'QUALITY_CHECKED', 'REVIEW_STARTED', 'LABELED_GOOD', 'LABELED_ANOMALY', 'LABELED_UNCERTAIN', 'SAMPLE_EXCLUDED', 'SAMPLE_ARCHIVED', 'SAMPLE_RESTORED_AFTER_ROUTING_FIX', 'REREVIEW_REQUESTED')),
            from_status TEXT,
            to_status TEXT,
            actor_id TEXT,
            payload_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY(sample_id) REFERENCES patchcore_samples(sample_id)
        );
        INSERT INTO patchcore_sample_events (
            event_id, sample_id, event_type, from_status, to_status, actor_id, payload_json, created_at
        )
        SELECT event_id, sample_id, event_type, from_status, to_status, actor_id, payload_json, created_at
        FROM patchcore_sample_events_legacy;
        DROP TABLE patchcore_sample_events_legacy;
        CREATE INDEX idx_patchcore_sample_events_created
            ON patchcore_sample_events(sample_id, created_at, event_id);
        """
    )


def _add_column_if_missing(
    connection: sqlite3.Connection,
    table: str,
    existing_columns: set[str],
    column: str,
    declaration: str,
) -> None:
    """Apply one explicit additive migration and surface failures."""
    if column in existing_columns:
        return
    try:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}")
    except sqlite3.Error:
        LOGGER.exception("SQLite migration failed table=%s column=%s", table, column)
        raise
    LOGGER.info("SQLite migration applied table=%s column=%s", table, column)


def _retired_model_ids() -> tuple[str, ...]:
    return (
        "severstal_unet_current",
        "severstal_unet_baseline",
        "patchcore_placeholder",
        "segformer_placeholder",
    )


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")
