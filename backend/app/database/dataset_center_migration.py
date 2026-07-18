"""Idempotent, additive SQLite migration for Dataset Center V1."""

from __future__ import annotations

import sqlite3


DATASET_COLUMNS = {
    "description": "TEXT NOT NULL DEFAULT ''",
    "material_scope_json": "TEXT NOT NULL DEFAULT '[]'",
    "source_type": "TEXT NOT NULL DEFAULT 'legacy'",
    "license_status": "TEXT NOT NULL DEFAULT 'license_unknown'",
    "defect_taxonomy_version": "TEXT NOT NULL DEFAULT 'unversioned'",
    "status": "TEXT NOT NULL DEFAULT 'active'",
    "latest_version_id": "TEXT",
    "updated_at": "TEXT",
    "created_by": "TEXT NOT NULL DEFAULT 'legacy_seed'",
    "row_version": "INTEGER NOT NULL DEFAULT 1",
    "extensions_json": "TEXT NOT NULL DEFAULT '{}'",
}


def apply_dataset_center_migration(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(datasets)")}
    for name, declaration in DATASET_COLUMNS.items():
        if name not in columns:
            connection.execute(f"ALTER TABLE datasets ADD COLUMN {name} {declaration}")
    connection.execute("UPDATE datasets SET updated_at = COALESCE(updated_at, created_at)")
    connection.executescript(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_datasets_active_name
            ON datasets(name COLLATE NOCASE) WHERE status != 'archived';

        CREATE TABLE IF NOT EXISTS dataset_items (
            item_id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            source_entity_type TEXT NOT NULL,
            source_entity_id TEXT NOT NULL,
            original_asset_id TEXT NOT NULL,
            image_relative_path TEXT NOT NULL,
            image_sha256 TEXT NOT NULL,
            perceptual_hash TEXT,
            annotation_relative_path TEXT,
            annotation_sha256 TEXT,
            label_type TEXT NOT NULL,
            class_labels_json TEXT NOT NULL DEFAULT '[]',
            bbox_annotations_json TEXT NOT NULL DEFAULT '[]',
            mask_annotations_json TEXT NOT NULL DEFAULT '[]',
            whole_image_label TEXT,
            quality_status TEXT NOT NULL,
            review_status TEXT NOT NULL,
            license_status TEXT NOT NULL,
            lineage_group TEXT NOT NULL,
            duplicate_group TEXT,
            batch_id TEXT,
            case_id TEXT,
            material_type TEXT,
            process_type TEXT,
            camera_id TEXT,
            capture_time TEXT,
            eligibility TEXT NOT NULL CHECK (eligibility IN ('eligible','conditionally_eligible','not_eligible','unknown')),
            exclusion_reasons_json TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
            FOREIGN KEY(dataset_id) REFERENCES datasets(id),
            UNIQUE(dataset_id, source_entity_type, source_entity_id)
        );
        CREATE INDEX IF NOT EXISTS idx_dataset_items_dataset ON dataset_items(dataset_id, created_at);
        CREATE INDEX IF NOT EXISTS idx_dataset_items_sha ON dataset_items(dataset_id, image_sha256);
        CREATE INDEX IF NOT EXISTS idx_dataset_items_groups ON dataset_items(dataset_id, duplicate_group, lineage_group, case_id, batch_id);

        CREATE TABLE IF NOT EXISTS dataset_versions (
            dataset_version_id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            version TEXT NOT NULL,
            task_type TEXT NOT NULL,
            purpose TEXT NOT NULL CHECK (purpose IN ('experiment','benchmark','production_candidate')),
            status TEXT NOT NULL CHECK (status IN ('building','validating','frozen','invalid','archived')),
            parent_version_id TEXT,
            manifest_relative_path TEXT,
            manifest_sha256 TEXT,
            item_count INTEGER NOT NULL DEFAULT 0,
            class_distribution_json TEXT NOT NULL DEFAULT '{}',
            split_summary_json TEXT NOT NULL DEFAULT '{}',
            source_summary_json TEXT NOT NULL DEFAULT '{}',
            quality_summary_json TEXT NOT NULL DEFAULT '{}',
            license_summary_json TEXT NOT NULL DEFAULT '{}',
            taxonomy_version TEXT NOT NULL,
            preprocessing_config_json TEXT NOT NULL DEFAULT '{}',
            augmentation_policy_json TEXT NOT NULL DEFAULT '{}',
            split_seed INTEGER,
            split_algorithm_version TEXT,
            provisional INTEGER NOT NULL DEFAULT 1,
            validation_result_json TEXT NOT NULL DEFAULT '{}',
            frozen_at TEXT,
            frozen_by TEXT,
            created_at TEXT NOT NULL,
            row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
            extensions_json TEXT NOT NULL DEFAULT '{}',
            FOREIGN KEY(dataset_id) REFERENCES datasets(id),
            FOREIGN KEY(parent_version_id) REFERENCES dataset_versions(dataset_version_id),
            UNIQUE(dataset_id, version)
        );
        CREATE INDEX IF NOT EXISTS idx_dataset_versions_dataset ON dataset_versions(dataset_id, created_at DESC);

        CREATE TABLE IF NOT EXISTS dataset_version_items (
            dataset_version_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            split TEXT NOT NULL CHECK (split IN ('train','validation','threshold_calibration','test','holdout','excluded')),
            frozen_image_sha256 TEXT NOT NULL,
            frozen_annotation_sha256 TEXT,
            frozen_label_snapshot_json TEXT NOT NULL,
            frozen_metadata_snapshot_json TEXT NOT NULL,
            source_reference_snapshot_json TEXT NOT NULL,
            lineage_group TEXT NOT NULL,
            duplicate_group TEXT,
            inclusion_reason TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY(dataset_version_id, item_id),
            FOREIGN KEY(dataset_version_id) REFERENCES dataset_versions(dataset_version_id),
            FOREIGN KEY(item_id) REFERENCES dataset_items(item_id)
        );
        CREATE INDEX IF NOT EXISTS idx_dataset_version_items_split ON dataset_version_items(dataset_version_id, split);

        CREATE TABLE IF NOT EXISTS dataset_splits (
            split_id TEXT PRIMARY KEY,
            dataset_version_id TEXT NOT NULL,
            name TEXT NOT NULL,
            item_count INTEGER NOT NULL,
            target_ratio REAL NOT NULL,
            actual_ratio REAL NOT NULL,
            deviation REAL NOT NULL,
            policy_json TEXT NOT NULL,
            warnings_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY(dataset_version_id) REFERENCES dataset_versions(dataset_version_id),
            UNIQUE(dataset_version_id, name)
        );

        CREATE TABLE IF NOT EXISTS dataset_events (
            event_id TEXT PRIMARY KEY,
            dataset_id TEXT NOT NULL,
            dataset_version_id TEXT,
            event_type TEXT NOT NULL,
            actor TEXT NOT NULL,
            payload_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            FOREIGN KEY(dataset_id) REFERENCES datasets(id),
            FOREIGN KEY(dataset_version_id) REFERENCES dataset_versions(dataset_version_id)
        );
        CREATE INDEX IF NOT EXISTS idx_dataset_events_scope ON dataset_events(dataset_id, dataset_version_id, created_at, event_id);

        CREATE TRIGGER IF NOT EXISTS trg_frozen_version_items_insert
        BEFORE INSERT ON dataset_version_items
        WHEN (SELECT status FROM dataset_versions WHERE dataset_version_id = NEW.dataset_version_id) IN ('frozen','archived')
        BEGIN SELECT RAISE(ABORT, 'frozen dataset version is immutable'); END;

        CREATE TRIGGER IF NOT EXISTS trg_frozen_version_items_update
        BEFORE UPDATE ON dataset_version_items
        WHEN (SELECT status FROM dataset_versions WHERE dataset_version_id = OLD.dataset_version_id) IN ('frozen','archived')
        BEGIN SELECT RAISE(ABORT, 'frozen dataset version is immutable'); END;

        CREATE TRIGGER IF NOT EXISTS trg_frozen_version_items_delete
        BEFORE DELETE ON dataset_version_items
        WHEN (SELECT status FROM dataset_versions WHERE dataset_version_id = OLD.dataset_version_id) IN ('frozen','archived')
        BEGIN SELECT RAISE(ABORT, 'frozen dataset version is immutable'); END;
        """
    )

