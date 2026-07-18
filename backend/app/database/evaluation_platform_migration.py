"""Idempotent additive migration for EvaluationRun and ModelCandidate V1."""

from __future__ import annotations

import sqlite3


def apply_evaluation_platform_migration(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS evaluation_runs (
            evaluation_id TEXT PRIMARY KEY,
            source_run_id TEXT NOT NULL,
            source_artifact_id TEXT NOT NULL,
            task_type TEXT NOT NULL CHECK(task_type IN ('detection','segmentation','anomaly_detection')),
            model_family TEXT NOT NULL,
            adapter_id TEXT NOT NULL,
            evaluation_dataset_version_id TEXT NOT NULL,
            evaluation_split TEXT NOT NULL CHECK(evaluation_split IN ('validation','test','holdout')),
            threshold_dataset_version_id TEXT,
            threshold_split TEXT CHECK(threshold_split IS NULL OR threshold_split IN ('validation','threshold_calibration')),
            status TEXT NOT NULL CHECK(status IN ('draft','validating','queued','preparing','running','succeeded','failed','cancelling','cancelled','orphaned','archived')),
            worker_id TEXT,
            lease_id TEXT,
            config_snapshot_json TEXT NOT NULL,
            source_artifact_manifest_sha256 TEXT NOT NULL,
            evaluation_manifest_sha256 TEXT NOT NULL,
            threshold_manifest_sha256 TEXT,
            evaluator_version TEXT NOT NULL,
            environment_snapshot_json TEXT NOT NULL DEFAULT '{}',
            started_at TEXT,
            finished_at TEXT,
            heartbeat_at TEXT,
            metrics_summary_json TEXT NOT NULL DEFAULT '{}',
            per_class_metrics_json TEXT NOT NULL DEFAULT '{}',
            limitations_json TEXT NOT NULL DEFAULT '[]',
            leakage_report_json TEXT NOT NULL DEFAULT '{}',
            error_code TEXT,
            error_summary TEXT,
            validated INTEGER NOT NULL DEFAULT 0,
            provisional INTEGER NOT NULL DEFAULT 1,
            created_by TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            row_version INTEGER NOT NULL DEFAULT 1 CHECK(row_version >= 1),
            extensions_json TEXT NOT NULL DEFAULT '{}',
            FOREIGN KEY(source_run_id) REFERENCES training_runs(run_id),
            FOREIGN KEY(source_artifact_id) REFERENCES training_artifacts(artifact_id),
            FOREIGN KEY(evaluation_dataset_version_id) REFERENCES dataset_versions(dataset_version_id),
            FOREIGN KEY(threshold_dataset_version_id) REFERENCES dataset_versions(dataset_version_id)
        );
        CREATE INDEX IF NOT EXISTS idx_evaluation_runs_status ON evaluation_runs(status,created_at,evaluation_id);
        CREATE INDEX IF NOT EXISTS idx_evaluation_runs_source ON evaluation_runs(source_run_id,created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_evaluation_runs_dataset ON evaluation_runs(evaluation_dataset_version_id,evaluation_split);

        CREATE TABLE IF NOT EXISTS evaluation_events (
            event_id TEXT PRIMARY KEY,
            evaluation_id TEXT NOT NULL,
            sequence INTEGER NOT NULL CHECK(sequence >= 1),
            event_type TEXT NOT NULL,
            level TEXT NOT NULL CHECK(level IN ('debug','info','warning','error')),
            occurred_at TEXT NOT NULL,
            message TEXT NOT NULL DEFAULT '',
            payload_json TEXT NOT NULL DEFAULT '{}',
            actor_type TEXT NOT NULL CHECK(actor_type IN ('user','api','system','worker')),
            actor_id TEXT,
            request_id TEXT,
            FOREIGN KEY(evaluation_id) REFERENCES evaluation_runs(evaluation_id),
            UNIQUE(evaluation_id,sequence)
        );
        CREATE INDEX IF NOT EXISTS idx_evaluation_events ON evaluation_events(evaluation_id,sequence);
        CREATE TRIGGER IF NOT EXISTS trg_evaluation_events_no_update BEFORE UPDATE ON evaluation_events
        BEGIN SELECT RAISE(ABORT,'evaluation events are append-only'); END;
        CREATE TRIGGER IF NOT EXISTS trg_evaluation_events_no_delete BEFORE DELETE ON evaluation_events
        BEGIN SELECT RAISE(ABORT,'evaluation events are append-only'); END;

        CREATE TABLE IF NOT EXISTS evaluation_artifacts (
            artifact_id TEXT PRIMARY KEY,
            evaluation_id TEXT NOT NULL,
            artifact_type TEXT NOT NULL CHECK(artifact_type IN ('metrics_json','per_class_metrics','confusion_matrix','roc_curve','pr_curve','calibration_curve','failure_case_preview','prediction_sample','evaluation_log','evaluation_report','config_snapshot','environment_snapshot','dataset_manifest','threshold_config','artifact_manifest')),
            relative_path TEXT NOT NULL,
            sha256 TEXT NOT NULL,
            size_bytes INTEGER NOT NULL CHECK(size_bytes >= 0),
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            row_version INTEGER NOT NULL DEFAULT 1,
            FOREIGN KEY(evaluation_id) REFERENCES evaluation_runs(evaluation_id),
            UNIQUE(evaluation_id,relative_path)
        );
        CREATE INDEX IF NOT EXISTS idx_evaluation_artifacts ON evaluation_artifacts(evaluation_id,artifact_type);

        CREATE TABLE IF NOT EXISTS evaluation_failure_cases (
            failure_case_id TEXT PRIMARY KEY,
            evaluation_id TEXT NOT NULL,
            item_id TEXT NOT NULL,
            split TEXT NOT NULL,
            failure_type TEXT NOT NULL,
            ground_truth_json TEXT NOT NULL,
            prediction_json TEXT NOT NULL,
            score REAL,
            class_name TEXT,
            source_reference_json TEXT NOT NULL DEFAULT '{}',
            preview_artifact_id TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(evaluation_id) REFERENCES evaluation_runs(evaluation_id),
            FOREIGN KEY(preview_artifact_id) REFERENCES evaluation_artifacts(artifact_id)
        );
        CREATE INDEX IF NOT EXISTS idx_evaluation_failure_cases ON evaluation_failure_cases(evaluation_id,failure_type,score DESC);

        CREATE TABLE IF NOT EXISTS model_candidates (
            candidate_id TEXT PRIMARY KEY,
            source_run_id TEXT NOT NULL,
            source_artifact_id TEXT NOT NULL,
            evaluation_id TEXT NOT NULL,
            task_type TEXT NOT NULL,
            model_family TEXT NOT NULL,
            adapter_id TEXT NOT NULL,
            candidate_version TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('pending_review','approved','rejected','archived')),
            purpose TEXT NOT NULL CHECK(purpose IN ('experiment','benchmark','production_candidate')),
            promotion_eligibility INTEGER NOT NULL DEFAULT 0,
            blocking_reasons_json TEXT NOT NULL DEFAULT '[]',
            warning_reasons_json TEXT NOT NULL DEFAULT '[]',
            baseline_model_id TEXT,
            baseline_evaluation_id TEXT,
            comparison_summary_json TEXT NOT NULL DEFAULT '{}',
            license_status TEXT NOT NULL,
            dataset_version_id TEXT NOT NULL,
            evaluation_dataset_version_id TEXT NOT NULL,
            provisional INTEGER NOT NULL DEFAULT 1,
            reviewed_by TEXT,
            reviewed_at TEXT,
            review_note TEXT,
            created_by TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            row_version INTEGER NOT NULL DEFAULT 1,
            extensions_json TEXT NOT NULL DEFAULT '{}',
            FOREIGN KEY(source_run_id) REFERENCES training_runs(run_id),
            FOREIGN KEY(source_artifact_id) REFERENCES training_artifacts(artifact_id),
            FOREIGN KEY(evaluation_id) REFERENCES evaluation_runs(evaluation_id),
            UNIQUE(evaluation_id,candidate_version)
        );
        CREATE INDEX IF NOT EXISTS idx_model_candidates_status ON model_candidates(status,purpose,created_at DESC);

        CREATE TABLE IF NOT EXISTS promotion_decisions (
            decision_id TEXT PRIMARY KEY,
            candidate_id TEXT NOT NULL,
            decision TEXT NOT NULL CHECK(decision IN ('approved_for_release_review','rejected','archived')),
            actor_id TEXT,
            reason TEXT NOT NULL,
            blocking_reasons_snapshot_json TEXT NOT NULL,
            metrics_snapshot_json TEXT NOT NULL,
            baseline_snapshot_json TEXT NOT NULL,
            occurred_at TEXT NOT NULL,
            request_id TEXT,
            FOREIGN KEY(candidate_id) REFERENCES model_candidates(candidate_id)
        );
        CREATE INDEX IF NOT EXISTS idx_promotion_decisions ON promotion_decisions(candidate_id,occurred_at,decision_id);
        CREATE TRIGGER IF NOT EXISTS trg_promotion_decisions_no_update BEFORE UPDATE ON promotion_decisions
        BEGIN SELECT RAISE(ABORT,'promotion decisions are append-only'); END;
        CREATE TRIGGER IF NOT EXISTS trg_promotion_decisions_no_delete BEFORE DELETE ON promotion_decisions
        BEGIN SELECT RAISE(ABORT,'promotion decisions are append-only'); END;
        """
    )
