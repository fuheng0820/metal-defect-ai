"""Idempotent additive migration for the non-executing Training Center V1."""

from __future__ import annotations

import sqlite3


def apply_training_center_migration(connection: sqlite3.Connection) -> None:
    try:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS training_jobs (
                job_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                task_type TEXT NOT NULL CHECK (task_type IN ('classification','detection','segmentation','anomaly_detection')),
                dataset_version_id TEXT NOT NULL,
                model_family TEXT NOT NULL,
                base_model TEXT NOT NULL,
                purpose TEXT NOT NULL CHECK (purpose IN ('experiment','benchmark','production_candidate')),
                config_json TEXT NOT NULL,
                config_schema_version TEXT NOT NULL,
                requested_resources_json TEXT NOT NULL,
                requested_by TEXT NOT NULL,
                priority TEXT NOT NULL CHECK (priority IN ('low','normal','high','urgent')),
                status TEXT NOT NULL CHECK (status IN ('draft','validating','queued','blocked','active','succeeded','failed','cancelling','cancelled','archived')),
                blocked_reasons_json TEXT NOT NULL DEFAULT '[]',
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 1 CHECK (max_attempts BETWEEN 1 AND 10),
                current_attempt INTEGER NOT NULL DEFAULT 0 CHECK (current_attempt >= 0),
                latest_run_id TEXT,
                provisional INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                submitted_at TEXT,
                completed_at TEXT,
                row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
                extensions_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY(dataset_version_id) REFERENCES dataset_versions(dataset_version_id)
            );

            CREATE TABLE IF NOT EXISTS training_runs (
                run_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                attempt INTEGER NOT NULL CHECK (attempt >= 1),
                status TEXT NOT NULL CHECK (status IN ('queued','preparing','running','evaluating','succeeded','failed','cancelling','cancelled','interrupted','orphaned')),
                worker_id TEXT,
                lease_id TEXT,
                queued_at TEXT NOT NULL,
                claimed_at TEXT,
                started_at TEXT,
                finished_at TEXT,
                heartbeat_at TEXT,
                device_json TEXT NOT NULL DEFAULT '{}',
                environment_snapshot_json TEXT NOT NULL DEFAULT '{}',
                git_commit TEXT,
                random_seed INTEGER NOT NULL,
                config_snapshot_json TEXT NOT NULL,
                dataset_version_id TEXT NOT NULL,
                dataset_manifest_sha256 TEXT NOT NULL,
                dataset_manifest_relative_path TEXT NOT NULL,
                resume_from_run_id TEXT,
                exit_code INTEGER,
                error_code TEXT,
                error_summary TEXT,
                progress REAL NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1),
                current_epoch INTEGER,
                total_epochs INTEGER,
                metrics_summary_json TEXT NOT NULL DEFAULT '{}',
                output_relative_path TEXT,
                artifact_manifest_sha256 TEXT,
                provisional INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
                extensions_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
                FOREIGN KEY(dataset_version_id) REFERENCES dataset_versions(dataset_version_id),
                FOREIGN KEY(resume_from_run_id) REFERENCES training_runs(run_id),
                UNIQUE(job_id, attempt)
            );

            CREATE TABLE IF NOT EXISTS training_events (
                event_id TEXT PRIMARY KEY,
                job_id TEXT NOT NULL,
                run_id TEXT,
                sequence INTEGER NOT NULL CHECK (sequence >= 1),
                event_type TEXT NOT NULL,
                level TEXT NOT NULL CHECK (level IN ('debug','info','warning','error')),
                occurred_at TEXT NOT NULL,
                progress REAL,
                epoch INTEGER,
                step INTEGER,
                metrics_json TEXT NOT NULL DEFAULT '{}',
                message TEXT NOT NULL DEFAULT '',
                payload_json TEXT NOT NULL DEFAULT '{}',
                actor_type TEXT NOT NULL CHECK (actor_type IN ('user','api','system','worker')),
                actor_id TEXT,
                request_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY(job_id) REFERENCES training_jobs(job_id),
                FOREIGN KEY(run_id) REFERENCES training_runs(run_id),
                UNIQUE(run_id, sequence)
            );

            CREATE INDEX IF NOT EXISTS idx_training_jobs_filters ON training_jobs(status,task_type,model_family,purpose,priority,created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_training_jobs_dataset ON training_jobs(dataset_version_id,created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_training_queue ON training_jobs(status,priority,submitted_at,job_id);
            CREATE INDEX IF NOT EXISTS idx_training_runs_job ON training_runs(job_id,attempt);
            CREATE INDEX IF NOT EXISTS idx_training_runs_status ON training_runs(status,queued_at,run_id);
            CREATE INDEX IF NOT EXISTS idx_training_events_job ON training_events(job_id,occurred_at,event_id);
            CREATE INDEX IF NOT EXISTS idx_training_events_run ON training_events(run_id,sequence);

            CREATE TRIGGER IF NOT EXISTS trg_training_events_no_update
            BEFORE UPDATE ON training_events
            BEGIN SELECT RAISE(ABORT, 'training events are append-only'); END;

            CREATE TRIGGER IF NOT EXISTS trg_training_events_no_delete
            BEFORE DELETE ON training_events
            BEGIN SELECT RAISE(ABORT, 'training events are append-only'); END;

            CREATE TABLE IF NOT EXISTS worker_nodes (
                worker_id TEXT PRIMARY KEY,
                worker_name TEXT NOT NULL,
                worker_type TEXT NOT NULL CHECK (worker_type IN ('local','remote')),
                transport TEXT NOT NULL CHECK (transport IN ('local_sqlite')),
                hostname_alias TEXT NOT NULL,
                operating_system TEXT NOT NULL,
                architecture TEXT NOT NULL,
                python_version TEXT NOT NULL,
                device_type TEXT NOT NULL CHECK (device_type IN ('cpu','cuda')),
                gpu_name TEXT,
                gpu_memory_mb INTEGER,
                cuda_version TEXT,
                capabilities_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL CHECK (status IN ('starting','online','draining','offline','unhealthy')),
                max_concurrent_jobs INTEGER NOT NULL DEFAULT 1 CHECK (max_concurrent_jobs >= 1),
                current_job_count INTEGER NOT NULL DEFAULT 0 CHECK (current_job_count >= 0),
                started_at TEXT NOT NULL,
                last_heartbeat_at TEXT NOT NULL,
                stopped_at TEXT,
                process_instance_id TEXT NOT NULL,
                version TEXT NOT NULL,
                row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
                extensions_json TEXT NOT NULL DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS resource_leases (
                lease_id TEXT PRIMARY KEY,
                worker_id TEXT NOT NULL,
                run_id TEXT NOT NULL,
                resource_type TEXT NOT NULL CHECK (resource_type IN ('gpu','cpu_slot','worker_slot')),
                resource_identifier TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('active','released','expired','revoked')),
                acquired_at TEXT NOT NULL,
                heartbeat_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                released_at TEXT,
                release_reason TEXT,
                row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
                extensions_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY(worker_id) REFERENCES worker_nodes(worker_id),
                FOREIGN KEY(run_id) REFERENCES training_runs(run_id)
            );

            CREATE INDEX IF NOT EXISTS idx_worker_nodes_status_heartbeat ON worker_nodes(status,last_heartbeat_at);
            CREATE INDEX IF NOT EXISTS idx_resource_leases_run ON resource_leases(run_id,status);
            CREATE INDEX IF NOT EXISTS idx_resource_leases_expiry ON resource_leases(status,expires_at);
            CREATE UNIQUE INDEX IF NOT EXISTS idx_resource_lease_active_identifier
                ON resource_leases(resource_type,resource_identifier) WHERE status='active';

            CREATE TABLE IF NOT EXISTS training_artifacts (
                artifact_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                artifact_type TEXT NOT NULL CHECK (artifact_type IN ('checkpoint','best_weights','last_weights','memory_bank','threshold_config','training_log','metrics_json','curve_image','confusion_matrix','prediction_sample','evaluation_report','label_map','config_snapshot','environment_snapshot','dataset_manifest','artifact_manifest')),
                relative_path TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
                created_at TEXT NOT NULL,
                public_visibility TEXT NOT NULL CHECK (public_visibility IN ('private','internal','public')),
                retention_policy TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                row_version INTEGER NOT NULL DEFAULT 1 CHECK (row_version >= 1),
                FOREIGN KEY(run_id) REFERENCES training_runs(run_id),
                UNIQUE(run_id,relative_path)
            );
            CREATE INDEX IF NOT EXISTS idx_training_artifacts_run_type ON training_artifacts(run_id,artifact_type);

            CREATE TABLE IF NOT EXISTS training_checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                artifact_id TEXT NOT NULL UNIQUE,
                run_id TEXT NOT NULL,
                adapter_id TEXT NOT NULL,
                checkpoint_type TEXT NOT NULL CHECK (checkpoint_type IN ('periodic','best','last','cancellation','failure_recovery')),
                epoch INTEGER,
                global_step INTEGER,
                metric_name TEXT,
                metric_value REAL,
                dataset_version_id TEXT NOT NULL,
                dataset_manifest_sha256 TEXT NOT NULL,
                config_snapshot_sha256 TEXT NOT NULL,
                taxonomy_sha256 TEXT NOT NULL,
                adapter_version TEXT NOT NULL,
                framework_version TEXT NOT NULL,
                resumable INTEGER NOT NULL DEFAULT 0,
                complete INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                row_version INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY(artifact_id) REFERENCES training_artifacts(artifact_id),
                FOREIGN KEY(run_id) REFERENCES training_runs(run_id),
                UNIQUE(run_id,checkpoint_type,epoch)
            );
            CREATE INDEX IF NOT EXISTS idx_training_checkpoints_run ON training_checkpoints(run_id,created_at,checkpoint_id);
            """
        )
    except sqlite3.DatabaseError as exc:
        raise RuntimeError(f"training center migration failed for training_jobs/training_runs/training_events: {exc}") from exc
