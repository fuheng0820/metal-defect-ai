"""Idempotent additive migration for the controlled model release platform."""

from __future__ import annotations

import sqlite3


MODEL_COLUMNS={
    "model_family":"TEXT", "adapter_id":"TEXT", "registry_relative_path":"TEXT", "model_manifest_sha256":"TEXT",
    "source_candidate_id":"TEXT", "source_run_id":"TEXT", "evaluation_id":"TEXT", "release_id":"TEXT",
}
INFERENCE_COLUMNS={
    "model_version":"TEXT","release_id":"TEXT","model_manifest_sha256":"TEXT","active_assignment_version":"INTEGER",
}


def apply_model_release_migration(connection:sqlite3.Connection)->None:
    existing={row[1] for row in connection.execute("PRAGMA table_info(models)")}
    for name,kind in MODEL_COLUMNS.items():
        if name not in existing:connection.execute(f"ALTER TABLE models ADD COLUMN {name} {kind}")
    inference_existing={row[1] for row in connection.execute("PRAGMA table_info(inference_records)")}
    for name,kind in INFERENCE_COLUMNS.items():
        if name not in inference_existing:connection.execute(f"ALTER TABLE inference_records ADD COLUMN {name} {kind}")
    connection.executescript("""
    CREATE TABLE IF NOT EXISTS model_releases(
      release_id TEXT PRIMARY KEY,candidate_id TEXT NOT NULL,model_id TEXT NOT NULL,task_type TEXT NOT NULL,model_family TEXT NOT NULL,adapter_id TEXT NOT NULL,
      version TEXT NOT NULL,target_environment TEXT NOT NULL CHECK(target_environment IN ('local_staging','local_production')),
      status TEXT NOT NULL CHECK(status IN ('draft','validating','blocked','registered','staging','staged','activating','active','failed','superseded','rolling_back','rolled_back','archived')),
      source_run_id TEXT NOT NULL,source_artifact_id TEXT NOT NULL,source_artifact_sha256 TEXT NOT NULL,source_artifact_manifest_sha256 TEXT NOT NULL,evaluation_id TEXT NOT NULL,
      registered_model_manifest_sha256 TEXT,registry_relative_path TEXT,baseline_release_id TEXT,rollback_target_release_id TEXT,
      validation_result_json TEXT NOT NULL DEFAULT '{}',staging_result_json TEXT NOT NULL DEFAULT '{}',activation_result_json TEXT NOT NULL DEFAULT '{}',health_check_result_json TEXT NOT NULL DEFAULT '{}',
      created_by TEXT,staged_by TEXT,activated_by TEXT,rolled_back_by TEXT,created_at TEXT NOT NULL,staged_at TEXT,activated_at TEXT,rolled_back_at TEXT,updated_at TEXT NOT NULL,
      row_version INTEGER NOT NULL DEFAULT 1,provisional INTEGER NOT NULL DEFAULT 0,extensions_json TEXT NOT NULL DEFAULT '{}',
      FOREIGN KEY(candidate_id) REFERENCES model_candidates(candidate_id),FOREIGN KEY(source_run_id) REFERENCES training_runs(run_id),FOREIGN KEY(source_artifact_id) REFERENCES training_artifacts(artifact_id),FOREIGN KEY(evaluation_id) REFERENCES evaluation_runs(evaluation_id),
      UNIQUE(model_id,version),UNIQUE(candidate_id,version)
    );
    CREATE INDEX IF NOT EXISTS idx_model_releases_status ON model_releases(status,task_type,created_at DESC);
    CREATE TABLE IF NOT EXISTS active_model_assignments(
      assignment_id TEXT PRIMARY KEY,slot TEXT NOT NULL UNIQUE CHECK(slot IN ('detector','segmenter','anomaly_detector')),task_type TEXT NOT NULL,
      active_release_id TEXT,previous_release_id TEXT,activated_at TEXT,activated_by TEXT,health_status TEXT NOT NULL CHECK(health_status IN ('healthy','degraded','unavailable','unknown')),
      model_manifest_sha256 TEXT,assignment_version INTEGER NOT NULL DEFAULT 1,row_version INTEGER NOT NULL DEFAULT 1,extensions_json TEXT NOT NULL DEFAULT '{}',
      FOREIGN KEY(active_release_id) REFERENCES model_releases(release_id),FOREIGN KEY(previous_release_id) REFERENCES model_releases(release_id)
    );
    CREATE TABLE IF NOT EXISTS model_release_events(
      event_id TEXT PRIMARY KEY,release_id TEXT NOT NULL,sequence INTEGER NOT NULL,event_type TEXT NOT NULL,level TEXT NOT NULL CHECK(level IN ('info','warning','error')),
      occurred_at TEXT NOT NULL,actor_id TEXT,request_id TEXT,message TEXT NOT NULL DEFAULT '',payload_json TEXT NOT NULL DEFAULT '{}',created_at TEXT NOT NULL,
      FOREIGN KEY(release_id) REFERENCES model_releases(release_id),UNIQUE(release_id,sequence)
    );
    CREATE TRIGGER IF NOT EXISTS trg_model_release_events_no_update BEFORE UPDATE ON model_release_events BEGIN SELECT RAISE(ABORT,'release events are append-only');END;
    CREATE TRIGGER IF NOT EXISTS trg_model_release_events_no_delete BEFORE DELETE ON model_release_events BEGIN SELECT RAISE(ABORT,'release events are append-only');END;
    CREATE TABLE IF NOT EXISTS model_activation_attempts(
      attempt_id TEXT PRIMARY KEY,release_id TEXT NOT NULL,slot TEXT NOT NULL,action TEXT NOT NULL CHECK(action IN ('activate','rollback','startup_recovery')),
      source_release_id TEXT,target_release_id TEXT NOT NULL,expected_assignment_version INTEGER,status TEXT NOT NULL CHECK(status IN ('preparing','switching','health_checking','succeeded','failed','compensated')),
      preload_result_json TEXT NOT NULL DEFAULT '{}',switch_result_json TEXT NOT NULL DEFAULT '{}',health_result_json TEXT NOT NULL DEFAULT '{}',compensation_result_json TEXT NOT NULL DEFAULT '{}',
      actor_id TEXT,request_id TEXT,started_at TEXT NOT NULL,finished_at TEXT,error_code TEXT,error_summary TEXT,created_at TEXT NOT NULL,
      FOREIGN KEY(release_id) REFERENCES model_releases(release_id)
    );
    CREATE INDEX IF NOT EXISTS idx_activation_attempts ON model_activation_attempts(release_id,created_at DESC);
    """)
