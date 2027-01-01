"""Versioned SQLite schema migrations for the Industrial Telemetry Historian (Phase 3A)."""

from __future__ import annotations

from datetime import datetime, timezone
import sqlite3

CURRENT_SCHEMA_VERSION = 6

_V1_DDL = (
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry_records (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scoped_dedup_key TEXT NOT NULL UNIQUE,
        asset_type TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        sensor_name TEXT NOT NULL,
        sensor_value REAL,
        expected_unit TEXT NOT NULL,
        raw_unit TEXT,
        source_timestamp TEXT,
        received_timestamp TEXT NOT NULL,
        source_timestamp_utc TEXT,
        timezone_status TEXT NOT NULL,
        source_protocol TEXT NOT NULL,
        source_endpoint_id TEXT NOT NULL,
        connection_id TEXT,
        source_quality TEXT NOT NULL,
        message_id TEXT,
        source_provenance TEXT NOT NULL,
        is_simulated INTEGER,
        unit_verified INTEGER NOT NULL,
        is_valid INTEGER NOT NULL,
        is_stale INTEGER NOT NULL,
        is_trusted INTEGER NOT NULL,
        validation_issues_json TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        created_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_telemetry_asset_time
    ON telemetry_records (asset_type, asset_id, source_timestamp_utc, id)
    """,
    """
    CREATE TABLE IF NOT EXISTS duplicate_arrivals (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        telemetry_record_id INTEGER NOT NULL REFERENCES telemetry_records(id) ON DELETE RESTRICT,
        scoped_dedup_key TEXT NOT NULL,
        source_identity TEXT NOT NULL,
        message_id TEXT,
        source_timestamp TEXT,
        received_timestamp TEXT NOT NULL,
        recorded_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_dup_telemetry_record
    ON duplicate_arrivals (telemetry_record_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS telemetry_conflicts (
        conflict_id TEXT PRIMARY KEY,
        category TEXT NOT NULL,
        asset_type TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        sensor_name TEXT NOT NULL,
        aligned_timestamp_utc TEXT,
        blocking INTEGER NOT NULL,
        details TEXT NOT NULL,
        record_dedup_keys_json TEXT NOT NULL,
        created_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_conflicts_asset
    ON telemetry_conflicts (asset_type, asset_id, aligned_timestamp_utc)
    """,
    """
    CREATE TABLE IF NOT EXISTS analysis_snapshots (
        snapshot_hash TEXT PRIMARY KEY,
        asset_type TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        alignment_config_json TEXT NOT NULL,
        source_policies_json TEXT NOT NULL,
        trust_report_json TEXT NOT NULL,
        ready_for_approval INTEGER NOT NULL,
        blocking_reasons_json TEXT NOT NULL,
        window_start_utc TEXT,
        window_end_utc TEXT,
        created_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS snapshot_telemetry_links (
        snapshot_hash TEXT NOT NULL REFERENCES analysis_snapshots(snapshot_hash) ON DELETE RESTRICT,
        telemetry_record_id INTEGER NOT NULL REFERENCES telemetry_records(id) ON DELETE RESTRICT,
        PRIMARY KEY (snapshot_hash, telemetry_record_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS approval_tokens (
        token_id INTEGER PRIMARY KEY AUTOINCREMENT,
        snapshot_hash TEXT NOT NULL REFERENCES analysis_snapshots(snapshot_hash) ON DELETE RESTRICT,
        asset_type TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        approved_at_utc TEXT NOT NULL,
        alignment_algo_version TEXT NOT NULL,
        units_confirmed INTEGER NOT NULL,
        UNIQUE (snapshot_hash, approved_at_utc)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS analysis_results (
        result_id INTEGER PRIMARY KEY AUTOINCREMENT,
        snapshot_hash TEXT NOT NULL REFERENCES analysis_snapshots(snapshot_hash) ON DELETE RESTRICT,
        approval_token_id INTEGER NOT NULL REFERENCES approval_tokens(token_id) ON DELETE RESTRICT,
        asset_type TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        overall_status TEXT,
        maintenance_urgency TEXT,
        maintenance_decision_trust TEXT NOT NULL,
        result_payload_json TEXT NOT NULL,
        report_ref TEXT,
        created_at_utc TEXT NOT NULL
    )
    """,
)


_V2_DDL = (
    """
    CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY,
        username TEXT NOT NULL UNIQUE,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('viewer', 'operator', 'administrator')),
        is_active INTEGER NOT NULL,
        failed_login_attempts INTEGER NOT NULL DEFAULT 0,
        locked_until_utc TEXT,
        must_change_password INTEGER NOT NULL DEFAULT 0,
        created_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS auth_sessions (
        session_id TEXT PRIMARY KEY,
        token_hash TEXT NOT NULL UNIQUE,
        user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE RESTRICT,
        issued_at_utc TEXT NOT NULL,
        expires_at_utc TEXT NOT NULL,
        last_seen_utc TEXT NOT NULL,
        revoked_at_utc TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_auth_sessions_user
    ON auth_sessions (user_id, revoked_at_utc)
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_events (
        event_id TEXT PRIMARY KEY,
        occurred_at_utc TEXT NOT NULL,
        actor_user_id TEXT,
        actor_username TEXT,
        actor_role TEXT,
        action TEXT NOT NULL,
        resource_type TEXT NOT NULL,
        resource_id TEXT,
        outcome TEXT NOT NULL,
        snapshot_hash TEXT,
        approval_token_id INTEGER,
        correlation_id TEXT,
        metadata_json TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_audit_events_time
    ON audit_events (occurred_at_utc, action)
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_update
    BEFORE UPDATE ON audit_events
    BEGIN
        SELECT RAISE(ABORT, 'audit_events is append-only');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_audit_events_no_delete
    BEFORE DELETE ON audit_events
    BEGIN
        SELECT RAISE(ABORT, 'audit_events is append-only');
    END
    """,
    "ALTER TABLE approval_tokens ADD COLUMN approved_by_user_id TEXT",
    "ALTER TABLE approval_tokens ADD COLUMN approved_by_username TEXT",
    "ALTER TABLE approval_tokens ADD COLUMN approved_role TEXT",
    "ALTER TABLE analysis_results ADD COLUMN executed_by_user_id TEXT",
    "ALTER TABLE analysis_results ADD COLUMN executed_by_username TEXT",
    "ALTER TABLE analysis_results ADD COLUMN executed_role TEXT",
)


_V3_DDL = (
    """
    CREATE TABLE IF NOT EXISTS ingestion_worker_state (
        worker_name TEXT PRIMARY KEY,
        instance_id TEXT NOT NULL,
        pid INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN ('STARTING', 'RUNNING', 'PAUSED_BACKPRESSURE', 'DEGRADED', 'STOPPED', 'FAILED')
        ),
        started_at_utc TEXT NOT NULL,
        last_heartbeat_utc TEXT NOT NULL,
        heartbeat_interval_sec REAL NOT NULL,
        last_successful_commit_utc TEXT,
        staging_queue_size INTEGER NOT NULL,
        staging_queue_capacity INTEGER NOT NULL,
        queue_utilization_pct REAL NOT NULL,
        received_count INTEGER NOT NULL,
        staged_count INTEGER NOT NULL,
        committed_count INTEGER NOT NULL,
        duplicate_count INTEGER NOT NULL,
        rejected_count INTEGER NOT NULL,
        failed_count INTEGER NOT NULL,
        recovered_count INTEGER NOT NULL,
        last_error_code TEXT,
        last_error_summary TEXT,
        updated_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS adapter_health_state (
        connection_id TEXT PRIMARY KEY,
        worker_instance_id TEXT NOT NULL,
        protocol TEXT NOT NULL,
        endpoint_redacted TEXT NOT NULL,
        connection_state TEXT NOT NULL,
        reconnect_attempts INTEGER NOT NULL,
        last_message_utc TEXT,
        last_failure_reason_redacted TEXT,
        buffer_size INTEGER NOT NULL,
        buffer_capacity INTEGER NOT NULL,
        dropped_count INTEGER NOT NULL,
        duplicate_count INTEGER NOT NULL,
        updated_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_adapter_health_worker
    ON adapter_health_state (worker_instance_id, updated_at_utc)
    """,
)


_V4_DDL = (
    """
    CREATE TABLE IF NOT EXISTS sites (
        site_id TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS user_site_access (
        user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE RESTRICT,
        site_id TEXT NOT NULL REFERENCES sites(site_id) ON DELETE RESTRICT,
        granted_at_utc TEXT NOT NULL,
        granted_by_user_id TEXT,
        PRIMARY KEY (user_id, site_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_user_site_access_site
    ON user_site_access (site_id, user_id)
    """,
    """
    CREATE TABLE telemetry_records_v4 (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT,
        scoped_dedup_key TEXT NOT NULL,
        asset_type TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        sensor_name TEXT NOT NULL,
        sensor_value REAL,
        expected_unit TEXT NOT NULL,
        raw_unit TEXT,
        source_timestamp TEXT,
        received_timestamp TEXT NOT NULL,
        source_timestamp_utc TEXT,
        timezone_status TEXT NOT NULL,
        source_protocol TEXT NOT NULL,
        source_endpoint_id TEXT NOT NULL,
        connection_id TEXT,
        source_quality TEXT NOT NULL,
        message_id TEXT,
        source_provenance TEXT NOT NULL,
        is_simulated INTEGER,
        unit_verified INTEGER NOT NULL,
        is_valid INTEGER NOT NULL,
        is_stale INTEGER NOT NULL,
        is_trusted INTEGER NOT NULL,
        validation_issues_json TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,
        UNIQUE (site_id, scoped_dedup_key)
    )
    """,
    """
    INSERT INTO telemetry_records_v4 (
        id, site_id, scoped_dedup_key, asset_type, asset_id, sensor_name, sensor_value,
        expected_unit, raw_unit, source_timestamp, received_timestamp, source_timestamp_utc,
        timezone_status, source_protocol, source_endpoint_id, connection_id, source_quality,
        message_id, source_provenance, is_simulated, unit_verified, is_valid, is_stale,
        is_trusted, validation_issues_json, metadata_json, created_at_utc
    )
    SELECT
        id, 'default', scoped_dedup_key, asset_type, asset_id, sensor_name, sensor_value,
        expected_unit, raw_unit, source_timestamp, received_timestamp, source_timestamp_utc,
        timezone_status, source_protocol, source_endpoint_id, connection_id, source_quality,
        message_id, source_provenance, is_simulated, unit_verified, is_valid, is_stale,
        is_trusted, validation_issues_json, metadata_json, created_at_utc
    FROM telemetry_records
    """,
    "DROP TABLE telemetry_records",
    "ALTER TABLE telemetry_records_v4 RENAME TO telemetry_records",
    """
    CREATE INDEX IF NOT EXISTS idx_telemetry_site_asset_time
    ON telemetry_records (site_id, asset_type, asset_id, source_timestamp_utc, id)
    """,
    "ALTER TABLE duplicate_arrivals ADD COLUMN site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT",
    """
    CREATE INDEX IF NOT EXISTS idx_dup_site_record
    ON duplicate_arrivals (site_id, telemetry_record_id)
    """,
    "ALTER TABLE telemetry_conflicts ADD COLUMN site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT",
    """
    CREATE INDEX IF NOT EXISTS idx_conflicts_site_asset
    ON telemetry_conflicts (site_id, asset_type, asset_id, aligned_timestamp_utc)
    """,
    "ALTER TABLE analysis_snapshots ADD COLUMN site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT",
    """
    CREATE INDEX IF NOT EXISTS idx_snapshots_site_asset
    ON analysis_snapshots (site_id, asset_type, asset_id)
    """,
    "ALTER TABLE approval_tokens ADD COLUMN site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT",
    """
    CREATE INDEX IF NOT EXISTS idx_tokens_site_asset
    ON approval_tokens (site_id, asset_type, asset_id)
    """,
    "ALTER TABLE analysis_results ADD COLUMN site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT",
    """
    CREATE INDEX IF NOT EXISTS idx_results_site_asset
    ON analysis_results (site_id, asset_type, asset_id)
    """,
    "ALTER TABLE audit_events ADD COLUMN site_id TEXT REFERENCES sites(site_id) ON DELETE RESTRICT",
    """
    CREATE INDEX IF NOT EXISTS idx_audit_events_site_time
    ON audit_events (site_id, occurred_at_utc, action)
    """,
    """
    CREATE TABLE ingestion_worker_state_v4 (
        site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT,
        worker_name TEXT NOT NULL,
        instance_id TEXT NOT NULL,
        pid INTEGER NOT NULL,
        status TEXT NOT NULL CHECK (
            status IN ('STARTING', 'RUNNING', 'PAUSED_BACKPRESSURE', 'DEGRADED', 'STOPPED', 'FAILED')
        ),
        started_at_utc TEXT NOT NULL,
        last_heartbeat_utc TEXT NOT NULL,
        heartbeat_interval_sec REAL NOT NULL,
        last_successful_commit_utc TEXT,
        staging_queue_size INTEGER NOT NULL,
        staging_queue_capacity INTEGER NOT NULL,
        queue_utilization_pct REAL NOT NULL,
        received_count INTEGER NOT NULL,
        staged_count INTEGER NOT NULL,
        committed_count INTEGER NOT NULL,
        duplicate_count INTEGER NOT NULL,
        rejected_count INTEGER NOT NULL,
        failed_count INTEGER NOT NULL,
        recovered_count INTEGER NOT NULL,
        last_error_code TEXT,
        last_error_summary TEXT,
        updated_at_utc TEXT NOT NULL,
        PRIMARY KEY (site_id, worker_name)
    )
    """,
    """
    INSERT INTO ingestion_worker_state_v4 (
        site_id, worker_name, instance_id, pid, status, started_at_utc, last_heartbeat_utc,
        heartbeat_interval_sec, last_successful_commit_utc, staging_queue_size,
        staging_queue_capacity, queue_utilization_pct, received_count, staged_count,
        committed_count, duplicate_count, rejected_count, failed_count, recovered_count,
        last_error_code, last_error_summary, updated_at_utc
    )
    SELECT
        'default', worker_name, instance_id, pid, status, started_at_utc, last_heartbeat_utc,
        heartbeat_interval_sec, last_successful_commit_utc, staging_queue_size,
        staging_queue_capacity, queue_utilization_pct, received_count, staged_count,
        committed_count, duplicate_count, rejected_count, failed_count, recovered_count,
        last_error_code, last_error_summary, updated_at_utc
    FROM ingestion_worker_state
    """,
    "DROP TABLE ingestion_worker_state",
    "ALTER TABLE ingestion_worker_state_v4 RENAME TO ingestion_worker_state",
    """
    CREATE TABLE adapter_health_state_v4 (
        site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT,
        connection_id TEXT NOT NULL,
        worker_instance_id TEXT NOT NULL,
        protocol TEXT NOT NULL,
        endpoint_redacted TEXT NOT NULL,
        connection_state TEXT NOT NULL,
        reconnect_attempts INTEGER NOT NULL,
        last_message_utc TEXT,
        last_failure_reason_redacted TEXT,
        buffer_size INTEGER NOT NULL,
        buffer_capacity INTEGER NOT NULL,
        dropped_count INTEGER NOT NULL,
        duplicate_count INTEGER NOT NULL,
        updated_at_utc TEXT NOT NULL,
        PRIMARY KEY (site_id, connection_id)
    )
    """,
    """
    INSERT INTO adapter_health_state_v4 (
        site_id, connection_id, worker_instance_id, protocol, endpoint_redacted,
        connection_state, reconnect_attempts, last_message_utc, last_failure_reason_redacted,
        buffer_size, buffer_capacity, dropped_count, duplicate_count, updated_at_utc
    )
    SELECT
        'default', connection_id, worker_instance_id, protocol, endpoint_redacted,
        connection_state, reconnect_attempts, last_message_utc, last_failure_reason_redacted,
        buffer_size, buffer_capacity, dropped_count, duplicate_count, updated_at_utc
    FROM adapter_health_state
    """,
    "DROP TABLE adapter_health_state",
    "ALTER TABLE adapter_health_state_v4 RENAME TO adapter_health_state",
    """
    CREATE INDEX IF NOT EXISTS idx_adapter_health_worker
    ON adapter_health_state (site_id, worker_instance_id, updated_at_utc)
    """,
)


_V5_DDL = (
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_snapshots_site_hash
    ON analysis_snapshots (site_id, snapshot_hash)
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_results_site_snap_asset_id
    ON analysis_results (site_id, snapshot_hash, asset_type, asset_id, result_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS maintenance_feedback (
        feedback_id TEXT PRIMARY KEY,
        site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT,
        snapshot_hash TEXT NOT NULL,
        result_id INTEGER NOT NULL,
        asset_type TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        feedback_category TEXT NOT NULL CHECK (
            feedback_category IN (
                'CONFIRMED_FAULT',
                'FALSE_POSITIVE',
                'MISSED_FAULT',
                'MAINTENANCE_COMPLETED',
                'SENSOR_DEFECT',
                'REGIME_CHANGE'
            )
        ),
        observed_severity TEXT,
        actual_fault_label TEXT,
        operator_comment TEXT CHECK (operator_comment IS NULL OR length(operator_comment) <= 2000),
        client_submission_id TEXT,
        submitted_by_user_id TEXT NOT NULL,
        submitted_by_username TEXT NOT NULL,
        submitted_role TEXT NOT NULL,
        submitted_at_utc TEXT NOT NULL,
        UNIQUE (site_id, feedback_id),
        FOREIGN KEY (site_id, snapshot_hash, asset_type, asset_id, result_id)
            REFERENCES analysis_results(site_id, snapshot_hash, asset_type, asset_id, result_id)
            ON DELETE RESTRICT
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_feedback_idempotency
    ON maintenance_feedback (site_id, submitted_by_user_id, client_submission_id)
    WHERE client_submission_id IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_feedback_site_result
    ON maintenance_feedback (site_id, result_id, submitted_at_utc)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_feedback_site_asset
    ON maintenance_feedback (site_id, asset_type, asset_id, submitted_at_utc)
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_maintenance_feedback_no_update
    BEFORE UPDATE ON maintenance_feedback
    BEGIN
        SELECT RAISE(ABORT, 'maintenance_feedback is immutable');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_maintenance_feedback_no_delete
    BEFORE DELETE ON maintenance_feedback
    BEGIN
        SELECT RAISE(ABORT, 'maintenance_feedback is immutable');
    END
    """,
    """
    CREATE TABLE IF NOT EXISTS feedback_reviews (
        review_id TEXT PRIMARY KEY,
        site_id TEXT NOT NULL DEFAULT 'default',
        feedback_id TEXT NOT NULL,
        review_status TEXT NOT NULL CHECK (
            review_status IN ('ACCEPTED', 'DISPUTED', 'SUPERSEDED')
        ),
        supersedes_review_id TEXT,
        review_comment TEXT CHECK (review_comment IS NULL OR length(review_comment) <= 2000),
        reviewed_by_user_id TEXT NOT NULL,
        reviewed_by_username TEXT NOT NULL,
        reviewed_role TEXT NOT NULL,
        reviewed_at_utc TEXT NOT NULL,
        CHECK (supersedes_review_id IS NULL OR supersedes_review_id <> review_id),
        UNIQUE (site_id, feedback_id, review_id),
        FOREIGN KEY (site_id, feedback_id)
            REFERENCES maintenance_feedback(site_id, feedback_id)
            ON DELETE RESTRICT,
        FOREIGN KEY (site_id, feedback_id, supersedes_review_id)
            REFERENCES feedback_reviews(site_id, feedback_id, review_id)
            ON DELETE RESTRICT
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_reviews_single_supersession
    ON feedback_reviews (supersedes_review_id)
    WHERE supersedes_review_id IS NOT NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_reviews_site_feedback
    ON feedback_reviews (site_id, feedback_id, reviewed_at_utc)
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_feedback_reviews_no_update
    BEFORE UPDATE ON feedback_reviews
    BEGIN
        SELECT RAISE(ABORT, 'feedback_reviews is append-only');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_feedback_reviews_no_delete
    BEFORE DELETE ON feedback_reviews
    BEGIN
        SELECT RAISE(ABORT, 'feedback_reviews is append-only');
    END
    """,
)


_V6_DDL = (
    """
    CREATE UNIQUE INDEX IF NOT EXISTS uq_telemetry_site_asset_id
    ON telemetry_records (site_id, asset_type, asset_id, id)
    """,
    """
    CREATE TABLE IF NOT EXISTS dataset_versions (
        dataset_id TEXT PRIMARY KEY,
        site_id TEXT NOT NULL DEFAULT 'default' REFERENCES sites(site_id) ON DELETE RESTRICT,
        dataset_name TEXT NOT NULL,
        version_tag TEXT NOT NULL,
        asset_type TEXT NOT NULL,
        asset_id TEXT,
        window_start_utc TEXT,
        window_end_utc TEXT,
        status TEXT NOT NULL DEFAULT 'DRAFT' CHECK (status IN ('DRAFT', 'FROZEN', 'ARCHIVED')),
        fingerprint_version TEXT NOT NULL DEFAULT 'DF.v1',
        content_sha256 TEXT,
        row_count INTEGER NOT NULL DEFAULT 0,
        inclusion_criteria_json TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        created_by_user_id TEXT NOT NULL,
        created_by_username TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,
        frozen_at_utc TEXT,
        archived_at_utc TEXT,
        UNIQUE (site_id, dataset_name, version_tag),
        UNIQUE (site_id, dataset_id),
        UNIQUE (site_id, asset_type, dataset_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_dataset_versions_site_asset
    ON dataset_versions (site_id, asset_type, asset_id, created_at_utc)
    """,
    """
    CREATE TABLE IF NOT EXISTS dataset_telemetry_links (
        site_id TEXT NOT NULL DEFAULT 'default',
        dataset_id TEXT NOT NULL,
        asset_type TEXT NOT NULL,
        asset_id TEXT NOT NULL,
        telemetry_record_id INTEGER NOT NULL,
        PRIMARY KEY (dataset_id, telemetry_record_id),
        FOREIGN KEY (site_id, asset_type, dataset_id)
            REFERENCES dataset_versions(site_id, asset_type, dataset_id)
            ON DELETE RESTRICT,
        FOREIGN KEY (site_id, asset_type, asset_id, telemetry_record_id)
            REFERENCES telemetry_records(site_id, asset_type, asset_id, id)
            ON DELETE RESTRICT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_dataset_telemetry_links_rec
    ON dataset_telemetry_links (site_id, telemetry_record_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS dataset_snapshot_links (
        site_id TEXT NOT NULL DEFAULT 'default',
        dataset_id TEXT NOT NULL,
        snapshot_hash TEXT NOT NULL,
        PRIMARY KEY (dataset_id, snapshot_hash),
        FOREIGN KEY (site_id, dataset_id)
            REFERENCES dataset_versions(site_id, dataset_id)
            ON DELETE RESTRICT,
        FOREIGN KEY (site_id, snapshot_hash)
            REFERENCES analysis_snapshots(site_id, snapshot_hash)
            ON DELETE RESTRICT
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_versions_immutable
    BEFORE UPDATE ON dataset_versions
    BEGIN
        SELECT RAISE(ABORT, 'invalid dataset_versions lifecycle transition')
        WHERE (OLD.status = 'FROZEN' AND NEW.status = 'DRAFT')
           OR (OLD.status = 'ARCHIVED' AND NEW.status <> 'ARCHIVED');

        SELECT RAISE(ABORT, 'frozen or archived dataset_versions metadata is immutable')
        WHERE OLD.status IN ('FROZEN', 'ARCHIVED')
          AND (
              NEW.dataset_id IS NOT OLD.dataset_id
              OR NEW.site_id IS NOT OLD.site_id
              OR NEW.dataset_name IS NOT OLD.dataset_name
              OR NEW.version_tag IS NOT OLD.version_tag
              OR NEW.asset_type IS NOT OLD.asset_type
              OR NEW.asset_id IS NOT OLD.asset_id
              OR NEW.window_start_utc IS NOT OLD.window_start_utc
              OR NEW.window_end_utc IS NOT OLD.window_end_utc
              OR NEW.fingerprint_version IS NOT OLD.fingerprint_version
              OR NEW.content_sha256 IS NOT OLD.content_sha256
              OR NEW.row_count IS NOT OLD.row_count
              OR NEW.inclusion_criteria_json IS NOT OLD.inclusion_criteria_json
              OR NEW.metadata_json IS NOT OLD.metadata_json
              OR NEW.created_by_user_id IS NOT OLD.created_by_user_id
              OR NEW.created_by_username IS NOT OLD.created_by_username
              OR NEW.created_at_utc IS NOT OLD.created_at_utc
              OR NEW.frozen_at_utc IS NOT OLD.frozen_at_utc
          );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_versions_no_delete_frozen
    BEFORE DELETE ON dataset_versions
    WHEN OLD.status IN ('FROZEN', 'ARCHIVED')
    BEGIN
        SELECT RAISE(ABORT, 'frozen or archived dataset_versions cannot be deleted');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_telemetry_links_no_insert_frozen
    BEFORE INSERT ON dataset_telemetry_links
    BEGIN
        SELECT RAISE(ABORT, 'cannot modify membership of non-DRAFT dataset_version')
        WHERE EXISTS (
            SELECT 1 FROM dataset_versions d
            WHERE d.dataset_id = NEW.dataset_id AND d.status <> 'DRAFT'
        );
        SELECT RAISE(ABORT, 'telemetry asset_id does not match single-asset dataset_version')
        WHERE EXISTS (
            SELECT 1 FROM dataset_versions d
            WHERE d.dataset_id = NEW.dataset_id
              AND d.asset_id IS NOT NULL
              AND d.asset_id <> NEW.asset_id
        );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_telemetry_links_no_update_frozen
    BEFORE UPDATE ON dataset_telemetry_links
    BEGIN
        SELECT RAISE(ABORT, 'cannot update membership of non-DRAFT dataset_version')
        WHERE EXISTS (
            SELECT 1 FROM dataset_versions d
            WHERE d.dataset_id = OLD.dataset_id AND d.status <> 'DRAFT'
        );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_telemetry_links_no_delete_frozen
    BEFORE DELETE ON dataset_telemetry_links
    BEGIN
        SELECT RAISE(ABORT, 'cannot delete membership of non-DRAFT dataset_version')
        WHERE EXISTS (
            SELECT 1 FROM dataset_versions d
            WHERE d.dataset_id = OLD.dataset_id AND d.status <> 'DRAFT'
        );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_snapshot_links_no_insert_frozen
    BEFORE INSERT ON dataset_snapshot_links
    BEGIN
        SELECT RAISE(ABORT, 'cannot modify snapshot membership of non-DRAFT dataset_version')
        WHERE EXISTS (
            SELECT 1 FROM dataset_versions d
            WHERE d.dataset_id = NEW.dataset_id AND d.status <> 'DRAFT'
        );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_snapshot_links_no_update_frozen
    BEFORE UPDATE ON dataset_snapshot_links
    BEGIN
        SELECT RAISE(ABORT, 'cannot update snapshot membership of non-DRAFT dataset_version')
        WHERE EXISTS (
            SELECT 1 FROM dataset_versions d
            WHERE d.dataset_id = OLD.dataset_id AND d.status <> 'DRAFT'
        );
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_dataset_snapshot_links_no_delete_frozen
    BEFORE DELETE ON dataset_snapshot_links
    BEGIN
        SELECT RAISE(ABORT, 'cannot delete snapshot membership of non-DRAFT dataset_version')
        WHERE EXISTS (
            SELECT 1 FROM dataset_versions d
            WHERE d.dataset_id = OLD.dataset_id AND d.status <> 'DRAFT'
        );
    END
    """,
)


def get_schema_version(conn: sqlite3.Connection) -> int:
    """Return the highest applied schema version, or 0 if uninitialized."""
    cur = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
    )
    if cur.fetchone() is None:
        return 0
    row = conn.execute("SELECT COALESCE(MAX(version), 0) FROM schema_migrations").fetchone()
    return int(row[0]) if row else 0


def inspect_unversioned_schema(conn: sqlite3.Connection) -> tuple[bool, list[str]]:
    """Return (is_genuinely_empty, existing_object_names) for non-internal SQLite objects."""
    rows = conn.execute(
        """
        SELECT name FROM sqlite_master
        WHERE type IN ('table', 'view', 'trigger')
          AND name NOT LIKE 'sqlite_%'
        ORDER BY name ASC
        """
    ).fetchall()
    names = [str(r[0]) for r in rows]
    return (len(names) == 0), names


def apply_migrations(conn: sqlite3.Connection) -> int:
    """Apply pending schema migrations idempotently inside an explicit transaction."""
    current = get_schema_version(conn)
    if current < 0 or current > CURRENT_SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected schema version {current}; supported range is 0..{CURRENT_SCHEMA_VERSION}."
        )
    if current == CURRENT_SCHEMA_VERSION:
        return current
    if current == 0:
        is_empty, existing_objects = inspect_unversioned_schema(conn)
        if not is_empty:
            raise ValueError(
                "Refusing automatic migration of non-empty unversioned database "
                f"(found existing objects without migration history: {existing_objects})."
            )

    prev_fk = int(conn.execute("PRAGMA foreign_keys").fetchone()[0])
    if current < 4:
        conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("BEGIN IMMEDIATE")
    try:
        now_iso = datetime.now(timezone.utc).isoformat()
        if current < 1:
            for stmt in _V1_DDL:
                conn.execute(stmt)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at_utc) VALUES (?, ?)",
                (1, now_iso),
            )
        if current < 2:
            for stmt in _V2_DDL:
                conn.execute(stmt)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at_utc) VALUES (?, ?)",
                (2, now_iso),
            )
        if current < 3:
            for stmt in _V3_DDL:
                conn.execute(stmt)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at_utc) VALUES (?, ?)",
                (3, now_iso),
            )
        if current < 4:
            for stmt in _V4_DDL:
                conn.execute(stmt)
            conn.execute(
                """
                INSERT OR IGNORE INTO sites (site_id, display_name, is_active, created_at_utc)
                VALUES ('default', 'Default Factory Site', 1, ?)
                """,
                (now_iso,),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO user_site_access (user_id, site_id, granted_at_utc, granted_by_user_id)
                SELECT user_id, 'default', ?, NULL FROM users
                """,
                (now_iso,),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at_utc) VALUES (?, ?)",
                (4, now_iso),
            )
        if current < 5:
            for stmt in _V5_DDL:
                conn.execute(stmt)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at_utc) VALUES (?, ?)",
                (5, now_iso),
            )
        if current < 6:
            for stmt in _V6_DDL:
                conn.execute(stmt)
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at_utc) VALUES (?, ?)",
                (6, now_iso),
            )
        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_violations:
            raise sqlite3.IntegrityError(
                f"Foreign-key verification failed after migration: {len(fk_violations)} violation(s)."
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        if current < 4:
            conn.execute(f"PRAGMA foreign_keys = {prev_fk}")
    return get_schema_version(conn)
