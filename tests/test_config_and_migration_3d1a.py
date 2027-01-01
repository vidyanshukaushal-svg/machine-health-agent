"""Stage 3D.1A: Canonical Configuration, Compatibility & Schema v3 Migration Tests."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity import NormalizedTelemetryRecord, TelemetryProvenance
from src.factory_dashboard_views import ASSET_MODE_UNIFIED
from src.security import AuditLogService, AuthService, AuthenticationError, Role
from src.storage import (
    AdapterHealthRecord,
    AnalysisResultRecord,
    CURRENT_SCHEMA_VERSION,
    DatabaseConfigError,
    DatabaseConflictError,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
    TelemetryWindowQuery,
    WorkerStatusRecord,
    check_database_compatibility,
    inspect_database_file,
    normalize_db_path,
    resolve_database_config,
)
from src.storage.migrations import _V1_DDL, _V2_DDL, get_schema_version
from src.telemetry_hub import UnifiedTelemetryHub
from src.unified_dashboard_view import query_canonical_historian_page
from tests._auth_test_helper import attach_test_auth


def _build_v2_db_with_data(db_path: Path) -> tuple[str, str]:
    """Create a populated schema v2 SQLite database (auth + historian + audit + approval)."""
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    for stmt in _V1_DDL:
        conn.execute(stmt)
    conn.execute("INSERT INTO schema_migrations (version, applied_at_utc) VALUES (1, '2026-01-01T00:00:00+00:00')")
    for stmt in _V2_DDL:
        conn.execute(stmt)
    conn.execute("INSERT INTO schema_migrations (version, applied_at_utc) VALUES (2, '2026-01-01T00:00:00+00:00')")
    conn.commit()
    conn.close()

    # Temporarily patch CURRENT_SCHEMA_VERSION? No, use v2 connection directly or AuthService/Repo!
    # Populate via SQLite so it remains strictly at schema version 2 before migration test.
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(
        """
        INSERT INTO users (
            user_id, username, password_hash, role, is_active,
            failed_login_attempts, locked_until_utc, must_change_password,
            created_at_utc, updated_at_utc
        ) VALUES ('u-adm', 'v2_admin', 'scrypt$fake', 'administrator', 1, 0, NULL, 0, '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')
        """
    )
    conn.execute(
        """
        INSERT INTO telemetry_records (
            scoped_dedup_key, asset_type, asset_id, sensor_name, sensor_value,
            expected_unit, raw_unit, source_timestamp, received_timestamp,
            source_timestamp_utc, timezone_status, source_protocol,
            source_endpoint_id, connection_id, source_quality, message_id,
            source_provenance, is_simulated, unit_verified, is_valid, is_stale,
            is_trusted, validation_issues_json, metadata_json, created_at_utc
        ) VALUES (
            '["k1"]', 'motor', 'Motor_01', 'temperature', 61.5,
            '°C', '°C', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:01+00:00',
            '2026-01-01T00:00:00+00:00', 'aware_utc_normalized', 'mqtt',
            'mqtt://127.0.0.1:1883', 'conn_1', 'Good', 'msg-v2-1',
            'external_mqtt', 0, 1, 1, 0, 1, '[]', '{}', '2026-01-01T00:00:01+00:00'
        )
        """
    )
    conn.execute(
        """
        INSERT INTO analysis_snapshots (
            snapshot_hash, asset_type, asset_id, alignment_config_json,
            source_policies_json, trust_report_json, ready_for_approval,
            blocking_reasons_json, created_at_utc
        ) VALUES ('snap-v2', 'motor', 'Motor_01', '{}', '[]', '{}', 1, '[]', '2026-01-01T00:00:02+00:00')
        """
    )
    conn.execute(
        """
        INSERT INTO approval_tokens (
            snapshot_hash, asset_type, asset_id, approved_at_utc,
            alignment_algo_version, units_confirmed,
            approved_by_user_id, approved_by_username, approved_role
        ) VALUES ('snap-v2', 'motor', 'Motor_01', '2026-01-01T00:00:03+00:00', '2H.v1', 1, 'u-adm', 'v2_admin', 'administrator')
        """
    )
    conn.execute(
        """
        INSERT INTO audit_events (
            event_id, occurred_at_utc, actor_user_id, actor_username, actor_role,
            action, resource_type, resource_id, outcome, metadata_json
        ) VALUES ('ev-v2', '2026-01-01T00:00:03+00:00', 'u-adm', 'v2_admin', 'administrator', 'USER_CREATED', 'user', 'u-adm', 'SUCCESS', '{}')
        """
    )
    conn.commit()
    conn.close()
    return "u-adm", "snap-v2"


class TestStage3D1AConfigAndMigrations(unittest.TestCase):
    def test_canonical_legacy_matching_conflicting_and_windows_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # 1. Default path when no env vars set
            cfg_def = resolve_database_config(base_dir=base, environ={})
            self.assertEqual(cfg_def.source, "default")
            self.assertEqual(cfg_def.resolved_path, (base / "data" / "telemetry_historian.db").resolve())

            # 2. Canonical MHI_DB_PATH (relative + Windows backslash)
            cfg_can = resolve_database_config(
                base_dir=base,
                environ={"MHI_DB_PATH": r"sub\hist.db"},
            )
            self.assertEqual(cfg_can.source, "MHI_DB_PATH")
            self.assertFalse(cfg_can.is_legacy_fallback)
            self.assertEqual(cfg_can.resolved_path, (base / "sub" / "hist.db").resolve())

            # 3. Legacy MHI_AUTH_DB_PATH fallback
            cfg_leg = resolve_database_config(
                base_dir=base,
                environ={"MHI_AUTH_DB_PATH": "legacy/auth.db"},
            )
            self.assertEqual(cfg_leg.source, "MHI_AUTH_DB_PATH")
            self.assertTrue(cfg_leg.is_legacy_fallback)
            self.assertEqual(cfg_leg.resolved_path, (base / "legacy" / "auth.db").resolve())

            # 4. Matching canonical and legacy paths (forward vs backslash) -> succeeds
            cfg_match = resolve_database_config(
                base_dir=base,
                environ={
                    "MHI_DB_PATH": r"data\shared.db",
                    "MHI_AUTH_DB_PATH": "data/shared.db",
                },
            )
            self.assertEqual(cfg_match.source, "MHI_DB_PATH")
            self.assertEqual(cfg_match.resolved_path, (base / "data" / "shared.db").resolve())

            # 5. Conflicting canonical vs legacy paths -> fails closed
            with self.assertRaises(DatabaseConflictError):
                resolve_database_config(
                    base_dir=base,
                    environ={
                        "MHI_DB_PATH": "a.db",
                        "MHI_AUTH_DB_PATH": "b.db",
                    },
                )

            # 6. Empty or directory path rejected
            with self.assertRaises(DatabaseConfigError):
                normalize_db_path("   ")
            with self.assertRaises(DatabaseConfigError):
                normalize_db_path(base)

            # 7. Cross-platform separator normalization converts relative backslashes to POSIX
            #    while preserving Windows drive and UNC roots and POSIX absolute paths.
            from pathlib import PurePosixPath
            from src.storage.config import _normalize_path_separators

            self.assertEqual(PurePosixPath(_normalize_path_separators(r"sub\hist.db")), PurePosixPath("sub/hist.db"))
            self.assertEqual(PurePosixPath(_normalize_path_separators(r"data\shared.db")), PurePosixPath("data/shared.db"))
            self.assertEqual(_normalize_path_separators("/var/lib/mhi/app.db"), "/var/lib/mhi/app.db")
            self.assertEqual(_normalize_path_separators(r"C:\mhi\app.db"), r"C:\mhi\app.db")
            self.assertEqual(_normalize_path_separators(r"\\server\share\app.db"), r"\\server\share\app.db")

    def test_missing_db_fails_closed_and_conflicting_env_fails_in_dashboard(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            missing = base / "missing.db"
            info = inspect_database_file(missing)
            self.assertFalse(info.exists)
            self.assertFalse(info.integrity_ok)
            self.assertFalse(missing.exists())

            with patch.dict(
                os.environ,
                {"MHI_DB_PATH": str(base / "one.db"), "MHI_AUTH_DB_PATH": str(base / "two.db")},
            ):
                at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(any("conflicting database paths" in e.value.lower() for e in at.error))
                self.assertEqual(len(at.sidebar.selectbox), 0)

    def test_two_populated_databases_refuse_auto_merge_or_empty_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            db_a = base / "db_a.db"
            db_b = base / "db_b.db"
            missing_target = base / "new_target.db"

            _build_v2_db_with_data(db_a)
            _build_v2_db_with_data(db_b)

            # Missing resolved target while legacy DB has data -> refuse silent empty DB
            with self.assertRaises(DatabaseConflictError):
                check_database_compatibility(missing_target, candidate_other_paths=(db_a,))

            # Both db_a and db_b contain data -> refuse automatic merge
            with self.assertRaises(DatabaseConflictError):
                check_database_compatibility(db_a, candidate_other_paths=(db_b,))

    def test_v2_to_v3_migration_creates_verified_backup_and_preserves_all_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "v2_hist.db"
            _build_v2_db_with_data(db_path)

            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                self.assertIsNotNone(repo.last_migration_backup_path)
                bak_path = Path(repo.last_migration_backup_path)
                self.assertTrue(bak_path.exists())

                # Verify backup is intact and still at v2
                bak_info = inspect_database_file(bak_path)
                self.assertTrue(bak_info.integrity_ok)
                self.assertEqual(bak_info.schema_version, 2)

                # Verify active DB migrated to CURRENT_SCHEMA_VERSION and preserved auth, audit, telemetry, and approvals
                self.assertEqual(get_schema_version(repo._require_conn()), CURRENT_SCHEMA_VERSION)
                self.assertGreaterEqual(CURRENT_SCHEMA_VERSION, 4)

                users = repo._require_conn().execute("SELECT username, role FROM users").fetchall()
                self.assertEqual([(u["username"], u["role"]) for u in users], [("v2_admin", "administrator")])

                recs = repo.get_telemetry_records("motor", "Motor_01")
                self.assertEqual(len(recs), 1)
                self.assertEqual(recs[0].message_id, "msg-v2-1")

                toks = repo.get_approval_tokens("snap-v2")
                self.assertEqual(len(toks), 1)
                self.assertEqual(toks[0].approved_by_username, "v2_admin")

                # Audit immutability triggers still enforced after v3 migration
                with self.assertRaises(sqlite3.DatabaseError):
                    repo._require_conn().execute("UPDATE audit_events SET outcome = 'TAMPERED'")
                with self.assertRaises(sqlite3.DatabaseError):
                    repo._require_conn().execute("DELETE FROM audit_events")

                # v3 worker & adapter health roundtrip
                now_iso = datetime.now(timezone.utc).isoformat()
                repo.upsert_worker_status(
                    WorkerStatusRecord(
                        worker_name="default",
                        instance_id="inst-1",
                        pid=1234,
                        status="RUNNING",
                        started_at_utc=now_iso,
                        last_heartbeat_utc=now_iso,
                        heartbeat_interval_sec=5.0,
                        committed_count=1,
                    )
                )
                ws = repo.get_worker_status("default")
                self.assertIsNotNone(ws)
                self.assertEqual(ws.instance_id, "inst-1")
                self.assertEqual(ws.committed_count, 1)

                repo.upsert_adapter_health(
                    AdapterHealthRecord(
                        connection_id="mqtt_1",
                        worker_instance_id="inst-1",
                        protocol="mqtt",
                        endpoint_redacted="mqtt://127.0.0.1:1883",
                        connection_state="CONNECTED",
                        buffer_size=0,
                        buffer_capacity=500,
                    )
                )
                adps = repo.list_adapter_health()
                self.assertEqual(len(adps), 1)
                self.assertEqual(adps[0].connection_id, "mqtt_1")
            finally:
                repo.close()

            # Reopening existing v3 DB is idempotent and creates no extra migration backup
            repo2 = SQLiteTelemetryRepository(db_path)
            repo2.initialize()
            try:
                self.assertIsNone(repo2.last_migration_backup_path)
                self.assertEqual(get_schema_version(repo2._require_conn()), CURRENT_SCHEMA_VERSION)
            finally:
                repo2.close()

    def test_unexpected_schema_version_backup_failure_and_partial_migration_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. Unexpected schema version (> CURRENT_SCHEMA_VERSION)
            bad_ver_db = base / "future.db"
            _build_v2_db_with_data(bad_ver_db)
            conn = sqlite3.connect(str(bad_ver_db))
            conn.execute("INSERT INTO schema_migrations (version, applied_at_utc) VALUES (99, '2026-01-01T00:00:00+00:00')")
            conn.commit()
            conn.close()

            repo_bad = SQLiteTelemetryRepository(bad_ver_db)
            with self.assertRaises(StorageIntegrityError):
                repo_bad.initialize()

            # 2. Backup failure refuses migration and keeps DB at v2
            v2_db = base / "bak_fail.db"
            _build_v2_db_with_data(v2_db)
            repo_bf = SQLiteTelemetryRepository(v2_db)
            with patch.object(
                SQLiteTelemetryRepository,
                "_validate_sqlite_file_strict",
                side_effect=StorageIntegrityError("corrupt backup"),
            ):
                with self.assertRaises(StorageIntegrityError):
                    repo_bf.initialize()
            self.assertEqual(inspect_database_file(v2_db).schema_version, 2)

            # 3. Partial migration failure rolls back cleanly to v2
            v2_rb = base / "rb.db"
            _build_v2_db_with_data(v2_rb)
            repo_rb = SQLiteTelemetryRepository(v2_rb)
            with patch("src.storage.migrations._V3_DDL", ("INVALID SQL SYNTAX HERE",)):
                with self.assertRaises(StorageIntegrityError):
                    repo_rb.initialize()
            info_after = inspect_database_file(v2_rb)
            self.assertTrue(info_after.integrity_ok)
            self.assertEqual(info_after.schema_version, 2)


class TestStage3D1ARemediation(unittest.TestCase):
    def test_historian_enforces_canonical_db_and_blocks_arbitrary_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            # Create a decoy alternate DB that must NEVER be opened/queried
            decoy_db = base / "decoy.db"
            c_dec = sqlite3.connect(str(decoy_db))
            c_dec.execute("CREATE TABLE widgets (id INTEGER PRIMARY KEY)")
            c_dec.execute("INSERT INTO widgets VALUES (1)")
            c_dec.commit()
            c_dec.close()
            decoy_sha_before = hashlib.sha256(decoy_db.read_bytes()).hexdigest()

            # Viewer session can query canonical DB, cannot redirect to decoy_db
            at_view = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
            view_b = attach_test_auth(at_view, role="viewer")
            self.addCleanup(view_b.close)
            view_b.repo.save_telemetry_records([
                NormalizedTelemetryRecord(
                    asset_type="motor",
                    asset_id="Motor_01",
                    sensor_name="temperature",
                    sensor_value=62.5,
                    expected_unit="°C",
                    source_timestamp="2026-12-01T08:00:00+00:00",
                    received_timestamp="2026-12-01T08:00:01+00:00",
                    source_protocol="mqtt",
                    source_endpoint_id="mqtt://127.0.0.1:1883",
                    source_quality="Good",
                    message_id="canon-1",
                    is_valid=True,
                    is_stale=False,
                    is_trusted=True,
                    source_provenance=TelemetryProvenance.EXTERNAL_MQTT.value,
                    unit_verified=True,
                    source_timestamp_utc="2026-12-01T08:00:00+00:00",
                    timezone_status="aware_utc_normalized",
                    connection_id="c1",
                )
            ])
            at_view.run()
            at_view.sidebar.selectbox[1].set_value(ASSET_MODE_UNIFIED).run()

            # Attempt to inject an arbitrary path into session_state
            at_view.session_state["unified_historian_db_path"] = str(decoy_db)
            next(b for b in at_view.button if b.label == "Query Historian Page").click().run()
            self.assertFalse(at_view.exception)
            page = at_view.session_state["unified_hist_last_page"]
            self.assertEqual(len(page.records), 1)
            self.assertEqual(page.records[0].message_id, "canon-1")
            # Decoy DB was never touched or migrated
            self.assertEqual(hashlib.sha256(decoy_db.read_bytes()).hexdigest(), decoy_sha_before)

            # Direct service-boundary checks
            with self.assertRaises(AuthenticationError):
                query_canonical_historian_page(
                    TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                    auth_service=None,
                    session_secret=None,
                )
            with patch.dict(os.environ, {"MHI_DB_PATH": str(decoy_db)}):
                with self.assertRaises(DatabaseConflictError):
                    query_canonical_historian_page(
                        TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                        auth_service=view_b.auth,
                        session_secret=at_view.session_state["auth_session_secret"],
                    )

    def test_nonempty_version_zero_databases_fail_closed_without_modification(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            # 1. Genuinely empty newly created SQLite file initializes normally to v3
            fresh_db = base / "fresh.db"
            fresh_db.touch()
            repo_fresh = SQLiteTelemetryRepository(fresh_db)
            repo_fresh.initialize()
            try:
                self.assertEqual(get_schema_version(repo_fresh._require_conn()), CURRENT_SCHEMA_VERSION)
            finally:
                repo_fresh.close()

            # Helper to assert non-empty v0 DB fails closed with zero byte changes
            def _assert_v0_rejected_unchanged(name: str, setup_sql: list[str]) -> None:
                p = base / f"{name}.db"
                conn = sqlite3.connect(str(p))
                for stmt in setup_sql:
                    conn.execute(stmt)
                conn.commit()
                conn.close()
                before_bytes = p.read_bytes()

                with self.assertRaises(StorageIntegrityError):
                    check_database_compatibility(p)
                repo = SQLiteTelemetryRepository(p)
                with self.assertRaises(StorageIntegrityError):
                    repo.initialize()
                self.assertEqual(p.read_bytes(), before_bytes, f"{name} was modified despite fail-closed rejection")

            # 2. Unrelated application table, no schema_migrations
            _assert_v0_rejected_unchanged(
                "unrelated_table",
                ["CREATE TABLE widgets (id INTEGER PRIMARY KEY, label TEXT)", "INSERT INTO widgets VALUES (1, 'w1')"],
            )
            # 3. Telemetry-like table, no schema_migrations
            _assert_v0_rejected_unchanged(
                "telemetry_like",
                ["CREATE TABLE telemetry_records (id INTEGER PRIMARY KEY, asset_id TEXT)", "INSERT INTO telemetry_records VALUES (1, 'Motor_01')"],
            )
            # 4. Partial application schema, no schema_migrations
            _assert_v0_rejected_unchanged(
                "partial_schema",
                ["CREATE TABLE users (user_id TEXT PRIMARY KEY)", "CREATE TABLE telemetry_records (id INTEGER PRIMARY KEY)"],
            )
            # 5. Data present with an EMPTY schema_migrations table
            _assert_v0_rejected_unchanged(
                "empty_migrations_table",
                [
                    "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at_utc TEXT NOT NULL)",
                    "CREATE TABLE widgets (id INTEGER PRIMARY KEY)",
                    "INSERT INTO widgets VALUES (42)",
                ],
            )

            # 6. Recognized v1 DB creates verified pre-migration backup and upgrades to v3
            v1_db = base / "v1_ok.db"
            c1 = sqlite3.connect(str(v1_db))
            for stmt in _V1_DDL:
                c1.execute(stmt)
            c1.execute("INSERT INTO schema_migrations (version, applied_at_utc) VALUES (1, '2026-01-01T00:00:00+00:00')")
            c1.commit()
            c1.close()
            repo_v1 = SQLiteTelemetryRepository(v1_db)
            repo_v1.initialize()
            try:
                self.assertIsNotNone(repo_v1.last_migration_backup_path)
                self.assertTrue(Path(repo_v1.last_migration_backup_path).exists())
                self.assertEqual(get_schema_version(repo_v1._require_conn()), CURRENT_SCHEMA_VERSION)
            finally:
                repo_v1.close()


if __name__ == "__main__":
    unittest.main()
