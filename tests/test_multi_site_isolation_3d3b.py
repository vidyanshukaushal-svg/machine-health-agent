"""Stage 3D.3B: Multi-Site Isolation & SQLite Schema v4 Tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity.base import BaseTelemetryAdapter
from src.connectivity.config import ConnectionConfig
from src.connectivity.ingestion_worker import HeadlessIngestionWorker, IngestionWorkerConfig
from src.connectivity.models import (
    AnalysisApprovalToken,
    ConnectionState,
    ConnectionStatusSnapshot,
    NormalizedTelemetryRecord,
    TelemetryProvenance,
)
from src.connectivity.worker_lock import WorkerLockContentionError, WorkerProcessLock
from src.security import (
    AuditAction,
    AuditLogService,
    AuthService,
    AuthenticationError,
    AuthorizationError,
    Role,
    authorize_site_access,
    Permission,
)
from src.storage import (
    AnalysisResultRecord,
    CURRENT_SCHEMA_VERSION,
    HistoricalQueryService,
    RetentionPolicy,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
    StoragePersistenceError,
    TelemetryWindowQuery,
)
from src.storage.config import inspect_database_file
from src.storage.migrations import _V1_DDL, _V2_DDL, _V3_DDL, apply_migrations, get_schema_version
from src.telemetry_hub import UnifiedTelemetryHub
from src.unified_dashboard_view import query_canonical_historian_page, read_worker_health_snapshot


def _make_motor_records(ts_utc: str, endpoint: str = "mqtt://localhost:1883") -> list[NormalizedTelemetryRecord]:
    sensors = [
        ("temperature", 62.5, "C"),
        ("vibration", 2.1, "mm/s"),
        ("current", 12.4, "A"),
        ("voltage", 400.0, "V"),
        ("rpm", 1480.0, "RPM"),
    ]
    out: list[NormalizedTelemetryRecord] = []
    for name, val, unit in sensors:
        out.append(
            NormalizedTelemetryRecord(
                asset_type="motor",
                asset_id="Motor_01",
                sensor_name=name,
                sensor_value=val,
                expected_unit=unit,
                raw_unit=unit,
                source_timestamp=ts_utc,
                received_timestamp=ts_utc,
                source_protocol="mqtt",
                source_endpoint_id=endpoint,
                source_quality="Good",
                message_id=f"msg-{name}-{ts_utc}",
                is_valid=True,
                is_stale=False,
                is_trusted=True,
                source_provenance=TelemetryProvenance.SIMULATED_MQTT.value,
                is_simulated=True,
                unit_verified=True,
                source_timestamp_utc=ts_utc,
                timezone_status="aware_utc_normalized",
                connection_id="mqtt_sim",
            )
        )
    return out


class _StubSiteAdapter(BaseTelemetryAdapter):
    def __init__(self, cid: str, records: list[NormalizedTelemetryRecord]) -> None:
        cfg = ConnectionConfig(
            connection_id=cid,
            protocol="mqtt",
            endpoint="mqtt://127.0.0.1:1883",
            tls_enabled=False,
            simulation_mode=True,
        )
        super().__init__(cfg)
        self._records = list(records)
        self._connected = False

    def connect(self) -> bool:
        self._connected = True
        self._state = ConnectionState.CONNECTED
        return True

    def disconnect(self) -> None:
        self._connected = False
        self._state = ConnectionState.DISCONNECTED

    def read_telemetry(self) -> list[NormalizedTelemetryRecord]:
        batch = list(self._records)
        self._records.clear()
        return batch

    def get_last_error(self) -> str | None:
        return None

    def get_status(self) -> ConnectionStatusSnapshot:
        return ConnectionStatusSnapshot(
            connection_id=self.config.connection_id,
            protocol="mqtt",
            endpoint_id=self.config.endpoint,
            state=ConnectionState.CONNECTED if self._connected else ConnectionState.DISCONNECTED,
            last_successful_communication=None,
            last_error=None,
            reconnection_count=0,
        )


def _create_populated_v3_db(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("BEGIN IMMEDIATE")
    now_iso = "2026-12-24T00:00:00+00:00"
    for stmt in _V1_DDL:
        conn.execute(stmt)
    conn.execute("INSERT INTO schema_migrations (version, applied_at_utc) VALUES (1, ?)", (now_iso,))
    for stmt in _V2_DDL:
        conn.execute(stmt)
    conn.execute("INSERT INTO schema_migrations (version, applied_at_utc) VALUES (2, ?)", (now_iso,))
    for stmt in _V3_DDL:
        conn.execute(stmt)
    conn.execute("INSERT INTO schema_migrations (version, applied_at_utc) VALUES (3, ?)", (now_iso,))

    # Seed v3 user, session, telemetry, duplicate, snapshot, token, result, worker, adapter, audit
    conn.execute(
        """
        INSERT INTO users (user_id, username, password_hash, role, is_active, created_at_utc, updated_at_utc)
        VALUES ('u-v3', 'legacy_admin', 'scrypt$salt$hash', 'administrator', 1, ?, ?)
        """,
        (now_iso, now_iso),
    )
    conn.execute(
        """
        INSERT INTO auth_sessions (session_id, token_hash, user_id, issued_at_utc, expires_at_utc, last_seen_utc)
        VALUES ('s-v3', 'th-v3', 'u-v3', ?, '2026-12-25T00:00:00+00:00', ?)
        """,
        (now_iso, now_iso),
    )
    conn.execute(
        """
        INSERT INTO telemetry_records (
            scoped_dedup_key, asset_type, asset_id, sensor_name, sensor_value, expected_unit,
            raw_unit, source_timestamp, received_timestamp, source_timestamp_utc, timezone_status,
            source_protocol, source_endpoint_id, connection_id, source_quality, message_id,
            source_provenance, is_simulated, unit_verified, is_valid, is_stale, is_trusted,
            validation_issues_json, metadata_json, created_at_utc
        ) VALUES ('dk-v3', 'motor', 'Motor_01', 'temperature', 60.0, 'C', 'C', ?, ?, ?, 'EXPLICIT_UTC',
                  'mqtt', 'mqtt://127.0.0.1:1883', 'mqtt_sim', 'GOOD', 'm-v3', 'simulated_mqtt', 1, 1, 1, 0, 1,
                  '[]', '[]', ?)
        """,
        (now_iso, now_iso, now_iso, now_iso),
    )
    conn.execute(
        """
        INSERT INTO duplicate_arrivals (
            telemetry_record_id, scoped_dedup_key, source_identity, message_id,
            source_timestamp, received_timestamp, recorded_at_utc
        ) VALUES (1, 'dk-v3', 'mqtt|mqtt://127.0.0.1:1883', 'm-v3', ?, ?, ?)
        """,
        (now_iso, now_iso, now_iso),
    )
    conn.execute(
        """
        INSERT INTO analysis_snapshots (
            snapshot_hash, asset_type, asset_id, alignment_config_json, source_policies_json,
            trust_report_json, ready_for_approval, blocking_reasons_json, created_at_utc
        ) VALUES ('snap-v3', 'motor', 'Motor_01', '{}', '[]', '{}', 1, '[]', ?)
        """,
        (now_iso,),
    )
    conn.execute("INSERT INTO snapshot_telemetry_links (snapshot_hash, telemetry_record_id) VALUES ('snap-v3', 1)")
    conn.execute(
        """
        INSERT INTO approval_tokens (
            snapshot_hash, asset_type, asset_id, approved_at_utc, alignment_algo_version,
            units_confirmed, approved_by_user_id, approved_by_username, approved_role
        ) VALUES ('snap-v3', 'motor', 'Motor_01', ?, '2H.v1', 1, 'u-v3', 'legacy_admin', 'administrator')
        """,
        (now_iso,),
    )
    conn.execute(
        """
        INSERT INTO analysis_results (
            snapshot_hash, approval_token_id, asset_type, asset_id, overall_status,
            maintenance_urgency, maintenance_decision_trust, result_payload_json, created_at_utc,
            executed_by_user_id, executed_by_username, executed_role
        ) VALUES ('snap-v3', 1, 'motor', 'Motor_01', 'HEALTHY', 'MONITOR', 'TRUSTED', '{}', ?,
                  'u-v3', 'legacy_admin', 'administrator')
        """,
        (now_iso,),
    )
    conn.execute(
        """
        INSERT INTO ingestion_worker_state (
            worker_name, instance_id, pid, status, started_at_utc, last_heartbeat_utc,
            heartbeat_interval_sec, staging_queue_size, staging_queue_capacity, queue_utilization_pct,
            received_count, staged_count, committed_count, duplicate_count, rejected_count,
            failed_count, recovered_count, updated_at_utc
        ) VALUES ('default', 'inst-v3', 1234, 'STOPPED', ?, ?, 5.0, 0, 100, 0.0, 1, 0, 1, 0, 0, 0, 0, ?)
        """,
        (now_iso, now_iso, now_iso),
    )
    conn.execute(
        """
        INSERT INTO adapter_health_state (
            connection_id, worker_instance_id, protocol, endpoint_redacted, connection_state,
            reconnect_attempts, buffer_size, buffer_capacity, dropped_count, duplicate_count, updated_at_utc
        ) VALUES ('mqtt_sim', 'inst-v3', 'mqtt', 'mqtt://127.0.0.1:1883', 'DISCONNECTED', 0, 0, 100, 0, 0, ?)
        """,
        (now_iso,),
    )
    conn.execute(
        """
        INSERT INTO audit_events (
            event_id, occurred_at_utc, actor_user_id, actor_username, actor_role,
            action, resource_type, resource_id, outcome, metadata_json
        ) VALUES ('ev-v3', ?, 'u-v3', 'legacy_admin', 'administrator', 'USER_CREATED', 'user', 'u-v3', 'SUCCESS', '{}')
        """,
        (now_iso,),
    )
    conn.commit()
    conn.close()


class TestStage3D3BMultiSiteIsolation(unittest.TestCase):
    def test_v3_to_v4_migration_preserves_data_grants_default_only_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "v3_hist.db"
            _create_populated_v3_db(db_path)

            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                self.assertEqual(CURRENT_SCHEMA_VERSION, 5)
                self.assertIsNotNone(repo.last_migration_backup_path)
                bak_info = inspect_database_file(Path(repo.last_migration_backup_path))
                self.assertTrue(bak_info.integrity_ok)
                self.assertEqual(bak_info.schema_version, 3)

                conn = repo._require_conn()
                self.assertEqual(get_schema_version(conn), CURRENT_SCHEMA_VERSION)
                self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])

                # Default site seeded and user assigned default-only
                sites = repo.list_sites()
                self.assertEqual([s["site_id"] for s in sites], ["default"])
                self.assertTrue(repo.user_has_site_access("u-v3", "default"))

                # All records assigned to 'default'
                recs = repo.get_telemetry_records("motor", "Motor_01", site_id="default")
                self.assertEqual(len(recs), 1)
                self.assertEqual(recs[0].message_id, "m-v3")
                self.assertEqual(len(repo.get_duplicate_arrivals("motor", "Motor_01", site_id="default")), 1)
                self.assertIsNotNone(repo.get_snapshot_metadata("snap-v3", site_id="default"))
                self.assertEqual(len(repo.get_approval_tokens("snap-v3", site_id="default")), 1)
                self.assertEqual(len(repo.get_analysis_results("snap-v3", site_id="default")), 1)
                self.assertIsNotNone(repo.get_worker_status("default", site_id="default"))
                self.assertEqual(len(repo.list_adapter_health(site_id="default")), 1)

                # Audit records preserved and append-only triggers intact
                audits = repo.query_audit_events(limit=20)
                self.assertEqual(len(audits), 1)
                self.assertIsNone(audits[0]["site_id"])
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute("UPDATE audit_events SET outcome = 'TAMPERED'")
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute("DELETE FROM audit_events")

                # Repeated migration is idempotent
                self.assertEqual(apply_migrations(conn), CURRENT_SCHEMA_VERSION)
            finally:
                repo.close()

    def test_interrupted_v3_to_v4_migration_rolls_back_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "v3_fail.db"
            _create_populated_v3_db(db_path)

            conn = sqlite3.connect(str(db_path), isolation_level=None)
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                with patch(
                    "src.storage.migrations._V4_DDL",
                    ("CREATE TABLE IF NOT EXISTS sites (site_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, is_active INTEGER NOT NULL, created_at_utc TEXT NOT NULL)", "INVALID SQL STATEMENT"),
                ):
                    with self.assertRaises(sqlite3.OperationalError):
                        apply_migrations(conn)

                self.assertEqual(get_schema_version(conn), 3)
                # Verify sites table was rolled back
                tbl = conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='sites'").fetchone()
                self.assertIsNone(tbl)
            finally:
                conn.close()

    def test_cross_site_isolation_telemetry_worker_snapshot_and_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "multisite.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                t0 = datetime.now(timezone.utc)
                auth = AuthService(repo)
                auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234", now_utc=t0)
                sec_adm = auth.login("root_admin", "AdminStrong!1234", now_utc=t0).session_secret

                # Create Site A and Site B; existing admin does NOT get auto-access until granted
                auth.create_site("site_a", "Plant A", actor_session_secret=sec_adm, now_utc=t0)
                auth.create_site("site_b", "Plant B", actor_session_secret=sec_adm, now_utc=t0)
                self.assertEqual([s.site_id for s in auth.list_authorized_sites(actor_session_secret=sec_adm, now_utc=t0)], ["default"])

                u_a = auth.create_user("op_a", "StrongPass!1234", Role.OPERATOR, actor_session_secret=sec_adm, now_utc=t0)
                u_b = auth.create_user("op_b", "StrongPass!1234", Role.OPERATOR, actor_session_secret=sec_adm, now_utc=t0)
                auth.grant_site_access(u_a.user_id, "site_a", actor_session_secret=sec_adm, now_utc=t0)
                auth.grant_site_access(u_b.user_id, "site_b", actor_session_secret=sec_adm, now_utc=t0)

                sec_a = auth.login("op_a", "StrongPass!1234", now_utc=t0).session_secret
                sec_b = auth.login("op_b", "StrongPass!1234", now_utc=t0).session_secret

                # Same dedup keys can exist in Site A and Site B independently
                recs = _make_motor_records((t0 - timedelta(seconds=10)).isoformat())
                res_a = repo.save_telemetry_records(recs, site_id="site_a")
                res_b = repo.save_telemetry_records(recs, site_id="site_b")
                self.assertEqual(res_a["inserted"], 5)
                self.assertEqual(res_b["inserted"], 5)

                # Site A user can query Site A, but NOT Site B
                qs = HistoricalQueryService(repo)
                page_a = qs.query_history(
                    TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", site_id="site_a"),
                    auth_service=auth,
                    session_secret=sec_a,
                )
                self.assertEqual(len(page_a.records), 5)

                with self.assertRaises(AuthorizationError):
                    qs.query_history(
                        TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", site_id="site_b"),
                        auth_service=auth,
                        session_secret=sec_a,
                    )

                with self.assertRaises(AuthorizationError):
                    query_canonical_historian_page(
                        TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", site_id="site_b"),
                        auth_service=auth,
                        session_secret=sec_a,
                    )

                with self.assertRaises(AuthorizationError):
                    read_worker_health_snapshot(auth_service=auth, session_secret=sec_a, site_id="site_b")

                # Denied cross-site attempt produced PERMISSION_DENIED audit event
                denied = AuditLogService(repo).query_events(action=AuditAction.PERMISSION_DENIED, site_id="site_b")
                self.assertGreaterEqual(len(denied), 1)

                # Snapshot hashing & approval isolation
                hub_a = UnifiedTelemetryHub(site_id="site_a")
                hub_b = UnifiedTelemetryHub(site_id="site_b")
                hub_a.ingest_records(recs)
                hub_b.ingest_records(recs)
                snap_a = hub_a.prepare_analysis_snapshot("motor", "Motor_01")
                snap_b = hub_b.prepare_analysis_snapshot("motor", "Motor_01")
                self.assertNotEqual(snap_a.snapshot_hash, snap_b.snapshot_hash)

                # Site A user cannot approve Site B snapshot
                with self.assertRaises(AuthorizationError):
                    hub_b.approve_snapshot(snap_b, auth_service=auth, session_secret=sec_a)

                # Site A token cannot authorize Site B analysis
                tok_a = hub_a.approve_snapshot(snap_a, auth_service=auth, session_secret=sec_a, approved_at=t0)
                self.assertEqual(tok_a.site_id, "site_a")
                with self.assertRaises(ValueError):
                    hub_b.run_approved_analysis("motor", "Motor_01", approval_token=tok_a, auth_service=auth, session_secret=sec_b)

                # Persisted cross-site token/result binding rejected at repository layer too
                repo.save_prepared_snapshot(snap_a)
                repo.save_prepared_snapshot(snap_b)
                bad_tok = AnalysisApprovalToken(
                    asset_type="motor",
                    asset_id="Motor_01",
                    snapshot_hash=snap_b.snapshot_hash,
                    approved_at_utc=t0.isoformat(),
                    units_confirmed=True,
                    site_id="site_a",
                )
                with self.assertRaises(StoragePersistenceError):
                    repo.save_approval_token(bad_tok)

                # Revoking site access immediately blocks user
                auth.revoke_site_access(u_a.user_id, "site_a", actor_session_secret=sec_adm, now_utc=t0)
                with self.assertRaises(AuthorizationError):
                    authorize_site_access(auth, sec_a, "site_a", Permission.VIEW_HISTORIAN, now_utc=t0)
            finally:
                repo.close()

    def test_ingestion_worker_site_isolation_and_lock_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "worker_sites.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            t0 = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
            auth = AuthService(repo)
            auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234", now_utc=t0)
            sec_adm = auth.login("root_admin", "AdminStrong!1234", now_utc=t0).session_secret
            auth.create_site("site_a", "Plant A", actor_session_secret=sec_adm, now_utc=t0)
            auth.create_site("site_b", "Plant B", actor_session_secret=sec_adm, now_utc=t0)
            repo.close()

            # Independent site locks do not collide, while same-site locks collide
            lock_a1 = WorkerProcessLock(db_path, site_id="site_a")
            lock_b1 = WorkerProcessLock(db_path, site_id="site_b")
            lock_a2 = WorkerProcessLock(db_path, site_id="site_a")
            lock_a1.acquire()
            lock_b1.acquire()
            with self.assertRaises(WorkerLockContentionError):
                lock_a2.acquire()
            lock_b1.release()
            lock_a1.release()

            # Unconfigured / nonexistent site fails closed
            bad_worker = HeadlessIngestionWorker(
                site_id="unknown_site",
                explicit_db_path=db_path,
                config=IngestionWorkerConfig(polling_interval_sec=0.05, flush_interval_sec=0.05, heartbeat_interval_sec=0.2),
            )
            with self.assertRaises(StorageIntegrityError):
                bad_worker.start()

            # Adapter metadata claiming site_b cannot override worker's configured site_a
            raw_rec = _make_motor_records((datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat())[0]
            spoofed_rec = NormalizedTelemetryRecord(
                **{**raw_rec.__dict__, "metadata": (("site_id", "site_b"),)}
            )
            adp = _StubSiteAdapter("mqtt_site_a", [spoofed_rec])
            worker_a = HeadlessIngestionWorker(
                site_id="site_a",
                explicit_db_path=db_path,
                adapters=[adp],
                config=IngestionWorkerConfig(polling_interval_sec=0.05, flush_interval_sec=0.05, heartbeat_interval_sec=0.2),
            )
            worker_a.start(start_heartbeat_thread=False)
            try:
                worker_a.poll_adapters_once()
                worker_a.flush_batch_once()
            finally:
                worker_a.stop()

            verify_repo = SQLiteTelemetryRepository(db_path)
            verify_repo.initialize()
            try:
                self.assertEqual(len(verify_repo.get_telemetry_records("motor", "Motor_01", site_id="site_a")), 1)
                self.assertEqual(len(verify_repo.get_telemetry_records("motor", "Motor_01", site_id="site_b")), 0)
                ws_a = verify_repo.get_worker_status("default", site_id="site_a")
                ws_b = verify_repo.get_worker_status("default", site_id="site_b")
                self.assertIsNotNone(ws_a)
                self.assertIsNone(ws_b)
                self.assertEqual(len(verify_repo.list_adapter_health(site_id="site_a")), 1)
                self.assertEqual(len(verify_repo.list_adapter_health(site_id="site_b")), 0)
            finally:
                verify_repo.close()

    def test_unscoped_getters_blocked_and_site_scoped_retrieval_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "getters.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                t0 = datetime.now(timezone.utc)
                auth = AuthService(repo)
                auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234", now_utc=t0)
                sec_adm = auth.login("root_admin", "AdminStrong!1234", now_utc=t0).session_secret
                auth.create_site("site_a", "Plant A", actor_session_secret=sec_adm, now_utc=t0)
                auth.create_site("site_b", "Plant B", actor_session_secret=sec_adm, now_utc=t0)
                u_b = auth.create_user("op_b", "StrongPass!1234", Role.OPERATOR, actor_session_secret=sec_adm, now_utc=t0)
                auth.grant_site_access(u_b.user_id, "site_b", actor_session_secret=sec_adm, now_utc=t0)
                sec_b = auth.login("op_b", "StrongPass!1234", now_utc=t0).session_secret

                recs = _make_motor_records((t0 - timedelta(seconds=10)).isoformat())
                repo.save_telemetry_records(recs, site_id="site_b")
                hub_b = UnifiedTelemetryHub(site_id="site_b")
                hub_b.ingest_records(recs)
                snap_b = hub_b.prepare_analysis_snapshot("motor", "Motor_01")
                repo.save_prepared_snapshot(snap_b)
                tok_b = hub_b.approve_snapshot(snap_b, auth_service=auth, session_secret=sec_b, approved_at=t0)
                tok_b_id = repo.save_approval_token(tok_b)
                repo.save_analysis_result(
                    AnalysisResultRecord(
                        snapshot_hash=snap_b.snapshot_hash,
                        approval_token_id=tok_b_id,
                        asset_type="motor",
                        asset_id="Motor_01",
                        overall_status="HEALTHY",
                        maintenance_urgency="MONITOR",
                        maintenance_decision_trust="TRUSTED",
                        result_payload_json="{}",
                        site_id="site_b",
                    )
                )

                # Site B retrieval works when site_id="site_b"
                self.assertIsNotNone(repo.get_snapshot_metadata(snap_b.snapshot_hash, site_id="site_b"))
                self.assertEqual(len(repo.get_snapshot_telemetry_records(snap_b.snapshot_hash, site_id="site_b")), 3)
                self.assertEqual(len(repo.get_approval_tokens(snap_b.snapshot_hash, site_id="site_b")), 1)
                self.assertEqual(len(repo.get_analysis_results(snap_b.snapshot_hash, site_id="site_b")), 1)

                # Site A (or omitted site_id defaulting to 'default') CANNOT retrieve Site B records
                for wrong_site in ("site_a", "default"):
                    self.assertIsNone(repo.get_snapshot_metadata(snap_b.snapshot_hash, site_id=wrong_site))
                    self.assertEqual(repo.get_snapshot_telemetry_records(snap_b.snapshot_hash, site_id=wrong_site), [])
                    self.assertEqual(repo.get_approval_tokens(snap_b.snapshot_hash, site_id=wrong_site), [])
                    self.assertEqual(repo.get_analysis_results(snap_b.snapshot_hash, site_id=wrong_site), [])
                self.assertIsNone(repo.get_snapshot_metadata(snap_b.snapshot_hash))
                self.assertEqual(repo.get_snapshot_telemetry_records(snap_b.snapshot_hash), [])
                self.assertEqual(repo.get_approval_tokens(snap_b.snapshot_hash), [])
                self.assertEqual(repo.get_analysis_results(snap_b.snapshot_hash), [])

                # None / invalid site_id rejected
                for bad_site in (None, "../evil", ""):
                    with self.assertRaises(ValueError):
                        repo.get_snapshot_metadata(snap_b.snapshot_hash, site_id=bad_site)  # type: ignore[arg-type]
                    with self.assertRaises(ValueError):
                        repo.get_snapshot_telemetry_records(snap_b.snapshot_hash, site_id=bad_site)  # type: ignore[arg-type]
                    with self.assertRaises(ValueError):
                        repo.get_approval_tokens(snap_b.snapshot_hash, site_id=bad_site)  # type: ignore[arg-type]
                    with self.assertRaises(ValueError):
                        repo.get_analysis_results(snap_b.snapshot_hash, site_id=bad_site)  # type: ignore[arg-type]
            finally:
                repo.close()

    def test_historian_direct_calls_fail_closed_without_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "hist_auth.db")
            repo.initialize()
            try:
                qs = HistoricalQueryService(repo)
                q = TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", site_id="default")
                with self.assertRaises(AuthenticationError):
                    qs.query_history(q)
                with self.assertRaises(AuthenticationError):
                    qs.load_window_into_hub(UnifiedTelemetryHub(site_id="default"), q)

                # Explicit trusted internal path remains available and bounded
                page = qs.query_history_internal_trusted(q)
                self.assertEqual(page.records, ())
            finally:
                repo.close()

    def test_worker_lock_site_id_validation_and_subprocess_contention(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "subproc_lock.db"
            for bad in ("", "   ", "../evil", "a/b", "a\\b", ".hidden", "site a", "site*"):
                with self.assertRaises(ValueError):
                    WorkerProcessLock(db_path, site_id=bad)

            default_lock = WorkerProcessLock(db_path, site_id="default")
            self.assertEqual(default_lock.lock_path.name, "subproc_lock.db.worker.lock")

            code = (
                "import sys, time\n"
                "from pathlib import Path\n"
                "from src.connectivity.worker_lock import WorkerProcessLock, WorkerLockContentionError\n"
                "db_p, sid, hold = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])\n"
                "lk = WorkerProcessLock(db_p, site_id=sid)\n"
                "try:\n"
                "    lk.acquire()\n"
                "except WorkerLockContentionError:\n"
                "    sys.exit(2)\n"
                "print('ACQUIRED', flush=True)\n"
                "time.sleep(hold)\n"
                "lk.release()\n"
            )
            p1 = subprocess.Popen(
                [sys.executable, "-c", code, str(db_path), "site_a", "3.0"],
                stdout=subprocess.PIPE,
                text=True,
                cwd=str(PROJECT_ROOT),
            )
            try:
                assert p1.stdout is not None
                self.assertEqual(p1.stdout.readline().strip(), "ACQUIRED")
                p_same = subprocess.run(
                    [sys.executable, "-c", code, str(db_path), "site_a", "0.1"],
                    capture_output=True,
                    text=True,
                    cwd=str(PROJECT_ROOT),
                )
                self.assertEqual(p_same.returncode, 2)
                p_diff = subprocess.run(
                    [sys.executable, "-c", code, str(db_path), "site_b", "0.1"],
                    capture_output=True,
                    text=True,
                    cwd=str(PROJECT_ROOT),
                )
                self.assertEqual(p_diff.returncode, 0)
            finally:
                p1.wait(timeout=10)

            # After process exit, lock can be acquired again
            lk_after = WorkerProcessLock(db_path, site_id="site_a")
            lk_after.acquire()
            lk_after.release()

    def test_inactive_site_rejects_auth_and_worker_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "inactive_site.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                t0 = datetime.now(timezone.utc)
                auth = AuthService(repo)
                auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234", now_utc=t0)
                sec_adm = auth.login("root_admin", "AdminStrong!1234", now_utc=t0).session_secret
                auth.create_site("site_off", "Decommissioned Plant", actor_session_secret=sec_adm, now_utc=t0)
                auth.grant_site_access(
                    auth.login("root_admin", "AdminStrong!1234", now_utc=t0).auth_context.user_id,
                    "site_off",
                    actor_session_secret=sec_adm,
                    now_utc=t0,
                )
                # Active site works
                ctx, norm = authorize_site_access(auth, sec_adm, "site_off", Permission.VIEW_HISTORIAN, now_utc=t0)
                self.assertEqual(norm, "site_off")

                # Deactivate site_off
                conn = repo._require_conn()
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("UPDATE sites SET is_active = 0 WHERE site_id = 'site_off'")
                conn.commit()

                with self.assertRaises(AuthorizationError):
                    authorize_site_access(auth, sec_adm, "site_off", Permission.VIEW_HISTORIAN, now_utc=t0)
            finally:
                repo.close()

            bad_worker = HeadlessIngestionWorker(site_id="site_off", explicit_db_path=db_path)
            with self.assertRaises(StorageIntegrityError):
                bad_worker.start(start_heartbeat_thread=False)

    def test_dashboard_site_switching_clears_stale_state_and_hides_unauthorized_sites(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ui_sites.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                t0 = datetime.now(timezone.utc)
                auth = AuthService(repo)
                auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234", now_utc=t0)
                sec_adm = auth.login("root_admin", "AdminStrong!1234", now_utc=t0).session_secret
                auth.create_site("site_a", "Plant A", actor_session_secret=sec_adm, now_utc=t0)
                auth.create_site("site_b", "Plant B", actor_session_secret=sec_adm, now_utc=t0)
                u_a = auth.create_user("op_a", "StrongPass!1234", Role.OPERATOR, actor_session_secret=sec_adm, now_utc=t0)
                auth.grant_site_access(u_a.user_id, "site_a", actor_session_secret=sec_adm, now_utc=t0)
                sec_a = auth.login("op_a", "StrongPass!1234", now_utc=t0).session_secret

                def _app():
                    import streamlit as st
                    from src.unified_dashboard_view import render_unified_telemetry_section

                    render_unified_telemetry_section()

                at = AppTest.from_function(_app)
                at.session_state["auth_service"] = auth
                at.session_state["auth_session_secret"] = sec_a
                at.session_state["unified_active_site_id"] = "default"
                at.session_state["unified_prepared_snapshot"] = "stale_snap"
                at.session_state["unified_approval_token"] = "stale_tok"
                at.session_state["unified_analysis_result"] = {"stale": True}
                at.run(timeout=30)

                site_sel = next(sb for sb in at.selectbox if sb.key == "unified_site_selector")
                self.assertEqual(
                    list(site_sel.options),
                    ["default — Default Factory Site", "site_a — Plant A"],
                )
                self.assertFalse(any("site_b" in opt for opt in site_sel.options))

                # Switch from default -> site_a: stale snapshot/approval/analysis must be cleared
                site_sel.set_value("site_a").run(timeout=30)
                self.assertEqual(at.session_state["unified_active_site_id"], "site_a")
                self.assertNotIn("unified_prepared_snapshot", at.session_state)
                self.assertNotIn("unified_approval_token", at.session_state)
                self.assertNotIn("unified_analysis_result", at.session_state)
            finally:
                repo.close()

    def test_retention_pruning_requires_admin_and_preserves_multi_site_audits(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ret_sites.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                t0 = datetime.now(timezone.utc)
                auth = AuthService(repo)
                auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234", now_utc=t0)
                sec_adm = auth.login("root_admin", "AdminStrong!1234", now_utc=t0).session_secret
                u_op = auth.create_user("op_ret", "StrongPass!1234", Role.OPERATOR, actor_session_secret=sec_adm, now_utc=t0)
                sec_op = auth.login("op_ret", "StrongPass!1234", now_utc=t0).session_secret

                auth.create_site("site_a", "Plant A", actor_session_secret=sec_adm, now_utc=t0)
                old_ts = (t0 - timedelta(days=30)).isoformat()
                recs = _make_motor_records(old_ts)
                repo.save_telemetry_records(recs, site_id="default")
                repo.save_telemetry_records(recs, site_id="site_a")

                policy = RetentionPolicy(max_age_days=7, archive_before_delete=True, archive_path=Path(tmp) / "arch.json")
                with self.assertRaises(AuthorizationError):
                    repo.execute_retention_pruning(
                        policy, dry_run=False, approved_by_operator=True, now_utc=t0, auth_service=auth, session_secret=sec_op
                    )
                with self.assertRaises(AuthenticationError):
                    repo.execute_retention_pruning(policy, dry_run=False, approved_by_operator=True, now_utc=t0)

                report = repo.execute_retention_pruning(
                    policy, dry_run=False, approved_by_operator=True, now_utc=t0, auth_service=auth, session_secret=sec_adm
                )
                self.assertEqual(report.deleted_telemetry_count, 10)
                self.assertEqual(len(repo.get_telemetry_records("motor", "Motor_01", site_id="default")), 0)
                self.assertEqual(len(repo.get_telemetry_records("motor", "Motor_01", site_id="site_a")), 0)
                # Audit events preserved and RETENTION_EXECUTED recorded
                ret_events = AuditLogService(repo).query_events(action=AuditAction.RETENTION_EXECUTED)
                self.assertEqual(len(ret_events), 1)
                with self.assertRaises(sqlite3.DatabaseError):
                    repo._require_conn().execute("DELETE FROM audit_events")
            finally:
                repo.close()


if __name__ == "__main__":
    unittest.main()
