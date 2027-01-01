"""Stage 3D.3C.7B: Runtime PostgreSQL Dashboard Cutover & App Integration Tests."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

try:
    import psycopg
except ImportError:
    psycopg = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity.models import NormalizedTelemetryRecord, TelemetryProvenance
from src.security import AuthService, AuthenticationError, AuthorizationError, Role
from src.storage import (
    AdapterHealthRecord,
    DatabaseConflictError,
    PostgresTelemetryRepository,
    SQLiteTelemetryRepository,
    TelemetryPageResult,
    TelemetryWindowQuery,
    WorkerStatusRecord,
)
from src.unified_dashboard_view import (
    _resolve_canonical_repo_for_read,
    query_canonical_historian_page,
    read_worker_health_snapshot,
)

_PG_TEST_DSN = os.environ.get("MHI_TEST_PG_DSN", "").strip()


class _FakePgRepo(PostgresTelemetryRepository):
    """Lightweight PostgresTelemetryRepository subclass for local unit tests without libpq."""

    def __init__(self) -> None:
        super().__init__(dsn="postgresql://u:pw@127.0.0.1:59999/mhi")
        self.close_calls = 0
        self.worker_queries = 0
        self.adapter_queries = 0

    def close(self) -> None:
        self.close_calls += 1

    def get_worker_status(self, worker_name: str = "default", *, site_id: str = "default"):
        self.worker_queries += 1
        return None

    def list_adapter_health(self, *, site_id: str = "default"):
        self.adapter_queries += 1
        return []


class _ArbitraryNonSqliteRepo:
    """Non-SQLite, non-PostgresTelemetryRepository stub that must NOT be reused as PG."""

    def __init__(self) -> None:
        self.close_calls = 0

    def close(self) -> None:
        self.close_calls += 1


class _StubAuthService:
    def __init__(self, repo: object) -> None:
        self._repo = repo


class TestPostgresDashboardCutoverUnit(unittest.TestCase):
    def test_postgres_reuses_existing_pg_repo_without_sqlite_checks_or_closing(self):
        pg_repo = _FakePgRepo()
        auth_svc = _StubAuthService(pg_repo)

        with (
            mock.patch.dict(os.environ, {"MHI_DB_BACKEND": "postgres"}, clear=False),
            mock.patch("src.unified_dashboard_view.create_repository") as mock_create,
            mock.patch("src.unified_dashboard_view.resolve_database_config") as mock_sq_cfg,
            mock.patch("src.unified_dashboard_view.check_database_compatibility") as mock_sq_compat,
        ):
            resolved, should_close = _resolve_canonical_repo_for_read(auth_svc)
            self.assertIs(resolved, pg_repo)
            self.assertFalse(should_close)
            mock_create.assert_not_called()
            mock_sq_cfg.assert_not_called()
            mock_sq_compat.assert_not_called()

            # Exercise both dashboard read entrypoints using the shared resolver
            with (
                mock.patch("src.unified_dashboard_view.AuditLogService"),
                mock.patch(
                    "src.unified_dashboard_view.authorize_site_access",
                    return_value=(mock.Mock(role=Role.OPERATOR), "default"),
                ),
                mock.patch("src.unified_dashboard_view.HistoricalQueryService") as mock_hqs,
            ):
                mock_hqs.return_value.query_history.return_value = TelemetryPageResult(
                    records=(),
                    next_cursor=None,
                    has_more=False,
                    page_size=50,
                )
                page = query_canonical_historian_page(
                    TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                    auth_service=auth_svc,
                    session_secret="sec-1",
                )
                self.assertEqual(len(page.records), 0)
                mock_hqs.assert_called_once_with(pg_repo)

                snap = read_worker_health_snapshot(
                    auth_service=auth_svc,
                    session_secret="sec-1",
                )
                self.assertIsNone(snap["worker"])
                self.assertEqual(snap["adapters"], [])
                self.assertEqual(pg_repo.worker_queries, 1)
                self.assertEqual(pg_repo.adapter_queries, 1)

            mock_create.assert_not_called()
            mock_sq_cfg.assert_not_called()
            mock_sq_compat.assert_not_called()
            self.assertEqual(pg_repo.close_calls, 0)

    def test_postgres_creates_single_fallback_and_closes_on_success_and_error(self):
        # An arbitrary non-SQLite object must NOT be reused as a PostgresTelemetryRepository
        auth_svc = _StubAuthService(_ArbitraryNonSqliteRepo())
        fallback_repo = _FakePgRepo()

        with (
            mock.patch.dict(os.environ, {"MHI_DB_BACKEND": "postgres"}, clear=False),
            mock.patch("src.unified_dashboard_view.create_repository", return_value=fallback_repo) as mock_create,
            mock.patch("src.unified_dashboard_view.resolve_database_config") as mock_sq_cfg,
            mock.patch("src.unified_dashboard_view.check_database_compatibility") as mock_sq_compat,
            mock.patch("src.unified_dashboard_view.AuditLogService"),
            mock.patch(
                "src.unified_dashboard_view.authorize_site_access",
                return_value=(mock.Mock(role=Role.VIEWER), "default"),
            ),
            mock.patch("src.unified_dashboard_view.HistoricalQueryService") as mock_hqs,
        ):
            mock_hqs.return_value.query_history.return_value = TelemetryPageResult(
                records=(), next_cursor=None, has_more=False, page_size=50
            )
            query_canonical_historian_page(
                TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                auth_service=auth_svc,
                session_secret="sec-1",
            )
            mock_create.assert_called_once_with(explicit_backend="postgres", initialize=True)
            mock_sq_cfg.assert_not_called()
            mock_sq_compat.assert_not_called()
            self.assertEqual(fallback_repo.close_calls, 1)

            # Exception path also closes the fallback repository
            fallback_err = _FakePgRepo()
            mock_create.reset_mock()
            mock_create.return_value = fallback_err
            mock_hqs.return_value.query_history.side_effect = RuntimeError("query boom")
            with self.assertRaises(RuntimeError):
                query_canonical_historian_page(
                    TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                    auth_service=auth_svc,
                    session_secret="sec-1",
                )
            mock_create.assert_called_once_with(explicit_backend="postgres", initialize=True)
            self.assertEqual(fallback_err.close_calls, 1)

    def test_authorization_still_enforced_before_repo_resolution(self):
        pg_repo = _FakePgRepo()
        auth_svc = _StubAuthService(pg_repo)

        with self.assertRaises(AuthenticationError):
            query_canonical_historian_page(
                TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                auth_service=auth_svc,
                session_secret=None,
            )
        with self.assertRaises(AuthenticationError):
            read_worker_health_snapshot(auth_service=auth_svc, session_secret=" ")

    def test_sqlite_canonical_path_and_conflict_checks_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            db1 = Path(tmp) / "canonical.db"
            db2 = Path(tmp) / "other.db"
            r1 = SQLiteTelemetryRepository(db1)
            r1.initialize()
            r2 = SQLiteTelemetryRepository(db2)
            r2.initialize()
            try:
                auth = AuthService(r1)
                auth.bootstrap_initial_admin("admin_sq", "StrongPass!1234")
                login = auth.login("admin_sq", "StrongPass!1234")
                assert login.session_secret is not None

                # Matching MHI_DB_PATH succeeds and reuses r1 without closing it
                with mock.patch.dict(os.environ, {"MHI_DB_BACKEND": "sqlite", "MHI_DB_PATH": str(db1)}):
                    resolved, should_close = _resolve_canonical_repo_for_read(auth)
                    self.assertIs(resolved, r1)
                    self.assertFalse(should_close)
                    page = query_canonical_historian_page(
                        TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                        auth_service=auth,
                        session_secret=login.session_secret,
                    )
                    self.assertEqual(len(page.records), 0)

                # Mismatched MHI_DB_PATH raises DatabaseConflictError
                with mock.patch.dict(os.environ, {"MHI_DB_BACKEND": "sqlite", "MHI_DB_PATH": str(db2)}):
                    with self.assertRaises(DatabaseConflictError):
                        _resolve_canonical_repo_for_read(auth)
                    with self.assertRaises(DatabaseConflictError):
                        query_canonical_historian_page(
                            TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                            auth_service=auth,
                            session_secret=login.session_secret,
                        )
            finally:
                r1.close()
                r2.close()


@unittest.skipUnless(
    bool(_PG_TEST_DSN) and psycopg is not None,
    "PostgreSQL app integration requires MHI_TEST_PG_DSN and psycopg",
)
class TestPostgresDashboardCutoverIntegration(unittest.TestCase):
    def _reset_pg(self) -> None:
        tables = (
            "audit_events",
            "adapter_health_state",
            "ingestion_worker_state",
            "analysis_results",
            "approval_tokens",
            "snapshot_telemetry_links",
            "analysis_snapshots",
            "telemetry_conflicts",
            "duplicate_arrivals",
            "telemetry_records",
            "auth_sessions",
            "user_site_access",
            "users",
            "sites",
            "schema_migrations",
        )
        with psycopg.connect(_PG_TEST_DSN) as conn:
            with conn.transaction():
                for tbl in tables:
                    conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
                conn.execute("DROP FUNCTION IF EXISTS mhi_audit_events_immutable() CASCADE")

    def setUp(self) -> None:
        self._reset_pg()

    def tearDown(self) -> None:
        self._reset_pg()

    def test_real_postgres_historian_and_worker_health_reads_reuse_auth_repo(self):
        repo = PostgresTelemetryRepository(dsn=_PG_TEST_DSN)
        repo.initialize()
        try:
            auth = AuthService(repo)
            admin = auth.bootstrap_initial_admin("pg_admin", "StrongPass!1234")
            login = auth.login("pg_admin", "StrongPass!1234")
            assert login.session_secret is not None

            ts = datetime.now(timezone.utc).isoformat()
            rec = NormalizedTelemetryRecord(
                asset_type="motor",
                asset_id="Motor_01",
                sensor_name="temperature",
                sensor_value=68.0,
                expected_unit="C",
                raw_unit="C",
                source_timestamp=ts,
                received_timestamp=ts,
                source_protocol="mqtt",
                source_endpoint_id="mqtt://127.0.0.1:1883",
                source_quality="Good",
                message_id="pg-cutover-1",
                is_valid=True,
                is_stale=False,
                is_trusted=True,
                source_provenance=TelemetryProvenance.SIMULATED_MQTT.value,
                is_simulated=True,
                unit_verified=True,
                source_timestamp_utc=ts,
                timezone_status="aware_utc_normalized",
                connection_id="mqtt_sim",
            )
            repo.save_telemetry_records([rec], site_id="default")
            repo.upsert_worker_status(
                WorkerStatusRecord(
                    worker_name="default",
                    instance_id="pg-inst-1",
                    pid=4242,
                    status="RUNNING",
                    started_at_utc=ts,
                    last_heartbeat_utc=ts,
                    heartbeat_interval_sec=2.0,
                    last_successful_commit_utc=ts,
                    staging_queue_size=0,
                    staging_queue_capacity=100,
                    queue_utilization_pct=0.0,
                    received_count=1,
                    staged_count=1,
                    committed_count=1,
                    duplicate_count=0,
                    rejected_count=0,
                    failed_count=0,
                    recovered_count=0,
                    last_error_code=None,
                    last_error_summary=None,
                    updated_at_utc=ts,
                    site_id="default",
                )
            )
            repo.upsert_adapter_health(
                AdapterHealthRecord(
                    connection_id="mqtt_sim",
                    worker_instance_id="pg-inst-1",
                    protocol="mqtt",
                    endpoint_redacted="mqtt://127.0.0.1:1883",
                    connection_state="CONNECTED",
                    reconnect_attempts=0,
                    last_message_utc=ts,
                    last_failure_reason_redacted=None,
                    buffer_size=0,
                    buffer_capacity=100,
                    dropped_count=0,
                    duplicate_count=0,
                    updated_at_utc=ts,
                    site_id="default",
                )
            )

            with (
                mock.patch.dict(os.environ, {"MHI_DB_BACKEND": "postgres"}, clear=False),
                mock.patch("src.unified_dashboard_view.create_repository") as mock_create,
            ):
                page = query_canonical_historian_page(
                    TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                    auth_service=auth,
                    session_secret=login.session_secret,
                )
                self.assertEqual(len(page.records), 1)
                self.assertEqual(page.records[0].sensor_value, 68.0)

                health = read_worker_health_snapshot(
                    auth_service=auth,
                    session_secret=login.session_secret,
                    site_id="default",
                )
                self.assertEqual(health["worker"]["instance_id"], "pg-inst-1")
                self.assertEqual(len(health["adapters"]), 1)
                mock_create.assert_not_called()

            # Site isolation remains enforced on PostgreSQL
            with mock.patch.dict(os.environ, {"MHI_DB_BACKEND": "postgres"}, clear=False):
                op = auth.create_user(
                    "pg_op",
                    "OperatorPass!123",
                    Role.OPERATOR,
                    actor_session_secret=login.session_secret,
                )
                op_login = auth.login("pg_op", "OperatorPass!123")
                assert op_login.session_secret is not None
                with self.assertRaises(AuthorizationError):
                    query_canonical_historian_page(
                        TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", site_id="plant_west"),
                        auth_service=auth,
                        session_secret=op_login.session_secret,
                    )
        finally:
            repo.close()


if __name__ == "__main__":
    unittest.main()
