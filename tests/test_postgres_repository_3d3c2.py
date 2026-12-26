"""Stage 3D.3C.2: PostgreSQL Repository Contract, Error Mapping & Integration Tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sys
import threading
import unittest

import pandas as pd

try:
    import psycopg
    import psycopg_pool
except ImportError:
    psycopg = None  # type: ignore[assignment]
    psycopg_pool = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity.conflict_resolver import AlignmentReport
from src.connectivity.models import (
    AlignmentConfig,
    AnalysisApprovalToken,
    ConflictCategory,
    NormalizedTelemetryRecord,
    TelemetryConflict,
    TelemetryProvenance,
)
from src.telemetry_trust import (
    EightDimensionTrustReport,
    PreparedAnalysisSnapshot,
    SourcePolicyEvaluation,
    TrustDimensionResult,
)
from src.security import (
    AuditAction,
    AuditLogService,
    AuthService,
    AuthorizationError,
    Permission,
    Role,
    authorize_site_access,
)
from src.storage import (
    AnalysisResultRecord,
    DuplicateEntityError,
    POSTGRES_SCHEMA_VERSION,
    PostgresTelemetryRepository,
    RetentionPolicy,
    SecurityRepository,
    StorageIntegrityError,
    StoragePersistenceError,
    StorageTransientError,
    TelemetryRepository,
    TelemetryWindowQuery,
)
from src.storage.postgres_repository import map_postgres_error
from src.telemetry_hub import UnifiedTelemetryHub

_PG_TEST_DSN = os.environ.get("MHI_TEST_PG_DSN", "").strip()


class _FakePgError(Exception):
    def __init__(self, msg: str, sqlstate: str) -> None:
        super().__init__(msg)
        self._sqlstate = sqlstate

    @property
    def sqlstate(self) -> str:
        return self._sqlstate


def _motor_recs(ts: str) -> list[NormalizedTelemetryRecord]:
    out: list[NormalizedTelemetryRecord] = []
    for name, val, unit in (("temperature", 62.5, "C"), ("vibration", 2.1, "mm/s"), ("rpm", 1480.0, "RPM")):
        out.append(
            NormalizedTelemetryRecord(
                asset_type="motor",
                asset_id="Motor_01",
                sensor_name=name,
                sensor_value=val,
                expected_unit=unit,
                raw_unit=unit,
                source_timestamp=ts,
                received_timestamp=ts,
                source_protocol="mqtt",
                source_endpoint_id="mqtt://127.0.0.1:1883",
                source_quality="Good",
                message_id=f"pg-{name}-{ts}",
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
        )
    return out


class TestPostgresRepositoryContractAndErrors(unittest.TestCase):
    def test_contract_and_error_mapping(self):
        repo = PostgresTelemetryRepository(dsn="postgresql://user:pw@127.0.0.1:59999/mhi")
        self.assertIsInstance(repo, TelemetryRepository)
        self.assertIsInstance(repo, SecurityRepository)
        self.assertFalse(repo.check_storage_health().healthy)

        with self.assertRaises(NotImplementedError):
            repo.create_backup("unused.bak")
        with self.assertRaises(NotImplementedError):
            repo.restore_backup("unused.bak", "unused.db")

        self.assertIsInstance(map_postgres_error(_FakePgError("dup", "23505"), "ctx"), DuplicateEntityError)
        self.assertIsInstance(map_postgres_error(_FakePgError("fk", "23503"), "ctx"), StorageIntegrityError)
        self.assertIsInstance(map_postgres_error(_FakePgError("nn", "23502"), "ctx"), StorageIntegrityError)
        self.assertIsInstance(map_postgres_error(_FakePgError("chk", "23514"), "ctx"), StorageIntegrityError)
        self.assertIsInstance(map_postgres_error(_FakePgError("ser", "40001"), "ctx"), StorageTransientError)
        self.assertIsInstance(map_postgres_error(_FakePgError("dl", "40P01"), "ctx"), StorageTransientError)
        self.assertIsInstance(map_postgres_error(_FakePgError("lck", "55P03"), "ctx"), StorageTransientError)
        if psycopg is not None and psycopg_pool is not None:
            self.assertIsInstance(map_postgres_error(psycopg.OperationalError("conn"), "ctx"), StorageTransientError)
            self.assertIsInstance(map_postgres_error(psycopg_pool.PoolTimeout("pool"), "ctx"), StorageTransientError)
        self.assertIsInstance(map_postgres_error(_FakePgError("other", "42601"), "ctx"), StoragePersistenceError)


class TestPostgresRepositoryPoolConfigure(unittest.TestCase):
    def test_pool_configure_callback_commits_and_leaves_idle(self):
        from unittest.mock import patch
        import src.storage.postgres_repository as pg_mod

        class _FakeConn:
            def __init__(self) -> None:
                self.row_factory = None
                self.statements: list[str] = []
                self.in_transaction = False
                self.commit_count = 0

            def execute(self, sql: str):
                self.statements.append(sql)
                self.in_transaction = True
                return self

            def commit(self) -> None:
                self.commit_count += 1
                self.in_transaction = False

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        captured: dict[str, object] = {}
        fake_conn = _FakeConn()

        class _FakePool:
            def __init__(self, *, configure=None, **kwargs) -> None:
                captured["configure"] = configure
                captured["kwargs"] = kwargs
                if configure is not None:
                    configure(fake_conn)
                    if fake_conn.in_transaction:
                        raise AssertionError("connection left in status INTRANS by configure function")

            def wait(self, timeout: float | None = None) -> None:
                return None

            def connection(self):
                return fake_conn

            def close(self) -> None:
                return None

        class _FakePoolModule:
            class ConnectionPool(_FakePool):
                @staticmethod
                def check_connection(conn) -> None:
                    return None

        with (
            patch.object(pg_mod, "_PSYCOPG_IMPORT_ERROR", None),
            patch.object(pg_mod, "psycopg_pool", _FakePoolModule),
            patch.object(pg_mod, "dict_row", object()),
            patch.object(pg_mod, "apply_postgres_migrations"),
        ):
            repo = PostgresTelemetryRepository(dsn="postgresql://user:pw@127.0.0.1:5432/mhi")
            repo.initialize()
            try:
                self.assertEqual(
                    fake_conn.statements,
                    ["SET TIME ZONE 'UTC'", "SET statement_timeout = 30000"],
                )
                self.assertEqual(fake_conn.commit_count, 1)
                self.assertFalse(fake_conn.in_transaction)
            finally:
                repo.close()


@unittest.skipUnless(
    bool(_PG_TEST_DSN) and psycopg is not None,
    "MHI_TEST_PG_DSN is not configured (or psycopg libpq unavailable); skipping live PostgreSQL integration tests.",
)
class TestPostgresRepositoryIntegration(unittest.TestCase):
    def _clean_pg(self, repo: PostgresTelemetryRepository) -> None:
        with repo._connection() as conn:
            with conn.transaction():
                conn.execute(
                    """
                    DROP TRIGGER IF EXISTS trg_audit_events_no_update_delete ON audit_events;
                    TRUNCATE TABLE
                        analysis_results, approval_tokens, snapshot_telemetry_links,
                        analysis_snapshots, telemetry_conflicts, duplicate_arrivals,
                        telemetry_records, ingestion_worker_state, adapter_health_state,
                        auth_sessions, user_site_access, audit_events, users, sites, schema_migrations
                    RESTART IDENTITY CASCADE;
                    """
                )
        repo.close()
        repo.initialize()

    def test_full_postgres_lifecycle_multisite_audit_and_concurrency(self):
        with PostgresTelemetryRepository(dsn=_PG_TEST_DSN) as repo:
            self._clean_pg(repo)
            with repo._connection() as conn:
                tz_row = conn.execute("SHOW TIME ZONE").fetchone()
                to_row = conn.execute("SHOW statement_timeout").fetchone()
                self.assertIsNotNone(tz_row)
                self.assertEqual(str(next(iter(tz_row.values()))).strip().upper(), "UTC")
                self.assertIsNotNone(to_row)
                self.assertIn(str(next(iter(to_row.values()))).strip().lower(), {"30s", "30000ms"})
            health = repo.check_storage_health()
            self.assertTrue(health.healthy)
            self.assertEqual(health.schema_version, POSTGRES_SCHEMA_VERSION)

            t0 = datetime.now(timezone.utc)
            auth = AuthService(repo)
            adm1 = auth.bootstrap_initial_admin("adm_one", "AdminStrong!1234", now_utc=t0)
            sec1 = auth.login("adm_one", "AdminStrong!1234", now_utc=t0).session_secret
            adm2 = auth.create_user("adm_two", "AdminStrong!5678", Role.ADMINISTRATOR, actor_session_secret=sec1, now_utc=t0)
            sec2 = auth.login("adm_two", "AdminStrong!5678", now_utc=t0).session_secret

            # Multi-site isolation
            auth.create_site("site_a", "Plant A", actor_session_secret=sec1, now_utc=t0)
            auth.create_site("site_b", "Plant B", actor_session_secret=sec1, now_utc=t0)
            auth.grant_site_access(adm1.user_id, "site_a", actor_session_secret=sec1, now_utc=t0)

            recs = _motor_recs((t0 - timedelta(seconds=10)).isoformat())
            res_a = repo.save_telemetry_records(recs, site_id="site_a")
            res_dup = repo.save_telemetry_records(recs[:1], site_id="site_a")
            self.assertEqual(res_a["inserted"], 3)
            self.assertEqual(res_dup["duplicates"], 1)
            self.assertEqual(len(repo.get_duplicate_arrivals("motor", "Motor_01", site_id="site_a")), 1)

            # Snapshot, token, and result with exact result_payload_json TEXT fidelity
            dim_ok = TrustDimensionResult(
                dimension="ok",
                state="PASS",
                evidence={},
                explanation="ok",
                blocks_analysis=False,
                blocks_trusted_diagnosis=False,
            )
            snap_a = PreparedAnalysisSnapshot(
                asset_type="motor",
                asset_id="Motor_01",
                snapshot_hash="pg-snap-001",
                alignment_config=AlignmentConfig(),
                source_policies=(),
                policy_evaluation=SourcePolicyEvaluation(
                    selected_records=tuple(recs),
                    superseded_records=(),
                    policy_errors=(),
                    sources_per_channel={},
                    selected_sources_per_channel={},
                ),
                alignment_report=AlignmentReport(
                    asset_type="motor",
                    asset_id="Motor_01",
                    config=AlignmentConfig(),
                    anchors_utc=(),
                    entries=(),
                    ambiguous_entries=(),
                    superseded_candidates=(),
                    unaligned_records=(),
                    conflicts=(),
                    competing_channels=(),
                    preview_rows=(),
                ),
                trust_report=EightDimensionTrustReport(
                    asset_type="motor",
                    asset_id="Motor_01",
                    connection_health=dim_ok,
                    message_validity=dim_ok,
                    source_quality=dim_ok,
                    timestamp_integrity=dim_ok,
                    unit_verification=dim_ok,
                    data_completeness=dim_ok,
                    analysis_eligibility=dim_ok,
                    maintenance_decision_trust=dim_ok,
                ),
                wide_df=pd.DataFrame(),
                ready_for_approval=True,
                blocking_reasons=(),
                site_id="site_a",
            )
            repo.save_prepared_snapshot(snap_a)
            tok_a = UnifiedTelemetryHub.approve_snapshot(snap_a, auth_service=auth, session_secret=sec1, approved_at=t0)
            tok_id = repo.save_approval_token(tok_a)
            exact_json = '{ "z": 1,  "a": 2 }'
            repo.save_analysis_result(
                AnalysisResultRecord(
                    snapshot_hash=snap_a.snapshot_hash,
                    approval_token_id=tok_id,
                    asset_type="motor",
                    asset_id="Motor_01",
                    overall_status="HEALTHY",
                    maintenance_urgency="MONITOR",
                    maintenance_decision_trust="TRUSTED",
                    result_payload_json=exact_json,
                    site_id="site_a",
                )
            )
            self.assertEqual(repo.get_analysis_results(snap_a.snapshot_hash, site_id="site_a")[0].result_payload_json, exact_json)

            # Audit immutability & after_seq_id pagination
            with repo._connection() as conn:
                with self.assertRaises(psycopg.Error):
                    conn.execute("DELETE FROM audit_events")
            audit_svc = AuditLogService(repo)
            page1, cur = audit_svc.query_events_chronological(limit=2)
            self.assertEqual(len(page1), 2)
            if cur is not None:
                page2, _ = audit_svc.query_events_chronological(after_occurred_at_utc=cur[0], after_seq_id=cur[1], limit=20)
                self.assertGreaterEqual(len(page2), 1)

            # Concurrent last-administrator protection (Barrier(2))
            barrier = threading.Barrier(2)
            outcomes: list[str] = []
            lock = threading.Lock()

            def _try_disable(target_id: str, secret: str) -> None:
                barrier.wait(timeout=5.0)
                try:
                    auth.disable_user(target_id, actor_session_secret=secret, now_utc=t0)
                    with lock:
                        outcomes.append("ok")
                except PermissionError:
                    with lock:
                        outcomes.append("denied")

            t1 = threading.Thread(target=_try_disable, args=(adm2.user_id, sec1))
            t2 = threading.Thread(target=_try_disable, args=(adm1.user_id, sec2))
            t1.start()
            t2.start()
            t1.join(timeout=10)
            t2.join(timeout=10)
            self.assertEqual(sorted(outcomes), ["denied", "ok"])
            self.assertTrue(repo.has_active_administrator())


if __name__ == "__main__":
    unittest.main()
