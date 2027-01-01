"""Stage 3D.3C.3: SQLite-to-PostgreSQL Migration CLI & Cutover Verification Tests."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

try:
    import psycopg
except ImportError:
    psycopg = None  # type: ignore[assignment]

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
from src.security import AuthService, Role
from src.storage import (
    AdapterHealthRecord,
    AnalysisResultRecord,
    POSTGRES_SCHEMA_VERSION,
    PostgresTelemetryRepository,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
    WorkerStatusRecord,
    get_postgres_schema_version,
)
from src.storage.migrate_to_postgres import (
    IDENTITY_SEQUENCE_COLUMNS,
    MIGRATION_TABLE_ORDER,
    TABLE_SPECS,
    _normalize_site_distribution,
    _quote_pg_ident,
    _verify_identity_sequences,
    _verify_site_distributions,
    convert_sqlite_row_for_postgres,
    main as migrate_main,
    open_sqlite_readonly,
    redact_dsn,
    run_dry_run,
    run_migration,
    run_verify_only,
)
from src.telemetry_trust import (
    EightDimensionTrustReport,
    PreparedAnalysisSnapshot,
    SourcePolicyEvaluation,
    TrustDimensionResult,
)

_PG_TEST_DSN = os.environ.get("MHI_TEST_PG_DSN", "").strip()


class _FakePgCursor:
    def __init__(self, conn: _FakePgConnection, rows: list[dict[str, object]] | None = None) -> None:
        self._conn = conn
        self._rows = list(rows or [])
        self._idx = 0

    def __enter__(self) -> _FakePgCursor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def fetchone(self):
        if self._idx >= len(self._rows):
            return None
        row = self._rows[self._idx]
        self._idx += 1
        return row

    def fetchall(self):
        rest = self._rows[self._idx :]
        self._idx = len(self._rows)
        return rest

    def fetchmany(self, n: int):
        chunk = self._rows[self._idx : self._idx + n]
        self._idx += len(chunk)
        return chunk

    def executemany(self, sql: str, params_seq) -> None:
        self._conn.executed.append((sql.strip(), list(params_seq)))

    def close(self) -> None:
        return None


class _FakePgConnection:
    """Minimal fake PostgreSQL connection for local unit verification without libpq."""

    def __init__(
        self,
        *,
        schema_version: int = 1,
        stray_tables: set[str] | None = None,
        table_counts: dict[str, int] | None = None,
        site_rows: list[dict[str, object]] | None = None,
    ) -> None:
        self.schema_version = schema_version
        self.stray_tables = set(stray_tables or set())
        self.table_counts = dict(table_counts or {})
        self.site_rows = list(site_rows or [])
        self.executed: list[tuple[str, object]] = []
        self.tx_depth = 0
        self.rolled_back = False
        self.committed = False

    @contextmanager
    def transaction(self):
        self.tx_depth += 1
        try:
            yield self
            self.committed = True
        except Exception:
            self.rolled_back = True
            raise
        finally:
            self.tx_depth -= 1

    def cursor(self) -> _FakePgCursor:
        return _FakePgCursor(self)

    def execute(self, sql: str, params=None) -> _FakePgCursor:
        norm = " ".join(sql.split())
        self.executed.append((norm, params))
        if "SELECT to_regclass(" in norm:
            if "public.schema_migrations" in norm:
                reg = "schema_migrations" if self.schema_version > 0 else None
            else:
                target = str((params or ("",))[0])
                tbl = target.removeprefix("public.")
                reg = tbl if tbl in self.stray_tables else None
            return _FakePgCursor(self, [{"reg": reg}])
        if "SELECT COALESCE(MAX(version), 0) AS ver FROM schema_migrations" in norm:
            return _FakePgCursor(self, [{"ver": self.schema_version}])
        if norm.startswith("SELECT COUNT(*) AS cnt FROM "):
            tbl = norm.removeprefix("SELECT COUNT(*) AS cnt FROM ").strip()
            return _FakePgCursor(self, [{"cnt": self.table_counts.get(tbl, 0)}])
        if norm.startswith("SELECT site_id, display_name, is_active FROM sites"):
            return _FakePgCursor(self, self.site_rows)
        if "SELECT setval(" in norm:
            return _FakePgCursor(self, [{"seq_val": 1}])
        return _FakePgCursor(self, [])

    def close(self) -> None:
        return None


def _populate_rich_sqlite_v4(db_path: Path) -> dict[str, object]:
    """Create a populated SQLite v4 database covering all 14 domain/security tables."""
    repo = SQLiteTelemetryRepository(db_path)
    repo.initialize()
    try:
        now_iso = "2026-12-20T09:59:00+00:00"
        auth = AuthService(repo)
        admin = auth.bootstrap_initial_admin("admin_mig", "StrongPass!1234")
        admin_login = auth.login("admin_mig", "StrongPass!1234")
        assert admin_login.auth_context is not None
        admin_ctx = admin_login.auth_context
        repo.create_site_tx(
            site_id="plant_west",
            display_name="Plant West",
            now_iso=now_iso,
            actor_user_id=admin.user_id,
            actor_username=admin.username,
            actor_role=admin.role.value,
        )
        op = auth.create_user(
            "op_mig",
            "OperatorPass!123",
            Role.OPERATOR,
            actor_session_secret=admin_login.session_secret,
        )
        repo.grant_user_site_access_tx(
            user_id=op.user_id,
            site_id="plant_west",
            now_iso=now_iso,
            actor_user_id=admin.user_id,
            actor_username=admin.username,
            actor_role=admin.role.value,
        )
        _op_login = auth.login("op_mig", "OperatorPass!123")

        ts1 = "2026-12-20T10:00:00+00:00"
        ts2 = "2026-12-20T10:01:00+00:00"
        recs_default = [
            NormalizedTelemetryRecord(
                asset_type="motor",
                asset_id="Motor_01",
                sensor_name="temperature",
                sensor_value=64.25,
                expected_unit="C",
                raw_unit="C",
                source_timestamp=ts1,
                received_timestamp=ts1,
                source_protocol="mqtt",
                source_endpoint_id="mqtt://127.0.0.1:1883",
                source_quality="Good",
                message_id="m-def-1",
                is_valid=True,
                is_stale=False,
                is_trusted=True,
                source_provenance=TelemetryProvenance.SIMULATED_MQTT.value,
                is_simulated=True,
                unit_verified=True,
                source_timestamp_utc=ts1,
                timezone_status="aware_utc_normalized",
                connection_id="mqtt_sim",
                metadata={"shift": "A", "nested": {"ok": True}},
            ),
            NormalizedTelemetryRecord(
                asset_type="motor",
                asset_id="Motor_01",
                sensor_name="vibration",
                sensor_value=2.1,
                expected_unit="mm/s",
                raw_unit="mm/s",
                source_timestamp=ts1,
                received_timestamp=ts1,
                source_protocol="mqtt",
                source_endpoint_id="mqtt://127.0.0.1:1883",
                source_quality="Good",
                message_id="m-def-2",
                is_valid=True,
                is_stale=False,
                is_trusted=True,
                source_provenance=TelemetryProvenance.UNKNOWN.value,
                is_simulated=None,  # verify nullable boolean preservation
                unit_verified=True,
                source_timestamp_utc=ts1,
                timezone_status="aware_utc_normalized",
                connection_id="mqtt_sim",
            ),
        ]
        recs_west = [
            NormalizedTelemetryRecord(
                asset_type="pump",
                asset_id="Pump_09",
                sensor_name="flow",
                sensor_value=118.5,
                expected_unit="m3/h",
                raw_unit="m3/h",
                source_timestamp=ts2,
                received_timestamp=ts2,
                source_protocol="opcua",
                source_endpoint_id="opc.tcp://127.0.0.1:4840",
                source_quality="Good",
                message_id="m-west-1",
                is_valid=True,
                is_stale=False,
                is_trusted=True,
                source_provenance=TelemetryProvenance.EXTERNAL_OPCUA.value,
                is_simulated=False,
                unit_verified=True,
                source_timestamp_utc=ts2,
                timezone_status="aware_utc_normalized",
                connection_id="opcua_west",
            )
        ]
        # Insert once, then insert duplicate to populate duplicate_arrivals
        repo.save_telemetry_records(recs_default, site_id="default")
        repo.save_telemetry_records(recs_default[:1], site_id="default")
        repo.save_telemetry_records(recs_west, site_id="plant_west")

        conflict = TelemetryConflict(
            conflict_id="conf-mig-1",
            category=ConflictCategory.VALUE_CONFLICT,
            asset_type="motor",
            asset_id="Motor_01",
            sensor_name="temperature",
            aligned_timestamp_utc=ts1,
            records=tuple(recs_default[:1]),
            blocking=False,
            details="Minor sensor delta",
        )
        repo.save_conflicts([conflict], site_id="default")

        def _dim(name: str) -> TrustDimensionResult:
            return TrustDimensionResult(
                dimension=name,
                state="PASS",
                evidence={"ok": True},
                explanation="verified",
                blocks_analysis=False,
                blocks_trusted_diagnosis=False,
            )

        trust = EightDimensionTrustReport(
            asset_type="motor",
            asset_id="Motor_01",
            connection_health=_dim("connection_health"),
            message_validity=_dim("message_validity"),
            source_quality=_dim("source_quality"),
            timestamp_integrity=_dim("timestamp_integrity"),
            unit_verification=_dim("unit_verification"),
            data_completeness=_dim("data_completeness"),
            analysis_eligibility=_dim("analysis_eligibility"),
            maintenance_decision_trust=_dim("maintenance_decision_trust"),
        )
        policy_eval = SourcePolicyEvaluation(
            selected_records=tuple(recs_default),
            superseded_records=(),
            policy_errors=(),
            sources_per_channel={"temperature": ("mqtt_sim",)},
            selected_sources_per_channel={"temperature": ("mqtt_sim",)},
        )
        alignment_report = AlignmentReport(
            asset_type="motor",
            asset_id="Motor_01",
            config=AlignmentConfig(),
            anchors_utc=(ts1,),
            entries=(),
            ambiguous_entries=(),
            superseded_candidates=(),
            unaligned_records=(),
            conflicts=(),
            competing_channels=(),
            preview_rows=(),
        )
        snap = PreparedAnalysisSnapshot(
            asset_type="motor",
            asset_id="Motor_01",
            snapshot_hash="snap_mig_hash_001",
            alignment_config=AlignmentConfig(),
            source_policies=(),
            policy_evaluation=policy_eval,
            alignment_report=alignment_report,
            trust_report=trust,
            wide_df=pd.DataFrame({"timestamp": [ts1], "temperature": [64.25]}),
            ready_for_approval=True,
            blocking_reasons=(),
            window_start_utc=ts1,
            window_end_utc=ts2,
            site_id="default",
        )
        repo.save_prepared_snapshot(snap)

        token = AnalysisApprovalToken(
            snapshot_hash="snap_mig_hash_001",
            asset_type="motor",
            asset_id="Motor_01",
            approved_at_utc=ts2,
            alignment_algo_version="2H.v1",
            units_confirmed=True,
            approved_by_user_id=admin.user_id,
            approved_by_username=admin.username,
            approved_role=admin.role.value,
            site_id="default",
        )
        token_id = repo.save_approval_token(token)
        result_rec = AnalysisResultRecord(
            snapshot_hash="snap_mig_hash_001",
            approval_token_id=token_id,
            asset_type="motor",
            asset_id="Motor_01",
            overall_status="Healthy",
            maintenance_urgency="Normal",
            maintenance_decision_trust="TRUSTED",
            result_payload_json=json.dumps({"score": 0.99, "notes": "ok"}),
            report_ref="reports/mig.pdf",
            created_at_utc=ts2,
            executed_by_user_id=op.user_id,
            executed_by_username=op.username,
            executed_role=op.role.value,
            site_id="default",
        )
        result_id = repo.save_analysis_result(result_rec)

        repo.upsert_worker_status(
            WorkerStatusRecord(
                worker_name="worker_default",
                instance_id="inst-1",
                pid=12345,
                status="RUNNING",
                started_at_utc=ts1,
                last_heartbeat_utc=ts2,
                heartbeat_interval_sec=2.0,
                last_successful_commit_utc=ts2,
                staging_queue_size=0,
                staging_queue_capacity=100,
                queue_utilization_pct=0.0,
                received_count=3,
                staged_count=3,
                committed_count=3,
                duplicate_count=1,
                rejected_count=0,
                failed_count=0,
                recovered_count=0,
                last_error_code=None,
                last_error_summary=None,
                updated_at_utc=ts2,
                site_id="default",
            )
        )
        repo.upsert_adapter_health(
            AdapterHealthRecord(
                connection_id="opcua_west",
                worker_instance_id="inst-1",
                protocol="opcua",
                endpoint_redacted="opc.tcp://127.0.0.1:4840",
                connection_state="CONNECTED",
                reconnect_attempts=0,
                last_message_utc=ts2,
                last_failure_reason_redacted=None,
                buffer_size=0,
                buffer_capacity=100,
                dropped_count=0,
                duplicate_count=0,
                updated_at_utc=ts2,
                site_id="plant_west",
            )
        )

        # Insert multiple audit events sharing the EXACT same occurred_at_utc timestamp.
        same_ts = "2026-12-20T10:05:00+00:00"
        for i in range(4):
            repo.append_audit_event(
                action="TELEMETRY_QUERY",
                resource_type="telemetry",
                resource_id=f"item-{i}",
                outcome="SUCCESS",
                actor_user_id=op.user_id,
                actor_username=op.username,
                actor_role=op.role.value,
                occurred_at_utc=same_ts,
                metadata={"seq_probe": i},
                site_id="plant_west" if i % 2 else "default",
            )

        return {
            "admin_username": admin.username,
            "op_username": op.username,
            "token_id": token_id,
            "result_id": result_id,
            "snapshot_hash": snap.snapshot_hash,
            "same_ts": same_ts,
        }
    finally:
        repo.close()


class TestSqliteToPostgresMigrationUnit(unittest.TestCase):
    def test_table_inventory_and_parent_before_child_order(self):
        self.assertEqual(len(MIGRATION_TABLE_ORDER), 19)
        self.assertEqual(set(TABLE_SPECS.keys()), set(MIGRATION_TABLE_ORDER))
        idx = {name: i for i, name in enumerate(MIGRATION_TABLE_ORDER)}
        self.assertLess(idx["sites"], idx["user_site_access"])
        self.assertLess(idx["users"], idx["user_site_access"])
        self.assertLess(idx["users"], idx["auth_sessions"])
        self.assertLess(idx["telemetry_records"], idx["duplicate_arrivals"])
        self.assertLess(idx["analysis_snapshots"], idx["snapshot_telemetry_links"])
        self.assertLess(idx["telemetry_records"], idx["snapshot_telemetry_links"])
        self.assertLess(idx["analysis_snapshots"], idx["approval_tokens"])
        self.assertLess(idx["approval_tokens"], idx["analysis_results"])
        self.assertLess(idx["analysis_results"], idx["maintenance_feedback"])
        self.assertLess(idx["maintenance_feedback"], idx["feedback_reviews"])
        self.assertLess(idx["sites"], idx["dataset_versions"])
        self.assertLess(idx["users"], idx["dataset_versions"])
        self.assertLess(idx["dataset_versions"], idx["dataset_telemetry_links"])
        self.assertLess(idx["telemetry_records"], idx["dataset_telemetry_links"])
        self.assertLess(idx["dataset_versions"], idx["dataset_snapshot_links"])
        self.assertLess(idx["analysis_snapshots"], idx["dataset_snapshot_links"])
        self.assertEqual(
            set(IDENTITY_SEQUENCE_COLUMNS),
            {
                ("telemetry_records", "id"),
                ("duplicate_arrivals", "id"),
                ("approval_tokens", "token_id"),
                ("analysis_results", "result_id"),
                ("audit_events", "seq_id"),
                ("feedback_reviews", "seq_id"),
            },
        )

    def test_corrupt_and_unsupported_sqlite_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            corrupt = Path(tmp) / "corrupt.db"
            corrupt.write_bytes(b"not a valid sqlite database" * 10)
            with self.assertRaises(StorageIntegrityError):
                open_sqlite_readonly(corrupt)

            v3 = Path(tmp) / "v3.db"
            conn = sqlite3.connect(str(v3))
            conn.execute("CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at_utc TEXT NOT NULL)")
            conn.execute("INSERT INTO schema_migrations VALUES (3, '2026-01-01T00:00:00+00:00')")
            conn.commit()
            conn.close()
            with self.assertRaises(StorageIntegrityError):
                open_sqlite_readonly(v3)

    def test_dry_run_strictly_readonly_and_does_not_initialize_pg(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "source.db"
            _populate_rich_sqlite_v4(db_path)
            sq_conn = open_sqlite_readonly(db_path)
            try:
                fake_pg = _FakePgConnection(schema_version=0)
                with mock.patch("src.storage.migrate_to_postgres.apply_postgres_migrations") as mock_apply:
                    report = run_dry_run(sq_conn, fake_pg, batch_size=2)
                mock_apply.assert_not_called()
                self.assertFalse(report["postgres_initialized"])
                self.assertEqual(report["postgres_schema_version"], 0)
                self.assertEqual(report["planned_row_counts"]["telemetry_records"], 3)
                self.assertEqual(report["planned_row_counts"]["duplicate_arrivals"], 1)
                self.assertEqual(report["planned_row_counts"]["sites"], 2)
                self.assertIn(("SET TRANSACTION READ ONLY", None), fake_pg.executed)
                self.assertFalse(
                    any(sql.startswith("INSERT") or sql.startswith("CREATE") for sql, _ in fake_pg.executed)
                )
            finally:
                sq_conn.close()

    def test_non_empty_pg_target_and_non_bootstrap_site_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "source.db"
            _populate_rich_sqlite_v4(db_path)
            sq_conn = open_sqlite_readonly(db_path)
            try:
                # Non-empty domain table
                pg_nonempty = _FakePgConnection(schema_version=POSTGRES_SCHEMA_VERSION, table_counts={"users": 1})
                with self.assertRaises(StorageIntegrityError):
                    run_dry_run(sq_conn, pg_nonempty)

                # Non-bootstrap site row
                pg_bad_site = _FakePgConnection(
                    schema_version=POSTGRES_SCHEMA_VERSION,
                    site_rows=[{"site_id": "plant_west", "display_name": "Plant West", "is_active": True}],
                )
                with self.assertRaises(StorageIntegrityError):
                    run_dry_run(sq_conn, pg_bad_site)

                # Exact bootstrap default site is accepted
                pg_bootstrap = _FakePgConnection(
                    schema_version=POSTGRES_SCHEMA_VERSION,
                    site_rows=[{"site_id": "default", "display_name": "Default Factory Site", "is_active": True}],
                )
                ok = run_dry_run(sq_conn, pg_bootstrap, batch_size=2)
                self.assertTrue(ok["bootstrap_default_site_present"])
            finally:
                sq_conn.close()

    def test_bounded_batch_processing_and_rollback_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "source.db"
            _populate_rich_sqlite_v4(db_path)
            sq_conn = open_sqlite_readonly(db_path)
            try:
                fake_pg = _FakePgConnection(schema_version=POSTGRES_SCHEMA_VERSION)

                def _boom(table_name: str) -> None:
                    if table_name == "analysis_snapshots":
                        raise RuntimeError("injected failure")

                with self.assertRaises(RuntimeError):
                    run_migration(sq_conn, fake_pg, batch_size=2, after_table_hook=_boom)
                self.assertTrue(fake_pg.rolled_back)

                # Safe retry succeeds
                fake_pg2 = _FakePgConnection(schema_version=POSTGRES_SCHEMA_VERSION)
                res = run_migration(sq_conn, fake_pg2, batch_size=2)
                self.assertTrue(fake_pg2.committed)
                self.assertEqual(res["migrated_row_counts"]["telemetry_records"], 3)
                self.assertEqual(res["migrated_row_counts"]["audit_events"], 12)
                # Confirm batch_size=2 split telemetry_records (3 rows -> 2 + 1)
                tel_inserts = [
                    params for sql, params in fake_pg2.executed if "INSERT INTO telemetry_records" in sql
                ]
                self.assertEqual([len(p) for p in tel_inserts], [2, 1])
            finally:
                sq_conn.close()

    def test_boolean_timestamp_json_and_dsn_redaction(self):
        spec = TABLE_SPECS["telemetry_records"]
        sample = {
            "id": 1,
            "site_id": "default",
            "scoped_dedup_key": "k",
            "asset_type": "motor",
            "asset_id": "Motor_01",
            "sensor_name": "temperature",
            "sensor_value": 55.0,
            "expected_unit": "C",
            "raw_unit": "C",
            "source_timestamp": "2026-12-20T10:00:00+00:00",
            "received_timestamp": "2026-12-20T10:00:00Z",
            "source_timestamp_utc": "2026-12-20T10:00:00+00:00",
            "timezone_status": "aware_utc_normalized",
            "source_protocol": "mqtt",
            "source_endpoint_id": "mqtt://127.0.0.1:1883",
            "connection_id": "c1",
            "source_quality": "Good",
            "message_id": "m1",
            "source_provenance": "simulated_mqtt",
            "is_simulated": None,
            "unit_verified": 1,
            "is_valid": 1,
            "is_stale": 0,
            "is_trusted": 1,
            "validation_issues_json": "[]",
            "metadata_json": '{"nested":{"k":1}}',
            "created_at_utc": "2026-12-20T10:00:00+00:00",
        }
        converted = convert_sqlite_row_for_postgres(spec, sample, wrap_jsonb=False)
        col_idx = {c: i for i, c in enumerate(sample.keys())}
        self.assertIsNone(converted[col_idx["is_simulated"]])
        self.assertIs(converted[col_idx["unit_verified"]], True)
        self.assertIs(converted[col_idx["is_stale"]], False)
        self.assertEqual(converted[col_idx["received_timestamp"]], datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc))
        self.assertEqual(converted[col_idx["metadata_json"]], {"nested": {"k": 1}})

        self.assertEqual(
            redact_dsn("postgresql://mhi_user:SuperSecret123@pg.internal:5432/mhi_db"),
            "postgresql://mhi_user:***@pg.internal:5432/mhi_db",
        )
        self.assertNotIn("SuperSecret123", redact_dsn("host=pg user=u password=SuperSecret123 dbname=d"))

    def test_cli_mutually_exclusive_modes_and_error_exit(self):
        with self.assertRaises(SystemExit) as ctx:
            migrate_main(["--dry-run", "--verify-only"])
        self.assertEqual(ctx.exception.code, 2)

        rc = migrate_main(["--sqlite-path", "nonexistent_missing_12345.db", "--dry-run"])
        self.assertEqual(rc, 1)

    def test_site_distribution_null_ordering_and_mixed_sites(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "source_null_sites.db"
            _populate_rich_sqlite_v4(db_path)
            sq_conn = open_sqlite_readonly(db_path)
            try:
                # Build expected site distributions from SQLite, but return them in
                # PostgreSQL-style NULLS LAST order / reversed insertion order to prove
                # both SQL ordering and canonical normalization match deterministically.
                sq_dists: dict[str, list[dict[str, object]]] = {}
                for table in MIGRATION_TABLE_ORDER:
                    spec = TABLE_SPECS[table]
                    if spec.site_column is None:
                        continue
                    rows = sq_conn.execute(
                        f"SELECT {spec.site_column} AS site_id, COUNT(*) AS cnt FROM {table} "
                        f"GROUP BY {spec.site_column}"
                    ).fetchall()
                    # Force NULLS LAST order (opposite of SQLite's default NULLS FIRST)
                    nulls_last = sorted(
                        rows,
                        key=lambda r: (r["site_id"] is None, "" if r["site_id"] is None else str(r["site_id"])),
                    )
                    sq_dists[table] = [
                        {"site_id": r["site_id"], "cnt": int(r["cnt"])} for r in nulls_last
                    ]

                # Confirm test fixture actually has mixed NULL and non-NULL audit_events rows
                audit_sites = {r["site_id"]: r["cnt"] for r in sq_dists["audit_events"]}
                self.assertIn(None, audit_sites)
                self.assertIn("default", audit_sites)
                self.assertIn("plant_west", audit_sites)
                self.assertGreaterEqual(int(audit_sites[None]), 2)

                class _DistPgConn(_FakePgConnection):
                    def execute(self, sql: str, params=None):
                        norm = " ".join(sql.split())
                        self.executed.append((norm, params))
                        if "GROUP BY " in norm and " FROM " in norm:
                            after_from = norm.split(" FROM ", 1)[1]
                            tbl = after_from.split(" ", 1)[0]
                            return _FakePgCursor(self, sq_dists[tbl])
                        return super().execute(sql, params)

                pg_conn = _DistPgConn(schema_version=1)
                _verify_site_distributions(sq_conn, pg_conn)

                # Confirm SQL uses explicit portable NULL-first CASE ordering
                pg_group_sqls = [sql for sql, _ in pg_conn.executed if "GROUP BY" in sql]
                self.assertTrue(pg_group_sqls)
                for sql in pg_group_sqls:
                    self.assertIn("CASE WHEN site_id IS NULL THEN 0 ELSE 1 END ASC", sql)

                # Confirm None stays None (not converted to placeholder string)
                normalized = _normalize_site_distribution(
                    [("plant_west", 2), (None, 3), ("default", 4)]
                )
                self.assertEqual(normalized, [(None, 3), ("default", 4), ("plant_west", 2)])
                self.assertIsNone(normalized[0][0])
            finally:
                sq_conn.close()

    def test_site_distribution_genuine_mismatch_still_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "source_mismatch.db"
            _populate_rich_sqlite_v4(db_path)
            sq_conn = open_sqlite_readonly(db_path)
            try:
                base_dists: dict[str, list[dict[str, object]]] = {}
                for table in MIGRATION_TABLE_ORDER:
                    spec = TABLE_SPECS[table]
                    if spec.site_column is None:
                        continue
                    rows = sq_conn.execute(
                        f"SELECT {spec.site_column} AS site_id, COUNT(*) AS cnt FROM {table} "
                        f"GROUP BY {spec.site_column}"
                    ).fetchall()
                    base_dists[table] = [
                        {"site_id": r["site_id"], "cnt": int(r["cnt"])} for r in rows
                    ]

                class _MismatchPgConn(_FakePgConnection):
                    def __init__(self, override_audit: list[dict[str, object]]) -> None:
                        super().__init__(schema_version=1)
                        self._override_audit = override_audit

                    def execute(self, sql: str, params=None):
                        norm = " ".join(sql.split())
                        if "GROUP BY " in norm and " FROM " in norm:
                            after_from = norm.split(" FROM ", 1)[1]
                            tbl = after_from.split(" ", 1)[0]
                            if tbl == "audit_events":
                                return _FakePgCursor(self, self._override_audit)
                            return _FakePgCursor(self, base_dists[tbl])
                        return super().execute(sql, params)

                # 1. NULL count mismatch must fail
                wrong_null_cnt = [
                    {
                        "site_id": r["site_id"],
                        "cnt": (int(r["cnt"]) + 1 if r["site_id"] is None else int(r["cnt"])),
                    }
                    for r in base_dists["audit_events"]
                ]
                with self.assertRaises(StorageIntegrityError):
                    _verify_site_distributions(sq_conn, _MismatchPgConn(wrong_null_cnt))

                # 2. Replacing NULL with string "None" or "" placeholder must fail
                placeholder_null = [
                    {
                        "site_id": ("None" if r["site_id"] is None else r["site_id"]),
                        "cnt": int(r["cnt"]),
                    }
                    for r in base_dists["audit_events"]
                ]
                with self.assertRaises(StorageIntegrityError):
                    _verify_site_distributions(sq_conn, _MismatchPgConn(placeholder_null))
            finally:
                sq_conn.close()

    def test_postgres16_sequence_verification_read_only_and_failures(self):
        class _SeqFakePgConn(_FakePgConnection):
            def __init__(
                self,
                *,
                max_counts: dict[str, tuple[int, int]],
                seq_meta: dict[tuple[str, str], tuple[str, str] | None],
                seq_states: dict[str, tuple[int, bool] | Exception],
            ) -> None:
                super().__init__(schema_version=1)
                self.max_counts = max_counts
                self.seq_meta = seq_meta
                self.seq_states = seq_states

            def execute(self, sql: str, params=None):
                norm = " ".join(sql.split())
                self.executed.append((norm, params))
                if norm.startswith("SELECT COALESCE(MAX("):
                    tbl = norm.rsplit(" FROM ", 1)[1].strip()
                    max_id, cnt = self.max_counts[tbl]
                    return _FakePgCursor(self, [{"max_id": max_id, "cnt": cnt}])
                if "FROM pg_catalog.pg_class" in norm:
                    key = (str(params[0]), str(params[1]))
                    meta = self.seq_meta.get(key)
                    if meta is None:
                        return _FakePgCursor(self, [])
                    return _FakePgCursor(self, [{"schema_name": meta[0], "seq_name": meta[1]}])
                if norm.startswith("SELECT last_value, is_called FROM "):
                    ident = norm.removeprefix("SELECT last_value, is_called FROM ").strip()
                    state = self.seq_states[ident]
                    if isinstance(state, Exception):
                        raise state
                    return _FakePgCursor(self, [{"last_value": state[0], "is_called": state[1]}])
                return super().execute(sql, params)

        base_counts = {
            "telemetry_records": (10, 3),
            "duplicate_arrivals": (4, 1),
            "approval_tokens": (2, 1),
            "analysis_results": (0, 0),  # empty table case
            "audit_events": (12, 12),
            "feedback_reviews": (3, 3),
        }
        base_meta = {
            ("telemetry_records", "id"): ("public", "telemetry_records_id_seq"),
            ("duplicate_arrivals", "id"): ("public", "duplicate_arrivals_id_seq"),
            ("approval_tokens", "token_id"): ("custom_schema", 'approval"tokens_seq'),
            ("analysis_results", "result_id"): ("public", "analysis_results_result_id_seq"),
            ("audit_events", "seq_id"): ("public", "audit_events_seq_id_seq"),
            ("feedback_reviews", "seq_id"): ("public", "feedback_reviews_seq_id_seq"),
        }
        base_states: dict[str, tuple[int, bool] | Exception] = {
            '"public"."telemetry_records_id_seq"': (10, True),
            '"public"."duplicate_arrivals_id_seq"': (4, True),
            '"custom_schema"."approval""tokens_seq"': (2, True),
            '"public"."analysis_results_result_id_seq"': (1, False),
            '"public"."audit_events_seq_id_seq"': (12, True),
            '"public"."feedback_reviews_seq_id_seq"': (3, True),
        }

        # 1. Valid PG16-compatible check across all 5 sequences, custom schema, and empty table
        pg_ok = _SeqFakePgConn(max_counts=base_counts, seq_meta=base_meta, seq_states=base_states)
        report = _verify_identity_sequences(pg_ok)
        self.assertEqual(set(report.keys()), {f"{t}.{c}" for t, c in IDENTITY_SEQUENCE_COLUMNS})
        self.assertEqual(report["approval_tokens.token_id"]["sequence"], 'custom_schema.approval"tokens_seq')
        self.assertEqual(report["analysis_results.result_id"]["is_called"], False)
        self.assertEqual(_quote_pg_ident('approval"tokens_seq'), '"approval""tokens_seq"')

        # Confirm strictly read-only: never queries pg_sequences.is_called and never mutates sequences
        all_sql = "\n".join(sql for sql, _ in pg_ok.executed)
        self.assertNotIn("pg_sequences", all_sql)
        self.assertNotIn("nextval", all_sql.lower())
        self.assertNotIn("setval", all_sql.lower())
        self.assertNotIn("alter sequence", all_sql.lower())

        # 2. Genuine sequence mismatch: last_value < max_id
        bad_last = dict(base_states)
        bad_last['"public"."audit_events_seq_id_seq"'] = (11, True)
        with self.assertRaises(StorageIntegrityError):
            _verify_identity_sequences(_SeqFakePgConn(max_counts=base_counts, seq_meta=base_meta, seq_states=bad_last))

        # 3. Genuine sequence mismatch: is_called is False on non-empty table
        bad_called = dict(base_states)
        bad_called['"public"."telemetry_records_id_seq"'] = (10, False)
        with self.assertRaises(StorageIntegrityError):
            _verify_identity_sequences(_SeqFakePgConn(max_counts=base_counts, seq_meta=base_meta, seq_states=bad_called))

        # 4. Missing sequence metadata
        missing_meta = dict(base_meta)
        missing_meta[("audit_events", "seq_id")] = None
        with self.assertRaises(StorageIntegrityError):
            _verify_identity_sequences(_SeqFakePgConn(max_counts=base_counts, seq_meta=missing_meta, seq_states=base_states))

        # 5. Inaccessible sequence relation (e.g. insufficient_privilege)
        inaccessible = dict(base_states)
        inaccessible['"public"."duplicate_arrivals_id_seq"'] = PermissionError("permission denied for sequence")
        with self.assertRaises(StorageIntegrityError):
            _verify_identity_sequences(_SeqFakePgConn(max_counts=base_counts, seq_meta=base_meta, seq_states=inaccessible))


@unittest.skipUnless(
    bool(_PG_TEST_DSN) and psycopg is not None,
    "PostgreSQL migration integration requires MHI_TEST_PG_DSN and psycopg",
)
class TestSqliteToPostgresMigrationIntegration(unittest.TestCase):
    def _reset_pg_schema(self) -> None:
        with psycopg.connect(_PG_TEST_DSN) as conn:
            with conn.transaction():
                for table in reversed(MIGRATION_TABLE_ORDER):
                    conn.execute(f"DROP TABLE IF EXISTS {table} CASCADE")
                conn.execute("DROP TABLE IF EXISTS schema_migrations CASCADE")
                conn.execute("DROP FUNCTION IF EXISTS mhi_audit_events_immutable() CASCADE")

    def setUp(self) -> None:
        self._reset_pg_schema()

    def tearDown(self) -> None:
        self._reset_pg_schema()

    def test_end_to_end_dry_run_rollback_retry_migration_verify_and_post_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "source_v4.db"
            meta = _populate_rich_sqlite_v4(db_path)

            # 1. Dry-run on uninitialized PostgreSQL does not initialize it or write anything
            rc_dry = migrate_main(["--sqlite-path", str(db_path), "--postgres-dsn", _PG_TEST_DSN, "--dry-run"])
            self.assertEqual(rc_dry, 0)
            with psycopg.connect(_PG_TEST_DSN) as pg_conn:
                self.assertEqual(get_postgres_schema_version(pg_conn), 0)

            # 2. Injected failure mid-migration rolls back atomically; retry succeeds cleanly
            sq_conn = open_sqlite_readonly(db_path)
            try:
                with psycopg.connect(_PG_TEST_DSN) as pg_conn:
                    pg_conn.execute("SET TIME ZONE 'UTC'")
                    pg_conn.commit()
                    with self.assertRaises(RuntimeError):
                        run_migration(
                            sq_conn,
                            pg_conn,
                            batch_size=2,
                            after_table_hook=lambda t: (_ for _ in ()).throw(RuntimeError("boom"))
                            if t == "approval_tokens"
                            else None,
                        )
                    # Retry succeeds
                    mig_res = run_migration(sq_conn, pg_conn, batch_size=2)
                    self.assertEqual(mig_res["migrated_row_counts"]["telemetry_records"], 3)
                    self.assertEqual(mig_res["migrated_row_counts"]["sites"], 2)

                    # 3. Non-empty PostgreSQL target is now rejected
                    with self.assertRaises(StorageIntegrityError):
                        run_dry_run(sq_conn, pg_conn)
                    with self.assertRaises(StorageIntegrityError):
                        run_migration(sq_conn, pg_conn)
            finally:
                sq_conn.close()

            # 4. --verify-only passes read-only and confirms row counts, PKs, FKs, audit, sequences
            rc_ver = migrate_main(["--sqlite-path", str(db_path), "--postgres-dsn", _PG_TEST_DSN, "--verify-only", "--batch-size", "2"])
            self.assertEqual(rc_ver, 0)

            # 5. Post-migration writes & audit cursor continuity via PostgresTelemetryRepository
            pg_repo = PostgresTelemetryRepository(dsn=_PG_TEST_DSN)
            pg_repo.initialize()
            try:
                auth_pg = AuthService(pg_repo)
                op_login = auth_pg.login("op_mig", "OperatorPass!123")
                self.assertTrue(op_login.success)
                assert op_login.auth_context is not None
                self.assertEqual(op_login.auth_context.username, meta["op_username"])

                # Audit chronological cursor continuity across identical timestamps + new event
                events_p1, cursor = pg_repo.query_audit_events_chronological(limit=3)
                self.assertEqual(len(events_p1), 3)
                self.assertIsNotNone(cursor)
                events_p2, _ = pg_repo.query_audit_events_chronological(
                    after_occurred_at_utc=cursor[0],
                    after_seq_id=cursor[1],
                    limit=50,
                )
                self.assertGreaterEqual(len(events_p2), 1)

                # New writes succeed without sequence/PK collisions
                new_rec = NormalizedTelemetryRecord(
                    asset_type="motor",
                    asset_id="Motor_01",
                    sensor_name="current",
                    sensor_value=14.2,
                    expected_unit="A",
                    raw_unit="A",
                    source_timestamp="2026-12-20T11:00:00+00:00",
                    received_timestamp="2026-12-20T11:00:00+00:00",
                    source_protocol="mqtt",
                    source_endpoint_id="mqtt://127.0.0.1:1883",
                    source_quality="Good",
                    message_id="post-mig-1",
                    is_valid=True,
                    is_stale=False,
                    is_trusted=True,
                    source_provenance=TelemetryProvenance.SIMULATED_MQTT.value,
                    is_simulated=True,
                    unit_verified=True,
                    source_timestamp_utc="2026-12-20T11:00:00+00:00",
                    timezone_status="aware_utc_normalized",
                    connection_id="mqtt_sim",
                )
                written = pg_repo.save_telemetry_records([new_rec], site_id="default")
                self.assertEqual(written["inserted"], 1)
                new_ev = pg_repo.append_audit_event(
                    action="POST_MIGRATION_CHECK",
                    resource_type="system",
                    outcome="SUCCESS",
                    site_id="default",
                )
                self.assertTrue(bool(new_ev))
            finally:
                pg_repo.close()


if __name__ == "__main__":
    unittest.main()
