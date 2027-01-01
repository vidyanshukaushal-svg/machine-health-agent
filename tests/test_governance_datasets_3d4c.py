"""Stage 3D.4C: Dataset Versioning & Exact Telemetry Membership Tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
from typing import Any
import unittest

import pandas as pd

try:
    import psycopg
except ImportError:
    psycopg = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity.conflict_resolver import AlignmentReport
from src.connectivity.models import AlignmentConfig, NormalizedTelemetryRecord, TelemetryProvenance
from src.security import AuthService, AuthorizationError, Role
from src.telemetry_trust import (
    EightDimensionTrustReport,
    PreparedAnalysisSnapshot,
    SourcePolicyEvaluation,
    TrustDimensionResult,
)
from src.storage import (
    CURRENT_SCHEMA_VERSION,
    DuplicateEntityError,
    POSTGRES_SCHEMA_VERSION,
    PostgresTelemetryRepository,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
)
from src.storage.migrate_to_postgres import (
    MIGRATION_TABLE_ORDER,
    open_sqlite_readonly,
    run_migration,
    run_verify_only,
)
from src.storage.migrations import (
    _V1_DDL,
    _V2_DDL,
    _V3_DDL,
    _V4_DDL,
    _V5_DDL,
    apply_migrations,
    get_schema_version,
)
from src.storage.repository import (
    DATASET_FINGERPRINT_VERSION,
    GovernanceRepository,
    compute_dataset_fingerprint_df_v1,
)

_PG_TEST_DSN = os.environ.get("MHI_TEST_PG_DSN", "").strip()


def _make_rec(
    asset_type: str,
    asset_id: str,
    ts: str,
    msg_id: str,
    val: float = 65.0,
    sensor: str = "temperature",
) -> NormalizedTelemetryRecord:
    return NormalizedTelemetryRecord(
        asset_type=asset_type,
        asset_id=asset_id,
        sensor_name=sensor,
        sensor_value=val,
        expected_unit="C" if sensor == "temperature" else "m3/h",
        raw_unit="C" if sensor == "temperature" else "m3/h",
        source_timestamp=ts,
        received_timestamp=ts,
        source_protocol="mqtt",
        source_endpoint_id="mqtt://127.0.0.1:1883",
        source_quality="Good",
        message_id=msg_id,
        is_valid=True,
        is_stale=False,
        is_trusted=True,
        source_provenance=TelemetryProvenance.SIMULATED_MQTT.value,
        is_simulated=True,
        unit_verified=True,
        source_timestamp_utc=ts,
        timezone_status="aware_utc_normalized",
        connection_id="mqtt_sim",
        metadata={"note": "caf\u00e9"},  # NFC
    )


def _seed_dataset_env(repo: Any) -> dict[str, Any]:
    now_iso = "2026-12-22T10:00:00+00:00"
    auth = AuthService(repo)
    admin = auth.bootstrap_initial_admin("ds_admin", "StrongPass!1234")
    a_login = auth.login("ds_admin", "StrongPass!1234")
    assert a_login.session_secret is not None

    op = auth.create_user(
        "ds_op",
        "OperatorPass!123",
        Role.OPERATOR,
        actor_session_secret=a_login.session_secret,
    )
    op_login = auth.login("ds_op", "OperatorPass!123")
    assert op_login.session_secret is not None

    viewer = auth.create_user(
        "ds_viewer",
        "ViewerPass!1234",
        Role.VIEWER,
        actor_session_secret=a_login.session_secret,
    )
    v_login = auth.login("ds_viewer", "ViewerPass!1234")
    assert v_login.session_secret is not None

    repo.create_site_tx(
        site_id="site_b",
        display_name="Site B",
        now_iso=now_iso,
        actor_user_id=admin.user_id,
        actor_username=admin.username,
        actor_role=admin.role.value,
    )
    repo.grant_user_site_access_tx(
        user_id=admin.user_id,
        site_id="site_b",
        now_iso=now_iso,
        actor_user_id=admin.user_id,
        actor_username=admin.username,
        actor_role=admin.role.value,
    )
    repo.grant_user_site_access_tx(
        user_id=op.user_id,
        site_id="site_b",
        now_iso=now_iso,
        actor_user_id=admin.user_id,
        actor_username=admin.username,
        actor_role=admin.role.value,
    )

    ts1 = "2026-12-22T09:00:00+00:00"
    ts2 = "2026-12-22T09:05:00+00:00"
    repo.save_telemetry_records(
        [
            _make_rec("motor", "Motor_01", ts1, "ds-m1-1", 65.125),
            _make_rec("motor", "Motor_01", ts2, "ds-m1-2", -0.0),
            _make_rec("motor", "Motor_02", ts1, "ds-m2-1", 71.0),
            _make_rec("pump", "Pump_01", ts1, "ds-p1-1", 120.5, sensor="flow"),
        ],
        site_id="default",
    )
    repo.save_telemetry_records(
        [_make_rec("motor", "Motor_01", ts1, "ds-sb-1", 80.0)],
        site_id="site_b",
    )
    return {
        "auth": auth,
        "admin_secret": a_login.session_secret,
        "op_secret": op_login.session_secret,
        "viewer_secret": v_login.session_secret,
        "ts1": ts1,
        "ts2": ts2,
    }


class TestGovernanceDatasetsSqlite(unittest.TestCase):
    def test_df_v1_canonical_fingerprint_and_float_edge_cases(self):
        ts = "2026-12-22T09:00:00+00:00"
        r_neg_zero = _make_rec("motor", "Motor_01", ts, "m1", -0.0)
        r_pos_zero = _make_rec("motor", "Motor_01", ts, "m1", 0.0)
        h1, cnt1 = compute_dataset_fingerprint_df_v1(
            site_id="default",
            asset_type="motor",
            asset_id="Motor_01",
            window_start_utc="2026-12-22T08:00:00Z",
            window_end_utc="2026-12-22T10:00:00+00:00",
            inclusion_criteria={"b": 2, "a": 1},
            records=[r_neg_zero],
        )
        h2, cnt2 = compute_dataset_fingerprint_df_v1(
            site_id="default",
            asset_type="motor",
            asset_id="Motor_01",
            window_start_utc="2026-12-22T08:00:00+00:00",
            window_end_utc="2026-12-22T10:00:00Z",
            inclusion_criteria={"a": 1, "b": 2},
            records=[r_pos_zero],
        )
        self.assertEqual(h1, h2)
        self.assertEqual(cnt1, 1)
        self.assertEqual(cnt2, 1)

        # Unicode NFD vs NFC produces identical fingerprint
        r_nfd = NormalizedTelemetryRecord(
            **{**r_pos_zero.__dict__, "metadata": {"note": "cafe\u0301"}}
        )
        h_nfd, _ = compute_dataset_fingerprint_df_v1(
            site_id="default",
            asset_type="motor",
            asset_id="Motor_01",
            window_start_utc="2026-12-22T08:00:00+00:00",
            window_end_utc="2026-12-22T10:00:00+00:00",
            inclusion_criteria={"a": 1, "b": 2},
            records=[r_nfd],
        )
        self.assertEqual(h1, h_nfd)

        # NaN, Inf, naive timestamps, and duplicate dedup keys are rejected
        with self.assertRaises(ValueError):
            compute_dataset_fingerprint_df_v1(
                site_id="default",
                asset_type="motor",
                asset_id="Motor_01",
                window_start_utc=None,
                window_end_utc=None,
                inclusion_criteria={},
                records=[_make_rec("motor", "Motor_01", ts, "m-nan", float("nan"))],
            )
        with self.assertRaises(ValueError):
            compute_dataset_fingerprint_df_v1(
                site_id="default",
                asset_type="motor",
                asset_id="Motor_01",
                window_start_utc=None,
                window_end_utc=None,
                inclusion_criteria={},
                records=[_make_rec("motor", "Motor_01", ts, "m-inf", float("inf"))],
            )
        with self.assertRaises(ValueError):
            compute_dataset_fingerprint_df_v1(
                site_id="default",
                asset_type="motor",
                asset_id="Motor_01",
                window_start_utc="2026-12-22T08:00:00",  # naive
                window_end_utc=None,
                inclusion_criteria={},
                records=[],
            )
        with self.assertRaises(StorageIntegrityError):
            compute_dataset_fingerprint_df_v1(
                site_id="default",
                asset_type="motor",
                asset_id="Motor_01",
                window_start_utc=None,
                window_end_utc=None,
                inclusion_criteria={},
                records=[r_pos_zero, r_pos_zero],
            )

    def test_dataset_lifecycle_membership_immutability_and_late_arrival_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ds.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                self.assertEqual(CURRENT_SCHEMA_VERSION, 6)
                self.assertIsInstance(repo, GovernanceRepository)
                fx = _seed_dataset_env(repo)

                # Viewer cannot create dataset
                with self.assertRaises(AuthorizationError):
                    repo.create_dataset_version(
                        dataset_name="motor_train",
                        version_tag="v1",
                        asset_type="motor",
                        asset_id="Motor_01",
                        auth_service=fx["auth"],
                        session_secret=fx["viewer_secret"],
                    )

                # Operator creates single-asset dataset + duplicate version_tag rejected
                ds = repo.create_dataset_version(
                    dataset_name="motor_train",
                    version_tag="v1",
                    asset_type="motor",
                    asset_id="Motor_01",
                    window_start_utc=fx["ts1"],
                    window_end_utc=fx["ts2"],
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                self.assertEqual(ds.status, "DRAFT")
                self.assertEqual(ds.fingerprint_version, DATASET_FINGERPRINT_VERSION)
                with self.assertRaises(DuplicateEntityError):
                    repo.create_dataset_version(
                        dataset_name="motor_train",
                        version_tag="v1",
                        asset_type="motor",
                        asset_id="Motor_01",
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )

                conn = repo._require_conn()
                m1_ids = [
                    int(r["id"])
                    for r in conn.execute(
                        "SELECT id FROM telemetry_records WHERE site_id='default' AND asset_type='motor' AND asset_id='Motor_01' ORDER BY id ASC"
                    ).fetchall()
                ]
                m2_id = int(
                    conn.execute(
                        "SELECT id FROM telemetry_records WHERE site_id='default' AND asset_id='Motor_02'"
                    ).fetchone()["id"]
                )
                p1_id = int(
                    conn.execute(
                        "SELECT id FROM telemetry_records WHERE site_id='default' AND asset_id='Pump_01'"
                    ).fetchone()["id"]
                )
                sb_id = int(
                    conn.execute(
                        "SELECT id FROM telemetry_records WHERE site_id='site_b'"
                    ).fetchone()["id"]
                )

                # Cross-site and cross-asset rejected
                with self.assertRaises(StorageIntegrityError):
                    repo.add_dataset_telemetry_links(
                        dataset_id=ds.dataset_id,
                        telemetry_record_ids=[sb_id],
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                with self.assertRaises(StorageIntegrityError):
                    repo.add_dataset_telemetry_links(
                        dataset_id=ds.dataset_id,
                        telemetry_record_ids=[m2_id],
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                with self.assertRaises(StorageIntegrityError):
                    repo.add_dataset_telemetry_links(
                        dataset_id=ds.dataset_id,
                        telemetry_record_ids=[p1_id],
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )

                added = repo.add_dataset_telemetry_links(
                    dataset_id=ds.dataset_id,
                    telemetry_record_ids=m1_ids,
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                self.assertEqual(added, 2)
                # Duplicate membership rejected
                with self.assertRaises(DuplicateEntityError):
                    repo.add_dataset_telemetry_links(
                        dataset_id=ds.dataset_id,
                        telemetry_record_ids=[m1_ids[0]],
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )

                # Operator cannot freeze; Admin freezes
                with self.assertRaises(AuthorizationError):
                    repo.freeze_dataset_version(
                        dataset_id=ds.dataset_id,
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                frozen = repo.freeze_dataset_version(
                    dataset_id=ds.dataset_id,
                    auth_service=fx["auth"],
                    session_secret=fx["admin_secret"],
                )
                self.assertEqual(frozen.status, "FROZEN")
                self.assertEqual(frozen.row_count, 2)
                self.assertIsNotNone(frozen.content_sha256)

                # Late-arriving telemetry in same time window does NOT change frozen dataset
                repo.save_telemetry_records(
                    [_make_rec("motor", "Motor_01", fx["ts1"], "ds-late-arrival", 99.9)],
                    site_id="default",
                )
                late_id = int(
                    conn.execute(
                        "SELECT id FROM telemetry_records WHERE message_id='ds-late-arrival'"
                    ).fetchone()["id"]
                )
                listed = repo.list_dataset_telemetry(
                    dataset_id=ds.dataset_id,
                    auth_service=fx["auth"],
                    session_secret=fx["viewer_secret"],
                )
                self.assertEqual(len(listed), 2)
                self.assertNotIn("ds-late-arrival", [r.message_id for r in listed])

                # Frozen membership protected at repository AND raw SQL trigger levels
                with self.assertRaises(StorageIntegrityError):
                    repo.add_dataset_telemetry_links(
                        dataset_id=ds.dataset_id,
                        telemetry_record_ids=[late_id],
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "INSERT INTO dataset_telemetry_links VALUES ('default', ?, 'motor', 'Motor_01', ?)",
                        (ds.dataset_id, late_id),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "UPDATE dataset_telemetry_links SET asset_id = 'Motor_02' WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "DELETE FROM dataset_telemetry_links WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "UPDATE dataset_versions SET status = 'DRAFT' WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "UPDATE dataset_versions SET content_sha256 = 'tampered' WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )

                # Archive transition allowed for Admin; archived remains immutable
                with self.assertRaises(AuthorizationError):
                    repo.archive_dataset_version(
                        dataset_id=ds.dataset_id,
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                archived = repo.archive_dataset_version(
                    dataset_id=ds.dataset_id,
                    auth_service=fx["auth"],
                    session_secret=fx["admin_secret"],
                )
                self.assertEqual(archived.status, "ARCHIVED")
                with self.assertRaises(StorageIntegrityError):
                    repo.freeze_dataset_version(
                        dataset_id=ds.dataset_id,
                        auth_service=fx["auth"],
                        session_secret=fx["admin_secret"],
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "UPDATE dataset_versions SET status = 'FROZEN' WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )

                # Fleet-wide dataset (asset_id=None) accepts Motor_01 + Motor_02, rejects Pump_01
                fleet = repo.create_dataset_version(
                    dataset_name="motor_fleet",
                    version_tag="v1",
                    asset_type="motor",
                    asset_id=None,
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                added_fleet = repo.add_dataset_telemetry_links(
                    dataset_id=fleet.dataset_id,
                    telemetry_record_ids=[m1_ids[0], m2_id],
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                self.assertEqual(added_fleet, 2)
                with self.assertRaises(StorageIntegrityError):
                    repo.add_dataset_telemetry_links(
                        dataset_id=fleet.dataset_id,
                        telemetry_record_ids=[p1_id],
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
            finally:
                repo.close()

    def test_audit_rollback_and_concurrent_freeze_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ds_conc.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                fx = _seed_dataset_env(repo)
                conn = repo._require_conn()
                m1_id = int(
                    conn.execute(
                        "SELECT id FROM telemetry_records WHERE site_id='default' AND asset_id='Motor_01' LIMIT 1"
                    ).fetchone()["id"]
                )

                ds = repo.create_dataset_version(
                    dataset_name="conc_ds",
                    version_tag="v1",
                    asset_type="motor",
                    asset_id="Motor_01",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                repo.add_dataset_telemetry_links(
                    dataset_id=ds.dataset_id,
                    telemetry_record_ids=[m1_id],
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )

                # Audit rollback check on DATASET_FROZEN
                conn.execute(
                    """
                    CREATE TRIGGER trg_fail_after_ds_audit
                    AFTER INSERT ON audit_events
                    WHEN NEW.action = 'DATASET_FROZEN'
                    BEGIN
                        SELECT RAISE(ABORT, 'injected dataset audit failure');
                    END
                    """
                )
                aud_before = conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]
                with self.assertRaises(StorageIntegrityError):
                    repo.freeze_dataset_version(
                        dataset_id=ds.dataset_id,
                        auth_service=fx["auth"],
                        session_secret=fx["admin_secret"],
                    )
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0], aud_before)
                self.assertEqual(
                    repo.get_dataset_version(
                        dataset_id=ds.dataset_id,
                        auth_service=fx["auth"],
                        session_secret=fx["viewer_secret"],
                    ).status,
                    "DRAFT",
                )
                conn.execute("DROP TRIGGER trg_fail_after_ds_audit")

                # Concurrent freeze + add_dataset_telemetry_links across separate connections
                m2_id = int(
                    conn.execute(
                        "SELECT id FROM telemetry_records WHERE site_id='default' AND asset_id='Motor_01' ORDER BY id DESC LIMIT 1"
                    ).fetchone()["id"]
                )
                freeze_hashes: list[str] = []
                link_outcomes: list[str] = []
                lock = threading.Lock()

                def _freezer() -> None:
                    r_loc = SQLiteTelemetryRepository(db_path, timeout_sec=10.0, busy_timeout_ms=10000)
                    r_loc.initialize()
                    try:
                        rec = r_loc.freeze_dataset_version(
                            dataset_id=ds.dataset_id,
                            auth_service=AuthService(r_loc),
                            session_secret=fx["admin_secret"],
                        )
                        with lock:
                            freeze_hashes.append(str(rec.content_sha256))
                    finally:
                        r_loc.close()

                def _linker() -> None:
                    r_loc = SQLiteTelemetryRepository(db_path, timeout_sec=10.0, busy_timeout_ms=10000)
                    r_loc.initialize()
                    try:
                        r_loc.add_dataset_telemetry_links(
                            dataset_id=ds.dataset_id,
                            telemetry_record_ids=[m2_id],
                            auth_service=AuthService(r_loc),
                            session_secret=fx["op_secret"],
                        )
                        with lock:
                            link_outcomes.append("ADDED")
                    except StorageIntegrityError:
                        with lock:
                            link_outcomes.append("REJECTED_FROZEN")
                    finally:
                        r_loc.close()

                t1 = threading.Thread(target=_freezer)
                t2 = threading.Thread(target=_linker)
                t1.start()
                t2.start()
                t1.join()
                t2.join()
                self.assertEqual(len(freeze_hashes), 1)
                self.assertEqual(len(link_outcomes), 1)
            finally:
                repo.close()

    def test_genuine_v5_to_v6_upgrade_preserves_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_v5.db"
            now_iso = "2026-12-20T08:00:00+00:00"
            raw = sqlite3.connect(str(db_path))
            try:
                raw.execute("PRAGMA foreign_keys = OFF")
                for ddl in (_V1_DDL, _V2_DDL, _V3_DDL, _V4_DDL, _V5_DDL):
                    for stmt in ddl:
                        raw.execute(stmt)
                for ver in (1, 2, 3, 4, 5):
                    raw.execute(
                        "INSERT INTO schema_migrations (version, applied_at_utc) VALUES (?, ?)",
                        (ver, now_iso),
                    )
                raw.execute(
                    "INSERT INTO sites (site_id, display_name, is_active, created_at_utc) VALUES ('default', 'Default Factory Site', 1, ?)",
                    (now_iso,),
                )
                raw.execute(
                    "INSERT INTO users (user_id, username, password_hash, role, is_active, created_at_utc, updated_at_utc) "
                    "VALUES ('u-v5', 'v5_admin', 'scrypt$fake', 'administrator', 1, ?, ?)",
                    (now_iso, now_iso),
                )
                raw.execute(
                    "INSERT INTO telemetry_records (id, site_id, scoped_dedup_key, asset_type, asset_id, sensor_name, sensor_value, expected_unit, raw_unit, source_timestamp, received_timestamp, source_timestamp_utc, timezone_status, source_protocol, source_endpoint_id, connection_id, source_quality, message_id, source_provenance, is_simulated, unit_verified, is_valid, is_stale, is_trusted, validation_issues_json, metadata_json, created_at_utc) "
                    "VALUES (100, 'default', 'k-v5', 'motor', 'Motor_01', 'temperature', 62.5, 'C', 'C', ?, ?, ?, 'aware_utc_normalized', 'mqtt', 'mqtt://127.0.0.1:1883', 'mqtt_sim', 'Good', 'm-v5', 'simulated_mqtt', 1, 1, 1, 0, 1, '[]', '{}', ?)",
                    (now_iso, now_iso, now_iso, now_iso),
                )
                raw.commit()
                self.assertEqual(get_schema_version(raw), 5)
            finally:
                raw.close()

            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                conn = repo._require_conn()
                self.assertEqual(get_schema_version(conn), 6)
                self.assertEqual(
                    conn.execute("SELECT sensor_value FROM telemetry_records WHERE id = 100").fetchone()["sensor_value"],
                    62.5,
                )
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                self.assertTrue({"dataset_versions", "dataset_telemetry_links", "dataset_snapshot_links"}.issubset(tables))
                self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(apply_migrations(conn), 6)
            finally:
                repo.close()

    def test_dataset_snapshot_links_validation_duplicates_and_immutability(self):
        def _dim(name: str) -> TrustDimensionResult:
            return TrustDimensionResult(name, "PASS", {"ok": True}, "ok", False, False)

        def _make_snap(site_id: str, asset_id: str, snap_hash: str, rec: NormalizedTelemetryRecord, ts: str) -> PreparedAnalysisSnapshot:
            trust = EightDimensionTrustReport(
                asset_type="motor",
                asset_id=asset_id,
                connection_health=_dim("connection_health"),
                message_validity=_dim("message_validity"),
                source_quality=_dim("source_quality"),
                timestamp_integrity=_dim("timestamp_integrity"),
                unit_verification=_dim("unit_verification"),
                data_completeness=_dim("data_completeness"),
                analysis_eligibility=_dim("analysis_eligibility"),
                maintenance_decision_trust=_dim("maintenance_decision_trust"),
            )
            return PreparedAnalysisSnapshot(
                asset_type="motor",
                asset_id=asset_id,
                snapshot_hash=snap_hash,
                alignment_config=AlignmentConfig(),
                source_policies=(),
                policy_evaluation=SourcePolicyEvaluation((rec,), (), (), {"temperature": ("mqtt_sim",)}, {"temperature": ("mqtt_sim",)}),
                alignment_report=AlignmentReport("motor", asset_id, AlignmentConfig(), (ts,), (), (), (), (), (), (), ()),
                trust_report=trust,
                wide_df=pd.DataFrame({"timestamp": [ts], "temperature": [65.0]}),
                ready_for_approval=True,
                blocking_reasons=(),
                window_start_utc=ts,
                window_end_utc=ts,
                site_id=site_id,
            )

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ds_snaps.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                fx = _seed_dataset_env(repo)
                ts1 = fx["ts1"]
                m1_rec = _make_rec("motor", "Motor_01", ts1, "ds-snap-m1")
                m2_rec = _make_rec("motor", "Motor_02", ts1, "ds-snap-m2")
                sb_rec = _make_rec("motor", "Motor_01", ts1, "ds-snap-sb")
                repo.save_telemetry_records([m1_rec, m2_rec], site_id="default")
                repo.save_telemetry_records([sb_rec], site_id="site_b")
                repo.save_prepared_snapshot(_make_snap("default", "Motor_01", "snap-m1-default", m1_rec, ts1))
                repo.save_prepared_snapshot(_make_snap("default", "Motor_02", "snap-m2-default", m2_rec, ts1))
                repo.save_prepared_snapshot(_make_snap("site_b", "Motor_01", "snap-m1-siteb", sb_rec, ts1))

                conn = repo._require_conn()
                m1_id = int(
                    conn.execute(
                        "SELECT id FROM telemetry_records WHERE site_id='default' AND asset_id='Motor_01' ORDER BY id LIMIT 1"
                    ).fetchone()[0]
                )

                ds = repo.create_dataset_version(
                    dataset_name="motor1_with_snap",
                    version_tag="v1",
                    asset_type="motor",
                    asset_id="Motor_01",
                    site_id="default",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                repo.add_dataset_telemetry_links(
                    dataset_id=ds.dataset_id,
                    telemetry_record_ids=[m1_id],
                    snapshot_hashes=["snap-m1-default"],
                    site_id="default",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                linked_snaps = [
                    r[0]
                    for r in conn.execute(
                        "SELECT snapshot_hash FROM dataset_snapshot_links WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    ).fetchall()
                ]
                self.assertEqual(linked_snaps, ["snap-m1-default"])

                # Invalid, cross-site, and wrong-asset snapshot references are rejected
                for bad_snap in ("snap-does-not-exist", "snap-m1-siteb", "snap-m2-default"):
                    with self.subTest(bad_snap=bad_snap):
                        with self.assertRaises(StorageIntegrityError):
                            repo.add_dataset_telemetry_links(
                                dataset_id=ds.dataset_id,
                                telemetry_record_ids=[],
                                snapshot_hashes=[bad_snap],
                                site_id="default",
                                auth_service=fx["auth"],
                                session_secret=fx["op_secret"],
                            )

                # Duplicate snapshot membership is rejected
                with self.assertRaises(DuplicateEntityError):
                    repo.add_dataset_telemetry_links(
                        dataset_id=ds.dataset_id,
                        telemetry_record_ids=[],
                        snapshot_hashes=["snap-m1-default"],
                        site_id="default",
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )

                # Freeze dataset and verify INSERT/UPDATE/DELETE triggers on dataset_snapshot_links
                frozen = repo.freeze_dataset_version(
                    dataset_id=ds.dataset_id,
                    site_id="default",
                    auth_service=fx["auth"],
                    session_secret=fx["admin_secret"],
                )
                self.assertEqual(frozen.status, "FROZEN")
                repo.save_prepared_snapshot(_make_snap("default", "Motor_01", "snap-m1-extra", m1_rec, ts1))
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "INSERT INTO dataset_snapshot_links (site_id, dataset_id, snapshot_hash) VALUES ('default', ?, 'snap-m1-extra')",
                        (ds.dataset_id,),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "UPDATE dataset_snapshot_links SET snapshot_hash = 'snap-m1-extra' WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "DELETE FROM dataset_snapshot_links WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )

                # Archive dataset and verify dataset_snapshot_links remains immutable
                archived = repo.archive_dataset_version(
                    dataset_id=ds.dataset_id,
                    site_id="default",
                    auth_service=fx["auth"],
                    session_secret=fx["admin_secret"],
                )
                self.assertEqual(archived.status, "ARCHIVED")
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "INSERT INTO dataset_snapshot_links (site_id, dataset_id, snapshot_hash) VALUES ('default', ?, 'snap-m1-extra')",
                        (ds.dataset_id,),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "UPDATE dataset_snapshot_links SET snapshot_hash = 'snap-m1-extra' WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute(
                        "DELETE FROM dataset_snapshot_links WHERE dataset_id = ?",
                        (ds.dataset_id,),
                    )
            finally:
                repo.close()


@unittest.skipUnless(
    bool(_PG_TEST_DSN) and psycopg is not None,
    "PostgreSQL dataset governance integration requires MHI_TEST_PG_DSN and psycopg",
)
class TestGovernanceDatasetsPostgresIntegration(unittest.TestCase):
    def _reset_pg(self) -> None:
        with psycopg.connect(_PG_TEST_DSN) as conn:
            with conn.transaction():
                for tbl in reversed(MIGRATION_TABLE_ORDER):
                    conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
                conn.execute("DROP TABLE IF EXISTS schema_migrations CASCADE")
                conn.execute("DROP FUNCTION IF EXISTS mhi_audit_events_immutable() CASCADE")
                conn.execute("DROP FUNCTION IF EXISTS mhi_governance_immutable() CASCADE")
                conn.execute("DROP FUNCTION IF EXISTS mhi_dataset_versions_guard() CASCADE")
                conn.execute("DROP FUNCTION IF EXISTS mhi_dataset_links_guard() CASCADE")

    def setUp(self) -> None:
        self._reset_pg()

    def tearDown(self) -> None:
        self._reset_pg()

    def test_postgres_v3_datasets_fingerprint_parity_and_v6_migration_cli(self):
        # 1. Direct PostgreSQL v3 dataset lifecycle + DF.v1 parity + triggers
        pg_repo = PostgresTelemetryRepository(dsn=_PG_TEST_DSN)
        pg_repo.initialize()
        try:
            self.assertEqual(POSTGRES_SCHEMA_VERSION, 3)
            fx_pg = _seed_dataset_env(pg_repo)
            recs_pg = pg_repo.get_telemetry_records("motor", "Motor_01", site_id="default")
            ds_pg = pg_repo.create_dataset_version(
                dataset_name="parity_ds",
                version_tag="v1",
                asset_type="motor",
                asset_id="Motor_01",
                window_start_utc=fx_pg["ts1"],
                window_end_utc=fx_pg["ts2"],
                inclusion_criteria={"sensor": "temperature"},
                auth_service=fx_pg["auth"],
                session_secret=fx_pg["op_secret"],
            )
            with psycopg.connect(_PG_TEST_DSN) as raw_pg:
                pg_ids = [
                    int(r[0])
                    for r in raw_pg.execute(
                        "SELECT id FROM telemetry_records WHERE site_id='default' AND asset_id='Motor_01' ORDER BY id ASC"
                    ).fetchall()
                ]
            pg_repo.add_dataset_telemetry_links(
                dataset_id=ds_pg.dataset_id,
                telemetry_record_ids=pg_ids,
                auth_service=fx_pg["auth"],
                session_secret=fx_pg["op_secret"],
            )
            frozen_pg = pg_repo.freeze_dataset_version(
                dataset_id=ds_pg.dataset_id,
                auth_service=fx_pg["auth"],
                session_secret=fx_pg["admin_secret"],
            )
            self.assertEqual(frozen_pg.status, "FROZEN")
            self.assertEqual(frozen_pg.row_count, len(recs_pg))
        finally:
            pg_repo.close()

        # 2. Reset PG and verify SQLite v6 -> PostgreSQL v3 migration + DF.v1 fingerprint parity
        self._reset_pg()
        with tempfile.TemporaryDirectory() as tmp:
            sq_path = Path(tmp) / "sq_v6.db"
            sq_repo = SQLiteTelemetryRepository(sq_path)
            sq_repo.initialize()
            try:
                fx_sq = _seed_dataset_env(sq_repo)
                ds_sq = sq_repo.create_dataset_version(
                    dataset_name="parity_ds",
                    version_tag="v1",
                    asset_type="motor",
                    asset_id="Motor_01",
                    window_start_utc=fx_sq["ts1"],
                    window_end_utc=fx_sq["ts2"],
                    inclusion_criteria={"sensor": "temperature"},
                    auth_service=fx_sq["auth"],
                    session_secret=fx_sq["op_secret"],
                )
                sq_ids = [
                    int(r["id"])
                    for r in sq_repo._require_conn().execute(
                        "SELECT id FROM telemetry_records WHERE site_id='default' AND asset_id='Motor_01' ORDER BY id ASC"
                    ).fetchall()
                ]
                sq_repo.add_dataset_telemetry_links(
                    dataset_id=ds_sq.dataset_id,
                    telemetry_record_ids=sq_ids,
                    auth_service=fx_sq["auth"],
                    session_secret=fx_sq["op_secret"],
                )
                frozen_sq = sq_repo.freeze_dataset_version(
                    dataset_id=ds_sq.dataset_id,
                    auth_service=fx_sq["auth"],
                    session_secret=fx_sq["admin_secret"],
                )
                self.assertEqual(frozen_sq.content_sha256, frozen_pg.content_sha256)
            finally:
                sq_repo.close()

            sq_conn = open_sqlite_readonly(sq_path)
            try:
                with psycopg.connect(_PG_TEST_DSN) as pg_conn:
                    pg_conn.execute("SET TIME ZONE 'UTC'")
                    pg_conn.commit()
                    mig = run_migration(sq_conn, pg_conn)
                    self.assertEqual(mig["migrated_row_counts"]["dataset_versions"], 1)
                    self.assertEqual(mig["migrated_row_counts"]["dataset_telemetry_links"], len(sq_ids))
                    ver = run_verify_only(sq_conn, pg_conn)
                    self.assertTrue(ver["verified"])
            finally:
                sq_conn.close()


if __name__ == "__main__":
    unittest.main()
