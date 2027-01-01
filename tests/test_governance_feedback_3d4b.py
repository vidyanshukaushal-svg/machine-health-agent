"""Stage 3D.4B: Maintenance Feedback Governance Foundation Tests."""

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
from src.connectivity.models import (
    AlignmentConfig,
    AnalysisApprovalToken,
    NormalizedTelemetryRecord,
    TelemetryProvenance,
)
from src.security import (
    AuthService,
    AuthenticationError,
    AuthorizationError,
    Permission,
    Role,
)
from src.storage import (
    AnalysisResultRecord,
    CURRENT_SCHEMA_VERSION,
    POSTGRES_SCHEMA_VERSION,
    PostgresTelemetryRepository,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
)
from src.storage.migrations import (
    _V1_DDL,
    _V2_DDL,
    _V3_DDL,
    _V4_DDL,
    apply_migrations,
    get_schema_version,
)
from src.storage.repository import GovernanceRepository
from src.storage.migrate_to_postgres import (
    IDENTITY_SEQUENCE_COLUMNS,
    MIGRATION_TABLE_ORDER,
    TABLE_SPECS,
    open_sqlite_readonly,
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


def _seed_analysis_fixture(repo: Any) -> dict[str, Any]:
    now_iso = "2026-12-21T10:00:00+00:00"
    auth = AuthService(repo)
    admin1 = auth.bootstrap_initial_admin("gov_admin1", "StrongPass!1234")
    a1_login = auth.login("gov_admin1", "StrongPass!1234")
    assert a1_login.session_secret is not None

    admin2 = auth.create_user(
        "gov_admin2",
        "StrongPass!5678",
        Role.ADMINISTRATOR,
        actor_session_secret=a1_login.session_secret,
    )
    a2_login = auth.login("gov_admin2", "StrongPass!5678")
    assert a2_login.session_secret is not None

    op = auth.create_user(
        "gov_op",
        "OperatorPass!123",
        Role.OPERATOR,
        actor_session_secret=a1_login.session_secret,
    )
    op_login = auth.login("gov_op", "OperatorPass!123")
    assert op_login.session_secret is not None

    viewer = auth.create_user(
        "gov_viewer",
        "ViewerPass!1234",
        Role.VIEWER,
        actor_session_secret=a1_login.session_secret,
    )
    v_login = auth.login("gov_viewer", "ViewerPass!1234")
    assert v_login.session_secret is not None

    repo.create_site_tx(
        site_id="plant_b",
        display_name="Plant B",
        now_iso=now_iso,
        actor_user_id=admin1.user_id,
        actor_username=admin1.username,
        actor_role=admin1.role.value,
    )
    repo.grant_user_site_access_tx(
        user_id=admin1.user_id,
        site_id="plant_b",
        now_iso=now_iso,
        actor_user_id=admin1.user_id,
        actor_username=admin1.username,
        actor_role=admin1.role.value,
    )
    repo.grant_user_site_access_tx(
        user_id=admin2.user_id,
        site_id="plant_b",
        now_iso=now_iso,
        actor_user_id=admin1.user_id,
        actor_username=admin1.username,
        actor_role=admin1.role.value,
    )
    repo.grant_user_site_access_tx(
        user_id=op.user_id,
        site_id="plant_b",
        now_iso=now_iso,
        actor_user_id=admin1.user_id,
        actor_username=admin1.username,
        actor_role=admin1.role.value,
    )

    def _make_rec(site_id: str, asset_type: str, asset_id: str, msg_id: str) -> NormalizedTelemetryRecord:
        return NormalizedTelemetryRecord(
            asset_type=asset_type,
            asset_id=asset_id,
            sensor_name="temperature",
            sensor_value=66.0,
            expected_unit="C",
            raw_unit="C",
            source_timestamp=now_iso,
            received_timestamp=now_iso,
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
            source_timestamp_utc=now_iso,
            timezone_status="aware_utc_normalized",
            connection_id="mqtt_sim",
        )

    def _make_snap_and_result(site_id: str, asset_type: str, asset_id: str, snap_hash: str, rec: NormalizedTelemetryRecord) -> int:
        repo.save_telemetry_records([rec], site_id=site_id)

        def _dim(name: str) -> TrustDimensionResult:
            return TrustDimensionResult(name, "PASS", {"ok": True}, "ok", False, False)

        trust = EightDimensionTrustReport(
            asset_type=asset_type,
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
        snap = PreparedAnalysisSnapshot(
            asset_type=asset_type,
            asset_id=asset_id,
            snapshot_hash=snap_hash,
            alignment_config=AlignmentConfig(),
            source_policies=(),
            policy_evaluation=SourcePolicyEvaluation((rec,), (), (), {"temperature": ("mqtt_sim",)}, {"temperature": ("mqtt_sim",)}),
            alignment_report=AlignmentReport(asset_type, asset_id, AlignmentConfig(), (now_iso,), (), (), (), (), (), (), ()),
            trust_report=trust,
            wide_df=pd.DataFrame({"timestamp": [now_iso], "temperature": [66.0]}),
            ready_for_approval=True,
            blocking_reasons=(),
            window_start_utc=now_iso,
            window_end_utc=now_iso,
            site_id=site_id,
        )
        repo.save_prepared_snapshot(snap)
        tok_id = repo.save_approval_token(
            AnalysisApprovalToken(
                snapshot_hash=snap_hash,
                asset_type=asset_type,
                asset_id=asset_id,
                approved_at_utc=now_iso,
                alignment_algo_version="2H.v1",
                units_confirmed=True,
                approved_by_user_id=admin1.user_id,
                approved_by_username=admin1.username,
                approved_role=admin1.role.value,
                site_id=site_id,
            )
        )
        return repo.save_analysis_result(
            AnalysisResultRecord(
                snapshot_hash=snap_hash,
                approval_token_id=tok_id,
                asset_type=asset_type,
                asset_id=asset_id,
                overall_status="Healthy",
                maintenance_urgency="Normal",
                maintenance_decision_trust="TRUSTED",
                result_payload_json='{"ok": true}',
                report_ref=None,
                created_at_utc=now_iso,
                executed_by_user_id=op.user_id,
                executed_by_username=op.username,
                executed_role=op.role.value,
                site_id=site_id,
            )
        )

    res1 = _make_snap_and_result("default", "motor", "Motor_01", "snap_gov_1", _make_rec("default", "motor", "Motor_01", "msg-1"))
    res2 = _make_snap_and_result("default", "pump", "Pump_02", "snap_gov_2", _make_rec("default", "pump", "Pump_02", "msg-2"))
    res_b = _make_snap_and_result("plant_b", "motor", "Motor_01", "snap_gov_b", _make_rec("plant_b", "motor", "Motor_01", "msg-b"))

    return {
        "auth": auth,
        "admin1_secret": a1_login.session_secret,
        "admin2_secret": a2_login.session_secret,
        "op_secret": op_login.session_secret,
        "viewer_secret": v_login.session_secret,
        "res1": res1,
        "res2": res2,
        "res_b": res_b,
        "snap1": "snap_gov_1",
        "snap2": "snap_gov_2",
        "snap_b": "snap_gov_b",
    }


class TestGovernanceFeedbackSqlite(unittest.TestCase):
    def test_schema_v5_protocol_and_immutability_triggers(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gov.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                self.assertIsInstance(repo, GovernanceRepository)
                self.assertEqual(CURRENT_SCHEMA_VERSION, 6)
                self.assertEqual(get_schema_version(repo._require_conn()), CURRENT_SCHEMA_VERSION)
                # Repeated migration is idempotent
                self.assertEqual(apply_migrations(repo._require_conn()), CURRENT_SCHEMA_VERSION)

                fx = _seed_analysis_fixture(repo)
                fb = repo.submit_maintenance_feedback(
                    result_id=fx["res1"],
                    snapshot_hash=fx["snap1"],
                    asset_type="motor",
                    asset_id="Motor_01",
                    feedback_category="CONFIRMED_FAULT",
                    operator_comment="Bearing noise confirmed",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                rev = repo.add_feedback_review(
                    feedback_id=fb.feedback_id,
                    review_status="ACCEPTED",
                    review_comment="Verified by admin",
                    auth_service=fx["auth"],
                    session_secret=fx["admin1_secret"],
                )

                conn = repo._require_conn()
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute("UPDATE maintenance_feedback SET operator_comment = 'tampered'")
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute("DELETE FROM maintenance_feedback")
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute("UPDATE feedback_reviews SET review_status = 'DISPUTED'")
                with self.assertRaises(sqlite3.DatabaseError):
                    conn.execute("DELETE FROM feedback_reviews")
                self.assertEqual(rev.review_status, "ACCEPTED")
            finally:
                repo.close()

    def test_feedback_integrity_idempotency_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gov_fb.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                fx = _seed_analysis_fixture(repo)
                # Viewer cannot submit feedback
                with self.assertRaises(AuthorizationError):
                    repo.submit_maintenance_feedback(
                        result_id=fx["res1"],
                        snapshot_hash=fx["snap1"],
                        asset_type="motor",
                        asset_id="Motor_01",
                        feedback_category="FALSE_POSITIVE",
                        auth_service=fx["auth"],
                        session_secret=fx["viewer_secret"],
                    )
                # Cross-site rejected
                with self.assertRaises(StorageIntegrityError):
                    repo.submit_maintenance_feedback(
                        result_id=fx["res1"],
                        snapshot_hash=fx["snap1"],
                        asset_type="motor",
                        asset_id="Motor_01",
                        feedback_category="FALSE_POSITIVE",
                        site_id="plant_b",
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                # Cross-result/snapshot pairing rejected
                with self.assertRaises(StorageIntegrityError):
                    repo.submit_maintenance_feedback(
                        result_id=fx["res1"],
                        snapshot_hash=fx["snap2"],
                        asset_type="motor",
                        asset_id="Motor_01",
                        feedback_category="FALSE_POSITIVE",
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                # Cross-asset rejected
                with self.assertRaises(StorageIntegrityError):
                    repo.submit_maintenance_feedback(
                        result_id=fx["res1"],
                        snapshot_hash=fx["snap1"],
                        asset_type="pump",
                        asset_id="Pump_02",
                        feedback_category="FALSE_POSITIVE",
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                # Invalid category and comment > 2000 rejected
                with self.assertRaises(ValueError):
                    repo.submit_maintenance_feedback(
                        result_id=fx["res1"],
                        snapshot_hash=fx["snap1"],
                        asset_type="motor",
                        asset_id="Motor_01",
                        feedback_category="BAD_CAT",
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                with self.assertRaises(ValueError):
                    repo.submit_maintenance_feedback(
                        result_id=fx["res1"],
                        snapshot_hash=fx["snap1"],
                        asset_type="motor",
                        asset_id="Motor_01",
                        feedback_category="FALSE_POSITIVE",
                        operator_comment="x" * 2001,
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )

                # Idempotent submission: duplicate returns same feedback without extra audit event
                secret_comment = "Sensitive operator note: check seal"
                fb1 = repo.submit_maintenance_feedback(
                    result_id=fx["res1"],
                    snapshot_hash=fx["snap1"],
                    asset_type="motor",
                    asset_id="Motor_01",
                    feedback_category="FALSE_POSITIVE",
                    operator_comment=secret_comment,
                    client_submission_id="idem-001",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                fb2 = repo.submit_maintenance_feedback(
                    result_id=fx["res1"],
                    snapshot_hash=fx["snap1"],
                    asset_type="motor",
                    asset_id="Motor_01",
                    feedback_category="FALSE_POSITIVE",
                    operator_comment=secret_comment,
                    client_submission_id="idem-001",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                self.assertEqual(fb1.feedback_id, fb2.feedback_id)
                self.assertEqual(fb1.effective_review_status, "PENDING_REVIEW")

                events = repo.query_audit_events(action="FEEDBACK_SUBMITTED", site_id="default")
                self.assertEqual(len(events), 1)
                self.assertNotIn("Sensitive operator note", json.dumps(events[0]["metadata"]))
            finally:
                repo.close()

    def test_review_lifecycle_rbac_self_review_and_supersession_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gov_rev.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                fx = _seed_analysis_fixture(repo)
                fb_op = repo.submit_maintenance_feedback(
                    result_id=fx["res1"],
                    snapshot_hash=fx["snap1"],
                    asset_type="motor",
                    asset_id="Motor_01",
                    feedback_category="MAINTENANCE_COMPLETED",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
                fb_a1 = repo.submit_maintenance_feedback(
                    result_id=fx["res2"],
                    snapshot_hash=fx["snap2"],
                    asset_type="pump",
                    asset_id="Pump_02",
                    feedback_category="SENSOR_DEFECT",
                    auth_service=fx["auth"],
                    session_secret=fx["admin1_secret"],
                )
                fb_b = repo.submit_maintenance_feedback(
                    result_id=fx["res_b"],
                    snapshot_hash=fx["snap_b"],
                    asset_type="motor",
                    asset_id="Motor_01",
                    feedback_category="REGIME_CHANGE",
                    site_id="plant_b",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )

                # Operator and Viewer cannot review
                with self.assertRaises(AuthorizationError):
                    repo.add_feedback_review(
                        feedback_id=fb_op.feedback_id,
                        review_status="ACCEPTED",
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                with self.assertRaises(AuthorizationError):
                    repo.add_feedback_review(
                        feedback_id=fb_op.feedback_id,
                        review_status="ACCEPTED",
                        auth_service=fx["auth"],
                        session_secret=fx["viewer_secret"],
                    )

                # Self-review by admin1 on fb_a1 is prohibited
                with self.assertRaises(AuthorizationError):
                    repo.add_feedback_review(
                        feedback_id=fb_a1.feedback_id,
                        review_status="ACCEPTED",
                        auth_service=fx["auth"],
                        session_secret=fx["admin1_secret"],
                    )

                # Valid admin1 review + admin2 superseding review
                r1 = repo.add_feedback_review(
                    feedback_id=fb_op.feedback_id,
                    review_status="DISPUTED",
                    review_comment="Initial dispute",
                    auth_service=fx["auth"],
                    session_secret=fx["admin1_secret"],
                )
                r2 = repo.add_feedback_review(
                    feedback_id=fb_op.feedback_id,
                    review_status="ACCEPTED",
                    supersedes_review_id=r1.review_id,
                    review_comment="Resolved after inspection",
                    auth_service=fx["auth"],
                    session_secret=fx["admin2_secret"],
                )
                # Branching supersession (superseding r1 again) rejected
                with self.assertRaises(StorageIntegrityError):
                    repo.add_feedback_review(
                        feedback_id=fb_op.feedback_id,
                        review_status="SUPERSEDED",
                        supersedes_review_id=r1.review_id,
                        auth_service=fx["auth"],
                        session_secret=fx["admin1_secret"],
                    )
                # Cross-feedback & cross-site supersession rejected
                with self.assertRaises(StorageIntegrityError):
                    repo.add_feedback_review(
                        feedback_id=fb_a1.feedback_id,
                        review_status="ACCEPTED",
                        supersedes_review_id=r2.review_id,
                        auth_service=fx["auth"],
                        session_secret=fx["admin2_secret"],
                    )
                with self.assertRaises(StorageIntegrityError):
                    repo.add_feedback_review(
                        feedback_id=fb_b.feedback_id,
                        review_status="ACCEPTED",
                        site_id="plant_b",
                        supersedes_review_id=r2.review_id,
                        auth_service=fx["auth"],
                        session_secret=fx["admin2_secret"],
                    )

                items = repo.list_maintenance_feedback(
                    site_id="default",
                    result_id=fx["res1"],
                    auth_service=fx["auth"],
                    session_secret=fx["viewer_secret"],
                )
                self.assertEqual(len(items), 1)
                self.assertEqual(items[0].effective_review_status, "ACCEPTED")
                self.assertIsNotNone(items[0].latest_review)
                self.assertEqual(items[0].latest_review.review_id, r2.review_id)
                self.assertEqual(len(items[0].reviews), 2)

                rev_events = repo.query_audit_events(action="FEEDBACK_REVIEWED", site_id="default")
                self.assertEqual(len(rev_events), 2)
                self.assertNotIn("Resolved after inspection", json.dumps(rev_events[0]["metadata"]))
            finally:
                repo.close()

    def test_concurrent_duplicate_submission_and_migration_cli_v5_inventory(self):
        self.assertIn("maintenance_feedback", MIGRATION_TABLE_ORDER)
        self.assertIn("feedback_reviews", MIGRATION_TABLE_ORDER)
        self.assertLess(
            MIGRATION_TABLE_ORDER.index("analysis_results"),
            MIGRATION_TABLE_ORDER.index("maintenance_feedback"),
        )
        self.assertLess(
            MIGRATION_TABLE_ORDER.index("maintenance_feedback"),
            MIGRATION_TABLE_ORDER.index("feedback_reviews"),
        )
        self.assertIn(("feedback_reviews", "seq_id"), IDENTITY_SEQUENCE_COLUMNS)
        self.assertIn("maintenance_feedback", TABLE_SPECS)
        self.assertIn("feedback_reviews", TABLE_SPECS)

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gov_conc.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                fx = _seed_analysis_fixture(repo)
                results: list[str] = []
                errors: list[Exception] = []
                lock = threading.Lock()

                def _worker() -> None:
                    r_local = SQLiteTelemetryRepository(db_path, timeout_sec=10.0, busy_timeout_ms=10000)
                    r_local.initialize()
                    try:
                        auth_local = AuthService(r_local)
                        rec = r_local.submit_maintenance_feedback(
                            result_id=fx["res1"],
                            snapshot_hash=fx["snap1"],
                            asset_type="motor",
                            asset_id="Motor_01",
                            feedback_category="CONFIRMED_FAULT",
                            client_submission_id="conc-idem-1",
                            auth_service=auth_local,
                            session_secret=fx["op_secret"],
                        )
                        with lock:
                            results.append(rec.feedback_id)
                    except Exception as exc:
                        with lock:
                            errors.append(exc)
                    finally:
                        r_local.close()

                t1 = threading.Thread(target=_worker)
                t2 = threading.Thread(target=_worker)
                t1.start()
                t2.start()
                t1.join()
                t2.join()
                self.assertEqual(errors, [])
                self.assertEqual(len(results), 2)
                self.assertEqual(results[0], results[1])
            finally:
                repo.close()

    def test_genuine_v4_to_v5_upgrade_preserves_data_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy_v4.db"
            now_iso = "2026-12-15T08:00:00+00:00"
            raw_conn = sqlite3.connect(str(db_path))
            try:
                raw_conn.execute("PRAGMA foreign_keys = OFF")
                for ddl in (_V1_DDL, _V2_DDL, _V3_DDL, _V4_DDL):
                    for stmt in ddl:
                        raw_conn.execute(stmt)
                for ver in (1, 2, 3, 4):
                    raw_conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at_utc) VALUES (?, ?)",
                        (ver, now_iso),
                    )
                raw_conn.execute(
                    "INSERT INTO sites (site_id, display_name, is_active, created_at_utc) VALUES ('default', 'Default Factory Site', 1, ?)",
                    (now_iso,),
                )
                raw_conn.execute(
                    "INSERT INTO users (user_id, username, password_hash, role, is_active, created_at_utc, updated_at_utc) "
                    "VALUES ('u-v4', 'v4_admin', 'scrypt$fake', 'administrator', 1, ?, ?)",
                    (now_iso, now_iso),
                )
                raw_conn.execute(
                    "INSERT INTO analysis_snapshots (snapshot_hash, site_id, asset_type, asset_id, alignment_config_json, source_policies_json, trust_report_json, ready_for_approval, blocking_reasons_json, created_at_utc) "
                    "VALUES ('snap-v4', 'default', 'motor', 'Motor_01', '{}', '[]', '{}', 1, '[]', ?)",
                    (now_iso,),
                )
                raw_conn.execute(
                    "INSERT INTO approval_tokens (token_id, snapshot_hash, site_id, asset_type, asset_id, approved_at_utc, alignment_algo_version, units_confirmed) "
                    "VALUES (10, 'snap-v4', 'default', 'motor', 'Motor_01', ?, '2H.v1', 1)",
                    (now_iso,),
                )
                raw_conn.execute(
                    "INSERT INTO analysis_results (result_id, snapshot_hash, approval_token_id, site_id, asset_type, asset_id, overall_status, maintenance_urgency, maintenance_decision_trust, result_payload_json, created_at_utc) "
                    "VALUES (20, 'snap-v4', 10, 'default', 'motor', 'Motor_01', 'Healthy', 'Normal', 'TRUSTED', '{\"v4\":true}', ?)",
                    (now_iso,),
                )
                raw_conn.commit()
                self.assertEqual(get_schema_version(raw_conn), 4)
                tables_before = {
                    r[0] for r in raw_conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                self.assertNotIn("maintenance_feedback", tables_before)
                self.assertNotIn("feedback_reviews", tables_before)
            finally:
                raw_conn.close()

            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                conn = repo._require_conn()
                self.assertEqual(get_schema_version(conn), CURRENT_SCHEMA_VERSION)
                # Pre-existing v4 records preserved intact
                self.assertEqual(
                    conn.execute("SELECT username FROM users WHERE user_id = 'u-v4'").fetchone()["username"],
                    "v4_admin",
                )
                res_row = conn.execute("SELECT result_payload_json FROM analysis_results WHERE result_id = 20").fetchone()
                self.assertEqual(res_row["result_payload_json"], '{"v4":true}')
                # Governance tables & indexes exist
                tables_after = {
                    r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                self.assertIn("maintenance_feedback", tables_after)
                self.assertIn("feedback_reviews", tables_after)
                self.assertEqual(conn.execute("PRAGMA foreign_key_check").fetchall(), [])
                # Idempotent re-run
                self.assertEqual(apply_migrations(conn), CURRENT_SCHEMA_VERSION)
            finally:
                repo.close()

    def test_audit_rollback_on_feedback_and_review_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "gov_rollback.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                fx = _seed_analysis_fixture(repo)
                conn = repo._require_conn()

                # Create a valid feedback first so we can also test review rollback
                fb_ok = repo.submit_maintenance_feedback(
                    result_id=fx["res1"],
                    snapshot_hash=fx["snap1"],
                    asset_type="motor",
                    asset_id="Motor_01",
                    feedback_category="CONFIRMED_FAULT",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )

                # Inject failure AFTER audit row insertion via AFTER INSERT trigger on audit_events
                conn.execute(
                    """
                    CREATE TRIGGER trg_fail_after_gov_audit
                    AFTER INSERT ON audit_events
                    WHEN NEW.action IN ('FEEDBACK_SUBMITTED', 'FEEDBACK_REVIEWED')
                    BEGIN
                        SELECT RAISE(ABORT, 'injected post-audit failure');
                    END
                    """
                )
                fb_before = conn.execute("SELECT COUNT(*) FROM maintenance_feedback").fetchone()[0]
                rev_before = conn.execute("SELECT COUNT(*) FROM feedback_reviews").fetchone()[0]
                aud_before = conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]

                with self.assertRaises(StorageIntegrityError):
                    repo.submit_maintenance_feedback(
                        result_id=fx["res2"],
                        snapshot_hash=fx["snap2"],
                        asset_type="pump",
                        asset_id="Pump_02",
                        feedback_category="FALSE_POSITIVE",
                        auth_service=fx["auth"],
                        session_secret=fx["op_secret"],
                    )
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM maintenance_feedback").fetchone()[0], fb_before)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0], aud_before)

                with self.assertRaises(StorageIntegrityError):
                    repo.add_feedback_review(
                        feedback_id=fb_ok.feedback_id,
                        review_status="ACCEPTED",
                        auth_service=fx["auth"],
                        session_secret=fx["admin1_secret"],
                    )
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM feedback_reviews").fetchone()[0], rev_before)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0], aud_before)
            finally:
                repo.close()


@unittest.skipUnless(
    bool(_PG_TEST_DSN) and psycopg is not None,
    "PostgreSQL governance integration requires MHI_TEST_PG_DSN and psycopg",
)
class TestGovernanceFeedbackPostgresIntegration(unittest.TestCase):
    def _reset_pg(self) -> None:
        with psycopg.connect(_PG_TEST_DSN) as conn:
            with conn.transaction():
                for tbl in reversed(MIGRATION_TABLE_ORDER):
                    conn.execute(f"DROP TABLE IF EXISTS {tbl} CASCADE")
                conn.execute("DROP TABLE IF EXISTS schema_migrations CASCADE")
                conn.execute("DROP FUNCTION IF EXISTS mhi_audit_events_immutable() CASCADE")
                conn.execute("DROP FUNCTION IF EXISTS mhi_governance_immutable() CASCADE")

    def setUp(self) -> None:
        self._reset_pg()

    def tearDown(self) -> None:
        self._reset_pg()

    def test_postgres_v2_governance_and_sqlite_v5_migration_cli(self):
        # 1. Direct PostgreSQL v2 governance lifecycle + triggers + RBAC + self-review block
        pg_repo = PostgresTelemetryRepository(dsn=_PG_TEST_DSN)
        pg_repo.initialize()
        try:
            self.assertEqual(POSTGRES_SCHEMA_VERSION, 3)
            self.assertIsInstance(pg_repo, GovernanceRepository)
            fx = _seed_analysis_fixture(pg_repo)
            fb = pg_repo.submit_maintenance_feedback(
                result_id=fx["res1"],
                snapshot_hash=fx["snap1"],
                asset_type="motor",
                asset_id="Motor_01",
                feedback_category="CONFIRMED_FAULT",
                operator_comment="PG confirmed fault",
                client_submission_id="pg-idem-1",
                auth_service=fx["auth"],
                session_secret=fx["op_secret"],
            )
            fb_dup = pg_repo.submit_maintenance_feedback(
                result_id=fx["res1"],
                snapshot_hash=fx["snap1"],
                asset_type="motor",
                asset_id="Motor_01",
                feedback_category="CONFIRMED_FAULT",
                operator_comment="PG confirmed fault",
                client_submission_id="pg-idem-1",
                auth_service=fx["auth"],
                session_secret=fx["op_secret"],
            )
            self.assertEqual(fb.feedback_id, fb_dup.feedback_id)
            rev = pg_repo.add_feedback_review(
                feedback_id=fb.feedback_id,
                review_status="ACCEPTED",
                review_comment="PG accepted",
                auth_service=fx["auth"],
                session_secret=fx["admin1_secret"],
            )
            self.assertEqual(rev.review_status, "ACCEPTED")
            with self.assertRaises(AuthorizationError):
                pg_repo.add_feedback_review(
                    feedback_id=fb.feedback_id,
                    review_status="DISPUTED",
                    auth_service=fx["auth"],
                    session_secret=fx["op_secret"],
                )
        finally:
            pg_repo.close()

        # 2. Reset PG and migrate SQLite v5 -> PostgreSQL v2 via migrate_to_postgres CLI functions
        self._reset_pg()
        with tempfile.TemporaryDirectory() as tmp:
            sq_path = Path(tmp) / "sq_v5.db"
            sq_repo = SQLiteTelemetryRepository(sq_path)
            sq_repo.initialize()
            try:
                fx_sq = _seed_analysis_fixture(sq_repo)
                fb_sq = sq_repo.submit_maintenance_feedback(
                    result_id=fx_sq["res1"],
                    snapshot_hash=fx_sq["snap1"],
                    asset_type="motor",
                    asset_id="Motor_01",
                    feedback_category="FALSE_POSITIVE",
                    auth_service=fx_sq["auth"],
                    session_secret=fx_sq["op_secret"],
                )
                sq_repo.add_feedback_review(
                    feedback_id=fb_sq.feedback_id,
                    review_status="ACCEPTED",
                    auth_service=fx_sq["auth"],
                    session_secret=fx_sq["admin1_secret"],
                )
            finally:
                sq_repo.close()

            sq_conn = open_sqlite_readonly(sq_path)
            try:
                with psycopg.connect(_PG_TEST_DSN) as pg_conn:
                    pg_conn.execute("SET TIME ZONE 'UTC'")
                    pg_conn.commit()
                    mig = run_migration(sq_conn, pg_conn)
                    self.assertEqual(mig["migrated_row_counts"]["maintenance_feedback"], 1)
                    self.assertEqual(mig["migrated_row_counts"]["feedback_reviews"], 1)
                    ver = run_verify_only(sq_conn, pg_conn)
                    self.assertTrue(ver["verified"])
                    self.assertIn("feedback_reviews.seq_id", ver["identity_sequences"])
            finally:
                sq_conn.close()


if __name__ == "__main__":
    unittest.main()
