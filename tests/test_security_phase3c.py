"""Phase 3C.1: Authentication, Schema v2 Migration & Session Security Tests."""

from datetime import datetime, timedelta, timezone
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
from src.security import (
    AuditAction,
    AuditLogService,
    AuthContext,
    AuthService,
    AuthenticationError,
    AuthorizationError,
    LOCKOUT_DURATION,
    MAX_FAILED_LOGIN_ATTEMPTS,
    MAX_SESSION_LIFETIME,
    PasswordPolicyError,
    Permission,
    Role,
    SESSION_INACTIVITY_TIMEOUT,
    authorize_live_session,
    hash_password,
    hash_session_secret,
    require_permission,
    verify_password,
)
from src.storage import (
    AnalysisResultRecord,
    CURRENT_SCHEMA_VERSION,
    DuplicateEntityError,
    RetentionPolicy,
    SQLiteTelemetryRepository,
    StoragePersistenceError,
)
from src.storage.migrations import _V1_DDL, get_schema_version
from src.telemetry_hub import UnifiedTelemetryHub
from src.auth_dashboard_view import ASSET_MODE_ADMIN
from src.factory_dashboard_views import ASSET_MODE_UNIFIED
from tests._auth_test_helper import attach_test_auth


class TestPhase3C1AuthenticationAndMigration(unittest.TestCase):
    def test_v1_to_v2_migration_preserves_legacy_approvals_as_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "v1_legacy.db"
            # Manually create a v1 database with a legacy approval_token
            conn = sqlite3.connect(str(db_path))
            for stmt in _V1_DDL:
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations (version, applied_at_utc) VALUES (1, '2026-01-01T00:00:00+00:00')"
            )
            conn.execute(
                """
                INSERT INTO analysis_snapshots (
                    snapshot_hash, asset_type, asset_id, alignment_config_json,
                    source_policies_json, trust_report_json, ready_for_approval,
                    blocking_reasons_json, created_at_utc
                ) VALUES ('h1', 'motor', 'Motor_01', '{}', '[]', '{}', 1, '[]', '2026-01-01T00:00:00+00:00')
                """
            )
            conn.execute(
                """
                INSERT INTO approval_tokens (
                    snapshot_hash, asset_type, asset_id, approved_at_utc,
                    alignment_algo_version, units_confirmed
                ) VALUES ('h1', 'motor', 'Motor_01', '2026-01-01T00:01:00+00:00', '2H.v1', 1)
                """
            )
            conn.commit()
            conn.close()

            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                self.assertEqual(get_schema_version(repo._require_conn()), CURRENT_SCHEMA_VERSION)
                row = repo._require_conn().execute(
                    "SELECT approved_by_user_id, approved_by_username, approved_role FROM approval_tokens WHERE snapshot_hash = 'h1'"
                ).fetchone()
                self.assertIsNone(row["approved_by_user_id"])
                self.assertIsNone(row["approved_by_username"])
                self.assertIsNone(row["approved_role"])
            finally:
                repo.close()

    def test_scrypt_salts_password_policy_and_unique_usernames(self):
        h1 = hash_password("StrongPass!1234")
        h2 = hash_password("StrongPass!1234")
        self.assertNotEqual(h1, h2)
        self.assertTrue(h1.startswith("scrypt$"))
        self.assertTrue(verify_password("StrongPass!1234", h1))
        self.assertFalse(verify_password("WrongPass!12345", h1))

        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "auth.db")
            repo.initialize()
            try:
                auth = AuthService(repo)
                auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234")
                adm_sec = auth.login("root_admin", "AdminStrong!1234").session_secret
                with self.assertRaises(PasswordPolicyError):
                    auth.create_user("alice", "short", Role.VIEWER, actor_session_secret=adm_sec)
                with self.assertRaises(PasswordPolicyError):
                    auth.create_user("alice_long_name", "alice_long_name", Role.VIEWER, actor_session_secret=adm_sec)

                u1 = auth.create_user("Alice", "StrongPass!1234", Role.OPERATOR, actor_session_secret=adm_sec)
                self.assertEqual(u1.username, "alice")
                with self.assertRaises(DuplicateEntityError):
                    auth.create_user("alice", "AnotherStrong!1", Role.VIEWER, actor_session_secret=adm_sec)
            finally:
                repo.close()

    def test_bootstrap_restrictions_and_audit_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "boot.db")
            repo.initialize()
            try:
                auth = AuthService(repo)
                self.assertFalse(auth.has_active_administrator())
                admin = auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234")
                self.assertEqual(admin.role, Role.ADMINISTRATOR)
                self.assertTrue(auth.has_active_administrator())

                with self.assertRaises(AuthenticationError):
                    auth.bootstrap_initial_admin("second_admin", "AdminStrong!5678")

                ev = repo._require_conn().execute(
                    "SELECT action, outcome FROM audit_events WHERE actor_user_id = ?",
                    (admin.user_id,),
                ).fetchone()
                self.assertEqual(ev["action"], "USER_CREATED")
                self.assertEqual(ev["outcome"], "SUCCESS")
            finally:
                repo.close()

    def test_login_generic_errors_brute_force_lockout_and_no_plaintext_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "login.db")
            repo.initialize()
            try:
                auth = AuthService(repo)
                t0 = datetime.now(timezone.utc)
                auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234", now_utc=t0)
                adm_sec = auth.login("root_admin", "AdminStrong!1234", now_utc=t0).session_secret
                u_op = auth.create_user("op1", "OperatorPass!123", Role.OPERATOR, actor_session_secret=adm_sec, now_utc=t0)

                # Unknown user and wrong password return identical generic message
                res_unk = auth.login("nobody", "SomePassword!123", now_utc=t0)
                res_bad = auth.login("op1", "WrongPassword!12", now_utc=t0)
                self.assertFalse(res_unk.success)
                self.assertFalse(res_bad.success)
                self.assertEqual(res_unk.error_message, res_bad.error_message)

                # Trigger lockout after MAX_FAILED_LOGIN_ATTEMPTS
                for i in range(MAX_FAILED_LOGIN_ATTEMPTS - 1):
                    auth.login("op1", "WrongPassword!12", now_utc=t0 + timedelta(seconds=i + 1))

                # Even with correct password during lockout, login fails generically
                res_locked = auth.login("op1", "OperatorPass!123", now_utc=t0 + timedelta(minutes=5))
                self.assertFalse(res_locked.success)
                self.assertEqual(res_locked.error_message, res_unk.error_message)

                # After lockout duration expires, correct password succeeds
                res_ok = auth.login(
                    "op1",
                    "OperatorPass!123",
                    now_utc=t0 + LOCKOUT_DURATION + timedelta(seconds=10),
                )
                self.assertTrue(res_ok.success)
                self.assertIsNotNone(res_ok.session_secret)

                # Plaintext session secret must NOT appear in auth_sessions
                stored = repo._require_conn().execute(
                    "SELECT token_hash FROM auth_sessions WHERE user_id = ?",
                    (u_op.user_id,),
                ).fetchone()
                self.assertNotEqual(stored["token_hash"], res_ok.session_secret)
                self.assertEqual(stored["token_hash"], hash_session_secret(res_ok.session_secret))
            finally:
                repo.close()

    def test_session_expiry_inactivity_logout_disable_and_role_change_revocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "sess.db")
            repo.initialize()
            try:
                auth = AuthService(repo)
                t0 = datetime.now(timezone.utc)
                auth.bootstrap_initial_admin("root_admin", "AdminStrong!1234", now_utc=t0)
                adm_sec = auth.login("root_admin", "AdminStrong!1234", now_utc=t0).session_secret
                u = auth.create_user("op1", "OperatorPass!123", Role.OPERATOR, actor_session_secret=adm_sec, now_utc=t0)

                login_res = auth.login("op1", "OperatorPass!123", now_utc=t0)
                sec = login_res.session_secret

                # Valid before inactivity timeout
                ctx = auth.validate_session(sec, now_utc=t0 + timedelta(minutes=10), touch=False)
                self.assertEqual(ctx.user_id, u.user_id)

                # Inactivity timeout (30 min)
                with self.assertRaises(AuthenticationError):
                    auth.validate_session(sec, now_utc=t0 + SESSION_INACTIVITY_TIMEOUT, touch=False)

                # Max lifetime (8h) even if touched
                auth.validate_session(sec, now_utc=t0 + timedelta(minutes=15), touch=True)
                with self.assertRaises(AuthenticationError):
                    auth.validate_session(sec, now_utc=t0 + MAX_SESSION_LIFETIME, touch=False)

                # Role change revokes active session
                sec2 = auth.login("op1", "OperatorPass!123", now_utc=t0).session_secret
                auth.set_user_role(u.user_id, Role.ADMINISTRATOR, actor_session_secret=adm_sec, now_utc=t0 + timedelta(minutes=1))
                with self.assertRaises(AuthenticationError):
                    auth.validate_session(sec2, now_utc=t0 + timedelta(minutes=2))

                # Disabled account revokes active session
                sec3 = auth.login("op1", "OperatorPass!123", now_utc=t0 + timedelta(minutes=3)).session_secret
                auth.disable_user(u.user_id, actor_session_secret=adm_sec, now_utc=t0 + timedelta(minutes=4))
                with self.assertRaises(AuthenticationError):
                    auth.validate_session(sec3, now_utc=t0 + timedelta(minutes=5))

                # Logout revokes session
                u2 = auth.create_user("op2", "OperatorPass!456", Role.OPERATOR, actor_session_secret=adm_sec, now_utc=t0)
                sec4 = auth.login("op2", "OperatorPass!456", now_utc=t0).session_secret
                auth.logout(sec4, now_utc=t0 + timedelta(minutes=1))
                with self.assertRaises(AuthenticationError):
                    auth.validate_session(sec4, now_utc=t0 + timedelta(minutes=2))
                self.assertEqual(u2.role, Role.OPERATOR)
            finally:
                repo.close()


def _motor_rec(sensor: str, val: float, ts: str, msg_id: str) -> NormalizedTelemetryRecord:
    units = {"temperature": "°C", "vibration": "mm/s", "rpm": "RPM"}
    return NormalizedTelemetryRecord(
        asset_type="motor",
        asset_id="Motor_01",
        sensor_name=sensor,
        sensor_value=val,
        expected_unit=units[sensor],
        source_timestamp=ts,
        received_timestamp=ts,
        source_protocol="mqtt",
        source_endpoint_id="mqtt://127.0.0.1:1883",
        source_quality="Good",
        message_id=msg_id,
        is_valid=True,
        is_stale=False,
        is_trusted=True,
        raw_unit=units[sensor],
        source_provenance=TelemetryProvenance.EXTERNAL_MQTT.value,
        unit_verified=True,
        source_timestamp_utc=ts,
        timezone_status="aware_utc_normalized",
        connection_id="conn_1",
    )


class TestPhase3C2RBACApprovalIdentityAndAudit(unittest.TestCase):
    def test_rbac_permission_matrix_and_default_deny(self):
        with self.assertRaises(AuthorizationError):
            require_permission(None, Permission.VIEW_DASHBOARD)
        with self.assertRaises(AuthorizationError):
            require_permission(
                AuthContext("u1", "v1", Role.VIEWER, "s1"),
                "unknown_permission",
            )

        viewer = AuthContext("u1", "v1", Role.VIEWER, "s1")
        operator = AuthContext("u2", "o1", Role.OPERATOR, "s2")
        admin = AuthContext("u3", "a1", Role.ADMINISTRATOR, "s3")

        # Viewer allowed vs denied
        require_permission(viewer, Permission.VIEW_DASHBOARD)
        require_permission(viewer, Permission.VIEW_HISTORIAN)
        require_permission(viewer, Permission.VIEW_REPORTS)
        for p in (
            Permission.PREPARE_SNAPSHOT,
            Permission.APPROVE_SNAPSHOT,
            Permission.RUN_APPROVED_ANALYSIS,
            Permission.MANAGE_USERS,
            Permission.VIEW_AUDIT_LOG,
            Permission.MANAGE_RETENTION,
        ):
            with self.assertRaises(AuthorizationError):
                require_permission(viewer, p)

        # Operator allowed vs denied
        for p in (Permission.PREPARE_SNAPSHOT, Permission.APPROVE_SNAPSHOT, Permission.RUN_APPROVED_ANALYSIS):
            require_permission(operator, p)
        for p in (Permission.MANAGE_USERS, Permission.ASSIGN_ROLES, Permission.VIEW_AUDIT_LOG, Permission.MANAGE_BACKUP_RESTORE):
            with self.assertRaises(AuthorizationError):
                require_permission(operator, p)

        # Administrator allowed all
        for p in Permission:
            require_permission(admin, p)

    def test_approval_execution_identity_viewer_denial_and_live_revalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "rbac.db")
            repo.initialize()
            try:
                auth = AuthService(repo)
                audit = AuditLogService(repo)
                auth.bootstrap_initial_admin("admin1", "AdminPass!12345")
                sec_adm = auth.login("admin1", "AdminPass!12345").session_secret
                u_view = auth.create_user("viewer1", "ViewerPass!1234", Role.VIEWER, actor_session_secret=sec_adm)
                u_op1 = auth.create_user("oper1", "OperatorPass!12", Role.OPERATOR, actor_session_secret=sec_adm)
                u_op2 = auth.create_user("oper2", "OperatorPass!34", Role.OPERATOR, actor_session_secret=sec_adm)

                sec_view = auth.login("viewer1", "ViewerPass!1234").session_secret
                sec_op1 = auth.login("oper1", "OperatorPass!12").session_secret
                sec_op2 = auth.login("oper2", "OperatorPass!34").session_secret
                sec_adm = auth.login("admin1", "AdminPass!12345").session_secret

                hub = UnifiedTelemetryHub(repository=repo)
                recs = []
                for i in range(4):
                    ts = f"2026-12-01T08:0{i}:00+00:00"
                    recs.append(_motor_rec("temperature", 60.0 + 0.1 * i, ts, f"t{i}"))
                    recs.append(_motor_rec("vibration", 2.0 + 0.01 * i, ts, f"v{i}"))
                    recs.append(_motor_rec("rpm", 1450.0 + i, ts, f"r{i}"))
                hub.ingest_records(recs)
                snap = hub.prepare_analysis_snapshot("motor", "Motor_01")

                # Viewer denied approval at backend boundary & audited as PERMISSION_DENIED
                with self.assertRaises(AuthorizationError):
                    hub.approve_snapshot(snap, auth_service=auth, session_secret=sec_view)
                denied_events = audit.query_events(action=AuditAction.PERMISSION_DENIED)
                self.assertGreaterEqual(len(denied_events), 1)

                # Forged/invalid session token rejected
                with self.assertRaises(AuthenticationError):
                    hub.approve_snapshot(snap, auth_service=auth, session_secret="forged-token")

                # Operator 1 approves -> token bound to oper1
                token = hub.approve_snapshot(snap, auth_service=auth, session_secret=sec_op1)
                self.assertEqual(token.approved_by_user_id, u_op1.user_id)
                self.assertEqual(token.approved_by_username, "oper1")
                self.assertEqual(token.approved_role, Role.OPERATOR.value)
                repo.save_prepared_snapshot(snap)
                tok_id = repo.save_approval_token(token)

                # Viewer denied execution
                with self.assertRaises(AuthorizationError):
                    hub.run_approved_analysis(
                        "motor", "Motor_01", approval_token=token, auth_service=auth, session_secret=sec_view
                    )

                # Operator 2 executes -> BOTH approver (oper1) and executor (oper2) preserved!
                res = hub.run_approved_analysis(
                    "motor", "Motor_01", approval_token=token, auth_service=auth, session_secret=sec_op2
                )
                self.assertEqual(res["approved_by_user_id"], u_op1.user_id)
                self.assertEqual(res["approved_by_username"], "oper1")
                self.assertEqual(res["executed_by_user_id"], u_op2.user_id)
                self.assertEqual(res["executed_by_username"], "oper2")
                self.assertEqual(res["executed_role"], Role.OPERATOR.value)

                repo.save_analysis_result(
                    AnalysisResultRecord(
                        snapshot_hash=snap.snapshot_hash,
                        approval_token_id=tok_id,
                        asset_type="motor",
                        asset_id="Motor_01",
                        overall_status=res["motor_analysis"]["overall_status"],
                        maintenance_urgency=res["maintenance_decision"]["urgency"],
                        maintenance_decision_trust=res["trust_report"].maintenance_decision_trust.state,
                        result_payload_json=json.dumps({"ok": True}),
                        executed_by_user_id=res["executed_by_user_id"],
                        executed_by_username=res["executed_by_username"],
                        executed_role=res["executed_role"],
                    )
                )
                persisted_res = repo.get_analysis_results(snap.snapshot_hash)[0]
                self.assertEqual(persisted_res.executed_by_username, "oper2")

                # Administrator CANNOT bypass snapshot-hash validation
                hub.ingest_records([_motor_rec("temperature", 65.0, "2026-12-01T08:10:00+00:00", "t_extra")])
                with self.assertRaises(ValueError):
                    hub.run_approved_analysis(
                        "motor", "Motor_01", approval_token=token, auth_service=auth, session_secret=sec_adm
                    )

                # Role change of oper1 revokes sec_op1 immediately, while persisted token keeps oper1
                auth.set_user_role(u_op1.user_id, Role.VIEWER, actor_session_secret=sec_adm)
                with self.assertRaises(AuthenticationError):
                    authorize_live_session(auth, sec_op1, Permission.VIEW_DASHBOARD)
                persisted_tok = repo.get_approval_tokens(snap.snapshot_hash)[0]
                self.assertEqual(persisted_tok.approved_by_username, "oper1")
                self.assertEqual(persisted_tok.approved_role, Role.OPERATOR.value)
                self.assertEqual(u_view.role, Role.VIEWER)
            finally:
                repo.close()

    def test_legacy_unattributed_approvals_append_only_triggers_atomic_rollback_and_scrubbing(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "audit.db"
            # Legacy v1 DB
            conn = sqlite3.connect(str(db_path))
            for stmt in _V1_DDL:
                conn.execute(stmt)
            conn.execute("INSERT INTO schema_migrations (version, applied_at_utc) VALUES (1, '2026-01-01T00:00:00+00:00')")
            conn.execute(
                """
                INSERT INTO analysis_snapshots (
                    snapshot_hash, asset_type, asset_id, alignment_config_json,
                    source_policies_json, trust_report_json, ready_for_approval,
                    blocking_reasons_json, created_at_utc
                ) VALUES ('leg_h', 'motor', 'Motor_01', '{}', '[]', '{}', 1, '[]', '2026-01-01T00:00:00+00:00')
                """
            )
            conn.execute(
                """
                INSERT INTO approval_tokens (
                    snapshot_hash, asset_type, asset_id, approved_at_utc,
                    alignment_algo_version, units_confirmed
                ) VALUES ('leg_h', 'motor', 'Motor_01', '2026-01-01T00:01:00+00:00', '2H.v1', 1)
                """
            )
            conn.commit()
            conn.close()

            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                legacy_toks = repo.get_approval_tokens("leg_h")
                self.assertEqual(len(legacy_toks), 1)
                self.assertEqual(legacy_toks[0].attribution_label, "legacy_unattributed")

                audit = AuditLogService(repo)
                audit.record_event(
                    action=AuditAction.SECURITY_CONFIG_CHANGED,
                    resource_type="config",
                    resource_id="auth",
                    outcome="SUCCESS",
                    metadata={"password": "leak", "token": "leak", "note": "password=secret123"},
                )
                ev = audit.query_events(action=AuditAction.SECURITY_CONFIG_CHANGED)[0]
                self.assertNotIn("password", ev.metadata)
                self.assertNotIn("token", ev.metadata)
                self.assertNotIn("secret123", ev.metadata.get("note", ""))

                # Append-only triggers block UPDATE and DELETE
                with self.assertRaises(sqlite3.DatabaseError):
                    repo._require_conn().execute("UPDATE audit_events SET outcome = 'TAMPERED'")
                with self.assertRaises(sqlite3.DatabaseError):
                    repo._require_conn().execute("DELETE FROM audit_events")

                # Atomic rollback: if audit fails inside save_approval_token, token is rolled back
                from src.connectivity import AnalysisApprovalToken

                tok = AnalysisApprovalToken("motor", "Motor_01", "leg_h", "2026-12-24T00:00:00+00:00", units_confirmed=True)
                with patch.object(SQLiteTelemetryRepository, "_insert_audit_event_in_tx", side_effect=RuntimeError("audit disk full")):
                    with self.assertRaises(StoragePersistenceError):
                        repo.save_approval_token(tok)
                # Still only the 1 legacy token exists
                self.assertEqual(len(repo.get_approval_tokens("leg_h")), 1)
            finally:
                repo.close()


class TestPhase3C2FailClosedRemediation(unittest.TestCase):
    def _setup_env(self, tmp_dir: Path):
        repo = SQLiteTelemetryRepository(tmp_dir / "remed.db")
        repo.initialize()
        auth = AuthService(repo)
        t0 = datetime.now(timezone.utc)
        adm = auth.bootstrap_initial_admin("admin_root", "AdminStrong!123", now_utc=t0)
        sec_adm = auth.login("admin_root", "AdminStrong!123", now_utc=t0).session_secret
        u_op = auth.create_user("op_user", "OperatorStrong!1", Role.OPERATOR, actor_session_secret=sec_adm, now_utc=t0)
        u_view = auth.create_user("view_user", "ViewerStrong!12", Role.VIEWER, actor_session_secret=sec_adm, now_utc=t0)
        sec_op = auth.login("op_user", "OperatorStrong!1", now_utc=t0).session_secret
        sec_view = auth.login("view_user", "ViewerStrong!12", now_utc=t0).session_secret
        return repo, auth, t0, adm, u_op, u_view, sec_adm, sec_op, sec_view

    def test_hub_approval_and_execution_fail_closed_without_live_auth(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, auth, t0, _adm, u_op, _u_view, sec_adm, sec_op, _sec_view = self._setup_env(Path(tmp))
            try:
                hub = UnifiedTelemetryHub(repository=repo)
                recs = []
                for i in range(4):
                    ts = f"2026-12-01T08:0{i}:00+00:00"
                    recs.append(_motor_rec("temperature", 60.0 + 0.1 * i, ts, f"ht{i}"))
                    recs.append(_motor_rec("vibration", 2.0 + 0.01 * i, ts, f"hv{i}"))
                    recs.append(_motor_rec("rpm", 1450.0 + i, ts, f"hr{i}"))
                hub.ingest_records(recs)
                snap = hub.prepare_analysis_snapshot("motor", "Motor_01")

                # Missing auth_service and/or session_secret MUST fail closed
                with self.assertRaises(AuthenticationError):
                    hub.approve_snapshot(snap, approved_by_user=True)
                with self.assertRaises(AuthenticationError):
                    hub.approve_snapshot(snap, auth_service=auth, session_secret=None)
                with self.assertRaises(AuthenticationError):
                    hub.approve_snapshot(snap, auth_service=auth, session_secret="")
                with self.assertRaises(AuthenticationError):
                    hub.approve_snapshot(snap, auth_service=None, session_secret=sec_op)

                # Valid approval
                tok = hub.approve_snapshot(snap, auth_service=auth, session_secret=sec_op)

                # Execution missing auth_service and/or session_secret MUST fail closed
                with self.assertRaises(AuthenticationError):
                    hub.run_approved_analysis("motor", "Motor_01", approval_token=tok)
                with self.assertRaises(AuthenticationError):
                    hub.run_approved_analysis("motor", "Motor_01", approval_token=tok, auth_service=auth, session_secret=None)
                with self.assertRaises(AuthenticationError):
                    hub.run_approved_analysis("motor", "Motor_01", approval_token=tok, auth_service=None, session_secret=sec_op)

                # Revoked (logged out) session rejected
                sec_op2 = auth.login("op_user", "OperatorStrong!1", now_utc=t0).session_secret
                auth.logout(sec_op2, now_utc=t0 + timedelta(seconds=5))
                with self.assertRaises(AuthenticationError):
                    hub.approve_snapshot(snap, auth_service=auth, session_secret=sec_op2)
                with self.assertRaises(AuthenticationError):
                    hub.run_approved_analysis("motor", "Motor_01", approval_token=tok, auth_service=auth, session_secret=sec_op2)

                # Stale role (demoted to VIEWER) revokes session and blocks execution
                auth.set_user_role(u_op.user_id, Role.VIEWER, actor_session_secret=sec_adm, now_utc=t0 + timedelta(seconds=10))
                with self.assertRaises(AuthenticationError):
                    hub.approve_snapshot(snap, auth_service=auth, session_secret=sec_op)
                with self.assertRaises(AuthenticationError):
                    hub.run_approved_analysis("motor", "Motor_01", approval_token=tok, auth_service=auth, session_secret=sec_op)

                # Disabled account rejected
                auth.disable_user(u_op.user_id, actor_session_secret=sec_adm, now_utc=t0 + timedelta(seconds=15))
                with self.assertRaises(AuthenticationError):
                    hub.run_approved_analysis("motor", "Motor_01", approval_token=tok, auth_service=auth, session_secret=sec_op)
            finally:
                repo.close()

    def test_auth_admin_operations_and_list_users_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, auth, t0, adm, u_op, u_view, sec_adm, sec_op, sec_view = self._setup_env(Path(tmp))
            try:
                initial_count = len(auth.list_users(actor_session_secret=sec_adm, now_utc=t0))

                # list_users fails closed without admin session
                with self.assertRaises(AuthenticationError):
                    auth.list_users()
                with self.assertRaises(AuthorizationError):
                    auth.list_users(actor_session_secret=sec_view, now_utc=t0)
                with self.assertRaises(AuthorizationError):
                    auth.list_users(actor_session_secret=sec_op, now_utc=t0)

                # All 4 admin mutations fail closed without session or with non-admin session
                for bad_sec, exc_type in ((None, AuthenticationError), (sec_view, AuthorizationError), (sec_op, AuthorizationError)):
                    with self.assertRaises(exc_type):
                        auth.create_user("unauth_u", "StrongPass!1234", Role.VIEWER, actor_session_secret=bad_sec, now_utc=t0)
                    with self.assertRaises(exc_type):
                        auth.set_user_role(u_view.user_id, Role.OPERATOR, actor_session_secret=bad_sec, now_utc=t0)
                    with self.assertRaises(exc_type):
                        auth.disable_user(u_op.user_id, actor_session_secret=bad_sec, now_utc=t0)
                    with self.assertRaises(exc_type):
                        auth.admin_reset_password(u_op.user_id, "NewStrong!1234", actor_session_secret=bad_sec, now_utc=t0)

                # DB unchanged after failed calls
                users_after = auth.list_users(actor_session_secret=sec_adm, now_utc=t0)
                self.assertEqual(len(users_after), initial_count)
                self.assertEqual([u.role for u in users_after if u.user_id == u_view.user_id][0], Role.VIEWER)

                # Expired admin session rejected
                with self.assertRaises(AuthenticationError):
                    auth.list_users(actor_session_secret=sec_adm, now_utc=t0 + SESSION_INACTIVITY_TIMEOUT)

                # Audit failure rolls back admin mutation
                with patch.object(SQLiteTelemetryRepository, "_insert_audit_event_in_tx", side_effect=RuntimeError("audit failure")):
                    with self.assertRaises(RuntimeError):
                        auth.create_user("rolled_back", "StrongPass!1234", Role.VIEWER, actor_session_secret=sec_adm, now_utc=t0)
                self.assertEqual(len(auth.list_users(actor_session_secret=sec_adm, now_utc=t0)), initial_count)
                self.assertIsNotNone(adm.user_id)
            finally:
                repo.close()

    def test_retention_execution_requires_live_admin_and_atomic_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            repo, auth, t0, adm, _u_op, _u_view, sec_adm, sec_op, sec_view = self._setup_env(tmp_dir)
            try:
                old_ts = "2026-01-01T08:00:00+00:00"
                now_ref = t0 + timedelta(minutes=1)
                repo.save_telemetry_records([
                    _motor_rec("temperature", 60.0, old_ts, "ret-old-1"),
                ])
                policy = RetentionPolicy(max_age_days=30, archive_before_delete=False)

                # Missing auth context fails closed even with approved_by_operator=True
                with self.assertRaises(AuthenticationError):
                    repo.execute_retention_pruning(policy, dry_run=False, approved_by_operator=True, now_utc=now_ref)
                with self.assertRaises(AuthenticationError):
                    repo.execute_retention_pruning(
                        policy, dry_run=False, approved_by_operator=True, now_utc=now_ref, auth_service=auth, session_secret=None
                    )
                with self.assertRaises(AuthenticationError):
                    repo.execute_retention_pruning(
                        policy, dry_run=False, approved_by_operator=True, now_utc=now_ref, auth_service=None, session_secret=sec_adm
                    )

                # Viewer and Operator denied
                with self.assertRaises(AuthorizationError):
                    repo.execute_retention_pruning(
                        policy, dry_run=False, approved_by_operator=True, now_utc=now_ref, auth_service=auth, session_secret=sec_view
                    )
                with self.assertRaises(AuthorizationError):
                    repo.execute_retention_pruning(
                        policy, dry_run=False, approved_by_operator=True, now_utc=now_ref, auth_service=auth, session_secret=sec_op
                    )

                # Expired admin session rejected
                with self.assertRaises(AuthenticationError):
                    repo.execute_retention_pruning(
                        policy,
                        dry_run=False,
                        approved_by_operator=True,
                        now_utc=t0 + MAX_SESSION_LIFETIME,
                        auth_service=auth,
                        session_secret=sec_adm,
                    )

                # Record still intact
                self.assertEqual(len(repo.get_telemetry_records("motor", "Motor_01")), 1)

                # Audit failure rolls back deletion atomically
                with patch.object(SQLiteTelemetryRepository, "_insert_audit_event_in_tx", side_effect=RuntimeError("audit failure")):
                    with self.assertRaises(StoragePersistenceError):
                        repo.execute_retention_pruning(
                            policy,
                            dry_run=False,
                            approved_by_operator=True,
                            now_utc=now_ref,
                            auth_service=auth,
                            session_secret=sec_adm,
                        )
                self.assertEqual(len(repo.get_telemetry_records("motor", "Motor_01")), 1)

                # Valid Administrator execution succeeds & binds actor into RETENTION_EXECUTED
                rep = repo.execute_retention_pruning(
                    policy,
                    dry_run=False,
                    approved_by_operator=True,
                    now_utc=now_ref,
                    auth_service=auth,
                    session_secret=sec_adm,
                )
                self.assertEqual(rep.deleted_telemetry_count, 1)
                self.assertEqual(len(repo.get_telemetry_records("motor", "Motor_01")), 0)

                audit = AuditLogService(repo)
                ret_events = audit.query_events(action=AuditAction.RETENTION_EXECUTED)
                self.assertEqual(len(ret_events), 1)
                self.assertEqual(ret_events[0].actor_user_id, adm.user_id)
                self.assertEqual(ret_events[0].actor_username, "admin_root")
                self.assertEqual(ret_events[0].actor_role, Role.ADMINISTRATOR.value)
            finally:
                repo.close()


class TestPhase3C3StreamlitAuthAndAdminUI(unittest.TestCase):
    def _create_db_with_users(self, tmp_dir: Path):
        db_path = tmp_dir / "ui_auth.db"
        repo = SQLiteTelemetryRepository(db_path)
        repo.initialize()
        auth = AuthService(repo)
        adm = auth.bootstrap_initial_admin("ui_admin", "AdminStrong!123")
        adm_sec = auth.login("ui_admin", "AdminStrong!123").session_secret
        u_op = auth.create_user("ui_op", "OperatorStrong!1", Role.OPERATOR, actor_session_secret=adm_sec)
        u_view = auth.create_user("ui_view", "ViewerStrong!12", Role.VIEWER, actor_session_secret=adm_sec)
        return db_path, repo, auth, adm, u_op, u_view, adm_sec

    def test_startup_fails_closed_when_db_missing_or_no_admin(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_db = Path(tmp) / "does_not_exist.db"
            with patch.dict(os.environ, {"MHI_AUTH_DB_PATH": str(missing_db)}):
                at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(any("not initialized" in e.value.lower() for e in at.error))
                # Protected sidebar navigation must NOT render
                self.assertEqual(len(at.sidebar.selectbox), 0)
                # No public admin creation form on login screen
                self.assertEqual(len(at.text_input), 0)

            empty_db = Path(tmp) / "no_admin.db"
            repo = SQLiteTelemetryRepository(empty_db)
            repo.initialize()
            repo.close()
            with patch.dict(os.environ, {"MHI_AUTH_DB_PATH": str(empty_db)}):
                at2 = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
                at2.run()
                self.assertFalse(at2.exception)
                self.assertTrue(any("no active administrator" in e.value.lower() for e in at2.error))
                self.assertEqual(len(at2.sidebar.selectbox), 0)

    def test_login_invalid_locked_disabled_valid_and_logout_revocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path, repo, auth, _adm, u_op, _u_view, adm_sec = self._create_db_with_users(Path(tmp))
            repo.close()
            try:
                with patch.dict(os.environ, {"MHI_AUTH_DB_PATH": str(db_path)}):
                    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
                    at.run()
                    self.assertFalse(at.exception)
                    # Unauthenticated: only login form, no protected sidebar
                    self.assertEqual(len(at.sidebar.selectbox), 0)

                    # Invalid password -> generic error
                    at.text_input(key="login_username_input").set_value("ui_op")
                    at.text_input(key="login_password_input").set_value("WrongPassword!12")
                    at.button[0].click().run()
                    self.assertTrue(any("invalid username or password" in e.value.lower() for e in at.error))
                    self.assertNotIn("auth_session_secret", at.session_state)

                    # Valid login -> renders protected dashboard
                    at.text_input(key="login_username_input").set_value("ui_op")
                    at.text_input(key="login_password_input").set_value("OperatorStrong!1")
                    at.button[0].click().run()
                    self.assertFalse(at.exception)
                    self.assertIn("auth_session_secret", at.session_state)
                    self.assertEqual(at.session_state["auth_user_context"]["username"], "ui_op")
                    self.assertGreaterEqual(len(at.sidebar.selectbox), 2)

                    sec_before_logout = at.session_state["auth_session_secret"]
                    # Sign Out -> revokes session in SQLite and clears session state
                    logout_btn = next(b for b in at.sidebar.button if b.key == "auth_logout_btn")
                    logout_btn.click().run()
                    self.assertNotIn("auth_session_secret", at.session_state)
                    self.assertNotIn("auth_user_context", at.session_state)
                    self.assertEqual(len(at.sidebar.selectbox), 0)

                    # Verify session revoked in SQLite
                    r_chk = SQLiteTelemetryRepository(db_path)
                    r_chk.initialize()
                    try:
                        with self.assertRaises(AuthenticationError):
                            AuthService(r_chk).validate_session(sec_before_logout)
                    finally:
                        r_chk.close()
            finally:
                repo_in_state = at.session_state["auth_repository"] if "auth_repository" in at.session_state else None
                if repo_in_state is not None:
                    repo_in_state.close()

    def test_session_revocation_disable_and_role_change_invalidate_streamlit_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path, repo, auth, _adm, u_op, _u_view, adm_sec = self._create_db_with_users(Path(tmp))
            try:
                at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
                op_sec = auth.login("ui_op", "OperatorStrong!1").session_secret
                at.session_state["auth_service"] = auth
                at.session_state["auth_session_secret"] = op_sec
                at.run()
                self.assertFalse(at.exception)
                self.assertGreaterEqual(len(at.sidebar.selectbox), 2)

                # Role changed externally -> next Streamlit rerun rejects stale session
                auth.set_user_role(u_op.user_id, Role.ADMINISTRATOR, actor_session_secret=adm_sec)
                at.run()
                self.assertNotIn("auth_session_secret", at.session_state)
                self.assertEqual(len(at.sidebar.selectbox), 0)

                # Disabled account during active session -> next rerun rejects
                op_sec2 = auth.login("ui_op", "OperatorStrong!1").session_secret
                at.session_state["auth_session_secret"] = op_sec2
                at.run()
                self.assertGreaterEqual(len(at.sidebar.selectbox), 2)
                auth.disable_user(u_op.user_id, actor_session_secret=adm_sec)
                at.run()
                self.assertNotIn("auth_session_secret", at.session_state)
                self.assertEqual(len(at.sidebar.selectbox), 0)
            finally:
                repo.close()

    def test_role_based_navigation_viewer_operator_and_admin_management_ui(self):
        # 1. Viewer cannot see User Administration and cannot prepare/approve in Unified Telemetry
        at_view = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
        view_bundle = attach_test_auth(at_view, role="viewer")
        self.addCleanup(view_bundle.close)
        at_view.run()
        self.assertNotIn(ASSET_MODE_ADMIN, list(at_view.sidebar.selectbox[1].options))
        at_view.sidebar.selectbox[1].set_value(ASSET_MODE_UNIFIED).run()
        next(b for b in at_view.button if b.label == "Load Built-in Pump CSV").click().run()
        prep_btn = next(b for b in at_view.button if b.key == "unified_prepare_snap_btn")
        self.assertTrue(prep_btn.disabled)

        # Direct backend call by Viewer is rejected with AuthorizationError
        with self.assertRaises(AuthorizationError):
            view_bundle.auth.list_users(actor_session_secret=at_view.session_state["auth_session_secret"])

        # 2. Operator cannot see User Administration
        at_op = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
        self.addCleanup(attach_test_auth(at_op, role="operator").close)
        at_op.run()
        self.assertNotIn(ASSET_MODE_ADMIN, list(at_op.sidebar.selectbox[1].options))

        # 3. Administrator sees User Administration and can create/manage users
        at_adm = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
        adm_bundle = attach_test_auth(at_adm, role="admin")
        self.addCleanup(adm_bundle.close)
        at_adm.run()
        self.assertIn(ASSET_MODE_ADMIN, list(at_adm.sidebar.selectbox[1].options))
        at_adm.sidebar.selectbox[1].set_value(ASSET_MODE_ADMIN).run()
        self.assertFalse(at_adm.exception)
        self.assertTrue(any("User & Role Administration" in s.value for s in at_adm.subheader))

        # Admin creates a user through the Admin UI form
        at_adm.text_input(key="admin_create_username").set_value("ui_created_op")
        at_adm.selectbox(key="admin_create_role").set_value("operator")
        at_adm.text_input(key="admin_create_pw").set_value("CreatedStrong!12")
        at_adm.text_input(key="admin_create_pw_confirm").set_value("CreatedStrong!12")
        next(b for b in at_adm.button if b.label == "Create User").click().run()
        self.assertFalse(at_adm.exception)
        created_names = {u.username for u in adm_bundle.auth.list_users(actor_session_secret=adm_bundle.admin_secret)}
        self.assertIn("ui_created_op", created_names)

        # Last-active-Administrator protection in AuthService
        admins = [u for u in adm_bundle.auth.list_users(actor_session_secret=adm_bundle.admin_secret) if u.role == Role.ADMINISTRATOR]
        self.assertEqual(len(admins), 1)
        with self.assertRaises(AuthorizationError):
            adm_bundle.auth.disable_user(admins[0].user_id, actor_session_secret=adm_bundle.admin_secret)
        with self.assertRaises(AuthorizationError):
            adm_bundle.auth.set_user_role(admins[0].user_id, Role.OPERATOR, actor_session_secret=adm_bundle.admin_secret)


if __name__ == "__main__":
    unittest.main()
