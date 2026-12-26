"""Stage 3D.3A: Repository & Security Decoupling Tests."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity.ingestion_worker import _is_transient_db_error
from src.connectivity.models import NormalizedTelemetryRecord, TelemetryProvenance
from src.security import (
    AuditAction,
    AuditLogService,
    AuthService,
    AuthorizationError,
    Role,
    prepare_audit_event_payload,
)
from src.storage import (
    DuplicateEntityError,
    SQLiteTelemetryRepository,
    SecurityRepository,
    StorageIntegrityError,
    StoragePersistenceError,
    StorageTransientError,
)


class TestStage3D3ARepositoryDecoupling(unittest.TestCase):
    def test_no_direct_sqlite3_imports_in_decoupled_modules(self):
        for rel in (
            "src/security/auth.py",
            "src/security/audit_log.py",
            "src/auth_dashboard_view.py",
            "src/connectivity/ingestion_worker.py",
        ):
            src = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("import sqlite3", src, f"{rel} should not import sqlite3 directly")

    def test_sqlite_repository_implements_security_repository_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "sec.db")
            repo.initialize()
            try:
                self.assertIsInstance(repo, SecurityRepository)
                auth = AuthService(repo)
                audit = AuditLogService(repo)

                adm = auth.bootstrap_initial_admin("root_admin", "AdminStrong!123")
                adm_sec = auth.login("root_admin", "AdminStrong!123").session_secret
                self.assertIsNotNone(adm_sec)

                # Duplicate username raises DuplicateEntityError (not raw sqlite3.IntegrityError)
                with self.assertRaises(DuplicateEntityError):
                    auth.create_user("root_admin", "AdminStrong!456", Role.VIEWER, actor_session_secret=adm_sec)

                # Last-active-Administrator protection enforced atomically
                with self.assertRaises(AuthorizationError):
                    auth.disable_user(adm.user_id, actor_session_secret=adm_sec)
                with self.assertRaises(AuthorizationError):
                    auth.set_user_role(adm.user_id, Role.OPERATOR, actor_session_secret=adm_sec)

                # Audit chronological keyset pagination & append-only triggers
                events, cur = audit.query_events_chronological(limit=1)
                self.assertEqual(len(events), 1)
                self.assertIsNotNone(cur)
                events2, _cur2 = audit.query_events_chronological(
                    after_occurred_at_utc=cur[0],
                    after_rowid=cur[1],
                    limit=10,
                )
                self.assertGreaterEqual(len(events2), 1)

                with self.assertRaises(sqlite3.DatabaseError):
                    repo._require_conn().execute("DELETE FROM audit_events")
            finally:
                repo.close()

    def test_sqlite_error_mapping_and_transient_classification(self):
        self.assertTrue(_is_transient_db_error(StorageTransientError("locked")))
        self.assertFalse(_is_transient_db_error(StorageIntegrityError("corrupt")))
        self.assertFalse(_is_transient_db_error(DuplicateEntityError("dup")))
        self.assertFalse(_is_transient_db_error(StoragePersistenceError("generic")))

        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "err.db")
            repo.initialize()
            try:
                rec = NormalizedTelemetryRecord(
                    asset_type="motor",
                    asset_id="Motor_01",
                    sensor_name="temperature",
                    sensor_value=60.0,
                    expected_unit="°C",
                    source_timestamp="2026-12-01T08:00:00+00:00",
                    received_timestamp="2026-12-01T08:00:01+00:00",
                    source_protocol="mqtt",
                    source_endpoint_id="mqtt://127.0.0.1:1883",
                    source_quality="Good",
                    message_id="m1",
                    is_valid=True,
                    is_stale=False,
                    is_trusted=True,
                    source_provenance=TelemetryProvenance.EXTERNAL_MQTT.value,
                    unit_verified=True,
                    source_timestamp_utc="2026-12-01T08:00:00+00:00",
                    timezone_status="aware_utc_normalized",
                    connection_id="c1",
                )
                # Map sqlite3.OperationalError("database is locked") -> StorageTransientError
                with patch.object(
                    repo,
                    "_require_conn",
                    side_effect=lambda: _RaisingConn(sqlite3.OperationalError("database is locked")),
                ):
                    with self.assertRaises(StorageTransientError):
                        repo.save_telemetry_records([rec])
            finally:
                repo.close()


    def test_audit_separation_and_no_raw_sql_in_audit_log_service(self):
        audit_src = (PROJECT_ROOT / "src" / "security" / "audit_log.py").read_text(encoding="utf-8")
        for forbidden in ("INSERT INTO", "SELECT ", "UPDATE ", "DELETE ", "conn.execute"):
            self.assertNotIn(forbidden, audit_src)

        payload = prepare_audit_event_payload(
            action=AuditAction.USER_CREATED,
            resource_type="user",
            resource_id="u-1",
            actor_user_id="admin-1",
            actor_username="root_admin\n",
            actor_role="administrator",
            metadata={"password": "secret", "role": "viewer"},
        )
        self.assertTrue(payload["event_id"])
        self.assertIn("T", payload["occurred_at_utc"])
        self.assertEqual(payload["action"], "USER_CREATED")
        self.assertNotIn("password", payload["metadata"])
        self.assertEqual(payload["metadata"]["role"], "viewer")

        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "audit_sep.db")
            repo.initialize()
            try:
                eid = repo.append_audit_event(
                    action="USER_CREATED",
                    resource_type="user",
                    resource_id="u-1",
                    metadata={"role": "viewer"},
                )
                rows = repo.query_audit_events(action="USER_CREATED", limit=10)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["event_id"], eid)
                with self.assertRaises(sqlite3.DatabaseError):
                    repo._require_conn().execute("UPDATE audit_events SET outcome = 'TAMPERED'")
                with self.assertRaises(sqlite3.DatabaseError):
                    repo._require_conn().execute("DELETE FROM audit_events")
            finally:
                repo.close()

    def test_no_duplicate_methods_in_sqlite_repository(self):
        repo_src = (PROJECT_ROOT / "src" / "storage" / "sqlite_repository.py").read_text(encoding="utf-8")
        tree = ast.parse(repo_src)
        cls = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SQLiteTelemetryRepository"
        )
        seen: dict[str, int] = {}
        duplicates: list[str] = []
        for item in cls.body:
            if isinstance(item, ast.FunctionDef):
                if item.name in seen:
                    duplicates.append(f"{item.name} (L{seen[item.name]} & L{item.lineno})")
                else:
                    seen[item.name] = item.lineno
        self.assertEqual(duplicates, [])

    def test_security_write_exception_mapping_and_atomic_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "exc_map.db")
            repo.initialize()
            try:
                # IntegrityError (non-unique FK violation) -> StorageIntegrityError
                with self.assertRaises(StorageIntegrityError):
                    repo.create_auth_session_tx(
                        session_id="s-fk",
                        token_hash="th-fk",
                        user_id="nonexistent-user",
                        username="ghost",
                        role="viewer",
                        now_iso="2026-12-24T00:00:00+00:00",
                        expires_iso="2026-12-24T01:00:00+00:00",
                    )

                # Unique constraint -> DuplicateEntityError
                repo.bootstrap_initial_admin_tx(
                    user_id="adm-1",
                    username="root_admin",
                    password_hash="hash-1",
                    now_iso="2026-12-24T00:00:00+00:00",
                )
                with self.assertRaises(DuplicateEntityError):
                    repo.create_user_tx(
                        user_id="u-dup",
                        username="root_admin",
                        password_hash="hash-2",
                        role="viewer",
                        must_change_password=False,
                        now_iso="2026-12-24T00:00:00+00:00",
                        actor_user_id="adm-1",
                        actor_username="root_admin",
                        actor_role="administrator",
                    )

                # OperationalError: locked/busy -> StorageTransientError
                locked_err = repo._map_sqlite_write_error(
                    sqlite3.OperationalError("database is locked"), "test_ctx"
                )
                self.assertIsInstance(locked_err, StorageTransientError)

                # OperationalError: disk full / no such table -> NOT StorageTransientError
                disk_full_err = repo._map_sqlite_write_error(
                    sqlite3.OperationalError("database or disk is full"), "test_ctx"
                )
                self.assertIsInstance(disk_full_err, StoragePersistenceError)
                self.assertNotIsInstance(disk_full_err, StorageTransientError)

                missing_tbl_err = repo._map_sqlite_write_error(
                    sqlite3.OperationalError("no such table: users"), "test_ctx"
                )
                self.assertIsInstance(missing_tbl_err, StoragePersistenceError)
                self.assertNotIsInstance(missing_tbl_err, StorageTransientError)

                # Unexpected RuntimeError / TypeError propagate unchanged after rollback
                with patch.object(
                    SQLiteTelemetryRepository,
                    "_insert_audit_event_in_tx",
                    side_effect=RuntimeError("unexpected runtime"),
                ):
                    with self.assertRaises(RuntimeError):
                        repo.create_user_tx(
                            user_id="u-rb-1",
                            username="rb_user_1",
                            password_hash="hash-rb1",
                            role="viewer",
                            must_change_password=False,
                            now_iso="2026-12-24T00:00:00+00:00",
                            actor_user_id="adm-1",
                            actor_username="root_admin",
                            actor_role="administrator",
                        )
                self.assertIsNone(repo.get_user_by_username("rb_user_1"))

                with patch.object(
                    SQLiteTelemetryRepository,
                    "_insert_audit_event_in_tx",
                    side_effect=TypeError("unexpected type"),
                ):
                    with self.assertRaises(TypeError):
                        repo.create_auth_session_tx(
                            session_id="s-rb",
                            token_hash="th-rb",
                            user_id="adm-1",
                            username="root_admin",
                            role="administrator",
                            now_iso="2026-12-24T00:00:00+00:00",
                            expires_iso="2026-12-24T01:00:00+00:00",
                        )
                self.assertIsNone(repo.get_session_with_user("th-rb"))
            finally:
                repo.close()


class _RaisingConn:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def execute(self, *args, **kwargs):
        if args and args[0] == "BEGIN IMMEDIATE":
            return None
        raise self._exc

    def rollback(self):
        return None


if __name__ == "__main__":
    unittest.main()
