"""Stage 3D.3C.1: Backend Configuration, Repository Factory & Audit Cursor Compatibility Tests."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auth_dashboard_view import resolve_auth_services
from src.connectivity.ingestion_worker import HeadlessIngestionWorker, IngestionWorkerConfig
from src.security import AuditAction, AuditLogService, AuthService, AuthenticationError
from src.security.bootstrap_admin import main as bootstrap_admin_main
from src.storage import (
    DatabaseConfigError,
    PostgresConfig,
    PostgresTelemetryRepository,
    SQLiteTelemetryRepository,
    SecurityRepository,
    StoragePersistenceError,
    TelemetryRepository,
    TelemetryWindowQuery,
    UnsupportedBackendError,
    create_repository,
    resolve_db_backend,
    resolve_postgres_config,
)
from src.unified_dashboard_view import query_canonical_historian_page


class TestStage3D3C1BackendConfigAndFactory(unittest.TestCase):
    def test_backend_resolution_and_postgres_config_validation(self):
        self.assertEqual(resolve_db_backend(environ={}), "sqlite")
        self.assertEqual(resolve_db_backend(environ={"MHI_DB_BACKEND": "  SQLITE  "}), "sqlite")
        self.assertEqual(resolve_db_backend(environ={"MHI_DB_BACKEND": "Postgres"}), "postgres")

        with self.assertRaises(UnsupportedBackendError):
            resolve_db_backend(environ={"MHI_DB_BACKEND": "mysql"})
        with self.assertRaises(UnsupportedBackendError):
            resolve_db_backend(explicit_backend="  ")

        # Invalid ports, timeouts, and pool bounds fail
        with self.assertRaises(DatabaseConfigError):
            PostgresConfig(host="db.local", dbname="mhi", user="mhi_app", port=0)
        with self.assertRaises(DatabaseConfigError):
            PostgresConfig(host="db.local", dbname="mhi", user="mhi_app", port=70000)
        with self.assertRaises(DatabaseConfigError):
            PostgresConfig(host="db.local", dbname="mhi", user="mhi_app", connect_timeout_sec=0)
        with self.assertRaises(DatabaseConfigError):
            PostgresConfig(host="db.local", dbname="mhi", user="mhi_app", statement_timeout_ms=10)
        with self.assertRaises(DatabaseConfigError):
            PostgresConfig(host="db.local", dbname="mhi", user="mhi_app", pool_min_size=5, pool_max_size=2)
        with self.assertRaises(DatabaseConfigError):
            PostgresConfig(host="db.local", dbname="mhi", user="mhi_app", sslmode="bogus")

        # Production rejects insecure TLS and missing password; never exposes secret in repr/errors
        secret_pw = "SuperSecretPgPassword!999"
        base_pg_env = {
            "MHI_PG_HOST": "pg.internal",
            "MHI_PG_DBNAME": "mhi_prod",
            "MHI_PG_USER": "mhi_app",
            "MHI_PG_PASSWORD": secret_pw,
        }
        with self.assertRaises(DatabaseConfigError):
            resolve_postgres_config(environ={**base_pg_env, "MHI_PG_SSLMODE": "disable"}, environment="production")
        with self.assertRaises(DatabaseConfigError):
            resolve_postgres_config(environ={**base_pg_env, "MHI_PG_SSLMODE": "prefer"}, environment="production")
        with self.assertRaises(DatabaseConfigError):
            resolve_postgres_config(
                environ={"MHI_PG_HOST": "pg.internal", "MHI_PG_DBNAME": "mhi_prod", "MHI_PG_USER": "mhi_app", "MHI_PG_SSLMODE": "verify-full"},
                environment="production",
            )

        pg_cfg = resolve_postgres_config(environ={**base_pg_env, "MHI_PG_SSLMODE": "verify-full"}, environment="production")
        self.assertEqual(pg_cfg.sslmode, "verify-full")
        self.assertEqual(pg_cfg.resolve_password(base_pg_env), secret_pw)
        self.assertNotIn(secret_pw, repr(pg_cfg))
        self.assertNotIn(secret_pw, str(pg_cfg))

    def test_repository_factory_sqlite_and_explicit_postgres_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "factory.db"
            repo = create_repository(explicit_db_path=db_path, initialize=True)
            try:
                self.assertIsInstance(repo, SQLiteTelemetryRepository)
                self.assertIsInstance(repo, TelemetryRepository)
                self.assertIsInstance(repo, SecurityRepository)
                self.assertTrue(repo.check_storage_health().healthy)
            finally:
                repo.close()

            pg_env = {
                "MHI_DB_BACKEND": "postgres",
                "MHI_PG_HOST": "127.0.0.1",
                "MHI_PG_PORT": "59999",
                "MHI_PG_DBNAME": "mhi",
                "MHI_PG_USER": "mhi_app",
                "MHI_PG_PASSWORD": "pw",
                "MHI_PG_CONNECT_TIMEOUT_SEC": "1",
            }
            pg_repo = create_repository(environ=pg_env)
            self.assertIsInstance(pg_repo, PostgresTelemetryRepository)
            self.assertIsInstance(pg_repo, TelemetryRepository)
            self.assertIsInstance(pg_repo, SecurityRepository)

    def test_no_circular_imports_in_fresh_subprocess(self):
        code = (
            "import src.storage.factory\n"
            "import src.storage\n"
            "import src.connectivity.ingestion_worker\n"
            "import src.auth_dashboard_view\n"
            "import src.unified_dashboard_view\n"
            "print('OK')\n"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        self.assertEqual(res.stdout.strip(), "OK")

    def test_entry_points_use_factory_and_preserve_isolation(self):
        pg_env = {
            "MHI_DB_BACKEND": "postgres",
            "MHI_PG_HOST": "127.0.0.1",
            "MHI_PG_PORT": "59999",
            "MHI_PG_DBNAME": "mhi",
            "MHI_PG_USER": "mhi_app",
            "MHI_PG_PASSWORD": "pw",
            "MHI_PG_CONNECT_TIMEOUT_SEC": "1",
        }
        # Worker rejects postgres cleanly without silent SQLite fallback
        w_pg = HeadlessIngestionWorker(environ=pg_env, config=IngestionWorkerConfig(heartbeat_interval_sec=0.2))
        with self.assertRaises(UnsupportedBackendError):
            w_pg.start(start_heartbeat_thread=False)

        # Custom repository_factory DI still works
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "di_worker.db"
            init_repo = SQLiteTelemetryRepository(db_path)
            init_repo.initialize()
            init_repo.close()

            injected_called = []

            def _custom_factory(p: Path) -> SQLiteTelemetryRepository:
                injected_called.append(p)
                return SQLiteTelemetryRepository(p)

            w_di = HeadlessIngestionWorker(
                explicit_db_path=db_path,
                repository_factory=_custom_factory,
                config=IngestionWorkerConfig(heartbeat_interval_sec=0.2),
            )
            w_di.start(start_heartbeat_thread=False)
            w_di.stop()
            self.assertEqual(len(injected_called), 1)

        # bootstrap_admin attempts PostgreSQL (no silent SQLite fallback) and fails closed when unreachable
        with patch.dict(os.environ, pg_env, clear=False):
            with self.assertRaises(StoragePersistenceError):
                bootstrap_admin_main(["--username", "root_admin"])

            # Dashboard auth bootstrap fails closed when PostgreSQL is unreachable
            auth_s, audit_s, err = resolve_auth_services(Path(tempfile.gettempdir()) / "unused.db")
            self.assertIsNone(auth_s)
            self.assertIsNone(audit_s)
            self.assertIsNotNone(err)

        # Historian fails closed without auth
        with self.assertRaises(AuthenticationError):
            query_canonical_historian_page(TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"))

    def test_audit_cursor_after_seq_id_and_after_rowid_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = create_repository(explicit_db_path=Path(tmp) / "audit_cursor.db", initialize=True)
            try:
                audit = AuditLogService(repo)
                same_ts = "2026-12-24T10:00:00+00:00"
                ids = [
                    audit.record_event(
                        action=AuditAction.LOGIN_SUCCESS,
                        resource_type="auth_session",
                        resource_id=f"s-{i}",
                        occurred_at_utc=same_ts,
                    )
                    for i in range(5)
                ]

                # Paginate with new after_seq_id
                collected_seq: list[str] = []
                cur_seq: tuple[str, int] | None = None
                while True:
                    page, cur_seq = audit.query_events_chronological(
                        after_occurred_at_utc=cur_seq[0] if cur_seq else None,
                        after_seq_id=cur_seq[1] if cur_seq else None,
                        limit=2,
                    )
                    collected_seq.extend(e.event_id for e in page)
                    if cur_seq is None:
                        break
                self.assertEqual(collected_seq, ids)

                # Paginate with legacy after_rowid
                collected_row: list[str] = []
                cur_row: tuple[str, int] | None = None
                while True:
                    page, cur_row = audit.query_events_chronological(
                        after_occurred_at_utc=cur_row[0] if cur_row else None,
                        after_rowid=cur_row[1] if cur_row else None,
                        limit=2,
                    )
                    collected_row.extend(e.event_id for e in page)
                    if cur_row is None:
                        break
                self.assertEqual(collected_row, ids)

                # Ambiguous simultaneous parameters fail explicitly
                with self.assertRaises(ValueError):
                    audit.query_events_chronological(
                        after_occurred_at_utc=same_ts,
                        after_seq_id=1,
                        after_rowid=1,
                    )
            finally:
                repo.close()


if __name__ == "__main__":
    unittest.main()
