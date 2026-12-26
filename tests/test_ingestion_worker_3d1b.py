"""Phase 3D.1B: Headless Ingestion Worker Lifecycle & Isolation Tests."""

from __future__ import annotations

import os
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

from src.connectivity.config import AssetSensorMapping, ConnectionConfig
from src.connectivity.ingestion_worker import HeadlessIngestionWorker
from src.connectivity.models import ConnectionProtocol, TelemetryProvenance
from src.connectivity.mqtt_adapter import ReadOnlyMQTTAdapter
from src.connectivity.worker_lock import WorkerLockContentionError, WorkerProcessLock
from src.storage import (
    DatabaseConflictError,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
    StoragePersistenceError,
    WorkerStatusRecord,
)


class _DummyMQTTClient:
    def __init__(self) -> None:
        self.connected = False
        self.subscribed: list[str] = []

    def connect(self, endpoint: str, timeout: float = 5.0) -> None:
        self.connected = True

    def subscribe(self, topic: str) -> None:
        self.subscribed.append(topic)

    def disconnect(self) -> None:
        self.connected = False


class TestHeadlessIngestionWorker3D1B(unittest.TestCase):
    def test_worker_uses_canonical_db_and_rejects_incompatible_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            db_path = base / "canon.db"
            w = HeadlessIngestionWorker(
                environ={"MHI_DB_PATH": str(db_path)},
                heartbeat_interval_sec=0.1,
            )
            w.start(start_heartbeat_thread=False)
            try:
                self.assertEqual(w.resolved_db_path, db_path.resolve())
                self.assertTrue(w.lock_owned)
                self.assertEqual(w.status, "RUNNING")
            finally:
                w.stop()

            # Conflicting MHI_DB_PATH vs MHI_AUTH_DB_PATH -> fails closed without acquiring lock
            w_bad = HeadlessIngestionWorker(
                environ={"MHI_DB_PATH": str(base / "a.db"), "MHI_AUTH_DB_PATH": str(base / "b.db")},
            )
            with self.assertRaises(DatabaseConflictError):
                w_bad.start(start_heartbeat_thread=False)
            self.assertFalse(w_bad.lock_owned)

    def test_failed_lock_acquisition_does_not_init_repo_or_overwrite_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "owned.db"
            w1 = HeadlessIngestionWorker(
                explicit_db_path=db_path,
                heartbeat_interval_sec=0.1,
            )
            w1.start(start_heartbeat_thread=False)
            try:
                w2 = HeadlessIngestionWorker(
                    explicit_db_path=db_path,
                    heartbeat_interval_sec=0.1,
                )
                self.assertNotEqual(w1.instance_id, w2.instance_id)
                with patch.object(SQLiteTelemetryRepository, "initialize") as spy_init:
                    with self.assertRaises(WorkerLockContentionError):
                        w2.start(start_heartbeat_thread=False)
                    spy_init.assert_not_called()

                # First worker's persisted state remains untouched
                st = w1._repo.get_worker_status("default")
                self.assertIsNotNone(st)
                self.assertEqual(st.instance_id, w1.instance_id)
                self.assertEqual(st.status, "RUNNING")
            finally:
                w1.stop()

    def test_startup_heartbeat_graceful_shutdown_and_repeated_stop_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "hb.db"
            cfg = ConnectionConfig(
                connection_id="mqtt_sim_1",
                protocol=ConnectionProtocol.MQTT.value,
                endpoint="mqtt://127.0.0.1:1883",
                asset_mappings=(
                    AssetSensorMapping(
                        source_key="factory/motor1/temp",
                        asset_type="motor",
                        asset_id="Motor_01",
                        sensor_name="temperature",
                        expected_unit="°C",
                    ),
                ),
            )
            adp = ReadOnlyMQTTAdapter(cfg, client=_DummyMQTTClient())
            w = HeadlessIngestionWorker(
                explicit_db_path=db_path,
                heartbeat_interval_sec=0.05,
                adapters=(adp,),
            )
            w.start(start_heartbeat_thread=True)
            hb_before = w._repo.get_worker_status("default").last_heartbeat_utc
            time.sleep(0.18)
            hb_after = w._repo.get_worker_status("default").last_heartbeat_utc
            self.assertGreater(hb_after, hb_before)
            self.assertTrue(w.heartbeat_healthy)

            # Adapter health persisted
            adp_rows = w._repo.list_adapter_health()
            self.assertEqual(len(adp_rows), 1)
            self.assertEqual(adp_rows[0].connection_state, "CONNECTED")

            # Graceful shutdown + repeated stop() safety
            w.stop()
            w.stop()
            self.assertEqual(w.status, "STOPPED")
            self.assertFalse(w.lock_owned)

            repo_chk = SQLiteTelemetryRepository(db_path)
            repo_chk.initialize()
            try:
                final_st = repo_chk.get_worker_status("default")
                self.assertEqual(final_st.status, "STOPPED")
            finally:
                repo_chk.close()

    def test_heartbeat_failure_surfaced_and_init_or_runtime_failure_releases_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "fail.db"

            # 1. Repository initialization failure releases lock
            def _failing_repo(p: Path) -> SQLiteTelemetryRepository:
                r = SQLiteTelemetryRepository(p)
                r.initialize = lambda: (_ for _ in ()).throw(StorageIntegrityError("init boom"))  # type: ignore[method-assign]
                return r

            w_init_fail = HeadlessIngestionWorker(
                explicit_db_path=db_path,
                repository_factory=_failing_repo,
            )
            with self.assertRaises(StorageIntegrityError):
                w_init_fail.start(start_heartbeat_thread=False)
            self.assertFalse(w_init_fail.lock_owned)
            with WorkerProcessLock(db_path) as check_lock:
                self.assertTrue(check_lock.is_owned)

            # 2. Heartbeat persistence failure surfaces unhealthy status
            w_hb = HeadlessIngestionWorker(explicit_db_path=db_path, heartbeat_interval_sec=0.1)
            w_hb.start(start_heartbeat_thread=False)
            try:
                with patch.object(
                    w_hb._repo,
                    "upsert_worker_status",
                    side_effect=StoragePersistenceError("disk readonly"),
                ):
                    ok = w_hb.pulse_heartbeat()
                    self.assertFalse(ok)
                    self.assertFalse(w_hb.heartbeat_healthy)
                    self.assertEqual(w_hb._last_error_code, "StoragePersistenceError")
            finally:
                w_hb.stop(failed=True)
            self.assertFalse(w_hb.lock_owned)

    def test_previous_pid_and_heartbeat_not_trusted_and_crash_restart_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "recover.db"
            # Seed stale RUNNING row from a dead PID without holding OS lock
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            repo.upsert_worker_status(
                WorkerStatusRecord(
                    worker_name="default",
                    instance_id="dead-instance",
                    pid=999999,
                    status="RUNNING",
                    started_at_utc="2026-01-01T00:00:00+00:00",
                    last_heartbeat_utc="2099-01-01T00:00:00+00:00",
                    heartbeat_interval_sec=5.0,
                )
            )
            repo.close()

            # New worker acquires OS lock regardless of stale RUNNING/PID metadata
            w_new = HeadlessIngestionWorker(explicit_db_path=db_path, heartbeat_interval_sec=0.1)
            w_new.start(start_heartbeat_thread=False)
            try:
                st = w_new._repo.get_worker_status("default")
                self.assertEqual(st.instance_id, w_new.instance_id)
                self.assertEqual(st.pid, os.getpid())
                self.assertEqual(st.status, "RUNNING")
            finally:
                w_new.stop()

    def test_worker_isolation_no_streamlit_no_auth_no_approval_no_retention(self):
        # 1. Fresh subprocess: importing worker never imports streamlit or auth
        code = (
            "import sys; "
            "import src.connectivity.ingestion_worker as iw; "
            "assert 'streamlit' not in sys.modules, 'streamlit imported'; "
            "assert 'src.security.auth' not in sys.modules, 'auth imported'; "
            "print('ISOLATED_OK')"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("ISOLATED_OK", res.stdout)

        # 2. Static check on ingestion_worker.py: zero references to forbidden modules/APIs
        worker_src = (PROJECT_ROOT / "src" / "connectivity" / "ingestion_worker.py").read_text(encoding="utf-8")
        for forbidden in (
            "streamlit",
            "AuthService",
            "approve_snapshot",
            "run_approved_analysis",
            "execute_retention_pruning",
            "telemetry_hub",
        ):
            self.assertNotIn(forbidden, worker_src)


if __name__ == "__main__":
    unittest.main()
