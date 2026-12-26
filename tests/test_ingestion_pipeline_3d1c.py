"""Phase 3D.1C: Bounded Ingestion, Backpressure, Persistence, Recovery & Dashboard Tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity.base import BaseTelemetryAdapter
from src.connectivity.config import AssetSensorMapping, ConnectionConfig
from src.connectivity.ingestion_worker import HeadlessIngestionWorker, IngestionWorkerConfig
from src.connectivity.models import (
    ConnectionProtocol,
    ConnectionState,
    ConnectionStatusSnapshot,
    NormalizedTelemetryRecord,
    TelemetryProvenance,
)
from src.connectivity.mqtt_adapter import ReadOnlyMQTTAdapter
from src.connectivity.opcua_adapter import ReadOnlyOPCUAAdapter
from src.factory_dashboard_views import ASSET_MODE_UNIFIED
from src.storage import SQLiteTelemetryRepository, StorageIntegrityError, StorageTransientError, WorkerStatusRecord
from src.unified_dashboard_view import read_worker_health_snapshot
from tests._auth_test_helper import attach_test_auth


def _rec(msg_id: str, *, val: float = 60.0, ts: str = "2026-12-01T08:00:00+00:00") -> NormalizedTelemetryRecord:
    return NormalizedTelemetryRecord(
        asset_type="motor",
        asset_id="Motor_01",
        sensor_name="temperature",
        sensor_value=val,
        expected_unit="°C",
        source_timestamp=ts,
        received_timestamp=ts,
        source_protocol="mqtt",
        source_endpoint_id="mqtt://127.0.0.1:1883",
        source_quality="Good",
        message_id=msg_id,
        is_valid=True,
        is_stale=False,
        is_trusted=True,
        source_provenance=TelemetryProvenance.EXTERNAL_MQTT.value,
        unit_verified=True,
        source_timestamp_utc=ts,
        timezone_status="aware_utc_normalized",
        connection_id="mqtt_1",
    )


class _PauseAwareAdapter(BaseTelemetryAdapter):
    def __init__(self, cid: str = "adp_1", *, fail_connect: bool = False, fail_pause: bool = False) -> None:
        cfg = ConnectionConfig(
            connection_id=cid,
            protocol=ConnectionProtocol.MQTT.value,
            endpoint="mqtt://user:secretpass@127.0.0.1:1883",
            asset_mappings=(
                AssetSensorMapping(
                    source_key="t/1",
                    asset_type="motor",
                    asset_id="Motor_01",
                    sensor_name="temperature",
                    expected_unit="°C",
                ),
            ),
        )
        super().__init__(cfg)
        self.fail_connect = fail_connect
        self.fail_pause = fail_pause
        self.connected = False
        self.disconnected = False
        self.paused = False
        self.pause_calls = 0
        self.resume_calls = 0
        self.queued: list[NormalizedTelemetryRecord] = []

    def connect(self) -> bool:
        if self.fail_connect:
            return False
        self.connected = True
        return True

    def disconnect(self) -> None:
        self.connected = False
        self.disconnected = True

    def pause_polling(self) -> None:
        self.pause_calls += 1
        if self.fail_pause:
            raise RuntimeError("pause failed password=leak")
        self.paused = True

    def resume_polling(self) -> None:
        self.resume_calls += 1
        self.paused = False

    def read_telemetry(self) -> list[NormalizedTelemetryRecord]:
        items = list(self.queued)
        self.queued.clear()
        return items

    def get_status(self) -> ConnectionStatusSnapshot:
        return ConnectionStatusSnapshot(
            connection_id=self._config.connection_id,
            protocol=self._config.protocol,
            endpoint_id=self._config.endpoint,
            state=ConnectionState.CONNECTED if self.connected else ConnectionState.DISCONNECTED,
            last_successful_communication=None,
            last_error="secret=topsecret" if self.fail_connect else None,
            reconnection_count=0,
            asset_mappings=self._config.asset_mappings,
        )

    def get_last_error(self) -> str | None:
        return None


class _MockMQTTClient:
    def __init__(self) -> None:
        self.msgs: list[tuple[str, bytes]] = []

    def connect(self, endpoint: str, timeout: float = 5.0) -> None:
        return None

    def subscribe(self, topic: str) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def poll_messages(self, timeout: float = 5.0) -> list[tuple[str, bytes]]:
        out = list(self.msgs)
        self.msgs.clear()
        return out


class _MockOPCUAClient:
    def __init__(self, payloads: dict[str, dict]) -> None:
        self.payloads = payloads

    def connect(self, endpoint: str, timeout: float = 5.0) -> None:
        return None

    def disconnect(self) -> None:
        return None

    def read_node(self, node_id: str, timeout: float = 5.0) -> dict:
        return self.payloads[node_id]


class TestStage3D1CIngestionPipeline(unittest.TestCase):
    def test_config_validation_rejects_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            IngestionWorkerConfig(queue_capacity=0)
        with self.assertRaises(ValueError):
            IngestionWorkerConfig(queue_capacity=10, high_water_threshold=5, low_water_threshold=5)
        with self.assertRaises(ValueError):
            IngestionWorkerConfig(queue_capacity=10, high_water_threshold=11, low_water_threshold=2)

    def test_bounded_queue_reject_newest_thread_safety_and_counter_semantics(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "q.db"
            cfg = IngestionWorkerConfig(
                queue_capacity=5,
                high_water_threshold=4,
                low_water_threshold=2,
                batch_size=3,
                heartbeat_interval_sec=5.0,
            )
            w = HeadlessIngestionWorker(explicit_db_path=db_path, config=cfg)
            w.start(start_heartbeat_thread=False)
            try:
                # Thread-safe concurrent submission exceeding capacity=5
                def _submit_many(prefix: str):
                    for i in range(4):
                        w.submit_record(_rec(f"{prefix}-{i}"))

                t1 = threading.Thread(target=_submit_many, args=("a",))
                t2 = threading.Thread(target=_submit_many, args=("b",))
                t1.start()
                t2.start()
                t1.join()
                t2.join()

                c = w.get_counters()
                self.assertEqual(c["received_count"], 8)
                self.assertEqual(c["staged_count"], 5)
                self.assertEqual(c["rejected_count"], 3)
                # Not committed before flush!
                self.assertEqual(c["committed_count"], 0)

                # Flush 3 records
                res1 = w.flush_batch_once()
                self.assertEqual(res1["inserted"], 3)
                c = w.get_counters()
                self.assertEqual(c["committed_count"], 3)
                self.assertEqual(c["staged_count"], 2)

                # Submit duplicate of already committed record -> duplicate_count increments, not committed_count
                first_id = w._repo.get_telemetry_records("motor", "Motor_01")[0].message_id
                self.assertTrue(w.submit_record(_rec(first_id)))
                w.flush_batch_once()
                c2 = w.get_counters()
                self.assertEqual(c2["committed_count"], 5)
                self.assertEqual(c2["duplicate_count"], 1)
            finally:
                w.stop()

    def test_backpressure_hysteresis_pause_resume_and_pause_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "bp.db"
            adp = _PauseAwareAdapter()
            cfg = IngestionWorkerConfig(
                queue_capacity=10,
                high_water_threshold=6,
                low_water_threshold=2,
                batch_size=3,
            )
            w = HeadlessIngestionWorker(explicit_db_path=db_path, config=cfg, adapters=(adp,))
            w.start(start_heartbeat_thread=False)
            try:
                # 5 records -> below high-water (6), not paused
                w.submit_records([_rec(f"m{i}") for i in range(5)])
                self.assertFalse(w.polling_paused)
                self.assertFalse(adp.paused)

                # 6th record -> reaches high-water, pauses adapter
                w.submit_record(_rec("m5"))
                self.assertTrue(w.polling_paused)
                self.assertTrue(adp.paused)
                self.assertEqual(w.status, "PAUSED_BACKPRESSURE")

                # Flush 3 -> 3 remaining (> low_water 2): hysteresis keeps polling paused!
                w.flush_batch_once()
                self.assertTrue(w.polling_paused)
                self.assertTrue(adp.paused)

                # Flush remaining 3 -> 0 remaining (<= low_water 2): resumes polling!
                w.flush_batch_once()
                self.assertFalse(w.polling_paused)
                self.assertFalse(adp.paused)
                self.assertEqual(w.status, "RUNNING")
            finally:
                w.stop()

            # Adapter pause exception is surfaced & redacted
            adp_err = _PauseAwareAdapter("adp_err", fail_pause=True)
            w2 = HeadlessIngestionWorker(explicit_db_path=db_path, config=cfg, adapters=(adp_err,))
            w2.start(start_heartbeat_thread=False)
            try:
                w2.submit_records([_rec(f"e{i}") for i in range(6)])
                self.assertEqual(w2.status, "DEGRADED")
                self.assertEqual(w2._last_error_code, "RuntimeError")
                self.assertNotIn("leak", w2._last_error_summary)
            finally:
                w2.stop()

    def test_transient_retry_recovery_and_permanent_failure_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "retry.db"
            cfg = IngestionWorkerConfig(
                queue_capacity=10,
                high_water_threshold=8,
                low_water_threshold=4,
                batch_size=5,
                max_transient_retries=1,
                retry_delay_sec=0.01,
            )
            w = HeadlessIngestionWorker(explicit_db_path=db_path, config=cfg)
            w.start(start_heartbeat_thread=False)
            try:
                w.submit_records([_rec("r1"), _rec("r2")])

                # 1. Transient StorageTransientError exhausts 1 retry -> failed_count=2, records stay staged
                with patch.object(
                    w._repo,
                    "save_telemetry_records",
                    side_effect=StorageTransientError("database is locked"),
                ):
                    res_fail = w.flush_batch_once()
                self.assertEqual(res_fail["failed"], 2)
                c = w.get_counters()
                self.assertEqual(c["failed_count"], 2)
                self.assertEqual(c["committed_count"], 0)
                self.assertEqual(c["staged_count"], 2)
                self.assertEqual(w.status, "DEGRADED")

                # 2. Subsequent flush succeeds -> recovered_count=2, committed_count=2
                res_ok = w.flush_batch_once()
                self.assertEqual(res_ok["inserted"], 2)
                c2 = w.get_counters()
                self.assertEqual(c2["committed_count"], 2)
                self.assertEqual(c2["recovered_count"], 2)
                self.assertEqual(c2["staged_count"], 0)

                # 3. Permanent StorageIntegrityError is NOT retried and sets FAILED
                w.submit_record(_rec("perm-1"))
                with patch.object(
                    w._repo,
                    "save_telemetry_records",
                    side_effect=StorageIntegrityError("corrupt"),
                ) as spy_save:
                    res_perm = w.flush_batch_once()
                self.assertEqual(spy_save.call_count, 1)
                self.assertEqual(res_perm["failed"], 1)
                self.assertEqual(w.status, "FAILED")
                self.assertEqual(w.get_counters()["staged_count"], 1)
            finally:
                w.stop()

    def test_mqtt_and_opcua_integration_redaction_partial_startup_and_drain_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "adapters.db"

            # 1. Partial startup failure disconnects previously connected adapter
            good_adp = _PauseAwareAdapter("good_1")
            bad_adp = _PauseAwareAdapter("bad_1", fail_connect=True)
            w_partial = HeadlessIngestionWorker(
                explicit_db_path=db_path,
                adapters=(good_adp, bad_adp),
            )
            w_partial.start(start_heartbeat_thread=False)
            self.assertEqual(w_partial.status, "DEGRADED")
            adp_states = {r.connection_id: r for r in w_partial._repo.list_adapter_health()}
            self.assertNotIn("secretpass", adp_states["good_1"].endpoint_redacted)
            self.assertNotIn("topsecret", adp_states["bad_1"].last_failure_reason_redacted or "")
            w_partial.stop()
            self.assertTrue(good_adp.disconnected)

            # 2. Real ReadOnlyMQTTAdapter + ReadOnlyOPCUAAdapter ingestion into SQLite
            mqtt_cfg = ConnectionConfig(
                connection_id="mqtt_real_mock",
                protocol=ConnectionProtocol.MQTT.value,
                endpoint="mqtt://127.0.0.1:1883",
                asset_mappings=(
                    AssetSensorMapping(
                        source_key="factory/m1/temp",
                        asset_type="motor",
                        asset_id="Motor_01",
                        sensor_name="temperature",
                        expected_unit="°C",
                    ),
                ),
            )
            mqtt_client = _MockMQTTClient()
            mqtt_client.msgs.append(
                ("factory/m1/temp", json.dumps({"value": 64.0, "timestamp": "2026-12-01T08:00:00+00:00", "unit": "°C", "message_id": "m-1"}).encode("utf-8"))
            )
            mqtt_adp = ReadOnlyMQTTAdapter(mqtt_cfg, client=mqtt_client)

            opc_cfg = ConnectionConfig(
                connection_id="opc_real_mock",
                protocol=ConnectionProtocol.OPCUA.value,
                endpoint="opc.tcp://127.0.0.1:4840",
                asset_mappings=(
                    AssetSensorMapping(
                        source_key="ns=2;s=Motor1.Vib",
                        asset_type="motor",
                        asset_id="Motor_01",
                        sensor_name="vibration",
                        expected_unit="mm/s",
                    ),
                ),
            )
            opc_client = _MockOPCUAClient(
                {
                    "ns=2;s=Motor1.Vib": {
                        "value": 2.3,
                        "source_timestamp": "2026-12-01T08:00:00+00:00",
                        "status_code": "Good",
                        "unit": "mm/s",
                        "sequence_id": "opc-1",
                    }
                }
            )
            opc_adp = ReadOnlyOPCUAAdapter(opc_cfg, client=opc_client)

            w = HeadlessIngestionWorker(
                explicit_db_path=db_path,
                adapters=(mqtt_adp, opc_adp),
            )
            w.start(start_heartbeat_thread=False)
            staged = w.poll_adapters_once()
            self.assertEqual(staged, 2)
            res = w.flush_batch_once()
            self.assertEqual(res["inserted"], 2)
            w.stop()

            repo_chk = SQLiteTelemetryRepository(db_path)
            repo_chk.initialize()
            try:
                recs = repo_chk.get_telemetry_records("motor", "Motor_01")
                self.assertEqual({r.message_id for r in recs}, {"m-1", "opc-1"})
            finally:
                repo_chk.close()

            # 3. Drain timeout reported honestly when flush cannot finish in time
            cfg_to = IngestionWorkerConfig(shutdown_drain_timeout_sec=0.01)
            w_to = HeadlessIngestionWorker(explicit_db_path=db_path, config=cfg_to)
            w_to.start(start_heartbeat_thread=False)
            w_to.submit_record(_rec("to-1"))
            with patch.object(w_to, "flush_batch_once", return_value={"inserted": 0, "duplicates": 0, "failed": 1}):
                w_to.stop()
            self.assertEqual(w_to._last_error_code, "DRAIN_TIMEOUT")
            self.assertIn("1 staged record(s)", w_to._last_error_summary)

    def test_dashboard_worker_health_stale_detection_and_viewer_rbac_redaction(self):
        # 1. Seed stale RUNNING worker heartbeat + adapter with redacted endpoint/error
        at_view = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
        view_b = attach_test_auth(at_view, role="viewer")
        self.addCleanup(view_b.close)

        stale_ts = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
        view_b.repo.upsert_worker_status(
            WorkerStatusRecord(
                worker_name="default",
                instance_id="secret-inst-uuid",
                pid=9999,
                status="RUNNING",
                started_at_utc=stale_ts,
                last_heartbeat_utc=stale_ts,
                heartbeat_interval_sec=5.0,
                staging_queue_size=4,
                staging_queue_capacity=2000,
                committed_count=12,
                last_error_code="OperationalError",
                last_error_summary="internal error detail",
            )
        )

        # Viewer snapshot hides instance_id, error details, and detects STALE / UNRESPONSIVE
        snap_view = read_worker_health_snapshot(
            auth_service=view_b.auth,
            session_secret=at_view.session_state["auth_session_secret"],
        )
        self.assertFalse(snap_view["include_sensitive_diagnostics"])
        self.assertEqual(snap_view["worker"]["effective_status"], "STALE / UNRESPONSIVE")
        self.assertTrue(snap_view["worker"]["is_stale_heartbeat"])
        self.assertNotIn("instance_id", snap_view["worker"])
        self.assertNotIn("last_error_summary", snap_view["worker"])

        # Operator snapshot includes redacted diagnostics
        snap_op = read_worker_health_snapshot(
            auth_service=view_b.auth,
            session_secret=view_b.operator_secret,
        )
        self.assertTrue(snap_op["include_sensitive_diagnostics"])
        self.assertEqual(snap_op["worker"]["instance_id"], "secret-inst-uuid")

        # Render in Streamlit AppTest as Viewer -> no exception, no second worker started
        at_view.run()
        at_view.sidebar.selectbox[1].set_value(ASSET_MODE_UNIFIED).run()
        self.assertFalse(at_view.exception)
        self.assertTrue(any("STALE" in w.value for w in at_view.warning))
        self.assertFalse(any("secret-inst-uuid" in c.value for c in at_view.caption))


if __name__ == "__main__":
    unittest.main()
