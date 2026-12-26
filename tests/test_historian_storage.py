"""Phase 3A: Industrial Telemetry Historian & SQLite WAL Persistence Tests."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity import (
    ConflictCategory,
    NormalizedTelemetryRecord,
    TelemetryConflict,
    TelemetryProvenance,
)
from src.storage import (
    AnalysisResultRecord,
    CURRENT_SCHEMA_VERSION,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
    StoragePersistenceError,
)
from src.storage.migrations import get_schema_version
from src.telemetry_hub import UnifiedTelemetryHub
from tests._auth_test_helper import make_test_auth_bundle


def _rec(
    *,
    asset_type: str = "motor",
    asset_id: str = "Motor_01",
    sensor: str = "temperature",
    value: float = 60.0,
    src_ts: str = "2026-12-01T08:00:00+00:00",
    message_id: str = "m1",
    provenance: TelemetryProvenance = TelemetryProvenance.EXTERNAL_MQTT,
    connection_id: str | None = "conn_mqtt",
    unit_verified: bool = True,
) -> NormalizedTelemetryRecord:
    units = {"temperature": "°C", "vibration": "mm/s", "rpm": "RPM"}
    return NormalizedTelemetryRecord(
        asset_type=asset_type,
        asset_id=asset_id,
        sensor_name=sensor,
        sensor_value=value,
        expected_unit=units[sensor],
        source_timestamp=src_ts,
        received_timestamp=src_ts,
        source_protocol="mqtt",
        source_endpoint_id="mqtt://127.0.0.1:1883",
        source_quality="Good",
        message_id=message_id,
        is_valid=True,
        is_stale=False,
        is_trusted=True,
        raw_unit=units[sensor],
        metadata=(("source_timezone", "UTC"),),
        source_provenance=provenance.value,
        unit_verified=unit_verified,
        source_timestamp_utc=src_ts,
        timezone_status="aware_utc_normalized",
        connection_id=connection_id,
    )


class TestPhase3AHistorianStorage(unittest.TestCase):
    def test_wal_pragmas_migrations_and_roundtrip_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "historian.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                pragmas = repo.get_pragma_settings()
                self.assertEqual(pragmas["journal_mode"].lower(), "wal")
                self.assertEqual(pragmas["foreign_keys"], 1)
                self.assertGreaterEqual(pragmas["busy_timeout"], 5000)
                self.assertEqual(get_schema_version(repo._require_conn()), CURRENT_SCHEMA_VERSION)

                r_ext = _rec(message_id="m1", provenance=TelemetryProvenance.EXTERNAL_MQTT)
                r_unk = _rec(sensor="vibration", value=2.1, message_id="v1", provenance=TelemetryProvenance.UNKNOWN, unit_verified=False)

                res1 = repo.save_telemetry_records([r_ext, r_unk])
                self.assertEqual(res1, {"inserted": 2, "duplicates": 0, "total": 2})

                # Idempotent duplicate write preserves duplicate_arrivals evidence
                res2 = repo.save_telemetry_records([r_ext])
                self.assertEqual(res2, {"inserted": 0, "duplicates": 1, "total": 1})

                loaded = repo.get_telemetry_records("motor", "Motor_01")
                self.assertEqual(len(loaded), 2)
                self.assertEqual(loaded[0], r_ext)
                self.assertEqual(loaded[1].source_provenance, TelemetryProvenance.UNKNOWN.value)
                self.assertIsNone(loaded[1].is_simulated)

                dups = repo.get_duplicate_arrivals("motor", "Motor_01")
                self.assertEqual(len(dups), 1)
                self.assertEqual(dups[0]["message_id"], "m1")
            finally:
                repo.close()

    def test_conflicts_snapshots_tokens_results_and_foreign_key_enforcement(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "historian.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                r1 = _rec(sensor="temperature", value=60.0, message_id="t1")
                r2 = _rec(sensor="temperature", value=68.0, message_id="t2", connection_id="conn_2")
                repo.save_telemetry_records([r1, r2])

                conflict = TelemetryConflict(
                    conflict_id="conf-1",
                    category=ConflictCategory.VALUE_CONFLICT,
                    asset_type="motor",
                    asset_id="Motor_01",
                    sensor_name="temperature",
                    aligned_timestamp_utc="2026-12-01T08:00:00+00:00",
                    records=(r1, r2),
                    blocking=True,
                    details="Conflicting temperature values",
                )
                self.assertEqual(repo.save_conflicts([conflict]), 1)
                loaded_conflicts = repo.get_conflicts("motor", "Motor_01")
                self.assertEqual(len(loaded_conflicts), 1)
                self.assertEqual(loaded_conflicts[0].category, ConflictCategory.VALUE_CONFLICT)
                self.assertEqual(len(loaded_conflicts[0].records), 2)

                # Foreign-key enforcement: token without snapshot must fail
                from src.connectivity import AnalysisApprovalToken

                orphan_token = AnalysisApprovalToken(
                    asset_type="motor",
                    asset_id="Motor_01",
                    snapshot_hash="nonexistent_hash",
                    approved_at_utc="2026-12-01T08:05:00+00:00",
                    units_confirmed=True,
                )
                with self.assertRaises(StoragePersistenceError):
                    repo.save_approval_token(orphan_token)

                # Foreign-key enforcement: analysis result without token must fail
                with self.assertRaises(StoragePersistenceError):
                    repo.save_analysis_result(
                        AnalysisResultRecord(
                            snapshot_hash="nonexistent_hash",
                            approval_token_id=999,
                            asset_type="motor",
                            asset_id="Motor_01",
                            overall_status="Normal",
                            maintenance_urgency="Routine Monitoring",
                            maintenance_decision_trust="TRUSTED",
                            result_payload_json="{}",
                        )
                    )
            finally:
                repo.close()

    def test_atomic_transaction_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "historian.db"
            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                r1 = _rec(message_id="ok-1")
                # Second item is invalid type -> whole batch must roll back atomically
                with self.assertRaises(TypeError):
                    repo.save_telemetry_records([r1, "not_a_record"])  # type: ignore[list-item]
                self.assertEqual(repo.get_telemetry_records("motor", "Motor_01"), [])
            finally:
                repo.close()

    def test_corrupted_database_fails_closed_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "corrupt.db"
            corrupt_bytes = b"not a valid sqlite database file at all"
            db_path.write_bytes(corrupt_bytes)

            repo = SQLiteTelemetryRepository(db_path)
            with self.assertRaises(StorageIntegrityError):
                repo.initialize()
            # Must not silently overwrite or delete the corrupted file
            self.assertEqual(db_path.read_bytes(), corrupt_bytes)

    def test_restart_recovery_and_strict_revalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "restart.db"
            repo1 = SQLiteTelemetryRepository(db_path)
            repo1.initialize()
            auth_b1 = make_test_auth_bundle(repo1)

            hub1 = UnifiedTelemetryHub(max_records_per_asset=100, repository=repo1)
            recs = []
            for i in range(4):
                ts = f"2026-12-01T08:0{i}:00+00:00"
                recs.append(_rec(sensor="temperature", value=60.0 + 0.1 * i, src_ts=ts, message_id=f"t{i}"))
                recs.append(_rec(sensor="vibration", value=2.0 + 0.01 * i, src_ts=ts, message_id=f"v{i}"))
                recs.append(_rec(sensor="rpm", value=1450.0 + i, src_ts=ts, message_id=f"r{i}"))

            hub1.ingest_records(recs)
            snap1 = hub1.prepare_analysis_snapshot("motor", "Motor_01")
            self.assertTrue(snap1.ready_for_approval)
            token1 = hub1.approve_snapshot(snap1, auth_service=auth_b1.auth, session_secret=auth_b1.operator_secret)

            repo1.save_prepared_snapshot(snap1)
            token_id = repo1.save_approval_token(token1)

            res1 = hub1.run_approved_analysis(
                "motor", "Motor_01", approval_token=token1,
                auth_service=auth_b1.auth, session_secret=auth_b1.operator_secret,
            )
            repo1.save_analysis_result(
                AnalysisResultRecord(
                    snapshot_hash=snap1.snapshot_hash,
                    approval_token_id=token_id,
                    asset_type="motor",
                    asset_id="Motor_01",
                    overall_status=res1["motor_analysis"].get("overall_status"),
                    maintenance_urgency=res1["maintenance_decision"].get("urgency"),
                    maintenance_decision_trust=res1["trust_report"].maintenance_decision_trust.state,
                    result_payload_json=json.dumps({"overall_status": res1["motor_analysis"].get("overall_status")}),
                    report_ref="unified_motor_Motor_01.pdf",
                )
            )
            op_secret_persisted = auth_b1.operator_secret
            repo1.close()
            del hub1

            # Reopen database in a fresh hub after simulated process restart
            repo2 = SQLiteTelemetryRepository(db_path)
            repo2.initialize()
            try:
                from src.security import AuthService

                auth2 = AuthService(repo2)
                hub2 = UnifiedTelemetryHub(max_records_per_asset=100, repository=repo2)
                hydrated_count = hub2.hydrate_from_repository("motor", "Motor_01")
                self.assertEqual(hydrated_count, 12)

                snap_meta = repo2.get_snapshot_metadata(snap1.snapshot_hash)
                self.assertIsNotNone(snap_meta)
                self.assertEqual(len(repo2.get_snapshot_telemetry_records(snap1.snapshot_hash)), 12)
                persisted_tokens = repo2.get_approval_tokens(snap1.snapshot_hash)
                self.assertEqual(len(persisted_tokens), 1)
                persisted_results = repo2.get_analysis_results(snap1.snapshot_hash)
                self.assertEqual(len(persisted_results), 1)
                self.assertEqual(persisted_results[0].report_ref, "unified_motor_Motor_01.pdf")

                # Revalidation with exact unchanged evidence succeeds
                res_revalidated = hub2.run_approved_analysis(
                    "motor", "Motor_01", approval_token=persisted_tokens[0],
                    auth_service=auth2, session_secret=op_secret_persisted,
                )
                self.assertEqual(res_revalidated["snapshot_hash"], snap1.snapshot_hash)

                # If evidence mutates after restart, persisted token MUST be rejected
                hub2.ingest_records([
                    _rec(sensor="temperature", value=65.0, src_ts="2026-12-01T08:10:00+00:00", message_id="t_new")
                ])
                with self.assertRaises(ValueError):
                    hub2.run_approved_analysis(
                        "motor", "Motor_01", approval_token=persisted_tokens[0],
                        auth_service=auth2, session_secret=op_secret_persisted,
                    )
            finally:
                repo2.close()


if __name__ == "__main__":
    unittest.main()
