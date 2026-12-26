"""Phase 3B.1: Historical Query Service, Keyset Pagination & Storage Health Tests."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from tests._auth_test_helper import attach_test_auth
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.connectivity import (
    ConflictCategory,
    NormalizedTelemetryRecord,
    TelemetryConflict,
    TelemetryProvenance,
)
from src.factory_dashboard_views import ASSET_MODE_UNIFIED
from src.storage import (
    AnalysisResultRecord,
    HistoricalQueryService,
    KeysetPaginationCursor,
    RetentionPolicy,
    SQLiteTelemetryRepository,
    StorageIntegrityError,
    StoragePersistenceError,
    TelemetryWindowQuery,
)
from src.telemetry_hub import UnifiedTelemetryHub
from tests._auth_test_helper import make_test_auth_bundle


def _rec(
    *,
    asset_type: str = "motor",
    asset_id: str = "Motor_01",
    sensor: str = "temperature",
    value: float = 60.0,
    src_ts: str | None = "2026-12-01T08:00:00+00:00",
    src_ts_utc: str | None = "2026-12-01T08:00:00+00:00",
    tz_status: str = "aware_utc_normalized",
    message_id: str = "m1",
) -> NormalizedTelemetryRecord:
    units = {"temperature": "°C", "vibration": "mm/s", "rpm": "RPM"}
    return NormalizedTelemetryRecord(
        asset_type=asset_type,
        asset_id=asset_id,
        sensor_name=sensor,
        sensor_value=value,
        expected_unit=units[sensor],
        source_timestamp=src_ts,
        received_timestamp=src_ts_utc or "2026-12-01T08:00:00+00:00",
        source_protocol="mqtt",
        source_endpoint_id="mqtt://127.0.0.1:1883",
        source_quality="Good",
        message_id=message_id,
        is_valid=(src_ts_utc is not None),
        is_stale=False,
        is_trusted=(src_ts_utc is not None),
        raw_unit=units[sensor],
        source_provenance=TelemetryProvenance.EXTERNAL_MQTT.value,
        unit_verified=True,
        source_timestamp_utc=src_ts_utc,
        timezone_status=tz_status,
        connection_id="conn_1",
    )


class TestPhase3B1HistoricalQueryAndHealth(unittest.TestCase):
    def test_query_validation_rejects_naive_invalid_bounds_and_bad_page_sizes(self):
        with self.assertRaises(ValueError):
            TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", start_utc="2026-12-01 08:00:00")
        with self.assertRaises(ValueError):
            TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", end_utc="not-a-timestamp")
        with self.assertRaises(ValueError):
            TelemetryWindowQuery(
                asset_type="motor",
                asset_id="Motor_01",
                start_utc="2026-12-01T09:00:00Z",
                end_utc="2026-12-01T08:00:00Z",
            )
        with self.assertRaises(ValueError):
            TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", page_size=1001)
        with self.assertRaises(ValueError):
            KeysetPaginationCursor(cursor_source_timestamp_utc="2026-12-01 08:00:00", cursor_id=1)

    def test_window_bounds_same_timestamp_keyset_pagination_and_filters(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "hist.db")
            repo.initialize()
            try:
                # 5 records at same timestamp, 1 at end boundary (excluded), 1 unaligned, 1 other asset
                recs = [
                    _rec(sensor="temperature", value=60.0 + i, src_ts="2026-12-01T08:00:00+00:00", src_ts_utc="2026-12-01T08:00:00+00:00", message_id=f"same-{i}")
                    for i in range(5)
                ]
                recs.append(_rec(sensor="vibration", value=2.1, src_ts="2026-12-01T08:05:00+00:00", src_ts_utc="2026-12-01T08:05:00+00:00", message_id="vib-1"))
                recs.append(_rec(sensor="temperature", value=69.0, src_ts="2026-12-01T09:00:00+00:00", src_ts_utc="2026-12-01T09:00:00+00:00", message_id="end-excl"))
                recs.append(_rec(sensor="temperature", value=55.0, src_ts="2026-12-01 08:00:00", src_ts_utc=None, tz_status="naive_unverified", message_id="naive-1"))
                recs.append(_rec(asset_id="Motor_02", sensor="temperature", value=70.0, message_id="other-asset"))
                repo.save_telemetry_records(recs)

                svc = HistoricalQueryService(repo)
                # Paginate [08:00, 09:00) across same-timestamp boundary with page_size=2
                collected = []
                cursor = None
                while True:
                    page = svc.query_history_internal_trusted(
                        TelemetryWindowQuery(
                            asset_type="motor",
                            asset_id="Motor_01",
                            start_utc="2026-12-01T08:00:00Z",
                            end_utc="2026-12-01T09:00:00Z",
                            page_size=2,
                            cursor=cursor,
                        )
                    )
                    collected.extend(page.records)
                    if not page.has_more:
                        self.assertIsNone(page.next_cursor)
                        break
                    cursor = page.next_cursor

                self.assertEqual([r.message_id for r in collected], ["same-0", "same-1", "same-2", "same-3", "same-4", "vib-1"])

                # Sensor filter
                vib_page = svc.query_history_internal_trusted(
                    TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", sensor_names=("vibration",))
                )
                self.assertEqual([r.message_id for r in vib_page.records], ["vib-1"])

                # Unaligned records isolated
                unaligned_page = svc.query_history_internal_trusted(
                    TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01", include_unaligned=True)
                )
                self.assertEqual([r.message_id for r in unaligned_page.records], ["naive-1"])
                self.assertEqual(unaligned_page.records[0].timezone_status, "naive_unverified")
            finally:
                repo.close()

    def test_large_dataset_5000_records_and_bounded_hub_hydration_and_snapshot_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "large.db")
            repo.initialize()
            try:
                base = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
                recs = []
                for i in range(5010):
                    ts = (base + timedelta(seconds=i)).isoformat()
                    sensor = ("temperature", "vibration", "rpm")[i % 3]
                    val = 60.0 if sensor == "temperature" else (2.0 if sensor == "vibration" else 1450.0)
                    recs.append(_rec(sensor=sensor, value=val, src_ts=ts, src_ts_utc=ts, message_id=f"lg-{i}"))
                repo.save_telemetry_records(recs)

                svc = HistoricalQueryService(repo)
                hub = UnifiedTelemetryHub(max_records_per_asset=60, repository=repo)

                # Load initial 12 records into hub, prepare & approve
                res_init = svc.load_window_into_hub_internal_trusted(
                    hub,
                    TelemetryWindowQuery(
                        asset_type="motor",
                        asset_id="Motor_01",
                        start_utc=base.isoformat(),
                        end_utc=(base + timedelta(seconds=12)).isoformat(),
                        page_size=12,
                    ),
                )
                self.assertEqual(res_init["loaded_count"], 12)
                snap = hub.prepare_analysis_snapshot("motor", "Motor_01")
                self.assertTrue(snap.ready_for_approval)
                auth_b = make_test_auth_bundle(repo)
                tok = hub.approve_snapshot(snap, auth_service=auth_b.auth, session_secret=auth_b.operator_secret)

                # Load bounded larger window (5000+ in DB, capped at hub max_records_per_asset=60)
                res_more = svc.load_window_into_hub_internal_trusted(
                    hub,
                    TelemetryWindowQuery(
                        asset_type="motor",
                        asset_id="Motor_01",
                        start_utc=(base + timedelta(seconds=12)).isoformat(),
                        end_utc=(base + timedelta(seconds=5010)).isoformat(),
                        page_size=500,
                    ),
                )
                self.assertEqual(res_more["loaded_count"], 60)
                self.assertTrue(res_more["has_more_beyond_hub_cap"])
                self.assertEqual(len(hub.get_records("motor", "Motor_01")), 60)

                # Prior approval token MUST be rejected after historical loading mutated hub
                with self.assertRaises(ValueError):
                    hub.run_approved_analysis(
                        "motor",
                        "Motor_01",
                        approval_token=tok,
                        auth_service=auth_b.auth,
                        session_secret=auth_b.operator_secret,
                    )
            finally:
                repo.close()

    def test_storage_health_success_and_fail_closed_when_unhealthy(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = SQLiteTelemetryRepository(Path(tmp) / "health.db")
            repo.initialize()
            health = repo.check_storage_health()
            self.assertTrue(health.healthy)
            self.assertEqual(health.integrity_check_result.lower(), "ok")
            self.assertTrue(health.foreign_keys_enabled)

            # Close repo -> unhealthy -> HistoricalQueryService must fail closed
            repo.close()
            unhealthy = repo.check_storage_health()
            self.assertFalse(unhealthy.healthy)

            svc = HistoricalQueryService(repo)
            with self.assertRaises(StorageIntegrityError):
                svc.query_history_internal_trusted(TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"))
            with self.assertRaises(StorageIntegrityError):
                svc.load_window_into_hub_internal_trusted(
                    UnifiedTelemetryHub(),
                    TelemetryWindowQuery(asset_type="motor", asset_id="Motor_01"),
                )


class TestPhase3B2RetentionBackupAndRestore(unittest.TestCase):
    def test_retention_dry_run_protected_evidence_archival_and_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "hist.db"
            archive_path = tmp_dir / "archive_1.json"

            repo = SQLiteTelemetryRepository(db_path)
            repo.initialize()
            try:
                old_ts = "2026-01-01T08:00:00+00:00"
                fresh_ts = "2026-12-20T08:00:00+00:00"
                now_ref = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc)

                # 1. Old unprotected record + duplicate arrival -> ELIGIBLE
                r_old_free = _rec(sensor="temperature", value=60.0, src_ts=old_ts, src_ts_utc=old_ts, message_id="old-free")
                # 2. Old record linked to snapshot/approval/result -> PROTECTED
                r_old_snap_t = _rec(sensor="temperature", value=61.0, src_ts=old_ts, src_ts_utc=old_ts, message_id="old-snap-t")
                r_old_snap_v = _rec(sensor="vibration", value=2.0, src_ts=old_ts, src_ts_utc=old_ts, message_id="old-snap-v")
                r_old_snap_r = _rec(sensor="rpm", value=1450.0, src_ts=old_ts, src_ts_utc=old_ts, message_id="old-snap-r")
                # 3. Old record linked to conflict -> PROTECTED
                r_old_conf = _rec(sensor="temperature", value=75.0, src_ts=old_ts, src_ts_utc=old_ts, message_id="old-conf")
                # 4. Old naive/unaligned record -> PROTECTED (age cannot be proven)
                r_old_naive = _rec(sensor="temperature", value=55.0, src_ts="2026-01-01 08:00:00", src_ts_utc=None, tz_status="naive_unverified", message_id="old-naive")
                # 5. Fresh record -> NOT ELIGIBLE (too recent)
                r_fresh = _rec(sensor="temperature", value=62.0, src_ts=fresh_ts, src_ts_utc=fresh_ts, message_id="fresh-1")

                repo.save_telemetry_records([r_old_free, r_old_free, r_old_snap_t, r_old_snap_v, r_old_snap_r, r_old_conf, r_old_naive, r_fresh])

                # Link snapshot, token, analysis result
                auth_b = make_test_auth_bundle(repo)
                hub = UnifiedTelemetryHub()
                hub.ingest_records([r_old_snap_t, r_old_snap_v, r_old_snap_r])
                snap = hub.prepare_analysis_snapshot("motor", "Motor_01")
                tok = hub.approve_snapshot(snap, auth_service=auth_b.auth, session_secret=auth_b.operator_secret)
                repo.save_prepared_snapshot(snap)
                tok_id = repo.save_approval_token(tok)
                repo.save_analysis_result(
                    AnalysisResultRecord(
                        snapshot_hash=snap.snapshot_hash,
                        approval_token_id=tok_id,
                        asset_type="motor",
                        asset_id="Motor_01",
                        overall_status="Normal",
                        maintenance_urgency="Routine Monitoring",
                        maintenance_decision_trust="TRUSTED",
                        result_payload_json="{}",
                    )
                )

                # Link conflict
                repo.save_conflicts([
                    TelemetryConflict(
                        conflict_id="c-prot",
                        category=ConflictCategory.VALUE_CONFLICT,
                        asset_type="motor",
                        asset_id="Motor_01",
                        sensor_name="temperature",
                        aligned_timestamp_utc=old_ts,
                        records=(r_old_conf,),
                        blocking=True,
                        details="Conflict",
                    )
                ])

                policy = RetentionPolicy(max_age_days=30, archive_before_delete=True, archive_path=archive_path)

                # Dry-run
                dry = repo.execute_retention_pruning(policy, dry_run=True, now_utc=now_ref)
                self.assertTrue(dry.dry_run)
                self.assertEqual(dry.eligible_telemetry_count, 1)
                self.assertEqual(dry.protected_telemetry_count, 5)
                self.assertEqual(dry.deleted_telemetry_count, 0)
                self.assertFalse(archive_path.exists())

                # Require approved_by_operator=True
                with self.assertRaises(PermissionError):
                    repo.execute_retention_pruning(
                        policy,
                        dry_run=False,
                        approved_by_operator=False,
                        now_utc=now_ref,
                        auth_service=auth_b.auth,
                        session_secret=auth_b.admin_secret,
                    )

                # Execute archival & pruning
                exec_rep = repo.execute_retention_pruning(
                    policy,
                    dry_run=False,
                    approved_by_operator=True,
                    now_utc=now_ref,
                    auth_service=auth_b.auth,
                    session_secret=auth_b.admin_secret,
                )
                self.assertEqual(exec_rep.outcome, "archived_and_pruned")
                self.assertEqual(exec_rep.deleted_telemetry_count, 1)
                self.assertEqual(exec_rep.deleted_duplicate_count, 1)
                self.assertTrue(archive_path.exists())

                # Verify archive content & checksum
                raw_arch = archive_path.read_bytes()
                self.assertEqual(hashlib.sha256(raw_arch).hexdigest(), exec_rep.archive_checksum_sha256)
                parsed_arch = json.loads(raw_arch.decode("utf-8"))
                self.assertEqual(len(parsed_arch["telemetry_records"]), 1)
                self.assertEqual(parsed_arch["telemetry_records"][0]["message_id"], "old-free")
                self.assertEqual(len(parsed_arch["duplicate_arrivals"]), 1)

                # Protected records remain untouched
                remaining_ids = {r.message_id for r in repo.get_telemetry_records("motor", "Motor_01")}
                self.assertEqual(remaining_ids, {"old-snap-t", "old-snap-v", "old-snap-r", "old-conf", "old-naive", "fresh-1"})

                # Existing archive collision rejected
                r_old_free_2 = _rec(sensor="temperature", value=60.5, src_ts=old_ts, src_ts_utc=old_ts, message_id="old-free-2")
                repo.save_telemetry_records([r_old_free_2])
                with self.assertRaises(FileExistsError):
                    repo.execute_retention_pruning(
                        policy,
                        dry_run=False,
                        approved_by_operator=True,
                        now_utc=now_ref,
                        auth_service=auth_b.auth,
                        session_secret=auth_b.admin_secret,
                    )
            finally:
                repo.close()

    def test_retention_rollback_on_mid_prune_failure_preserves_unused_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            repo = SQLiteTelemetryRepository(tmp_dir / "roll.db")
            repo.initialize()
            try:
                old_ts = "2026-01-01T08:00:00+00:00"
                now_ref = datetime(2026, 12, 24, 0, 0, 0, tzinfo=timezone.utc)
                r_old = _rec(src_ts=old_ts, src_ts_utc=old_ts, message_id="old-rb")
                repo.save_telemetry_records([r_old])

                arch = tmp_dir / "unused_arch.json"
                policy = RetentionPolicy(max_age_days=30, archive_before_delete=True, archive_path=arch)

                # Simulate an in-transaction recheck failure after archive creation
                auth_b = make_test_auth_bundle(repo)
                with patch.object(repo, "_collect_protected_record_ids", side_effect=[set(), {1}]):
                    with self.assertRaises(StoragePersistenceError) as ctx:
                        repo.execute_retention_pruning(
                            policy,
                            dry_run=False,
                            approved_by_operator=True,
                            now_utc=now_ref,
                            auth_service=auth_b.auth,
                            session_secret=auth_b.admin_secret,
                        )
                    self.assertIn("Verified unused archive retained", str(ctx.exception))

                # Both unused archive and original DB record are preserved!
                self.assertTrue(arch.exists())
                self.assertEqual(len(repo.get_telemetry_records("motor", "Motor_01")), 1)
            finally:
                repo.close()

    def test_backup_wal_restore_isolation_and_corruption_schema_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            active_db = tmp_dir / "active.db"
            backup_db = tmp_dir / "backup.db"
            restored_db = tmp_dir / "restored.db"

            repo = SQLiteTelemetryRepository(active_db)
            repo.initialize()
            try:
                recs = [
                    _rec(sensor="temperature", value=60.0, message_id="bt1"),
                    _rec(sensor="vibration", value=2.0, message_id="bv1"),
                    _rec(sensor="rpm", value=1450.0, message_id="br1"),
                ]
                repo.save_telemetry_records(recs)
                auth_b = make_test_auth_bundle(repo)
                hub = UnifiedTelemetryHub()
                hub.ingest_records(recs)
                snap = hub.prepare_analysis_snapshot("motor", "Motor_01")
                tok = hub.approve_snapshot(snap, auth_service=auth_b.auth, session_secret=auth_b.operator_secret)
                repo.save_prepared_snapshot(snap)
                tok_id = repo.save_approval_token(tok)
                repo.save_analysis_result(
                    AnalysisResultRecord(
                        snapshot_hash=snap.snapshot_hash,
                        approval_token_id=tok_id,
                        asset_type="motor",
                        asset_id="Motor_01",
                        overall_status="Normal",
                        maintenance_urgency="Routine Monitoring",
                        maintenance_decision_trust="TRUSTED",
                        result_payload_json="{}",
                    )
                )

                # Backup while WAL is active
                b_res = repo.create_backup(backup_db)
                self.assertEqual(b_res.integrity_check_result.lower(), "ok")
                self.assertTrue(backup_db.exists())

                # Refuse restore over active DB
                with self.assertRaises(StoragePersistenceError):
                    repo.restore_backup(backup_db, active_db)

                # Restore to separate destination preserves snapshots, tokens & results
                r_res = repo.restore_backup(backup_db, restored_db)
                self.assertEqual(r_res.integrity_check_result.lower(), "ok")

                restored_repo = SQLiteTelemetryRepository(restored_db)
                restored_repo.initialize()
                try:
                    self.assertIsNotNone(restored_repo.get_snapshot_metadata(snap.snapshot_hash))
                    self.assertEqual(len(restored_repo.get_approval_tokens(snap.snapshot_hash)), 1)
                    self.assertEqual(len(restored_repo.get_analysis_results(snap.snapshot_hash)), 1)
                finally:
                    restored_repo.close()

                # Corrupted backup rejected
                corrupt_bak = tmp_dir / "corrupt_bak.db"
                corrupt_bak.write_bytes(b"corrupt")
                with self.assertRaises(StorageIntegrityError):
                    repo.restore_backup(corrupt_bak, tmp_dir / "should_not_exist.db")
                self.assertFalse((tmp_dir / "should_not_exist.db").exists())

                # Incompatible schema version rejected
                bad_schema_bak = tmp_dir / "bad_schema.db"
                repo.create_backup(bad_schema_bak)
                c_bad = sqlite3.connect(str(bad_schema_bak))
                try:
                    c_bad.execute(
                        "INSERT INTO schema_migrations (version, applied_at_utc) VALUES (999, '2026-01-01T00:00:00+00:00')"
                    )
                    c_bad.commit()
                finally:
                    c_bad.close()
                with self.assertRaises(StorageIntegrityError):
                    repo.restore_backup(bad_schema_bak, tmp_dir / "should_not_exist_2.db")
                self.assertFalse((tmp_dir / "should_not_exist_2.db").exists())
            finally:
                repo.close()

    def test_dashboard_historian_expander_no_autocreate_and_loads_into_hub(self):
        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=30)
        auth_b = attach_test_auth(at)
        self.addCleanup(auth_b.close)
        auth_b.repo.save_telemetry_records([_rec(sensor="temperature", value=63.2, message_id="ui-1")])

        at.run()
        at.sidebar.selectbox[1].set_value(ASSET_MODE_UNIFIED).run()
        self.assertFalse(at.exception)

        # Free-form DB path input is removed; canonical DB is enforced automatically
        self.assertFalse(any("Historian SQLite DB Path" in t.label for t in at.text_input))
        next(b for b in at.button if b.label == "Query Historian Page").click().run()
        self.assertFalse(at.exception)
        self.assertIn("unified_hist_last_page", at.session_state)

        next(b for b in at.button if b.label == "Load Page into Hub for Review").click().run()
        self.assertFalse(at.exception)
        hub = at.session_state["unified_telemetry_hub"]
        self.assertEqual(len(hub.get_records("motor", "Motor_01")), 1)


if __name__ == "__main__":
    unittest.main()
