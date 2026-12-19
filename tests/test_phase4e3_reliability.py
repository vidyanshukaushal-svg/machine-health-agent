"""Comprehensive Phase 4E.3 regression tests:
- Timestamp integrity & UTC normalization (including DST spring-forward/fall-back)
- Duplicate & conflicting timestamp handling
- Bounded-gap persistence reliability
- Trusted Adaptive Baseline (warm-up, recovery, drift pause, anchor immutability)
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from zoneinfo import ZoneInfo

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_quality import assess_motor_data_quality
from src.historical_monitoring import analyze_motor_history, analyze_motor_persistence
from src.maintenance_decision import (
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
)
from src.motor_analysis import analyze_motor_with_quality
from src.persistence_detection import detect_persistent_warning
from src.timestamp_utils import normalize_timestamp_sequence, safe_elapsed_seconds


class TestPhase4E3TimestampAndDuplicateIntegrity(unittest.TestCase):
    def test_mixed_valid_and_invalid_latest_arrival_fails_closed(self):
        df = pd.DataFrame(
            {
                "timestamp": [
                    "2026-11-30 08:00:00",
                    "2026-11-30 08:10:00",
                    "2026-11-30 08:20:00",
                    "INVALID_LATEST_TS",
                ],
                "motor_id": ["M_TS"] * 4,
                "temperature": [60.0, 60.1, 60.2, 60.1],
                "vibration": [2.0, 2.0, 2.1, 2.0],
                "rpm": [1450, 1450, 1451, 1450],
            }
        )
        analysis = analyze_motor_with_quality(df, motor_id="M_TS")
        self.assertFalse(analysis["is_analysis_trusted"])
        self.assertEqual(analysis["overall_status"], "Insufficient Data")

        hist = analyze_motor_history(df, "M_TS")
        pers = analyze_motor_persistence(df, "M_TS", history=hist)
        dec = build_maintenance_decision(
            analysis, hist, None, pers, data_quality=analysis["data_quality"]
        )
        self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_all_invalid_timestamps_fail_closed(self):
        df = pd.DataFrame(
            {
                "timestamp": ["bad_1", "bad_2", None, "bad_4"],
                "motor_id": ["M_ALL_BAD"] * 4,
                "temperature": [60.0, 60.1, 60.2, 60.1],
                "vibration": [2.0, 2.0, 2.1, 2.0],
                "rpm": [1450, 1450, 1451, 1450],
            }
        )
        quality = assess_motor_data_quality(df, motor_id="M_ALL_BAD")
        self.assertFalse(quality["is_analysis_trusted"])
        self.assertTrue(quality["timestamp_integrity"]["all_invalid"])
        analysis = analyze_motor_with_quality(df, motor_id="M_ALL_BAD")
        self.assertEqual(analysis["overall_status"], "Insufficient Data")

    def test_naive_aware_and_mixed_timezone_policies(self):
        # 1. All-naive preserved without assuming UTC
        naive_meta = normalize_timestamp_sequence(
            ["2026-11-30 08:00:00", "2026-11-30 08:10:00"]
        )
        self.assertEqual(naive_meta["tz_mode"], "naive")
        self.assertTrue(naive_meta["latest_arrival_valid"])

        # 2. Mixed aware/naive with source_timezone=None fails closed
        mixed_meta = normalize_timestamp_sequence(
            ["2026-11-30 08:00:00", "2026-11-30 08:10:00+00:00"]
        )
        self.assertTrue(mixed_meta["has_mixed_tz"])
        self.assertTrue(mixed_meta["all_invalid"])
        self.assertFalse(mixed_meta["latest_arrival_valid"])

        # 3. Explicit source_timezone localizes naive timestamps & normalizes to UTC
        loc_meta = normalize_timestamp_sequence(
            ["2026-11-30 08:00:00", "2026-11-30 13:10:00+00:00"],
            source_timezone="America/New_York",
        )
        self.assertEqual(loc_meta["tz_mode"], "utc")
        self.assertTrue(loc_meta["latest_arrival_valid"])
        self.assertEqual(
            safe_elapsed_seconds(loc_meta["timestamps"][1], loc_meta["timestamps"][0]),
            600.0,
        )

    def test_safe_elapsed_seconds_dst_and_utc_offsets(self):
        ny = ZoneInfo("America/New_York")

        # Spring forward: 01:55 -05:00 -> 03:05 -04:00 is 10 min = 600.0 s physical elapsed
        sf_prev = datetime(2026, 3, 8, 1, 55, tzinfo=ny)
        sf_curr = datetime(2026, 3, 8, 3, 5, tzinfo=ny)
        self.assertEqual(safe_elapsed_seconds(sf_curr, sf_prev), 600.0)

        # Fall back: 01:55 -04:00 (fold=0) -> 01:05 -05:00 (fold=1) is 10 min = 600.0 s physical elapsed
        fb_prev = datetime(2026, 11, 1, 1, 55, fold=0, tzinfo=ny)
        fb_curr = datetime(2026, 11, 1, 1, 5, fold=1, tzinfo=ny)
        self.assertEqual(safe_elapsed_seconds(fb_curr, fb_prev), 600.0)

        # Different UTC offsets on same physical timeline (+00:00 vs +05:30)
        utc_prev = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
        ist_curr = datetime(2026, 1, 1, 5, 31, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        self.assertEqual(safe_elapsed_seconds(ist_curr, utc_prev), 60.0)

        # Mixed naive/aware, invalid objects, missing, non-positive
        naive_dt = datetime(2026, 1, 1, 0, 0)
        self.assertIsNone(safe_elapsed_seconds(utc_prev, naive_dt))
        self.assertIsNone(safe_elapsed_seconds("2026-01-01", utc_prev))
        self.assertIsNone(safe_elapsed_seconds(None, utc_prev))
        self.assertEqual(safe_elapsed_seconds(utc_prev, utc_prev), 0.0)

    def test_duplicate_exact_collapse_and_conflicting_median_fail_closed(self):
        # Exact duplicates collapse downstream; conflicting latest timestamp fails closed
        df = pd.DataFrame(
            {
                "timestamp": [
                    "2026-11-30 08:00:00",
                    "2026-11-30 08:00:00",  # exact duplicate
                    "2026-11-30 08:10:00",
                    "2026-11-30 08:20:00",
                    "2026-11-30 08:20:00",  # conflicting latest
                    "2026-11-30 08:20:00",  # conflicting latest
                ],
                "motor_id": ["M_DUP"] * 6,
                "temperature": [60.0, 60.0, 60.1, 78.0, 80.0, 84.0],
                "vibration": [2.0, 2.0, 2.0, 2.0, 2.1, 2.2],
                "rpm": [1450, 1450, 1450, 1450, 1450, 1450],
            }
        )
        quality = assess_motor_data_quality(df, motor_id="M_DUP")
        self.assertEqual(quality["issue_counts"]["exact_duplicate_records"], 1)
        self.assertEqual(quality["issue_counts"]["duplicate_timestamps"], 1)
        self.assertTrue(quality["timestamp_integrity"]["latest_timestamp_conflicting"])
        self.assertFalse(quality["is_analysis_trusted"])

        hist = analyze_motor_history(df, "M_DUP")
        self.assertEqual(hist["reading_count"], 3)
        self.assertEqual(hist["status_history"][-1]["sensor_results"]["temperature"], "Conflicting Duplicate")
        pers = analyze_motor_persistence(df, "M_DUP", history=hist)
        self.assertEqual(pers["overall_persistence_status"], "No Persistent Warning")


class TestPhase4E3PersistenceAndAdaptiveBaseline(unittest.TestCase):
    def test_direct_detect_persistent_warning_backward_compatibility(self):
        statuses = ["Anomaly Detected", "Anomaly Detected", "Insufficient Data", "Anomaly Detected"]
        self.assertEqual(detect_persistent_warning(statuses, required_count=3), "No Persistent Warning")
        self.assertEqual(
            detect_persistent_warning(statuses, required_count=3, max_unknown_gap=1),
            "Persistent Warning",
        )

    def test_one_unknown_gap_preserves_and_two_resets_persistence(self):
        ts = pd.date_range("2026-11-30 08:00:00", periods=5, freq="10min")
        df_one_gap = pd.DataFrame(
            {
                "timestamp": ts,
                "motor_id": ["M_1GAP"] * 5,
                "temperature": [60.0, 80.0, 82.0, "ERR", 84.0],
                "vibration": [2.0] * 5,
                "rpm": [1450] * 5,
            }
        )
        p1 = analyze_motor_persistence(df_one_gap, "M_1GAP")
        self.assertEqual(p1["sensor_persistence"]["temperature"]["status"], "Persistent Warning")

        ts6 = pd.date_range("2026-11-30 08:00:00", periods=6, freq="10min")
        df_two_gap = pd.DataFrame(
            {
                "timestamp": ts6,
                "motor_id": ["M_2GAP"] * 6,
                "temperature": [60.0, 80.0, 82.0, "ERR", "ERR", 84.0],
                "vibration": [2.0] * 6,
                "rpm": [1450] * 6,
            }
        )
        p2 = analyze_motor_persistence(df_two_gap, "M_2GAP")
        self.assertEqual(p2["sensor_persistence"]["temperature"]["status"], "No Persistent Warning")
        self.assertEqual(p2["sensor_persistence"]["temperature"]["max_consecutive_anomalies"], 2)

    def test_warmup_arithmetic_mean_trace_and_ema_activation(self):
        ts4 = pd.date_range("2026-11-30 08:00:00", periods=4, freq="10min")
        df4 = pd.DataFrame(
            {
                "timestamp": ts4,
                "motor_id": ["M_WARM"] * 4,
                "temperature": [60.0, 60.1, 60.2, 60.3],
                "vibration": [2.0, 2.0, 2.0, 2.0],
                "rpm": [1450, 1450, 1450, 1450],
            }
        )
        hist4 = analyze_motor_history(df4, "M_WARM")
        t_state = hist4["baseline_state"]["temperature"]
        self.assertEqual(t_state["confirmed_normal_count"], 3)
        self.assertTrue(t_state["warmup_complete"])
        self.assertEqual(t_state["baseline_value"], 60.2)
        self.assertEqual(t_state["baseline_anchor"], 60.2)
        self.assertEqual(t_state["baseline_trust_state"], "trusted")
        self.assertEqual(hist4["status_history"][0]["sensor_trust_states"]["temperature"], "warming_up")
        self.assertEqual(hist4["status_history"][2]["sensor_trust_states"]["temperature"], "warming_up")
        self.assertEqual(hist4["status_history"][3]["sensor_trust_states"]["temperature"], "trusted")

        # 5th observation (61.2) triggers bounded EMA: 60.2 + 0.10*(61.2 - 60.2) = 60.3
        ts5 = pd.date_range("2026-11-30 08:00:00", periods=5, freq="10min")
        df5 = pd.DataFrame(
            {
                "timestamp": ts5,
                "motor_id": ["M_WARM"] * 5,
                "temperature": [60.0, 60.1, 60.2, 60.3, 61.2],
                "vibration": [2.0] * 5,
                "rpm": [1450] * 5,
            }
        )
        hist5 = analyze_motor_history(df5, "M_WARM")
        self.assertAlmostEqual(hist5["baseline_state"]["temperature"]["baseline_value"], 60.3, places=4)
        self.assertEqual(hist5["baseline_state"]["temperature"]["baseline_anchor"], 60.2)

    def test_anomaly_excluded_and_two_observation_recovery_and_gap_reset(self):
        # Anomaly during warm-up + 2-observation recovery + warm-up completion
        ts = pd.date_range("2026-11-30 08:00:00", periods=5, freq="10min")
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "motor_id": ["M_REC_WU"] * 5,
                "temperature": [60.0, 185.0, 60.0, 60.1, 60.2],
                "vibration": [2.0] * 5,
                "rpm": [1450] * 5,
            }
        )
        hist = analyze_motor_history(df, "M_REC_WU")
        trust_seq = [e["sensor_trust_states"]["temperature"] for e in hist["status_history"]]
        self.assertEqual(
            trust_seq,
            ["warming_up", "recovering", "recovering", "warming_up", "trusted"],
        )
        self.assertEqual(hist["baseline_state"]["temperature"]["baseline_value"], 60.1)
        self.assertEqual(hist["baseline_state"]["temperature"]["baseline_anchor"], 60.1)

        # Invalid elapsed time / outage > 1800s resets recovery confirmation so next normal starts fresh at 1
        df_outage = pd.DataFrame(
            {
                "timestamp": [
                    "2026-11-30 08:00:00",
                    "2026-11-30 08:10:00",
                    "2026-11-30 08:20:00",
                    "2026-11-30 09:00:00",  # > 1800s since 08:20:00
                ],
                "motor_id": ["M_OUTAGE"] * 4,
                "temperature": [60.0, 185.0, 60.0, 60.1],
                "vibration": [2.0] * 4,
                "rpm": [1450] * 4,
            }
        )
        hist_outage = analyze_motor_history(df_outage, "M_OUTAGE")
        self.assertEqual(hist_outage["baseline_state"]["temperature"]["recovery_confirm_streak"], 1)
        self.assertTrue(hist_outage["baseline_state"]["temperature"]["in_recovery"])

    def test_drift_pause_blocks_routine_monitoring_and_preserves_anchor(self):
        # Seed + 3 warm-up -> anchor = 60.0, then gradual ~1% steps push EMA past +10% drift (>= 66.0)
        temps = [60.0, 60.0, 60.0, 60.0] + [68.45 + 0.05 * (i % 3) for i in range(25)]
        ts = pd.date_range("2026-11-30 08:00:00", periods=len(temps), freq="10min")
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "motor_id": ["M_DRIFT"] * len(temps),
                "temperature": temps,
                "vibration": [2.0 + 0.02 * (i % 3) for i in range(len(temps))],
                "rpm": [1450 + (i % 3) for i in range(len(temps))],
            }
        )
        hist = analyze_motor_history(df, "M_DRIFT")
        t_state = hist["baseline_state"]["temperature"]
        self.assertTrue(t_state["drift_paused"])
        self.assertEqual(t_state["baseline_anchor"], 60.0)
        self.assertTrue(hist["any_drift_paused"])

        analysis = analyze_motor_with_quality(df, motor_id="M_DRIFT")
        pers = analyze_motor_persistence(df, "M_DRIFT", history=hist)
        dec = build_maintenance_decision(
            analysis, hist, None, pers, data_quality=analysis["data_quality"]
        )
        self.assertEqual(dec["urgency"], URGENCY_ELEVATED_WATCHLIST)
        self.assertEqual(dec["detected_pattern"], "baseline_drift_paused")

        # Authorized re-anchoring resets anchor to new warm-up mean
        hist_reanchor = analyze_motor_history(
            df, "M_DRIFT", baseline_review_acknowledgment="reanchor_from_next_warmup"
        )
        self.assertFalse(hist_reanchor["baseline_state"]["temperature"]["drift_paused"])
        self.assertGreater(hist_reanchor["baseline_state"]["temperature"]["baseline_anchor"], 66.0)


class TestPhase4E3FailClosedHardeningAndDisplay(unittest.TestCase):
    @staticmethod
    def _synthetic_normal_analysis():
        return {
            "motor_id": "M_DIRECT",
            "overall_status": "Normal",
            "reading_count": 4,
            "is_analysis_trusted": True,
            "quality_category": "Good",
            "quality_score": 100.0,
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
        }

    def test_direct_decision_data_quality_none_and_invalid_latest_ts_fails_closed(self):
        analysis = self._synthetic_normal_analysis()
        hist = {
            "motor_id": "M_DIRECT",
            "reading_count": 3,
            "total_anomalies": 0,
            "timestamp_integrity": {
                "latest_arrival_valid": False,
                "all_invalid": False,
            },
        }
        dec = build_maintenance_decision(analysis, history=hist, data_quality=None)
        self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_direct_decision_missing_integrity_passed_fails_closed(self):
        analysis = self._synthetic_normal_analysis()
        hist = {
            "motor_id": "M_DIRECT",
            "reading_count": 4,
            "total_anomalies": 0,
            "timestamp_integrity": {
                "latest_arrival_valid": True,
                "all_invalid": False,
                # integrity_passed omitted intentionally
            },
        }
        dec = build_maintenance_decision(analysis, history=hist, data_quality=None)
        self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_direct_decision_invalid_integrity_metadata_in_analysis_fails_closed(self):
        for flag_key, flag_val in (
            ("latest_arrival_valid", False),
            ("all_invalid", True),
            ("has_ambiguous_tz", True),
            ("has_mixed_tz", True),
            ("invalid_source_timezone", True),
            ("latest_timestamp_conflicting", True),
        ):
            analysis = self._synthetic_normal_analysis()
            analysis["data_quality"] = {
                "quality_score": 100.0,
                "quality_category": "Good",
                "is_analysis_trusted": True,
                "timestamp_integrity": {
                    "integrity_passed": True,
                    flag_key: flag_val,
                },
            }
            dec = build_maintenance_decision(analysis, data_quality=None)
            self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY, msg=f"Failed on {flag_key}={flag_val}")

    def test_valid_timestamp_integrity_retains_routine_monitoring(self):
        ts = pd.date_range("2026-11-30 08:00:00", periods=4, freq="10min")
        df = pd.DataFrame(
            {
                "timestamp": ts,
                "motor_id": ["M_OK"] * 4,
                "temperature": [60.0, 60.1, 60.2, 60.1],
                "vibration": [2.0, 2.0, 2.1, 2.0],
                "rpm": [1450, 1450, 1451, 1450],
            }
        )
        analysis = analyze_motor_with_quality(df, motor_id="M_OK")
        hist = analyze_motor_history(df, "M_OK")
        pers = analyze_motor_persistence(df, "M_OK", history=hist)
        self.assertTrue(hist["timestamp_integrity"]["integrity_passed"])
        dec = build_maintenance_decision(
            analysis, hist, None, pers, data_quality=analysis["data_quality"]
        )
        self.assertEqual(dec["urgency"], URGENCY_ROUTINE_MONITORING)

    def test_dashboard_extract_latest_timestamp_str_fails_closed_on_invalid_or_mixed(self):
        from dashboard import _extract_latest_timestamp_str

        df_trailing_bad = pd.DataFrame(
            {
                "timestamp": ["2026-11-30 08:00:00", "2026-11-30 08:10:00", "BAD_TS"],
            }
        )
        self.assertEqual(
            _extract_latest_timestamp_str(df_trailing_bad),
            "N/A (Invalid/Untrusted Latest)",
        )

        df_all_bad = pd.DataFrame({"timestamp": ["bad1", None, "bad2"]})
        self.assertEqual(
            _extract_latest_timestamp_str(df_all_bad),
            "N/A (Invalid/Untrusted Latest)",
        )

        df_mixed_tz = pd.DataFrame(
            {"timestamp": ["2026-11-30 08:00:00", "2026-11-30 08:10:00+00:00"]}
        )
        self.assertEqual(
            _extract_latest_timestamp_str(df_mixed_tz),
            "N/A (Invalid/Untrusted Latest)",
        )

        df_valid = pd.DataFrame(
            {"timestamp": ["2026-11-30 08:20:00", "2026-11-30 08:00:00", "2026-11-30 08:10:00"]}
        )
        self.assertEqual(_extract_latest_timestamp_str(df_valid), "2026-11-30 08:20:00")


if __name__ == "__main__":
    unittest.main()
