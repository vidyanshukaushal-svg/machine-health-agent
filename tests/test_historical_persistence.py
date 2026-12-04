"""Tests for historical persistence integration in src.historical_monitoring."""

from pathlib import Path
import sys
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_sensor_data
from src.historical_monitoring import (
    DEFAULT_PERSISTENCE_REQUIRED_COUNT,
    analyze_motor_history,
    analyze_motor_persistence,
    assess_persistence_from_history,
)


class TestHistoricalPersistence(unittest.TestCase):
    """Verify per-sensor and per-motor persistence detection without breaking legacy contracts."""

    @staticmethod
    def _make_df(timestamps, motor_id, temps, vibs, rpms):
        return pd.DataFrame(
            {
                "timestamp": timestamps,
                "motor_id": motor_id,
                "temperature": temps,
                "vibration": vibs,
                "rpm": rpms,
            }
        )

    def test_one_two_and_three_consecutive_anomalies(self):
        self.assertEqual(DEFAULT_PERSISTENCE_REQUIRED_COUNT, 3)

        # Row 0 baseline = 60.0 -> 1 anomaly (row 1 = 80.0), others normal
        ts4 = pd.date_range("2026-11-30 08:00:00", periods=4, freq="10min")
        one_anom = self._make_df(
            ts4, "M1", [60.0, 80.0, 65.0, 65.0], [2.0, 2.0, 2.0, 2.0], [1450, 1450, 1450, 1450]
        )
        p1 = analyze_motor_persistence(one_anom, "M1")
        t1 = p1["sensor_persistence"]["temperature"]
        self.assertEqual(t1["status"], "No Persistent Warning")
        self.assertFalse(t1["is_persistent"])
        self.assertEqual(t1["max_consecutive_anomalies"], 1)
        self.assertEqual(t1["current_consecutive_anomalies"], 0)

        # Row 0 = 60.0 (seed); row 1 = 80.0 (+33.33%), row 2 = 85.0 (+41.67%), row 3 = 62.0 (normal) -> 2 consecutive
        two_anom = self._make_df(
            ts4, "M1", [60.0, 80.0, 85.0, 62.0], [2.0, 2.0, 2.0, 2.0], [1450, 1450, 1450, 1450]
        )
        p2 = analyze_motor_persistence(two_anom, "M1")
        t2 = p2["sensor_persistence"]["temperature"]
        self.assertEqual(t2["status"], "No Persistent Warning")
        self.assertEqual(t2["max_consecutive_anomalies"], 2)
        self.assertEqual(t2["current_consecutive_anomalies"], 0)
        self.assertFalse(p2["has_persistent_warning"])

        # Rows 1, 2, 3 escalate cleanly so all 3 exceed 15% over expanding prior avg -> 3 consecutive
        three_anom = self._make_df(
            ts4, "M1", [60.0, 80.0, 90.0, 105.0], [2.0, 2.0, 2.0, 2.0], [1450, 1450, 1450, 1450]
        )
        p3 = analyze_motor_persistence(three_anom, "M1")
        t3 = p3["sensor_persistence"]["temperature"]
        self.assertEqual(t3["status"], "Persistent Warning")
        self.assertTrue(t3["is_persistent"])
        self.assertEqual(t3["max_consecutive_anomalies"], 3)
        self.assertEqual(t3["current_consecutive_anomalies"], 3)
        self.assertTrue(p3["has_persistent_warning"])
        self.assertEqual(p3["persistent_sensors"], ["temperature"])
        self.assertEqual(p3["overall_persistence_status"], "Persistent Warning")

    def test_counter_reset_and_historical_max_vs_current_trailing_streak(self):
        # Escalate for 3 readings (rows 1,2,3 -> max=3), reset cleanly at row 4 (62.0), then 1 anomaly at row 5
        ts6 = pd.date_range("2026-11-30 08:00:00", periods=6, freq="10min")
        df = self._make_df(
            ts6,
            "M_REC",
            [60.0, 80.0, 95.0, 115.0, 62.0, 110.0],
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            [1450, 1450, 1450, 1450, 1450, 1450],
        )
        # Verify row-by-row statuses directly
        hist = analyze_motor_history(df, "M_REC")
        statuses = [e["sensor_results"]["temperature"] for e in hist["status_history"]]
        self.assertEqual(
            statuses,
            [
                "Insufficient Data",
                "Anomaly Detected",
                "Anomaly Detected",
                "Anomaly Detected",
                "Normal Behaviour",
                "Anomaly Detected",
            ],
        )

        res = analyze_motor_persistence(df, "M_REC", history=hist)
        temp = res["sensor_persistence"]["temperature"]
        self.assertEqual(temp["status"], "Persistent Warning")
        self.assertEqual(temp["max_consecutive_anomalies"], 3)
        self.assertEqual(temp["current_consecutive_anomalies"], 1)

    def test_independent_sensor_counters_and_multi_motor_isolation(self):
        # Motor_A has alternating temperature and vibration anomalies (never 3 consecutive on same sensor)
        ts5 = pd.date_range("2026-11-30 08:00:00", periods=5, freq="10min")
        df_a = self._make_df(
            ts5,
            "Motor_A",
            [60.0, 80.0, 62.0, 85.0, 65.0],
            [2.0, 2.0, 3.2, 2.1, 3.8],
            [1450, 1450, 1450, 1450, 1450],
        )
        # Motor_B has 4 consecutive vibration anomalies (rows 1..4) under Trusted Adaptive Baseline
        df_b = self._make_df(
            ts5,
            "Motor_B",
            [60.0, 60.0, 60.0, 60.0, 60.0],
            [2.0, 3.0, 3.8, 5.0, 3.5],
            [1450, 1450, 1450, 1450, 1450],
        )
        combined = pd.concat([df_a, df_b], ignore_index=True)

        pa = analyze_motor_persistence(combined, "Motor_A")
        self.assertFalse(pa["has_persistent_warning"])
        self.assertEqual(pa["overall_persistence_status"], "No Persistent Warning")
        self.assertEqual(pa["sensor_persistence"]["temperature"]["max_consecutive_anomalies"], 1)
        self.assertEqual(pa["sensor_persistence"]["vibration"]["max_consecutive_anomalies"], 1)

        pb = analyze_motor_persistence(combined, "Motor_B")
        self.assertTrue(pb["has_persistent_warning"])
        self.assertEqual(pb["persistent_sensors"], ["vibration"])
        self.assertEqual(pb["sensor_persistence"]["vibration"]["max_consecutive_anomalies"], 4)
        self.assertEqual(pb["sensor_persistence"]["vibration"]["current_consecutive_anomalies"], 4)
        self.assertEqual(pb["sensor_persistence"]["temperature"]["max_consecutive_anomalies"], 0)

        # Separate recovery scenario: 3 consecutive anomalies followed by genuine normal recovery (2.0, 2.05)
        ts6 = pd.date_range("2026-11-30 08:00:00", periods=6, freq="10min")
        df_b_rec = self._make_df(
            ts6,
            "Motor_B_Rec",
            [60.0, 60.0, 60.0, 60.0, 60.0, 60.0],
            [2.0, 3.0, 3.8, 5.0, 2.0, 2.05],
            [1450, 1450, 1450, 1450, 1450, 1450],
        )
        pb_rec = analyze_motor_persistence(df_b_rec, "Motor_B_Rec")
        self.assertTrue(pb_rec["has_persistent_warning"])
        self.assertEqual(pb_rec["sensor_persistence"]["vibration"]["max_consecutive_anomalies"], 3)
        self.assertEqual(pb_rec["sensor_persistence"]["vibration"]["current_consecutive_anomalies"], 0)

    def test_missing_invalid_and_zero_baseline_readings_reset_counters(self):
        ts5 = pd.date_range("2026-11-30 08:00:00", periods=5, freq="10min")
        # Row 1 & 2 = Anomaly; Row 3 = 1 "ERR" preserves streak (max_unknown_gap_records=1); Row 4 = Anomaly -> Persistent Warning (3)
        df_dirty = self._make_df(
            ts5,
            "M_DIRTY",
            [60.0, 80.0, 95.0, "ERR", 110.0],
            [2.0, 3.0, float("nan"), 3.8, 5.0],
            [0.0, 0.0, 0.0, 1450, 1450],
        )
        res = analyze_motor_persistence(df_dirty, "M_DIRTY")
        t_res = res["sensor_persistence"]["temperature"]
        self.assertEqual(t_res["status"], "Persistent Warning")
        self.assertEqual(t_res["max_consecutive_anomalies"], 3)
        self.assertEqual(t_res["current_consecutive_anomalies"], 3)

        # Two consecutive "ERR" packets reset persistence streak
        ts6 = pd.date_range("2026-11-30 08:00:00", periods=6, freq="10min")
        df_two_err = self._make_df(
            ts6,
            "M_TWO_ERR",
            [60.0, 80.0, 95.0, "ERR", "ERR", 110.0],
            [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            [1450, 1450, 1450, 1450, 1450, 1450],
        )
        res_two_err = analyze_motor_persistence(df_two_err, "M_TWO_ERR")
        t_two = res_two_err["sensor_persistence"]["temperature"]
        self.assertEqual(t_two["status"], "No Persistent Warning")
        self.assertEqual(t_two["max_consecutive_anomalies"], 2)
        self.assertEqual(t_two["current_consecutive_anomalies"], 1)

        # Row 2 NaN preserves 1-gap vibration streak across 3.0 -> NaN -> 3.8 -> 5.0
        v_res = res["sensor_persistence"]["vibration"]
        self.assertEqual(v_res["status"], "Persistent Warning")
        self.assertEqual(v_res["max_consecutive_anomalies"], 3)
        self.assertEqual(v_res["current_consecutive_anomalies"], 3)

        # Rows 1..4 RPM have Zero Baseline -> never updates baseline or counts as Anomaly Detected
        r_res = res["sensor_persistence"]["rpm"]
        self.assertEqual(r_res["status"], "No Persistent Warning")
        self.assertEqual(r_res["max_consecutive_anomalies"], 0)

    def test_chronological_ordering_before_streak_detection(self):
        # Scrambled timestamps: chronological temperatures are 60 -> 80 -> 95 -> 115 (3 consecutive anomalies)
        df_scrambled = self._make_df(
            [
                "2026-11-30 08:30:00",
                "2026-11-30 08:00:00",
                "2026-11-30 08:20:00",
                "2026-11-30 08:10:00",
            ],
            "M_SORT",
            [115.0, 60.0, 95.0, 80.0],
            [2.0, 2.0, 2.0, 2.0],
            [1450, 1450, 1450, 1450],
        )
        res = analyze_motor_persistence(df_scrambled, "M_SORT")
        self.assertTrue(res["has_persistent_warning"])
        self.assertEqual(res["sensor_persistence"]["temperature"]["max_consecutive_anomalies"], 3)
        self.assertEqual(res["sensor_persistence"]["temperature"]["current_consecutive_anomalies"], 3)

    def test_empty_missing_history_and_invalid_required_count(self):
        for bad_count in (0, -1, -5, True, False, 2.5, "3", None):
            with self.assertRaises(ValueError):
                assess_persistence_from_history({}, required_count=bad_count)
            with self.assertRaises(ValueError):
                analyze_motor_persistence(pd.DataFrame(), "M1", required_count=bad_count)

        for empty_hist in (None, {}, {"motor_id": "M_EMPTY"}, {"motor_id": "M_EMPTY", "status_history": None}):
            res = assess_persistence_from_history(empty_hist)
            self.assertEqual(res["overall_persistence_status"], "No Persistent Warning")
            self.assertFalse(res["has_persistent_warning"])
            self.assertEqual(res["persistent_sensors"], [])
            for sensor in ("temperature", "vibration", "rpm"):
                self.assertEqual(res["sensor_persistence"][sensor]["status"], "No Persistent Warning")
                self.assertEqual(res["sensor_persistence"][sensor]["max_consecutive_anomalies"], 0)
                self.assertEqual(res["sensor_persistence"][sensor]["current_consecutive_anomalies"], 0)

        # Malformed entries and unknown statuses reset safely
        custom_hist = {
            "motor_id": "M_UNKNOWN",
            "reading_count": 5,
            "status_history": [
                {"sensor_results": {"temperature": "Anomaly Detected"}},
                {"sensor_results": {"temperature": "Anomaly Detected"}},
                {"sensor_results": {"temperature": "Unknown Custom Status"}},
                "malformed_entry",
                {"sensor_results": {"temperature": "Anomaly Detected"}},
            ],
        }
        unk_res = assess_persistence_from_history(custom_hist)
        self.assertEqual(unk_res["sensor_persistence"]["temperature"]["status"], "No Persistent Warning")
        self.assertEqual(unk_res["sensor_persistence"]["temperature"]["max_consecutive_anomalies"], 2)
        self.assertEqual(unk_res["sensor_persistence"]["temperature"]["current_consecutive_anomalies"], 1)

    def test_builtin_csv_reuse_precomputed_history_and_backward_compatibility(self):
        df = load_sensor_data(PROJECT_ROOT / "data" / "motor_sensor_data.csv")

        expected_hist_keys = {
            "motor_id",
            "reading_count",
            "timeline",
            "anomaly_counts_by_sensor",
            "total_anomalies",
            "sensor_trends",
            "status_history",
            "baseline_state",
            "any_drift_paused",
            "any_baseline_untrusted",
            "timestamp_integrity",
            "duplicate_summary",
        }

        for motor_id in ("Motor_01", "Motor_02", "Motor_03"):
            hist = analyze_motor_history(df, motor_id)
            self.assertEqual(set(hist.keys()), expected_hist_keys)
            from_df = analyze_motor_persistence(df, motor_id)
            from_hist = assess_persistence_from_history(hist)
            from_reused = analyze_motor_persistence(df, motor_id, history=hist)
            self.assertEqual(from_df, from_hist)
            self.assertEqual(from_df, from_reused)

        # Verified against actual data/motor_sensor_data.csv contents:
        p1 = analyze_motor_persistence(df, "Motor_01")
        self.assertFalse(p1["has_persistent_warning"])
        self.assertEqual(p1["sensor_persistence"]["temperature"]["max_consecutive_anomalies"], 0)
        self.assertEqual(p1["sensor_persistence"]["vibration"]["max_consecutive_anomalies"], 0)

        # Motor_02: 4 consecutive temperature anomalies (09:00..09:30), 7 consecutive vibration anomalies (08:30..09:30) under Trusted Adaptive Baseline
        p2 = analyze_motor_persistence(df, "Motor_02")
        self.assertTrue(p2["has_persistent_warning"])
        self.assertEqual(p2["persistent_sensors"], ["temperature", "vibration"])
        self.assertEqual(p2["sensor_persistence"]["temperature"]["max_consecutive_anomalies"], 4)
        self.assertEqual(p2["sensor_persistence"]["temperature"]["current_consecutive_anomalies"], 4)
        self.assertEqual(p2["sensor_persistence"]["vibration"]["max_consecutive_anomalies"], 7)
        self.assertEqual(p2["sensor_persistence"]["vibration"]["current_consecutive_anomalies"], 7)
        self.assertEqual(p2["sensor_persistence"]["rpm"]["status"], "No Persistent Warning")

        # Motor_03: 2 consecutive vibration anomalies (09:20, 09:30) -> below required_count=3
        p3 = analyze_motor_persistence(df, "Motor_03")
        self.assertFalse(p3["has_persistent_warning"])
        self.assertEqual(p3["sensor_persistence"]["vibration"]["max_consecutive_anomalies"], 2)
        self.assertEqual(p3["sensor_persistence"]["vibration"]["current_consecutive_anomalies"], 2)
        self.assertEqual(p3["sensor_persistence"]["vibration"]["status"], "No Persistent Warning")

    def test_precomputed_history_mismatched_motor_id_raises_value_error(self):
        df = load_sensor_data(PROJECT_ROOT / "data" / "motor_sensor_data.csv")
        hist_m2 = analyze_motor_history(df, "Motor_02")

        with self.assertRaises(ValueError) as ctx:
            analyze_motor_persistence(df, "Motor_01", history=hist_m2)
        self.assertIn("Motor_02", str(ctx.exception))
        self.assertIn("Motor_01", str(ctx.exception))

        # Matching ID still reuses cleanly
        reused = analyze_motor_persistence(df, "Motor_02", history=hist_m2)
        self.assertTrue(reused["has_persistent_warning"])

        # History without motor_id still works without spurious mismatch
        anon_hist = {"status_history": hist_m2["status_history"]}
        res_anon = analyze_motor_persistence(df, "Motor_02", history=anon_hist)
        self.assertEqual(res_anon["motor_id"], "Motor_02")
        self.assertTrue(res_anon["has_persistent_warning"])


if __name__ == "__main__":
    unittest.main()
