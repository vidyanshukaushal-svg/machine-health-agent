"""Tests for src.trend_detection hardening, timestamp spacing, and dashboard integration."""

from pathlib import Path
import sys
import unittest
from tests._auth_test_helper import attach_test_auth

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_audit import validate_and_load_uploaded_csv
from src.data_loader import load_sensor_data
from src.data_quality import assess_fleet_data_quality
from src.historical_monitoring import analyze_motor_history, analyze_motor_trend_dynamics
from src.trend_detection import (
    analyze_channel_dynamics,
    analyze_trend,
    assess_timestamp_spacing,
    calculate_maximum_absolute_jump,
    calculate_maximum_jump,
    calculate_rate_of_change,
    detect_trend,
)


class TestTrendDetectionModule(unittest.TestCase):
    """Verify backward compatibility and dirty-data/timestamp hardening in trend_detection.py."""

    def test_existing_valid_numeric_signatures_and_outputs_preserved(self):
        inc = [56.0, 58.5, 61.2, 64.0]
        self.assertEqual(detect_trend(inc), "INCREASING")
        self.assertEqual(calculate_rate_of_change(inc), 2.67)
        self.assertEqual(calculate_maximum_jump(inc), 2.8)
        self.assertEqual(
            analyze_trend(inc),
            {
                "direction": "INCREASING",
                "rate_of_change": 2.67,
                "maximum_jump": 2.8,
            },
        )

        dec = [1450, 1440, 1420]
        self.assertEqual(detect_trend(dec), "DECREASING")
        self.assertEqual(calculate_rate_of_change(dec), -15.0)
        self.assertEqual(calculate_maximum_jump(dec), -10)

        flat = [60.0, 62.0, 60.0]
        self.assertEqual(detect_trend(flat), "STABLE")
        self.assertEqual(calculate_rate_of_change(flat), 0.0)
        self.assertEqual(calculate_maximum_jump(flat), 2.0)

        self.assertEqual(analyze_trend([60.0]), {"status": "Insufficient Data"})
        self.assertEqual(analyze_trend([]), {"status": "Insufficient Data"})

    def test_dirty_values_none_nan_inf_bool_and_invalid_strings_handled_safely(self):
        dirty = [None, 60.0, float("nan"), True, "ERR", 63.0, float("inf"), "69.0", -float("inf")]
        self.assertEqual(detect_trend(dirty), "INCREASING")
        self.assertEqual(calculate_rate_of_change(dirty), 4.5)
        self.assertEqual(calculate_maximum_jump(dirty), 6.0)
        self.assertEqual(calculate_maximum_absolute_jump(dirty), (6.0, 0.0))

        only_one_valid = [None, float("nan"), True, "BAD", 55.5]
        self.assertEqual(detect_trend(only_one_valid), "Insufficient Data")
        self.assertIsNone(calculate_rate_of_change(only_one_valid))
        self.assertIsNone(calculate_maximum_jump(only_one_valid))
        self.assertEqual(analyze_trend(only_one_valid), {"status": "Insufficient Data"})

    def test_max_positive_jump_preserved_and_abs_jump_plus_drop_captured(self):
        # Sudden drop of -250 RPM dominates while max positive step is +10
        rpm_drop = [1450, 1455, 1205, 1215]
        self.assertEqual(calculate_maximum_jump(rpm_drop), 10)
        self.assertEqual(calculate_maximum_absolute_jump(rpm_drop), (250, 250))

        # Mixed swings: +2.0 upward vs -6.5 downward
        mixed = [60.0, 62.0, 55.5, 56.5]
        self.assertEqual(calculate_maximum_jump(mixed), 2.0)
        self.assertEqual(calculate_maximum_absolute_jump(mixed), (6.5, 6.5))

    def test_timestamp_alignment_and_spacing_guard_for_rate_of_change(self):
        # Equally spaced 10-minute intervals support time-normalized rate_per_hour
        ts_equal = pd.date_range("2026-11-27 08:00:00", periods=4, freq="10min")
        dyn_eq = analyze_channel_dynamics([60.0, 61.0, 62.0, 63.0], timestamps=ts_equal)
        self.assertTrue(dyn_eq["timestamp_spacing"]["is_equally_spaced"])
        self.assertTrue(dyn_eq["timestamp_spacing"]["supports_time_rate"])
        self.assertEqual(dyn_eq["timestamp_spacing"]["interval_seconds"], 600)
        self.assertEqual(dyn_eq["rate_per_observation"], 1.0)
        self.assertEqual(dyn_eq["rate_per_hour"], 6.0)

        # Dropping row index 1 ('ERR') creates an uneven gap (08:00 -> 08:20 -> 08:30)!
        # Alignment must preserve 08:00, 08:20, 08:30 -> irregular spacing -> NO time rate!
        dyn_gap = analyze_channel_dynamics(
            [60.0, "ERR", 62.0, 63.0],
            timestamps=ts_equal,
        )
        self.assertEqual(dyn_gap["valid_count"], 3)
        self.assertFalse(dyn_gap["timestamp_spacing"]["is_equally_spaced"])
        self.assertFalse(dyn_gap["timestamp_spacing"]["supports_time_rate"])
        self.assertEqual(dyn_gap["timestamp_spacing"]["status"], "irregular")
        self.assertEqual(dyn_gap["rate_per_observation"], 1.5)
        self.assertIsNone(dyn_gap["rate_per_hour"])

        # Duplicate timestamps -> supports_time_rate False, rate_per_hour None
        ts_dup = [
            "2026-11-27 08:00:00",
            "2026-11-27 08:10:00",
            "2026-11-27 08:10:00",
            "2026-11-27 08:20:00",
        ]
        dyn_dup = analyze_channel_dynamics([60.0, 61.0, 62.0, 63.0], timestamps=ts_dup)
        self.assertEqual(dyn_dup["timestamp_spacing"]["status"], "duplicate_timestamps")
        self.assertFalse(dyn_dup["timestamp_spacing"]["supports_time_rate"])
        self.assertIsNone(dyn_dup["rate_per_hour"])

        # Missing timestamps altogether -> rate_per_hour stays None
        dyn_no_ts = analyze_channel_dynamics([60.0, 61.0, 62.0])
        self.assertEqual(dyn_no_ts["timestamp_spacing"]["status"], "unavailable")
        self.assertIsNone(dyn_no_ts["rate_per_hour"])


class TestHistoricalTrendDynamicsIntegration(unittest.TestCase):
    """Verify additive integration with src.historical_monitoring without schema breakage."""

    def test_builtin_dataset_motor_dynamics_and_analyze_motor_history_schema_unchanged(self):
        df = load_sensor_data(PROJECT_ROOT / "data" / "motor_sensor_data.csv")

        hist_keys = {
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
        hist_m2 = analyze_motor_history(df, "Motor_02")
        self.assertEqual(set(hist_m2.keys()), hist_keys)
        self.assertEqual(
            set(hist_m2["sensor_trends"]["temperature"].keys()),
            {"sensor", "direction", "earlier_avg", "recent_avg", "change_ratio"},
        )

        dyn_m2 = analyze_motor_trend_dynamics(df, "Motor_02")
        temp_m2 = dyn_m2["channel_dynamics"]["temperature"]
        self.assertTrue(temp_m2["timestamp_spacing"]["supports_time_rate"])
        self.assertEqual(temp_m2["timestamp_spacing"]["interval_seconds"], 600)
        self.assertEqual(temp_m2["rate_per_observation"], 3.18)
        self.assertEqual(temp_m2["rate_per_hour"], 19.07)
        self.assertEqual(temp_m2["maximum_positive_jump"], 3.8)
        self.assertEqual(temp_m2["maximum_drop"], 0.0)

        rpm_m2 = dyn_m2["channel_dynamics"]["rpm"]
        self.assertEqual(rpm_m2["maximum_positive_jump"], -1)
        self.assertEqual(rpm_m2["maximum_absolute_jump"], 2)
        self.assertEqual(rpm_m2["maximum_drop"], 2)

        dyn_m3 = analyze_motor_trend_dynamics(df, "Motor_03")
        vib_m3 = dyn_m3["channel_dynamics"]["vibration"]
        self.assertEqual(vib_m3["maximum_positive_jump"], 2.3)

    def test_out_of_order_dirty_missing_and_duplicate_rows_preserve_alignment(self):
        raw = pd.DataFrame(
            {
                "timestamp": [
                    "2026-11-27 08:30:00",
                    "2026-11-27 08:00:00",
                    "2026-11-27 08:10:00",
                    "2026-11-27 08:20:00",
                    "2026-11-27 08:20:00",
                    "bad-timestamp",
                ],
                "motor_id": ["M_MIX", "M_MIX", "M_MIX", "M_MIX", "M_MIX", "M_MIX"],
                # Temperature drops one reading ('ERR' at 08:10) and keeps duplicate 08:20 -> irregular
                "temperature": [69.0, 60.0, "ERR", 64.0, 66.0, 999.0],
                # Vibration is valid cleanly at all timestamps, with duplicate 08:20 -> duplicate_timestamps
                "vibration": [5.0, 2.0, 2.5, 2.2, 3.0, 99.0],
                "rpm": [1450, 1450, None, float("nan"), 1400, 1450],
            }
        )
        dyn = analyze_motor_trend_dynamics(raw, "M_MIX")
        # 5 valid timestamps after dropping bad-timestamp (invalid timestamp row 999.0 excluded)
        self.assertEqual(dyn["reading_count"], 5)

        t_dyn = dyn["channel_dynamics"]["temperature"]
        self.assertEqual(t_dyn["valid_count"], 4)
        self.assertFalse(t_dyn["timestamp_spacing"]["supports_time_rate"])
        self.assertIsNone(t_dyn["rate_per_hour"])
        self.assertEqual(t_dyn["rate_per_observation"], 3.0)
        self.assertEqual(t_dyn["maximum_positive_jump"], 4.0)

        v_dyn = dyn["channel_dynamics"]["vibration"]
        self.assertEqual(v_dyn["timestamp_spacing"]["status"], "duplicate_timestamps")
        self.assertIsNone(v_dyn["rate_per_hour"])
        self.assertEqual(v_dyn["maximum_drop"], 0.3)

        r_dyn = dyn["channel_dynamics"]["rpm"]
        self.assertEqual(r_dyn["valid_count"], 3)
        self.assertEqual(r_dyn["maximum_drop"], 50)
        self.assertEqual(r_dyn["maximum_positive_jump"], 50)


class TestDashboardTrendDynamicsUI(unittest.TestCase):
    """AppTest checks verifying Motor Analytics renders trend dynamics cleanly."""

    def test_motor_analytics_displays_step_rates_jumps_and_irregular_spacing_honestly(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=20)
        self.addCleanup(attach_test_auth(at).close)
        at.run()
        at.sidebar.radio[0].set_value("Motor Analytics").run()
        at.selectbox(key="analytics_motor").select("Motor_02").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)

        captions = [c.value for c in at.caption]
        self.assertTrue(any("Avg Change: +3.18 °C/reading (+19.07 °C/hr · 600s cadence)" in c for c in captions))
        self.assertTrue(any("Max Positive Jump: +3.80 °C" in c for c in captions))
        self.assertTrue(any("Max Drop: -2.00 RPM" in c for c in captions))

        # Switch to irregular-interval uploaded dataset -> MUST NOT emit '/hr' time rate
        irregular_csv = (
            "timestamp,motor_id,temperature,vibration,rpm\n"
            "2026-11-27 08:00:00,M_IRR,60.0,2.0,1450\n"
            "2026-11-27 08:10:00,M_IRR,62.0,2.2,1440\n"
            "2026-11-27 08:40:00,M_IRR,68.0,4.5,1410\n"
        ).encode("utf-8")
        val = validate_and_load_uploaded_csv(irregular_csv, "irregular.csv")
        self.assertTrue(val["is_valid"])
        fq = assess_fleet_data_quality(val["raw_df"])
        at.session_state["data_audit_workspace"] = {
            "fingerprint": "fp_trend_irregular",
            "is_valid": True,
            "validation": val,
            "error": None,
            "metadata": val["metadata"],
            "raw_df": val["raw_df"],
            "initial_fleet_quality": fq,
            "initial_findings": [],
            "initial_suggestions": [],
            "current_findings": [],
            "current_suggestions": [],
            "reviewed_df": None,
            "reviewed_fleet_quality": None,
            "audit_trail": [],
            "decision_log": [],
            "pending_previews": {},
            "applied_keys": {},
            "rejected_keys": {},
        }
        at.run()
        next(
            s for s in at.sidebar.selectbox if s.key == "active_analytics_dataset_selector"
        ).select("Uploaded Raw Dataset").run()
        self.assertFalse(at.exception)

        irr_captions = [c.value for c in at.caption]
        self.assertTrue(any("Avg Change: +4.00 °C/reading (irregular)" in c for c in irr_captions))
        self.assertFalse(any("/hr" in c for c in irr_captions))


if __name__ == "__main__":
    unittest.main()
