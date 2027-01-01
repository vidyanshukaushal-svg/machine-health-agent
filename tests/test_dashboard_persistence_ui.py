"""Streamlit AppTest checks for V1.2 historical persistence UI integration."""

from pathlib import Path
import sys
import unittest
from tests._auth_test_helper import attach_test_auth
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_audit import validate_and_load_uploaded_csv
from src.data_quality import assess_fleet_data_quality
from src.historical_monitoring import analyze_motor_history


def _build_valid_audit_ws(csv_bytes, filename, fingerprint):
    val = validate_and_load_uploaded_csv(csv_bytes, filename)
    assert val["is_valid"], f"Unexpected upload failure: {val.get('error')}"
    fq = assess_fleet_data_quality(val["raw_df"])
    return {
        "fingerprint": fingerprint,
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


class TestDashboardPersistenceUI(unittest.TestCase):
    """Verify Motor Analytics persistence display, cache reuse, and failure isolation."""

    def test_builtin_motors_persistence_and_sudden_vs_persistent_distinction(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
        self.addCleanup(attach_test_auth(at).close)
        at.run()
        at.sidebar.radio[0].set_value("Motor Analytics").run()

        # 1. Motor_01: Normal, 0 anomalies, No Persistent Warning
        at.selectbox(key="analytics_motor").select("Motor_01").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        m1_captions = [c.value for c in at.caption]
        m1_markdown = [m.value for m in at.markdown]
        self.assertTrue(any("Anomaly Persistence Summary" in m for m in m1_markdown))
        self.assertTrue(any("No anomaly events recorded; no consecutive persistence streak observed" in c for c in m1_captions))
        self.assertTrue(any("Consecutive Streak: 0 current | 0 max (threshold 3)" in c for c in m1_captions))

        # 2. Motor_02: Critical, persistent warnings on Temperature (4) & Vibration (7) under Trusted Adaptive Baseline
        at.selectbox(key="analytics_motor").select("Motor_02").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        m2_captions = [c.value for c in at.caption]
        self.assertTrue(
            any("Sustained consecutive anomalies (>= 3 consecutive abnormal readings) detected on: Temperature, Vibration" in c for c in m2_captions)
        )
        self.assertTrue(any("Consecutive Streak: 4 current | 4 max (threshold 3)" in c for c in m2_captions))
        self.assertTrue(any("Consecutive Streak: 7 current | 7 max (threshold 3)" in c for c in m2_captions))
        # Existing trend dynamics & baseline captions remain preserved
        self.assertTrue(any("Earlier Avg:" in c and "Recent Avg:" in c for c in m2_captions))
        self.assertTrue(any("Avg Change: +3.18 °C/reading" in c for c in m2_captions))
        self.assertTrue(any("Max Positive Jump: +3.80 °C" in c for c in m2_captions))

        # 3. Motor_03: Short-run anomalies (2 vibration < 3) -> No Persistent Warning, Warning posture preserved
        at.selectbox(key="analytics_motor").select("Motor_03").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.error), 0)
        m3_captions = [c.value for c in at.caption]
        m3_markdown = [m.value for m in at.markdown]
        self.assertTrue(any("Motor_03" in m for m in m3_markdown))
        self.assertTrue(
            any("Sudden or short-run anomalies only: no single sensor reached 3 consecutive abnormal readings" in c for c in m3_captions)
        )
        self.assertTrue(any("Consecutive Streak: 2 current | 2 max (threshold 3)" in c for c in m3_captions))
        self.assertTrue(any("Short-run / sudden anomaly below persistence threshold" in c for c in m3_captions))

    def test_dirty_upload_streak_reset_and_recovered_historical_streak_notice(self):
        from streamlit.testing.v1 import AppTest

        # Motor M_RESET:
        # - temperature has 2 anomalies ("80", "95") preserved across 1 "ERR" (max_unknown_gap_records=1) -> "110" => 3 current | 3 max (Persistent Warning)
        # - vibration has 4 consecutive anomalies ("3.0", "3.8", "5.0", "3.5") under Trusted Adaptive Baseline (baseline=2.0)
        csv_bytes = (
            "timestamp,motor_id,temperature,vibration,rpm\n"
            "2026-11-30 08:00:00,M_RESET,60.0,2.0,1450\n"
            "2026-11-30 08:10:00,M_RESET,80.0,3.0,1450\n"
            "2026-11-30 08:20:00,M_RESET,95.0,3.8,1450\n"
            "2026-11-30 08:30:00,M_RESET,ERR,5.0,1450\n"
            "2026-11-30 08:40:00,M_RESET,110.0,2.0,1450\n"
        ).encode("utf-8")

        at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
        self.addCleanup(attach_test_auth(at).close)
        at.run()
        at.session_state["data_audit_workspace"] = _build_valid_audit_ws(
            csv_bytes, "reset_test.csv", "fp_v12_reset"
        )
        at.run()
        next(
            s for s in at.sidebar.selectbox if s.key == "active_analytics_dataset_selector"
        ).select("Uploaded Raw Dataset").run()
        at.sidebar.radio[0].set_value("Motor Analytics").run()
        self.assertFalse(at.exception)

        captions = [c.value for c in at.caption]
        # Temperature preserved across single ERR -> 3 current | 3 max
        self.assertTrue(any("Consecutive Streak: 3 current | 3 max (threshold 3)" in c for c in captions))
        # Vibration achieved persistent 3-streak then reset to 0 after normal 2.0 reading
        self.assertTrue(any("Consecutive Streak: 0 current | 3 max (threshold 3)" in c for c in captions))
        self.assertTrue(any("Earlier persistent streak reset on Vibration" in c for c in captions))
        self.assertTrue(
            any("Historical persistent streak reset after a later non-anomaly or missing/invalid reading." in c for c in captions)
        )

    def test_history_reuse_cache_hit_and_persistence_failure_isolation(self):
        from streamlit.testing.v1 import AppTest

        # 1. Verify analyze_motor_history is called once for Motor_02 on miss and 0 extra times on rerun cache hit
        with patch(
            "dashboard.analyze_motor_history", wraps=analyze_motor_history
        ) as spy_hist:
            at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at).close)
            at.run()
            at.sidebar.radio[0].set_value("Motor Analytics").run()
            at.selectbox(key="analytics_motor").select("Motor_02").run()
            self.assertFalse(at.exception)
            calls_after_first_render = spy_hist.call_count
            # Verify cached motor_detail holds persistence alongside history and trend_dynamics
            detail_cache = at.session_state["_motor_detail_cache"]
            m2_entry = next(v for k, v in detail_cache.items() if k.endswith("::Motor_02"))
            self.assertIn("history", m2_entry)
            self.assertIn("trend_dynamics", m2_entry)
            self.assertIn("persistence", m2_entry)
            self.assertTrue(m2_entry["persistence"]["has_persistent_warning"])

            # Rerun on the same motor hits cache -> analyze_motor_history call count unchanged
            at.run()
            self.assertEqual(spy_hist.call_count, calls_after_first_render)

        # 2. Verify persistence error isolation: failing analyze_motor_persistence must NOT break page
        with patch(
            "dashboard.analyze_motor_persistence",
            side_effect=RuntimeError("simulated_persistence_failure_secret"),
        ):
            at_err = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at_err).close)
            at_err.run()
            at_err.sidebar.radio[0].set_value("Motor Analytics").run()
            at_err.selectbox(key="analytics_motor").select("Motor_02").run()
            self.assertFalse(at_err.exception)
            err_texts = [e.value for e in at_err.error]
            self.assertFalse(any("simulated_persistence_failure_secret" in t for t in err_texts))
            # Core historical monitoring & trend sections still render cleanly
            err_captions = [c.value for c in at_err.caption]
            self.assertTrue(any("Avg Change: +3.18 °C/reading" in c for c in err_captions))
            metric_labels = [m.label for m in at_err.metric]
            self.assertIn("Total Anomalies", metric_labels)
            self.assertGreaterEqual(len(at_err.dataframe), 2)


if __name__ == "__main__":
    unittest.main()
