"""Phase 4B noisy, incomplete, and corrupted telemetry validation tests (offline)."""

from datetime import datetime, timedelta
import importlib
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_audit import (
    apply_approved_corrections,
    build_audit_findings_table,
    generate_correction_suggestions,
    validate_and_load_uploaded_csv,
)
from src.data_quality import assess_fleet_data_quality, assess_motor_data_quality
from src.gemini_explainer import create_gemini_guard_state, summarize_motor_metrics
from src.historical_monitoring import (
    analyze_motor_history,
    analyze_motor_persistence,
    analyze_motor_trend_dynamics,
    assess_sensor_trend,
)
from src.maintenance_decision import (
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
)
from src.maintenance_priority import assess_motor_priority
from src.motor_analysis import analyze_motor_with_quality
from src.report_generator import generate_motor_report_pdf
from src.trend_detection import analyze_channel_dynamics


def _make_timestamps(count, start="2026-11-30 08:00:00", interval_minutes=10):
    """Build deterministic timestamp strings at fixed minute intervals."""
    base = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    return [
        (base + timedelta(minutes=interval_minutes * idx)).strftime("%Y-%m-%d %H:%M:%S")
        for idx in range(count)
    ]


def _make_noisy_df(
    motor_id,
    temperatures,
    vibrations,
    rpms,
    timestamps=None,
    interval_minutes=10,
):
    """Build a synthetic telemetry DataFrame with explicit units and optional custom timestamps."""
    n = len(temperatures)
    assert len(vibrations) == n and len(rpms) == n
    ts_list = (
        list(timestamps)
        if timestamps is not None
        else _make_timestamps(n, interval_minutes=interval_minutes)
    )
    assert len(ts_list) == n
    return pd.DataFrame(
        {
            "timestamp": ts_list,
            "motor_id": [motor_id] * n,
            "temperature": list(temperatures),
            "vibration": list(vibrations),
            "rpm": list(rpms),
        }
    )


def _run_full_pipeline(df, motor_id, reference_time=None):
    """Run deterministic data-quality, snapshot, history, trend, and decision pipeline."""
    sub = df[df["motor_id"] == motor_id].copy()
    motor_quality = assess_motor_data_quality(
        sub, motor_id=motor_id, reference_time=reference_time
    )
    analysis = analyze_motor_with_quality(sub, motor_id=motor_id)
    if isinstance(motor_quality, dict):
        analysis["data_quality"] = motor_quality
        analysis["quality_score"] = motor_quality.get("quality_score")
        analysis["quality_category"] = motor_quality.get("quality_category")
        analysis["is_analysis_trusted"] = bool(
            motor_quality.get("is_analysis_trusted", True)
        )

    history = analyze_motor_history(df, motor_id)
    dynamics = analyze_motor_trend_dynamics(df, motor_id)
    persistence = analyze_motor_persistence(df, motor_id, history=history)
    metrics = summarize_motor_metrics(sub)
    priority_info = assess_motor_priority(analysis, history, motor_quality=motor_quality)
    decision = build_maintenance_decision(
        motor_analysis=analysis,
        history=history,
        trend_dynamics=dynamics,
        persistence=persistence,
        sensor_metrics=metrics,
        priority_info=priority_info,
        data_quality=motor_quality,
    )
    return {
        "quality": motor_quality,
        "analysis": analysis,
        "history": history,
        "dynamics": dynamics,
        "persistence": persistence,
        "metrics": metrics,
        "priority": priority_info,
        "decision": decision,
    }


def _extract_pdf_text(pdf_bytes):
    """Extract literal text runs from an uncompressed ReportLab PDF stream."""
    chunks = re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", pdf_bytes)
    parts = []
    for raw in chunks:
        decoded = (
            raw.replace(rb"\\", b"\\")
            .replace(rb"\(", b"(")
            .replace(rb"\)", b")")
            .decode("latin-1", errors="replace")
        )
        parts.append(decoded)
    return " ".join(parts)


class TestMissingReadingsNoisyTelemetry(unittest.TestCase):
    """Category 1: Missing readings, single-channel outages, and trailing dropouts."""

    def test_single_channel_intermittent_missing_temp_vib_and_rpm(self):
        cases = [
            (
                "M_MISS_TEMP",
                [60.0, None, 60.2, "", 60.1, np.nan, 60.3, 60.1, 60.0, 60.2],
                [2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
                [1450, 1451, 1449, 1450, 1451, 1450, 1449, 1450, 1451, 1450],
                3,
            ),
            (
                "M_MISS_VIB",
                [60.0, 60.1, 60.2, 60.0, 60.1, 60.2, 60.1, 60.0, 60.2, 60.1],
                [2.0, None, 2.1, np.nan, 2.0, "", 2.1, 2.0, 2.1, 2.0],
                [1450, 1451, 1449, 1450, 1451, 1450, 1449, 1450, 1451, 1450],
                3,
            ),
            (
                "M_MISS_RPM",
                [60.0, 60.1, 60.2, 60.0, 60.1, 60.2, 60.1, 60.0, 60.2, 60.1],
                [2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
                [1450, None, 1451, np.nan, 1449, "", 1450, 1451, 1450, 1449],
                3,
            ),
        ]
        for motor_id, temps, vibs, rpms, expected_missing in cases:
            with self.subTest(motor_id=motor_id):
                df = _make_noisy_df(motor_id, temps, vibs, rpms)
                out = _run_full_pipeline(df, motor_id)
                q = out["quality"]
                self.assertEqual(q["issue_counts"]["missing_cells"], expected_missing)
                self.assertTrue(q["is_analysis_trusted"])
                self.assertGreaterEqual(q["quality_score"], 85.0)
                self.assertEqual(out["decision"]["urgency"], URGENCY_ROUTINE_MONITORING)

    def test_heavy_intermittent_missing_drops_trust_and_triggers_verify(self):
        # 10 rows (50 cells): 2 valid rows keep usable_channels=3 (not Insufficient Data),
        # while 19 invalid + 12 missing cells yield invalid=30.0(cap) + missing=14.4 -> 55.6 Poor (<60.0)
        ts = _make_timestamps(10)
        for idx in (1, 2, 3, 4):
            ts[idx] = "BAD_TS"
        for idx in (6, 7, 8):
            ts[idx] = None
        df = _make_noisy_df(
            motor_id="M_HEAVY_MISS",
            temperatures=[60.0, "ERR", "ERR", "ERR", "ERR", "ERR", None, None, None, 60.2],
            vibrations=[2.0, "ERR", "ERR", "ERR", "ERR", "ERR", None, None, None, 2.1],
            rpms=[1450, "ERR", "ERR", "ERR", "ERR", "ERR", None, None, None, 1451],
            timestamps=ts,
        )
        out = _run_full_pipeline(df, "M_HEAVY_MISS")
        q = out["quality"]
        self.assertFalse(q["is_analysis_trusted"])
        self.assertLess(q["quality_score"], 60.0)
        self.assertEqual(q["quality_category"], "Poor")
        self.assertEqual(out["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_complete_channel_outage_triggers_verify_telemetry_first(self):
        # Total temperature channel outage while vibration and RPM remain valid
        df = _make_noisy_df(
            motor_id="M_OUTAGE_TEMP",
            temperatures=[None, np.nan, "", None, np.nan, ""],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450],
        )
        out = _run_full_pipeline(df, "M_OUTAGE_TEMP")
        # Even if raw quality penalty on one missing column leaves Fair score,
        # downstream channel availability enforces Verify Telemetry First.
        self.assertEqual(out["analysis"]["overall_status"], "Insufficient Data")
        self.assertEqual(out["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_latest_row_missing_or_invalid_should_not_be_masked_by_prior_row(self):
        # Stage A fix: missing/invalid final chronological reading must mark channel Insufficient Data
        # and trigger Verify Telemetry First rather than silently evaluating row N-2.
        df = _make_noisy_df(
            motor_id="M_TRAIL_MASK",
            temperatures=[60.0, 60.1, 60.2, 60.0, 60.2, None],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1450, 1449, 1450, 1451],
        )
        out = _run_full_pipeline(df, "M_TRAIL_MASK")
        self.assertEqual(out["analysis"]["sensor_results"]["temperature"], "Insufficient Data")
        self.assertEqual(out["analysis"]["overall_status"], "Insufficient Data")
        self.assertEqual(out["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_out_of_order_trailing_invalid_readings_across_channels_and_dashboard_parity(self):
        import dashboard as dash_mod

        tokens = [None, "ERR", float("nan"), float("inf"), float("-inf")]
        base_ts = _make_timestamps(6)
        # Shuffle so the chronologically latest timestamp (idx 5) sits in the middle of input rows
        order = [0, 2, 5, 1, 4, 3]
        shuffled_ts = [base_ts[i] for i in order]

        for sensor_name in ("temperature", "vibration", "rpm"):
            for tok in tokens:
                with self.subTest(sensor=sensor_name, token=repr(tok)):
                    vals_t = [60.0, 60.1, 60.2, 60.0, 60.1, 60.2]
                    vals_v = [2.0, 2.1, 2.0, 2.1, 2.0, 2.1]
                    vals_r = [1450, 1451, 1449, 1450, 1451, 1450]
                    target_map = {"temperature": vals_t, "vibration": vals_v, "rpm": vals_r}
                    target_map[sensor_name][5] = tok  # chronologically latest sample

                    df = _make_noisy_df(
                        f"M_OOO_{sensor_name}",
                        [vals_t[i] for i in order],
                        [vals_v[i] for i in order],
                        [vals_r[i] for i in order],
                        timestamps=shuffled_ts,
                    )
                    out = _run_full_pipeline(df, f"M_OOO_{sensor_name}")
                    self.assertEqual(
                        out["analysis"]["sensor_results"][sensor_name], "Insufficient Data"
                    )
                    self.assertEqual(out["analysis"]["overall_status"], "Insufficient Data")
                    self.assertEqual(out["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

                    fleet_analyses = dash_mod.compute_fleet_analyses(
                        df, fleet_quality=assess_fleet_data_quality(df)
                    )
                    dash_res = fleet_analyses[f"M_OOO_{sensor_name}"]
                    self.assertEqual(dash_res["sensor_results"][sensor_name], "Insufficient Data")
                    self.assertEqual(dash_res["overall_status"], "Insufficient Data")


class TestSpikesAndOutliersNoisyTelemetry(unittest.TestCase):
    """Category 2: Single mid-series spikes, final spikes, consecutive spikes, recovery poisoning."""

    def test_single_mid_series_spikes_flagged_for_temp_vib_and_rpm(self):
        # Long enough baseline (12 rows) so expanding baseline stays close to normal by row 11
        base_t = [60.0, 60.2, 60.1, 60.3, 60.0, 130.0, 60.2, 60.1, 60.0, 60.2, 60.1, 60.0]
        base_v = [2.0, 2.1, 2.0, 2.1, 2.0, 12.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0]
        base_r = [1450, 1451, 1449, 1450, 1451, 2100, 1450, 1449, 1451, 1450, 1449, 1450]

        df_t = _make_noisy_df(
            "M_SPIKE_T",
            base_t,
            [2.0, 2.1] * 6,
            [1450, 1451] * 6,
        )
        df_v = _make_noisy_df(
            "M_SPIKE_V",
            [60.0, 60.1] * 6,
            base_v,
            [1450, 1451] * 6,
        )
        df_r = _make_noisy_df(
            "M_SPIKE_R",
            [60.0, 60.1] * 6,
            [2.0, 2.1] * 6,
            base_r,
        )
        for motor_id, df in (("M_SPIKE_T", df_t), ("M_SPIKE_V", df_v), ("M_SPIKE_R", df_r)):
            with self.subTest(motor_id=motor_id):
                out = _run_full_pipeline(df, motor_id)
                q = out["quality"]
                self.assertEqual(q["issue_counts"]["sudden_spikes"], 1)
                self.assertEqual(q["issue_counts"]["implausible_readings"], 0)
                self.assertEqual(q["quality_score"], 95.0)
                self.assertTrue(q["is_analysis_trusted"])

    def test_final_row_spike_vs_persistent_abnormal_behavior(self):
        # Single final-row spike (bounded within plausibility) vs 3+ consecutive deviations
        df_single = _make_noisy_df(
            motor_id="M_FINAL_SPIKE",
            temperatures=[60.0, 60.2, 60.1, 59.9, 60.0, 60.1, 60.2, 130.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450, 1449, 1450],
        )
        out_single = _run_full_pipeline(df_single, "M_FINAL_SPIKE")
        # Final-row spike cannot be detected as mid-series sudden_spike (score stays 100.0)
        self.assertEqual(out_single["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertEqual(out_single["quality"]["quality_score"], 100.0)
        self.assertEqual(
            out_single["persistence"]["overall_persistence_status"],
            "No Persistent Warning",
        )
        self.assertEqual(out_single["decision"]["urgency"], URGENCY_PRIORITY_INSPECTION)

        df_pers = _make_noisy_df(
            motor_id="M_PERS_ABNORM",
            temperatures=[60.0, 60.2, 60.1, 59.9, 60.0, 88.0, 90.0, 92.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450, 1449, 1450],
        )
        out_pers = _run_full_pipeline(df_pers, "M_PERS_ABNORM")
        self.assertEqual(
            out_pers["persistence"]["overall_persistence_status"],
            "Persistent Warning",
        )
        self.assertEqual(out_pers["decision"]["urgency"], URGENCY_URGENT_REVIEW)

    def test_spike_followed_by_normal_recovery_should_not_corrupt_baseline(self):
        # Phase 4F.3: [60.0, 185.0, 60.0] °C excludes the confirmed isolated spike 185.0
        # from single-point prior baseline (overall_status="Normal"), while preserving
        # 185.0 in historical timeline (total_anomalies=1 -> URGENCY_ELEVATED_WATCHLIST).
        df = _make_noisy_df(
            motor_id="M_SPIKE_POISON",
            temperatures=[60.0, 185.0, 60.0],
            vibrations=[2.0, 2.1, 2.0],
            rpms=[1450, 1451, 1450],
        )
        out = _run_full_pipeline(df, "M_SPIKE_POISON")
        self.assertEqual(out["analysis"]["overall_status"], "Normal")
        self.assertEqual(out["history"]["total_anomalies"], 1)
        self.assertEqual(out["decision"]["urgency"], URGENCY_ELEVATED_WATCHLIST)

    def test_consecutive_in_bounds_glitch_spikes_should_not_pass_as_clean_telemetry(self):
        # Phase 4F.3: _check_sudden_spikes() detects reverting 2-3 point in-bounds bursts
        # as a single spike event without double-counting.
        df = _make_noisy_df(
            motor_id="M_CONSEC_GLITCH",
            temperatures=[60.0, 60.1, 145.0, 148.0, 150.0, 60.2, 60.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450, 1449],
        )
        out = _run_full_pipeline(df, "M_CONSEC_GLITCH")
        self.assertEqual(out["quality"]["issue_counts"]["sudden_spikes"], 1)
        self.assertEqual(out["quality"]["quality_score"], 95.0)
        self.assertEqual(out["analysis"]["overall_status"], "Normal")


class TestGradualSensorDriftNoisyTelemetry(unittest.TestCase):
    """Category 3: Positive drift, negative drift, and expanding-baseline limitations."""

    def test_positive_temp_and_vib_drift_trigger_trend_only_priority_inspection(self):
        # Slow linear temperature drift (+1.2 °C/step: 60.0 -> 73.2 °C) stays < 15% above expanding mean
        temp_drift = [60.0 + 1.2 * i for i in range(12)]
        df_temp = _make_noisy_df(
            "M_DRIFT_POS_T",
            temp_drift,
            [2.0 + 0.01 * (i % 3) for i in range(12)],
            [1450 + (i % 3) for i in range(12)],
        )
        out_t = _run_full_pipeline(df_temp, "M_DRIFT_POS_T")
        self.assertEqual(out_t["quality"]["quality_score"], 100.0)
        self.assertEqual(out_t["analysis"]["overall_status"], "Normal")
        self.assertEqual(
            out_t["persistence"]["overall_persistence_status"],
            "No Persistent Warning",
        )
        self.assertEqual(out_t["history"]["sensor_trends"]["temperature"]["direction"], "Worsening")
        self.assertEqual(out_t["decision"]["urgency"], URGENCY_PRIORITY_INSPECTION)

        # Slow linear vibration drift (+0.06 mm/s/step: 2.0 -> 2.66 mm/s) stays < 20% above expanding mean
        vib_drift = [2.0 + 0.06 * i for i in range(12)]
        df_vib = _make_noisy_df(
            "M_DRIFT_POS_V",
            [60.0 + 0.05 * (i % 3) for i in range(12)],
            vib_drift,
            [1450 + (i % 3) for i in range(12)],
        )
        out_v = _run_full_pipeline(df_vib, "M_DRIFT_POS_V")
        self.assertEqual(out_v["quality"]["quality_score"], 100.0)
        self.assertEqual(out_v["analysis"]["overall_status"], "Normal")
        self.assertEqual(
            out_v["persistence"]["overall_persistence_status"],
            "No Persistent Warning",
        )
        self.assertEqual(out_v["history"]["sensor_trends"]["vibration"]["direction"], "Worsening")
        self.assertEqual(out_v["decision"]["urgency"], URGENCY_PRIORITY_INSPECTION)

    def test_negative_temp_and_vib_drift_masked_by_expanding_baseline(self):
        # Downward calibration offset (-0.5 °C/step: 60.0 -> 54.5 °C, -0.04 mm/s/step: 2.0 -> 1.56 mm/s)
        # remains inside plausibility limits, < 15%/20% from expanding prior mean, and non-Worsening.
        neg_temp = [60.0 - 0.5 * i for i in range(12)]
        neg_vib = [2.0 - 0.04 * i for i in range(12)]
        df_neg = _make_noisy_df(
            "M_DRIFT_NEG",
            neg_temp,
            neg_vib,
            [1450 + (i % 3) for i in range(12)],
        )
        out = _run_full_pipeline(df_neg, "M_DRIFT_NEG")
        self.assertEqual(out["quality"]["quality_score"], 100.0)
        self.assertEqual(out["analysis"]["overall_status"], "Normal")
        self.assertNotEqual(out["history"]["sensor_trends"]["temperature"]["direction"], "Worsening")
        self.assertNotEqual(out["history"]["sensor_trends"]["vibration"]["direction"], "Worsening")
        self.assertEqual(out["decision"]["urgency"], URGENCY_ROUTINE_MONITORING)

    def test_slow_drift_vs_progressive_deterioration_comparison(self):
        # Progressive wear accelerates faster than slow offset, hitting step threshold + persistence
        df_drift = _make_noisy_df(
            "M_SLOW_DRIFT",
            [60.0 + 0.05 * (i % 3) for i in range(12)],
            [2.0 + 0.06 * i for i in range(12)],
            [1450 + (i % 3) for i in range(12)],
        )
        df_wear = _make_noisy_df(
            "M_PROG_WEAR",
            [60.0, 60.1, 60.2, 60.0, 60.3, 60.5, 62.0, 66.0, 71.0, 77.0, 82.0, 87.0],
            [2.0, 2.05, 2.0, 2.1, 2.15, 2.2, 2.4, 2.9, 3.6, 4.4, 5.1, 5.8],
            [1450, 1451, 1449, 1450, 1450, 1449, 1448, 1445, 1440, 1435, 1430, 1425],
        )
        out_drift = _run_full_pipeline(df_drift, "M_SLOW_DRIFT")
        out_wear = _run_full_pipeline(df_wear, "M_PROG_WEAR")

        # Quality module cannot separate sensor drift from real deterioration (both 100.0 Good)
        self.assertEqual(out_drift["quality"]["quality_score"], 100.0)
        self.assertEqual(out_wear["quality"]["quality_score"], 100.0)
        # Decision layer distinguishes sustained multi-step escalation vs trend-only drift
        self.assertEqual(out_drift["decision"]["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(
            out_wear["persistence"]["overall_persistence_status"],
            "Persistent Warning",
        )
        self.assertEqual(out_wear["decision"]["urgency"], URGENCY_URGENT_REVIEW)


class TestTimestampAndSamplingErrorsNoisyTelemetry(unittest.TestCase):
    """Category 4: Duplicates, out-of-order, gaps, explicit staleness, all-invalid timestamps."""

    def test_exact_vs_conflicting_duplicate_timestamps_and_trend_rejection(self):
        ts_exact = [
            "2026-11-30 08:00:00",
            "2026-11-30 08:10:00",
            "2026-11-30 08:10:00",
            "2026-11-30 08:20:00",
            "2026-11-30 08:30:00",
        ]
        df_exact = _make_noisy_df(
            "M_DUP_EXACT",
            [60.0, 60.1, 60.1, 60.2, 60.0],
            [2.0, 2.1, 2.1, 2.0, 2.1],
            [1450, 1451, 1451, 1449, 1450],
            timestamps=ts_exact,
        )
        df_conflict = _make_noisy_df(
            "M_DUP_CONFLICT",
            [60.0, 60.1, 64.5, 60.2, 60.0],
            [2.0, 2.1, 2.1, 2.0, 2.1],
            [1450, 1451, 1451, 1449, 1450],
            timestamps=ts_exact,
        )
        q_exact = assess_motor_data_quality(df_exact, "M_DUP_EXACT")
        q_conflict = assess_motor_data_quality(df_conflict, "M_DUP_CONFLICT")
        self.assertEqual(q_exact["issue_counts"]["exact_duplicate_records"], 1)
        self.assertEqual(q_exact["issue_counts"]["duplicate_timestamps"], 0)
        self.assertEqual(q_exact["quality_score"], 96.0)
        self.assertEqual(q_conflict["issue_counts"]["duplicate_timestamps"], 1)
        self.assertEqual(q_conflict["quality_score"], 92.0)

        dyn = analyze_channel_dynamics(df_exact["temperature"].tolist(), ts_exact)
        self.assertTrue(dyn["timestamp_spacing"]["has_duplicates"])
        self.assertIsNone(dyn["rate_per_hour"])

    def test_duplicate_timestamps_should_not_inflate_persistence_to_urgent_review(self):
        # Phase 4E.3 fix: conflicting duplicate records at timestamp 08:40:00
        # emit at most one ambiguous observation and fail closed instead of inflating persistence.
        ts_dup = [
            "2026-11-30 08:00:00",
            "2026-11-30 08:10:00",
            "2026-11-30 08:20:00",
            "2026-11-30 08:30:00",
            "2026-11-30 08:40:00",
            "2026-11-30 08:40:00",
            "2026-11-30 08:40:00",
        ]
        df = _make_noisy_df(
            "M_DUP_INFLATE",
            [60.0, 60.1, 59.9, 60.0, 78.0, 78.0, 78.0],
            [2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0],
            [1450, 1451, 1449, 1450, 1450, 1451, 1449],
            timestamps=ts_dup,
        )
        out = _run_full_pipeline(df, "M_DUP_INFLATE")
        # Desired property: one repeated timestamp should not produce Persistent Warning / Urgent Review
        self.assertNotEqual(out["decision"]["urgency"], URGENCY_URGENT_REVIEW)

    def test_out_of_order_timestamps_pipeline_vs_trend_detection_behavior(self):
        chrono_ts = _make_timestamps(6, interval_minutes=10)
        chrono_t = [60.0, 60.2, 60.1, 60.0, 60.3, 60.2]
        chrono_v = [2.0, 2.1, 2.0, 2.1, 2.0, 2.1]
        chrono_r = [1450, 1451, 1449, 1450, 1451, 1450]

        order = [3, 0, 5, 1, 4, 2]
        shuf_df = _make_noisy_df(
            "M_SHUF",
            [chrono_t[i] for i in order],
            [chrono_v[i] for i in order],
            [chrono_r[i] for i in order],
            timestamps=[chrono_ts[i] for i in order],
        )
        chrono_df = _make_noisy_df("M_CHRONO", chrono_t, chrono_v, chrono_r, timestamps=chrono_ts)

        out_shuf = _run_full_pipeline(shuf_df, "M_SHUF")
        out_chrono = _run_full_pipeline(chrono_df, "M_CHRONO")
        self.assertEqual(out_shuf["analysis"]["overall_status"], out_chrono["analysis"]["overall_status"])
        self.assertEqual(
            out_shuf["persistence"]["overall_persistence_status"],
            out_chrono["persistence"]["overall_persistence_status"],
        )
        self.assertEqual(out_shuf["decision"]["urgency"], out_chrono["decision"]["urgency"])

        # Direct trend_detection preserves arrival order without sorting -> non_monotonic
        dyn_direct = analyze_channel_dynamics(
            shuf_df["temperature"].tolist(), shuf_df["timestamp"].tolist()
        )
        self.assertEqual(dyn_direct["timestamp_spacing"]["status"], "non_monotonic")
        self.assertIsNone(dyn_direct["rate_per_hour"])

    def test_missing_intervals_large_gaps_and_explicit_reference_time_staleness(self):
        # 45-minute gap (2700s > 1800s threshold) flags timestamp_gaps == 1 (-5.0 -> 95.0 Good)
        ts_gapped = [
            "2026-11-30 08:00:00",
            "2026-11-30 08:10:00",
            "2026-11-30 08:55:00",
            "2026-11-30 09:05:00",
            "2026-11-30 09:15:00",
        ]
        df_gap = _make_noisy_df(
            "M_GAP",
            [60.0, 60.2, 60.1, 60.3, 60.0],
            [2.0, 2.1, 2.0, 2.1, 2.0],
            [1450, 1451, 1449, 1450, 1451],
            timestamps=ts_gapped,
        )
        q_no_ref = assess_motor_data_quality(df_gap, "M_GAP")
        self.assertEqual(q_no_ref["issue_counts"]["timestamp_gaps"], 1)
        self.assertEqual(q_no_ref["freshness_check_status"], "not_checked_no_reference_time")
        self.assertEqual(q_no_ref["quality_score"], 95.0)

        dyn_gap = analyze_channel_dynamics(df_gap["temperature"].tolist(), ts_gapped)
        self.assertFalse(dyn_gap["timestamp_spacing"]["is_equally_spaced"])
        self.assertIsNone(dyn_gap["rate_per_hour"])

        # Explicit reference_time > 3600s later adds freshness_stale == 1 (-10.0, total gap+stale = -15.0)
        q_stale = assess_motor_data_quality(
            df_gap, "M_GAP", reference_time="2026-11-30 12:30:00"
        )
        self.assertEqual(q_stale["freshness_check_status"], "checked_stale")
        self.assertEqual(q_stale["issue_counts"]["freshness_stale"], 1)
        self.assertEqual(q_stale["quality_score"], 85.0)

    def test_all_invalid_timestamps_trigger_verify_telemetry_and_show_module_discrepancy(self):
        df = _make_noisy_df(
            motor_id="M_BAD_TS",
            temperatures=[60.0, 60.2, 60.1, 60.3],
            vibrations=[2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450],
            timestamps=["BAD_TS_1", "BAD_TS_2", "BAD_TS_3", "BAD_TS_4"],
        )
        out = _run_full_pipeline(df, "M_BAD_TS")
        # data_quality deducts only for invalid timestamp cells (84.0 Fair) since channels stay numeric,
        # while historical_monitoring drops all NaT rows (reading_count=0) forcing Verify Telemetry First.
        self.assertEqual(out["quality"]["quality_category"], "Fair")
        self.assertEqual(out["quality"]["quality_score"], 84.0)
        self.assertEqual(out["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)
        # Phase 4E.3 fail-closed behavior: both historical_monitoring (reading_count=0)
        # and motor_analysis (overall_status=Insufficient Data) fail closed on all-invalid timestamps.
        self.assertEqual(out["history"]["reading_count"], 0)
        self.assertEqual(out["analysis"]["overall_status"], "Insufficient Data")
        self.assertEqual(
            out["analysis"]["sensor_results"]["temperature"], "Insufficient Data"
        )


class TestIntermittentSignalsAndRecoveryNoisyTelemetry(unittest.TestCase):
    """Categories 5 & 6: Intermittent signals, trust/score recovery, cache invalidation, PDF sync."""

    def test_alternating_valid_and_invalid_baseline_remains_trusted_or_fails_safely(self):
        # Moderate intermittent missing values (3 out of 40 monitored cells) remain healthy & Fair/Good
        df = _make_noisy_df(
            motor_id="M_ALT_OK",
            temperatures=[60.0, None, 60.2, "ERR", 60.1, None, 60.3, 60.2, 60.1, 60.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450, 1449, 1450, 1451, 1450],
        )
        out = _run_full_pipeline(df, "M_ALT_OK")
        self.assertTrue(out["quality"]["is_analysis_trusted"])
        self.assertEqual(
            out["persistence"]["overall_persistence_status"],
            "No Persistent Warning",
        )
        self.assertEqual(out["decision"]["urgency"], URGENCY_ROUTINE_MONITORING)

    def test_intermittent_invalid_packets_during_ongoing_fault_should_preserve_persistence(self):
        # Phase 4E.3 fix: bounded unknown-gap (max_unknown_gap_records=1) preserves
        # persistence across [85.0, 'ERR', 86.0, 'ERR', 87.0] °C fault -> Urgent Review.
        df = _make_noisy_df(
            motor_id="M_FAULT_INTERMIT",
            temperatures=[60.0, 60.1, 60.0, 60.2, 60.1, 60.0, 60.2, 85.0, "ERR", 86.0, "ERR", 87.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450, 1449, 1450, 1451, 1450, 1449, 1450],
        )
        out = _run_full_pipeline(df, "M_FAULT_INTERMIT")
        # Telemetry remains trusted (2 invalid cells out of 48 -> Good), so fault escalation matters
        self.assertTrue(out["quality"]["is_analysis_trusted"])
        self.assertEqual(out["decision"]["urgency"], URGENCY_URGENT_REVIEW)

    def test_recovery_after_missing_and_invalid_outage_restores_trust_and_clears_urgency(self):
        # Corrupted head: 4 rows full of missing / invalid tokens across all 3 channels
        outage_df = _make_noisy_df(
            motor_id="M_RECOVER_MISS",
            temperatures=[None, "ERR", None, "BAD"],
            vibrations=["ERR", None, "ERR", None],
            rpms=[None, "ERR", "BAD", None],
        )
        out_bad = _run_full_pipeline(outage_df, "M_RECOVER_MISS")
        self.assertFalse(out_bad["quality"]["is_analysis_trusted"])
        self.assertEqual(out_bad["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

        # Append 24 consecutive healthy rows after outage -> rate-based penalties dilute cleanly
        n_clean = 24
        clean_t = [60.0 + 0.1 * (i % 4) for i in range(n_clean)]
        clean_v = [2.0 + 0.05 * (i % 3) for i in range(n_clean)]
        clean_r = [1450 + (i % 4) for i in range(n_clean)]
        recovered_df = _make_noisy_df(
            motor_id="M_RECOVER_MISS",
            temperatures=list(outage_df["temperature"]) + clean_t,
            vibrations=list(outage_df["vibration"]) + clean_v,
            rpms=list(outage_df["rpm"]) + clean_r,
        )
        out_ok = _run_full_pipeline(recovered_df, "M_RECOVER_MISS")
        self.assertGreater(out_ok["quality"]["quality_score"], out_bad["quality"]["quality_score"])
        self.assertGreaterEqual(out_ok["quality"]["quality_score"], 60.0)
        self.assertTrue(out_ok["quality"]["is_analysis_trusted"])
        self.assertEqual(out_ok["decision"]["urgency"], URGENCY_ROUTINE_MONITORING)

    def test_recovery_from_gap_implausible_and_flatline_should_regain_trust_after_many_valid_rows(self):
        # Phase 4F.4: 6 corrupted head rows (2 implausible=-30, 2 gaps=-10, 1 flatline=-8)
        # followed by 60 clean rows yields >=12 consecutive clean observations (61 total from row 5),
        # releasing effective historical penalties while preserving raw issue_counts.
        head_ts = [
            "2026-11-30 08:00:00",
            "2026-11-30 08:10:00",
            "2026-11-30 09:00:00",  # gap 1 (>1800s)
            "2026-11-30 09:10:00",
            "2026-11-30 10:00:00",  # gap 2 (>1800s)
            "2026-11-30 10:10:00",
        ]
        head_t = [60.0, 60.0, 60.0, 60.0, 60.0, 60.2]  # 5 identical 60.0 -> 1 flatline (-8)
        head_v = [2.0, -5.0, 2.1, -4.0, 2.0, 2.1]  # 2 implausible (-30)
        head_r = [1450, 1451, 1449, 1450, 1451, 1450]

        n_clean = 60
        tail_ts = _make_timestamps(n_clean, start="2026-11-30 10:20:00", interval_minutes=10)
        tail_t = [60.1 + 0.1 * (i % 4) for i in range(n_clean)]
        tail_v = [2.0 + 0.05 * (i % 3) for i in range(n_clean)]
        tail_r = [1450 + (i % 4) for i in range(n_clean)]

        df = _make_noisy_df(
            motor_id="M_STUCK_COUNT",
            temperatures=head_t + tail_t,
            vibrations=head_v + tail_v,
            rpms=head_r + tail_r,
            timestamps=head_ts + tail_ts,
        )
        out = _run_full_pipeline(df, "M_STUCK_COUNT")
        # Historical issue counts remain preserved while effective penalties & trust recover
        self.assertEqual(out["quality"]["issue_counts"]["implausible_readings"], 2)
        self.assertEqual(out["quality"]["issue_counts"]["suspected_flatlines"], 1)
        self.assertEqual(out["quality"]["issue_counts"]["timestamp_gaps"], 2)
        self.assertTrue(out["quality"]["recovery"]["recovery_achieved"])
        self.assertTrue(out["quality"]["recovery"]["historical_penalties_released"])
        self.assertEqual(out["quality"]["recovery"]["consecutive_clean_observations"], 61)
        self.assertEqual(out["quality"]["quality_score"], 100.0)
        self.assertTrue(out["quality"]["is_analysis_trusted"])
        self.assertEqual(out["decision"]["urgency"], URGENCY_ROUTINE_MONITORING)

    def test_recovery_does_not_clear_genuine_persistent_motor_fault(self):
        # Early missing rows followed by healthy recovery and then 3 consecutive real faults
        df = _make_noisy_df(
            motor_id="M_FAULT_AFTER_REC",
            temperatures=[
                None,
                None,
                60.0,
                60.1,
                59.9,
                60.2,
                60.0,
                60.1,
                60.0,
                60.2,
                60.1,
                60.0,
                88.0,
                91.0,
                94.0,
            ],
            vibrations=[2.0, 2.1] * 7 + [2.1],
            rpms=[1450, 1451] * 7 + [1450],
        )
        out = _run_full_pipeline(df, "M_FAULT_AFTER_REC")
        self.assertTrue(out["quality"]["is_analysis_trusted"])
        self.assertEqual(
            out["persistence"]["overall_persistence_status"],
            "Persistent Warning",
        )
        self.assertEqual(out["decision"]["urgency"], URGENCY_URGENT_REVIEW)

    def test_dashboard_bundle_cache_invalidation_and_pdf_decision_consistency(self):
        import streamlit as st
        import dashboard as dash_mod

        st.cache_data.clear()
        dash_mod = importlib.reload(dash_mod)

        # Uploaded CSV starts with implausible + invalid cells (< 60 Poor -> Verify Telemetry First)
        csv_bad = (
            "timestamp,motor_id,temperature,vibration,rpm\n"
            "2026-11-30 08:00:00,U_REC,60.0,2.0,1450\n"
            "2026-11-30 08:10:00,U_REC,-50.0,-5.0,1451\n"
            "2026-11-30 08:20:00,U_REC,ERR_T1,ERR_V1,ERR_R1\n"
            "2026-11-30 08:30:00,U_REC,ERR_T2,ERR_V2,ERR_R2\n"
            "2026-11-30 08:40:00,U_REC,ERR_T3,2.0,1450\n"
            "2026-11-30 08:50:00,U_REC,60.1,2.0,1451\n"
        ).encode("utf-8")

        val = validate_and_load_uploaded_csv(csv_bad, "recovery_test.csv")
        raw_df = val["raw_df"]
        findings = build_audit_findings_table(raw_df, val["fleet_quality"])
        sugs = generate_correction_suggestions(raw_df, val["fleet_quality"], findings)
        ws = {
            "fingerprint": "fp_recovery_raw",
            "is_valid": True,
            "validation": val,
            "error": None,
            "metadata": val["metadata"],
            "raw_df": raw_df,
            "initial_fleet_quality": val["fleet_quality"],
            "initial_findings": findings,
            "initial_suggestions": sugs,
            "current_findings": list(findings),
            "current_suggestions": list(sugs),
            "reviewed_df": None,
            "reviewed_fleet_quality": None,
            "audit_trail": [],
            "decision_log": [],
            "pending_previews": {},
            "applied_keys": {},
            "rejected_keys": {},
        }

        approvals = {}
        target_sugs = [s for s in sugs if s["column"] in ("temperature", "vibration", "rpm")]
        for s in target_sugs:
            default_fix = {"temperature": "60.1", "vibration": "2.05", "rpm": "1450"}[
                s["column"]
            ]
            approvals[s["suggestion_id"]] = {"approved": True, "approved_value": default_fix}

        applied = apply_approved_corrections(ws["raw_df"], target_sugs, approvals)
        ws_rev = dict(ws)
        ws_rev["reviewed_df"] = applied["reviewed_df"]
        ws_rev["reviewed_fleet_quality"] = applied["reviewed_fleet_quality"]
        ws_rev["audit_trail"] = applied["audit_trail"]

        stale_gemini = {
            "source": "gemini",
            "model": "gemini-mock",
            "ai_explanation": "MOCK_STALE_NORMAL_NARRATIVE",
        }
        guard_unused = create_gemini_guard_state()
        self.assertEqual(guard_unused["requests_used"], 0)

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "google.genai.Client"
        ) as mock_genai, patch("src.gemini_explainer.genai.Client") as mock_explainer_client:
            tmp_csv = Path(tmpdir) / "builtin_recovery.csv"
            # Built-in CSV path uses strict load_sensor_data(), so provide valid schema CSV files
            tmp_csv.write_text(
                "timestamp,motor_id,temperature,vibration,rpm\n"
                "2026-11-30 08:00:00,U_REC,60.0,2.0,1450\n"
                "2026-11-30 08:10:00,U_REC,60.1,2.1,1451\n"
                "2026-11-30 08:20:00,U_REC,60.0,2.0,1449\n",
                encoding="utf-8",
            )

            st.session_state["_active_bundle_cache"] = {}
            bundle_raw = dash_mod.resolve_active_dataset_bundle(
                active_source="Uploaded Raw Dataset",
                data_path=tmp_csv,
                workspace=ws_rev,
            )
            bundle_rev = dash_mod.resolve_active_dataset_bundle(
                active_source="User-Reviewed Dataset",
                data_path=tmp_csv,
                workspace=ws_rev,
            )
            self.assertNotEqual(
                bundle_raw["dataset_signature"], bundle_rev["dataset_signature"]
            )
            self.assertGreater(
                bundle_rev["quality_results"]["fleet_average_score"],
                bundle_raw["quality_results"]["fleet_average_score"],
            )

            # Built-in CSV replacement with new mtime/size must invalidate builtin bundle cache
            b_builtin_1 = dash_mod.resolve_active_dataset_bundle(
                active_source="Built-in Sample Dataset",
                data_path=tmp_csv,
                workspace=ws_rev,
            )
            time.sleep(0.05)
            tmp_csv.write_text(
                "timestamp,motor_id,temperature,vibration,rpm\n"
                "2026-11-30 08:00:00,U_REC,60.0,2.0,1450\n"
                "2026-11-30 08:10:00,U_REC,60.1,2.1,1451\n"
                "2026-11-30 08:20:00,U_REC,60.0,2.0,1449\n"
                "2026-11-30 08:30:00,U_REC,60.2,2.1,1450\n",
                encoding="utf-8",
            )
            b_builtin_2 = dash_mod.resolve_active_dataset_bundle(
                active_source="Built-in Sample Dataset",
                data_path=tmp_csv,
                workspace=ws_rev,
            )
            self.assertNotEqual(
                b_builtin_1["dataset_signature"], b_builtin_2["dataset_signature"]
            )
            self.assertEqual(b_builtin_2["quality_results"]["fleet_average_score"], 100.0)

            # Verify dashboard decision helper & PDF decision consistency before vs after recovery
            mq_raw = bundle_raw["quality_results"]["motor_quality"]["U_REC"]
            analysis_raw = bundle_raw["motor_analyses"]["U_REC"]
            sub_raw = bundle_raw["analytics_df"][
                bundle_raw["analytics_df"]["motor_id"] == "U_REC"
            ].copy()
            hist_raw = analyze_motor_history(bundle_raw["analytics_df"], "U_REC")
            dyn_raw = analyze_motor_trend_dynamics(bundle_raw["analytics_df"], "U_REC")
            pers_raw = analyze_motor_persistence(
                bundle_raw["analytics_df"], "U_REC", history=hist_raw
            )
            metrics_raw = summarize_motor_metrics(sub_raw)
            prio_raw = assess_motor_priority(analysis_raw, hist_raw, motor_quality=mq_raw)
            dec_raw = dash_mod._build_motor_decision_for_detail(
                analysis_raw, hist_raw, dyn_raw, pers_raw, metrics_raw, prio_raw
            )
            # Raw uploaded bundle has < 60 quality -> Verify Telemetry First -> Gemini suppressed in PDF
            self.assertLess(mq_raw["quality_score"], 60.0)
            self.assertEqual(dec_raw["urgency"], URGENCY_VERIFY_TELEMETRY)
            pdf_raw = dash_mod.build_motor_pdf_download_fn(
                "U_REC",
                analysis_raw,
                metrics_raw,
                None,
                stale_gemini,
                bundle_raw["dataset_label"],
                bundle_raw["dataset_signature"],
                maintenance_decision=dec_raw,
            )()
            txt_raw = _extract_pdf_text(pdf_raw)
            self.assertIn("Verify Telemetry First (Level 1/5)", txt_raw)
            self.assertNotIn("MOCK_STALE_NORMAL_NARRATIVE", txt_raw)
            self.assertNotIn("Advisory Only", txt_raw)

            # Reviewed bundle has restored trust -> Routine Monitoring -> PDF matches latest decision
            mq_rev = bundle_rev["quality_results"]["motor_quality"]["U_REC"]
            analysis_rev = bundle_rev["motor_analyses"]["U_REC"]
            sub_rev = bundle_rev["analytics_df"][
                bundle_rev["analytics_df"]["motor_id"] == "U_REC"
            ].copy()
            hist_rev = analyze_motor_history(bundle_rev["analytics_df"], "U_REC")
            dyn_rev = analyze_motor_trend_dynamics(bundle_rev["analytics_df"], "U_REC")
            pers_rev = analyze_motor_persistence(
                bundle_rev["analytics_df"], "U_REC", history=hist_rev
            )
            metrics_rev = summarize_motor_metrics(sub_rev)
            prio_rev = assess_motor_priority(analysis_rev, hist_rev, motor_quality=mq_rev)
            dec_rev = dash_mod._build_motor_decision_for_detail(
                analysis_rev, hist_rev, dyn_rev, pers_rev, metrics_rev, prio_rev
            )
            self.assertEqual(dec_rev["urgency"], URGENCY_ROUTINE_MONITORING)
            valid_gemini = {
                "source": "gemini",
                "motor_id": dec_rev["motor_id"],
                "urgency": dec_rev["urgency"],
                "model": "gemini-mock",
                "ai_explanation": "VERIFIED_RECOVERY_ADVISORY_SUMMARY",
            }
            pdf_rev = dash_mod.build_motor_pdf_download_fn(
                "U_REC",
                analysis_rev,
                metrics_rev,
                None,
                valid_gemini,
                bundle_rev["dataset_label"],
                bundle_rev["dataset_signature"],
                maintenance_decision=dec_rev,
            )()
            txt_rev = _extract_pdf_text(pdf_rev)
            self.assertIn("Routine Monitoring (Level 5/5)", txt_rev)
            self.assertIn("VERIFIED_RECOVERY_ADVISORY_SUMMARY", txt_rev)

            mock_genai.assert_not_called()
            mock_explainer_client.assert_not_called()


class TestImplausibleFiniteReadingsNoisyTelemetry(unittest.TestCase):
    """Category 7 (Required): Finite physically implausible telemetry trust & handling."""

    def test_implausible_finite_readings_should_not_be_trusted_as_valid_motor_telemetry(self):
        # Stage B fix: physically implausible values (5000.0 °C and -100.0 RPM) preserve their
        # 70.0 numeric score, but untrust_on_implausible=True marks telemetry Untrusted -> Verify Telemetry First,
        # excludes 5000.0 from temperature baseline, and marks latest -100.0 RPM Insufficient Data.
        df = _make_noisy_df(
            motor_id="M_IMPLAUSIBLE_FINITE",
            temperatures=[60.0, 60.2, 60.1, 60.0, 5000.0, 60.2, 60.1, 60.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450, 1449, -100.0],
        )
        out = _run_full_pipeline(df, "M_IMPLAUSIBLE_FINITE")
        self.assertEqual(out["quality"]["issue_counts"]["implausible_readings"], 2)
        self.assertEqual(out["quality"]["quality_score"], 70.0)
        self.assertFalse(out["quality"]["is_analysis_trusted"])
        self.assertEqual(out["quality"]["confidence_level"], "Untrusted")
        self.assertIn("UNTRUSTED", out["quality"]["trust_summary"])
        self.assertEqual(out["analysis"]["sensor_results"]["temperature"], "Normal Behaviour")
        self.assertEqual(out["analysis"]["sensor_results"]["rpm"], "Insufficient Data")
        self.assertEqual(out["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_single_mid_series_implausible_excluded_from_baseline_and_untrusted(self):
        # Single mid-series 5000.0 °C spike at row 3: score=85.0 (Good), yet untrusted & excluded from baseline
        df = _make_noisy_df(
            motor_id="M_MID_IMP",
            temperatures=[60.0, 60.1, 60.0, 5000.0, 60.2, 60.1, 60.0, 60.2],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450, 1449, 1450],
        )
        out = _run_full_pipeline(df, "M_MID_IMP")
        self.assertEqual(out["quality"]["issue_counts"]["implausible_readings"], 1)
        self.assertEqual(out["quality"]["quality_score"], 85.0)
        self.assertFalse(out["quality"]["is_analysis_trusted"])
        self.assertEqual(out["quality"]["confidence_level"], "Untrusted")
        # 5000.0 °C must not poison prior mean for row 7 (60.2 °C stays Normal Behaviour)
        self.assertEqual(out["analysis"]["sensor_results"]["temperature"], "Normal Behaviour")
        self.assertEqual(out["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_custom_plausibility_limits_honored_consistently_across_modules(self):
        import dashboard as dash_mod

        custom_cfg = {"plausibility_limits": {"temperature": (0.0, 90.0)}}
        df = _make_noisy_df(
            motor_id="M_CUSTOM_LIM",
            temperatures=[60.0, 60.1, 60.2, 60.0, 60.1, 95.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450],
        )
        fleet_q = assess_fleet_data_quality(df, config=custom_cfg)
        mq = fleet_q["motor_quality"]["M_CUSTOM_LIM"]
        self.assertEqual(mq["issue_counts"]["implausible_readings"], 1)
        self.assertFalse(mq["is_analysis_trusted"])

        analysis = analyze_motor_with_quality(
            df, motor_id="M_CUSTOM_LIM", quality_config=custom_cfg
        )
        self.assertFalse(analysis["is_analysis_trusted"])
        self.assertEqual(analysis["sensor_results"]["temperature"], "Insufficient Data")

        dash_analyses = dash_mod.compute_fleet_analyses(
            df, fleet_quality=fleet_q, quality_config=custom_cfg
        )
        self.assertEqual(
            dash_analyses["M_CUSTOM_LIM"]["sensor_results"]["temperature"],
            "Insufficient Data",
        )
        self.assertFalse(dash_analyses["M_CUSTOM_LIM"]["is_analysis_trusted"])


class TestPhase4F3SpikeAndBurstHardening(unittest.TestCase):
    """Comprehensive 15-scenario regression matrix for Phase 4F.3 spike & burst hardening."""

    def test_latest_active_spike_and_sustained_and_step_change_never_masked(self):
        # Scenario 2: Latest active spike [60, 60.1, 185]
        df_active = _make_noisy_df("M_ACTIVE", [60.0, 60.1, 185.0], [2.0, 2.0, 2.0], [1450, 1450, 1450])
        out_active = _run_full_pipeline(df_active, "M_ACTIVE")
        self.assertEqual(out_active["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertEqual(out_active["analysis"]["overall_status"], "Warning")
        self.assertEqual(out_active["decision"]["urgency"], URGENCY_PRIORITY_INSPECTION)

        # Scenario 4: Sustained escalation [60, 60.1, 145, 148, 150]
        df_sust = _make_noisy_df(
            "M_SUST",
            [60.0, 60.1, 145.0, 148.0, 150.0],
            [2.0, 2.04, 1.98, 2.03, 2.01],
            [1450, 1452, 1449, 1451, 1450],
        )
        out_sust = _run_full_pipeline(df_sust, "M_SUST")
        self.assertEqual(out_sust["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertEqual(out_sust["analysis"]["overall_status"], "Warning")
        self.assertEqual(out_sust["persistence"]["overall_persistence_status"], "Persistent Warning")
        self.assertEqual(out_sust["decision"]["urgency"], URGENCY_URGENT_REVIEW)

        # Scenario 5: Step change [60, 60.1, 145, 148, 150, 149]
        df_step = _make_noisy_df(
            "M_STEP",
            [60.0, 60.1, 145.0, 148.0, 150.0, 149.0],
            [2.0, 2.04, 1.98, 2.03, 2.01, 1.99],
            [1450, 1452, 1449, 1451, 1450, 1452],
        )
        out_step = _run_full_pipeline(df_step, "M_STEP")
        self.assertEqual(out_step["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertEqual(out_step["analysis"]["overall_status"], "Warning")
        self.assertEqual(out_step["persistence"]["overall_persistence_status"], "Persistent Warning")
        self.assertEqual(out_step["decision"]["urgency"], URGENCY_URGENT_REVIEW)

    def test_missing_pre_post_and_invalid_intermediate_break_burst_continuity(self):
        # Scenario 6: Missing pre-observation [None, 145, 148, 60.1]
        df_pre = _make_noisy_df("M_PRE_MISS", [None, 145.0, 148.0, 60.1], [2.0] * 4, [1450] * 4)
        out_pre = _run_full_pipeline(df_pre, "M_PRE_MISS")
        self.assertEqual(out_pre["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertEqual(out_pre["analysis"]["overall_status"], "Warning")
        self.assertEqual(out_pre["quality"]["quality_score"], 97.0)
        self.assertTrue(out_pre["quality"]["is_analysis_trusted"])
        self.assertEqual(out_pre["decision"]["urgency"], URGENCY_PRIORITY_INSPECTION)

        # Scenario 7: Missing post-observation [60, 60.1, 145, 148, 150, None]
        df_post = _make_noisy_df("M_POST_MISS", [60.0, 60.1, 145.0, 148.0, 150.0, None], [2.0] * 6, [1450] * 6)
        out_post = _run_full_pipeline(df_post, "M_POST_MISS")
        self.assertEqual(out_post["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertEqual(out_post["analysis"]["overall_status"], "Insufficient Data")
        self.assertEqual(out_post["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

        # Scenario 8: Invalid observation inside potential burst [60, 145, "ERR", 148, 60.1]
        df_mid = _make_noisy_df(
            "M_MID_ERR",
            [60.0, 145.0, "ERR", 148.0, 60.1],
            [2.0, 2.04, 1.98, 2.03, 2.01],
            [1450, 1452, 1449, 1451, 1450],
        )
        out_mid = _run_full_pipeline(df_mid, "M_MID_ERR")
        self.assertEqual(out_mid["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertEqual(out_mid["analysis"]["overall_status"], "Warning")
        self.assertEqual(out_mid["decision"]["urgency"], URGENCY_PRIORITY_INSPECTION)

    def test_integrity_failures_disable_burst_and_spike_exclusion(self):
        # Scenario 9: Invalid latest timestamp
        ts_bad = ["2026-11-30 08:00:00", "2026-11-30 08:10:00", "2026-11-30 08:20:00", "BAD_TS"]
        df_bad_ts = _make_noisy_df("M_BAD_TS", [60.0, 145.0, 148.0, 60.1], [2.0] * 4, [1450] * 4, timestamps=ts_bad)
        out_bad_ts = _run_full_pipeline(df_bad_ts, "M_BAD_TS")
        self.assertEqual(out_bad_ts["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertFalse(out_bad_ts["quality"]["is_analysis_trusted"])
        self.assertEqual(out_bad_ts["analysis"]["overall_status"], "Insufficient Data")
        self.assertEqual(out_bad_ts["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

        # Scenario 10: Conflicting duplicate latest timestamp
        ts_conf = [
            "2026-11-30 08:00:00",
            "2026-11-30 08:10:00",
            "2026-11-30 08:20:00",
            "2026-11-30 08:30:00",
            "2026-11-30 08:30:00",
        ]
        df_conf = _make_noisy_df("M_CONF", [60.0, 145.0, 148.0, 60.1, 65.0], [2.0] * 5, [1450] * 5, timestamps=ts_conf)
        out_conf = _run_full_pipeline(df_conf, "M_CONF")
        self.assertEqual(out_conf["quality"]["issue_counts"]["sudden_spikes"], 0)
        self.assertFalse(out_conf["quality"]["is_analysis_trusted"])
        self.assertEqual(out_conf["analysis"]["overall_status"], "Insufficient Data")
        self.assertEqual(out_conf["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_row_position_identity_adversarial_latest_out_of_order_and_multisensor(self):
        from src.motor_analysis import extract_ordered_channel_series

        # Scenario 11: Non-unique DataFrame index [0, 0, 0]
        df_dup_idx = _make_noisy_df("M_DUP_IDX", [60.0, 185.0, 60.0], [2.0] * 3, [1450] * 3)
        df_dup_idx.index = [0, 0, 0]
        out_dup_idx = _run_full_pipeline(df_dup_idx, "M_DUP_IDX")
        self.assertEqual(out_dup_idx["quality"]["issue_counts"]["sudden_spikes"], 1)
        self.assertEqual(out_dup_idx["analysis"]["overall_status"], "Normal")
        self.assertEqual(out_dup_idx["decision"]["urgency"], URGENCY_ELEVATED_WATCHLIST)

        # Scenario 12: Direct helper adversarial latest-row exclusion
        df_adv = _make_noisy_df("M_ADV", [60.0, 60.1, 185.0], [2.0] * 3, [1450] * 3)
        readings_adv, latest_valid_adv = extract_ordered_channel_series(
            df_adv, "temperature", exclude_prior_spike_positions={2}
        )
        self.assertEqual(readings_adv, [60.0, 60.1, 185.0])
        self.assertTrue(latest_valid_adv)

        # Scenario 13: Out-of-order rows + exact duplicate
        ts_ooo = [
            "2026-11-30 08:20:00",
            "2026-11-30 08:00:00",
            "2026-11-30 08:10:00",
            "2026-11-30 08:00:00",
        ]
        df_ooo = _make_noisy_df("M_OOO", [60.0, 60.0, 185.0, 60.0], [2.0] * 4, [1450] * 4, timestamps=ts_ooo)
        out_ooo = _run_full_pipeline(df_ooo, "M_OOO")
        self.assertEqual(out_ooo["quality"]["issue_counts"]["sudden_spikes"], 1)
        self.assertEqual(out_ooo["analysis"]["overall_status"], "Normal")
        self.assertEqual(out_ooo["decision"]["urgency"], URGENCY_ELEVATED_WATCHLIST)

        # Scenario 14: Independent multi-sensor patterns (Temp spike + Vib sustained fault)
        df_multi = _make_noisy_df(
            "M_MULTI",
            [60.0, 185.0, 60.0, 60.1, 60.0],
            [2.0, 2.0, 4.5, 4.8, 5.2],
            [1450, 1452, 1449, 1451, 1450],
        )
        out_multi = _run_full_pipeline(df_multi, "M_MULTI")
        self.assertEqual(out_multi["analysis"]["sensor_results"]["temperature"], "Normal Behaviour")
        self.assertEqual(out_multi["analysis"]["sensor_results"]["vibration"], "Anomaly Detected")
        self.assertEqual(out_multi["decision"]["urgency"], URGENCY_URGENT_REVIEW)

        # Scenario 15: No-timestamp legacy positional fallback (spike exclusion disabled, fails closed)
        df_no_ts = pd.DataFrame(
            {
                "motor_id": ["M_NO_TS"] * 3,
                "temperature": [60.0, 185.0, 60.0],
                "vibration": [2.0, 2.0, 2.0],
                "rpm": [1450, 1450, 1450],
            }
        )
        readings_no_ts, valid_no_ts = extract_ordered_channel_series(
            df_no_ts, "temperature", exclude_prior_spike_positions={1}
        )
        self.assertEqual(readings_no_ts, [60.0, 185.0, 60.0])
        self.assertTrue(valid_no_ts)
        out_no_ts = _run_full_pipeline(df_no_ts, "M_NO_TS")
        self.assertFalse(out_no_ts["quality"]["timestamp_integrity"]["integrity_passed"])
        self.assertFalse(out_no_ts["quality"]["is_analysis_trusted"])
        self.assertEqual(out_no_ts["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)


class TestPhase4F4RecoveryAndTrustHardening(unittest.TestCase):
    """Comprehensive Phase 4F.4 regression matrix for 12-obs recovery, F-13/F-14, and F-18/F-19."""

    @staticmethod
    def _clean_tail(n, start="2026-11-30 09:00:00"):
        ts = _make_timestamps(n, start=start, interval_minutes=10)
        t = [60.0 + 0.1 * (i % 4) for i in range(n)]
        v = [2.0 + 0.05 * (i % 3) for i in range(n)]
        r = [1450 + (i % 5) for i in range(n)]
        return ts, t, v, r

    def test_recovery_threshold_boundary_11_vs_12_vs_13_clean_rows(self):
        # 1 implausible head row + 11 clean rows -> still Untrusted
        ts11, t11, v11, r11 = self._clean_tail(11, start="2026-11-30 08:10:00")
        df11 = _make_noisy_df(
            "M_REC_11",
            [60.0] + t11,
            [-5.0] + v11,
            [1450] + r11,
            timestamps=["2026-11-30 08:00:00"] + ts11,
        )
        out11 = _run_full_pipeline(df11, "M_REC_11")
        self.assertEqual(out11["quality"]["recovery"]["consecutive_clean_observations"], 11)
        self.assertFalse(out11["quality"]["recovery"]["recovery_achieved"])
        self.assertFalse(out11["quality"]["recovery"]["historical_penalties_released"])
        self.assertFalse(out11["quality"]["is_analysis_trusted"])
        self.assertEqual(out11["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

        # 1 implausible head row + 12 clean rows -> recovery achieved, penalties released
        ts12, t12, v12, r12 = self._clean_tail(12, start="2026-11-30 08:10:00")
        df12 = _make_noisy_df(
            "M_REC_12",
            [60.0] + t12,
            [-5.0] + v12,
            [1450] + r12,
            timestamps=["2026-11-30 08:00:00"] + ts12,
        )
        out12 = _run_full_pipeline(df12, "M_REC_12")
        self.assertEqual(out12["quality"]["recovery"]["consecutive_clean_observations"], 12)
        self.assertTrue(out12["quality"]["recovery"]["recovery_achieved"])
        self.assertTrue(out12["quality"]["recovery"]["historical_penalties_released"])
        self.assertEqual(out12["quality"]["recovery"]["last_reset_reason"], "missing_invalid_or_implausible_sensor")
        self.assertEqual(out12["quality"]["issue_counts"]["implausible_readings"], 1)
        self.assertEqual(out12["quality"]["quality_score"], 100.0)
        self.assertEqual(out12["history"]["sensor_trends"]["vibration"]["direction"], "Stable")
        self.assertTrue(out12["quality"]["is_analysis_trusted"])
        self.assertEqual(out12["decision"]["urgency"], URGENCY_ROUTINE_MONITORING)

        # 13 clean rows -> remains stable
        ts13, t13, v13, r13 = self._clean_tail(13, start="2026-11-30 08:10:00")
        df13 = _make_noisy_df(
            "M_REC_13",
            [60.0] + t13,
            [-5.0] + v13,
            [1450] + r13,
            timestamps=["2026-11-30 08:00:00"] + ts13,
        )
        out13 = _run_full_pipeline(df13, "M_REC_13")
        self.assertEqual(out13["quality"]["recovery"]["consecutive_clean_observations"], 13)
        self.assertTrue(out13["quality"]["recovery"]["recovery_achieved"])
        self.assertTrue(out13["quality"]["is_analysis_trusted"])

    def test_gap_resets_streak_and_latest_invalidity_blocks_trust_after_recovery(self):
        # 1 implausible + 11 clean + 50-min gap + 5 clean -> gap resets streak to 0 at post-gap row
        ts_a, t_a, v_a, r_a = self._clean_tail(11, start="2026-11-30 08:10:00")
        ts_b, t_b, v_b, r_b = self._clean_tail(5, start="2026-11-30 10:40:00")  # 09:50 -> 10:40 = 50 min gap
        df_gap = _make_noisy_df(
            "M_GAP_RST",
            [60.0] + t_a + t_b,
            [-5.0] + v_a + v_b,
            [1450] + r_a + r_b,
            timestamps=["2026-11-30 08:00:00"] + ts_a + ts_b,
        )
        out_gap = _run_full_pipeline(df_gap, "M_GAP_RST")
        self.assertEqual(out_gap["quality"]["recovery"]["consecutive_clean_observations"], 4)
        self.assertEqual(out_gap["quality"]["recovery"]["max_clean_streak_observed"], 11)
        self.assertEqual(out_gap["quality"]["recovery"]["last_reset_reason"], "timestamp_gap")
        self.assertFalse(out_gap["quality"]["recovery"]["recovery_achieved"])
        self.assertFalse(out_gap["quality"]["is_analysis_trusted"])

        # 12 clean rows followed by invalid latest reading -> Verify Telemetry First
        ts13, t13, v13, r13 = self._clean_tail(13, start="2026-11-30 08:00:00")
        t13[-1] = "ERR"
        df_bad_last = _make_noisy_df("M_BAD_LAST", t13, v13, r13, timestamps=ts13)
        out_bad = _run_full_pipeline(df_bad_last, "M_BAD_LAST")
        self.assertFalse(out_bad["quality"]["recovery"]["latest_observation_valid"])
        self.assertFalse(out_bad["quality"]["is_analysis_trusted"])
        self.assertEqual(out_bad["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_latest_row_confirmed_flatline_and_gap_block_trust_and_provisional_heuristics(self):
        # Confirmed 5-row flatline ending on latest row blocks trust via latest_observation_valid
        ts15, t15, v15, r15 = self._clean_tail(15, start="2026-11-30 08:00:00")
        t15[-5:] = [60.0, 60.0, 60.0, 60.0, 60.0]
        df_flat_last = _make_noisy_df("M_FLAT_LAST", t15, v15, r15, timestamps=ts15)
        out_flat = _run_full_pipeline(df_flat_last, "M_FLAT_LAST")
        self.assertEqual(out_flat["quality"]["issue_counts"]["suspected_flatlines"], 1)
        self.assertFalse(out_flat["quality"]["recovery"]["latest_observation_valid"])
        self.assertFalse(out_flat["quality"]["recovery"]["provisional_trailing_flatline_active"])
        self.assertFalse(out_flat["quality"]["is_analysis_trusted"])
        self.assertEqual(out_flat["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

        # Latest-row gap blocks trust even with score 95.0
        ts_g = _make_timestamps(12, start="2026-11-30 08:00:00", interval_minutes=10) + ["2026-11-30 10:40:00"]
        _, t_g, v_g, r_g = self._clean_tail(13, start="2026-11-30 08:00:00")
        df_gap_last = _make_noisy_df("M_GAP_LAST", t_g, v_g, r_g, timestamps=ts_g)
        out_gap_last = _run_full_pipeline(df_gap_last, "M_GAP_LAST")
        self.assertFalse(out_gap_last["quality"]["recovery"]["latest_observation_valid"])
        self.assertFalse(out_gap_last["quality"]["is_analysis_trusted"])

        # Sensor-specific provisional flatlines during recovery:
        # 2 identical trailing temp (<3) allowed once >=12 clean; 3 identical trailing temp (>=3) blocks recovery
        ts_p, t_p, v_p, r_p = self._clean_tail(14, start="2026-11-30 08:10:00")
        t_p[-3:] = [60.2, 60.2, 60.2]
        df_prov_t = _make_noisy_df(
            "M_PROV_T",
            [60.0] + t_p,
            [-5.0] + v_p,
            [1450] + r_p,
            timestamps=["2026-11-30 08:00:00"] + ts_p,
        )
        out_prov_t = _run_full_pipeline(df_prov_t, "M_PROV_T")
        self.assertEqual(out_prov_t["quality"]["issue_counts"]["suspected_flatlines"], 0)
        self.assertTrue(out_prov_t["quality"]["recovery"]["provisional_trailing_flatline_active"])
        self.assertFalse(out_prov_t["quality"]["recovery"]["recovery_achieved"])
        self.assertFalse(out_prov_t["quality"]["is_analysis_trusted"])

        # Subsequent valid variation resolves provisional flatline -> recovery succeeds
        ts_res = ts_p + ["2026-11-30 10:30:00"]
        t_res = t_p + [60.4]
        v_res = v_p + [2.15]
        r_res = r_p + [1454]
        df_res = _make_noisy_df(
            "M_PROV_RES",
            [60.0] + t_res,
            [-5.0] + v_res,
            [1450] + r_res,
            timestamps=["2026-11-30 08:00:00"] + ts_res,
        )
        out_res = _run_full_pipeline(df_res, "M_PROV_RES")
        self.assertFalse(out_res["quality"]["recovery"]["provisional_trailing_flatline_active"])
        self.assertTrue(out_res["quality"]["recovery"]["recovery_achieved"])
        self.assertTrue(out_res["quality"]["is_analysis_trusted"])

        # Legitimate steady RPM (3 identical < 4) during recovery does NOT falsely block recovery
        ts_r, t_r, v_r, r_r = self._clean_tail(12, start="2026-11-30 08:10:00")
        r_r[-3:] = [1450, 1450, 1450]
        df_rpm_ok = _make_noisy_df(
            "M_RPM_OK",
            [60.0] + t_r,
            [-5.0] + v_r,
            [1451] + r_r,
            timestamps=["2026-11-30 08:00:00"] + ts_r,
        )
        out_rpm_ok = _run_full_pipeline(df_rpm_ok, "M_RPM_OK")
        self.assertFalse(out_rpm_ok["quality"]["recovery"]["provisional_trailing_flatline_active"])
        self.assertTrue(out_rpm_ok["quality"]["recovery"]["recovery_achieved"])
        self.assertTrue(out_rpm_ok["quality"]["is_analysis_trusted"])

    def test_f18_penalty_release_invariant_and_f19_reset_reason_and_persistent_fault(self):
        # Clean dataset with zero historical issues -> recovery_achieved=True, historical_penalties_released=False, last_reset_reason=None
        ts12, t12, v12, r12 = self._clean_tail(12, start="2026-11-30 08:00:00")
        df_clean = _make_noisy_df("M_ALL_CLEAN", t12, v12, r12, timestamps=ts12)
        out_clean = _run_full_pipeline(df_clean, "M_ALL_CLEAN")
        self.assertTrue(out_clean["quality"]["recovery"]["recovery_achieved"])
        self.assertFalse(out_clean["quality"]["recovery"]["recovery_required_for_penalty_release"])
        self.assertFalse(out_clean["quality"]["recovery"]["historical_penalties_released"])
        self.assertIsNone(out_clean["quality"]["recovery"]["last_reset_reason"])

        # Persistent in-range fault after recovery -> Urgent Review (never masked)
        ts16, t16, v16, r16 = self._clean_tail(16, start="2026-11-30 08:10:00")
        t16[-3:] = [88.0, 91.0, 94.0]
        df_fault = _make_noisy_df(
            "M_FAULT_REC",
            [60.0] + t16,
            [-5.0] + v16,
            [1450] + r16,
            timestamps=["2026-11-30 08:00:00"] + ts16,
        )
        out_fault = _run_full_pipeline(df_fault, "M_FAULT_REC")
        self.assertTrue(out_fault["quality"]["is_analysis_trusted"])
        self.assertEqual(out_fault["persistence"]["overall_persistence_status"], "Persistent Warning")
        self.assertEqual(out_fault["decision"]["urgency"], URGENCY_URGENT_REVIEW)


if __name__ == "__main__":
    unittest.main()
