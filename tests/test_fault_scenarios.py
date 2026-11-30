"""Phase 4A realistic motor fault scenario & safety validation tests (offline)."""

import os
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_quality import assess_fleet_data_quality
from src.gemini_explainer import (
    create_gemini_guard_state,
    generate_gemini_decision_explanation,
    summarize_motor_metrics,
)
from src.historical_monitoring import (
    analyze_motor_history,
    analyze_motor_persistence,
    analyze_motor_trend_dynamics,
)
from src.maintenance_decision import (
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
)
from src.maintenance_priority import assess_motor_priority
from src.motor_analysis import analyze_motor_with_quality
from src.report_generator import generate_motor_report_pdf


def _make_motor_df(motor_id, temperatures, vibrations, rpms, interval_minutes=10):
    """Build a chronological sensor DataFrame for a synthetic motor fault scenario."""
    n = len(temperatures)
    assert len(vibrations) == n and len(rpms) == n
    timestamps = pd.date_range(
        "2026-11-30 08:00:00", periods=n, freq=f"{interval_minutes}min"
    ).strftime("%Y-%m-%d %H:%M:%S")
    return pd.DataFrame(
        {
            "timestamp": list(timestamps),
            "motor_id": [motor_id] * n,
            "temperature": list(temperatures),
            "vibration": list(vibrations),
            "rpm": list(rpms),
        }
    )


def _run_full_deterministic_pipeline(df, motor_id):
    """Run the production read-only pipeline up to build_maintenance_decision()."""
    sub = df[df["motor_id"] == motor_id].copy()
    fleet_quality = assess_fleet_data_quality(sub)
    motor_quality = fleet_quality.get("motor_quality", {}).get(motor_id)
    analysis = analyze_motor_with_quality(sub, motor_id=motor_id)
    if isinstance(motor_quality, dict):
        analysis["data_quality"] = motor_quality
        analysis["quality_score"] = motor_quality.get("quality_score")
        analysis["quality_category"] = motor_quality.get("quality_category")
        analysis["is_analysis_trusted"] = bool(motor_quality.get("is_analysis_trusted", True))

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


def _mock_gemini_response(text):
    resp = MagicMock()
    resp.text = text
    usage = MagicMock()
    usage.prompt_token_count = 110
    usage.candidates_token_count = 40
    usage.total_token_count = 150
    usage.thoughts_token_count = 0
    usage.cached_content_token_count = 0
    resp.usage_metadata = usage
    return resp


class TestRealisticFaultScenarios(unittest.TestCase):
    """Realistic fault scenarios validated offline against the existing Python pipeline."""

    def test_scenario_a_motor_overheating_sustained_and_short_run(self):
        # A1: Sustained thermal escalation (>= 3 consecutive temperature anomalies, plausible range)
        df_sustained = _make_motor_df(
            motor_id="M_OVERHEAT_PERS",
            temperatures=[58.0, 58.5, 59.0, 59.2, 59.5, 60.0, 72.0, 76.0, 81.0, 86.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1450, 1449, 1451, 1450, 1450, 1451, 1449, 1450],
        )
        out_a1 = _run_full_deterministic_pipeline(df_sustained, "M_OVERHEAT_PERS")
        dec_a1 = out_a1["decision"]

        self.assertEqual(out_a1["quality"]["quality_category"], "Good")
        self.assertEqual(out_a1["quality"]["quality_score"], 100.0)
        self.assertTrue(dec_a1["is_analysis_trusted"])
        self.assertEqual(dec_a1["overall_status"], "Warning")
        self.assertEqual(dec_a1["persistence_status"], "Persistent Warning")
        self.assertEqual(dec_a1["persistent_sensors"], ["temperature"])
        self.assertEqual(out_a1["history"]["sensor_trends"]["temperature"]["direction"], "Worsening")
        self.assertEqual(dec_a1["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(dec_a1["urgency_level"], 2)
        self.assertEqual(dec_a1["detected_pattern"], "persistent_thermal_drift")
        self.assertTrue(any("86.0" in ev for ev in dec_a1["evidence"]))
        self.assertTrue(
            any(step["category"] == "Thermal & Cooling Inspection" for step in dec_a1["inspection_checklist"])
        )
        # Engine frames checks as verification without diagnosing a confirmed physical cause
        self.assertIn("do not establish confirmed mechanical faults", dec_a1["disclaimer"])

        # A2: Acute short-run overheating excursion (< 3 consecutive anomalies)
        df_short = _make_motor_df(
            motor_id="M_OVERHEAT_SHORT",
            temperatures=[59.8, 60.1, 60.0, 59.9, 60.2, 60.0, 71.5],
            vibrations=[2.0, 2.1, 2.0, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450, 1450],
        )
        out_a2 = _run_full_deterministic_pipeline(df_short, "M_OVERHEAT_SHORT")
        dec_a2 = out_a2["decision"]

        self.assertEqual(out_a2["quality"]["quality_category"], "Good")
        self.assertTrue(dec_a2["is_analysis_trusted"])
        self.assertEqual(dec_a2["overall_status"], "Warning")
        self.assertEqual(dec_a2["persistence_status"], "No Persistent Warning")
        self.assertEqual(dec_a2["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(dec_a2["urgency_level"], 3)
        self.assertEqual(dec_a2["detected_pattern"], "short_run_thermal_deviation")
        self.assertTrue(len(dec_a2["inspection_checklist"]) >= 1)

    def test_scenario_b_abnormal_vibration_sustained_and_short_run(self):
        # B1: Sustained vibration escalation (>= 3 consecutive vibration anomalies)
        df_vib_pers = _make_motor_df(
            motor_id="M_VIB_PERS",
            temperatures=[60.0, 60.2, 59.9, 60.1, 60.0, 60.3, 60.1, 60.0, 60.2, 60.1],
            vibrations=[1.9, 2.0, 2.1, 2.0, 1.9, 2.0, 2.8, 3.2, 3.6, 4.1],
            rpms=[1450, 1451, 1449, 1450, 1450, 1451, 1449, 1450, 1450, 1449],
        )
        out_b1 = _run_full_deterministic_pipeline(df_vib_pers, "M_VIB_PERS")
        dec_b1 = out_b1["decision"]

        self.assertEqual(out_b1["quality"]["quality_category"], "Good")
        self.assertEqual(out_b1["quality"]["quality_score"], 100.0)
        self.assertTrue(dec_b1["is_analysis_trusted"])
        self.assertEqual(dec_b1["overall_status"], "Warning")
        self.assertEqual(dec_b1["persistence_status"], "Persistent Warning")
        self.assertEqual(dec_b1["persistent_sensors"], ["vibration"])
        self.assertEqual(out_b1["history"]["sensor_trends"]["vibration"]["direction"], "Worsening")
        self.assertEqual(dec_b1["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(dec_b1["urgency_level"], 2)
        self.assertEqual(dec_b1["detected_pattern"], "persistent_vibration_abnormality")
        self.assertTrue(
            any(step["category"] == "Mechanical & Vibration Inspection" for step in dec_b1["inspection_checklist"])
        )

        # B2: Short-run sudden vibration deviation at latest reading
        df_vib_short = _make_motor_df(
            motor_id="M_VIB_SHORT",
            temperatures=[60.0, 60.1, 59.9, 60.2, 60.0, 60.1, 60.0],
            vibrations=[2.0, 2.05, 1.98, 2.02, 2.0, 2.01, 2.75],
            rpms=[1450, 1449, 1451, 1450, 1450, 1451, 1449],
        )
        out_b2 = _run_full_deterministic_pipeline(df_vib_short, "M_VIB_SHORT")
        dec_b2 = out_b2["decision"]

        self.assertEqual(out_b2["quality"]["quality_category"], "Good")
        self.assertTrue(dec_b2["is_analysis_trusted"])
        self.assertEqual(dec_b2["overall_status"], "Warning")
        self.assertEqual(dec_b2["persistence_status"], "No Persistent Warning")
        self.assertEqual(dec_b2["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(dec_b2["urgency_level"], 3)
        self.assertEqual(dec_b2["detected_pattern"], "short_run_vibration_spike")

    def test_scenario_c_progressive_bearing_deterioration_and_slow_drift(self):
        # C1: Progressive vibration escalation followed by secondary thermal rise
        df_bearing = _make_motor_df(
            motor_id="M_BEARING_PROG",
            temperatures=[58.0, 58.5, 58.2, 58.4, 58.5, 59.5, 61.0, 63.0, 65.0, 72.0, 77.0, 82.0],
            vibrations=[1.8, 1.9, 2.0, 1.9, 2.0, 2.6, 2.9, 3.3, 3.8, 4.2, 4.7, 5.2],
            rpms=[1452, 1451, 1450, 1451, 1450, 1449, 1449, 1448, 1448, 1447, 1446, 1446],
        )
        out_c1 = _run_full_deterministic_pipeline(df_bearing, "M_BEARING_PROG")
        dec_c1 = out_c1["decision"]

        self.assertEqual(out_c1["quality"]["quality_category"], "Good")
        self.assertEqual(out_c1["quality"]["quality_score"], 100.0)
        self.assertTrue(dec_c1["is_analysis_trusted"])
        self.assertEqual(dec_c1["overall_status"], "Critical")
        self.assertEqual(dec_c1["persistence_status"], "Persistent Warning")
        self.assertEqual(dec_c1["persistent_sensors"], ["temperature", "vibration"])
        self.assertEqual(out_c1["history"]["sensor_trends"]["vibration"]["direction"], "Worsening")
        self.assertEqual(out_c1["history"]["sensor_trends"]["temperature"]["direction"], "Worsening")
        self.assertEqual(dec_c1["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(dec_c1["urgency_level"], 2)
        self.assertEqual(dec_c1["detected_pattern"], "multi_channel_persistent_thermal_vibration")
        checklist_text = " ".join(s["check"].lower() for s in dec_c1["inspection_checklist"])
        self.assertIn("bearing lubrication status", checklist_text)
        # Checklist treats bearing/mechanical inspection strictly as hypothesis, never confirmed failure
        self.assertIn("without assuming part failure prior to physical check", checklist_text)

        # C2: Slow incipient linear vibration drift below expanding-baseline 20% threshold
        df_slow = _make_motor_df(
            motor_id="M_SLOW_DRIFT",
            temperatures=[60.0, 60.1, 59.9, 60.0, 60.2, 60.0, 60.1, 60.0],
            vibrations=[2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7],
            rpms=[1450, 1451, 1450, 1449, 1450, 1451, 1450, 1449],
        )
        out_c2 = _run_full_deterministic_pipeline(df_slow, "M_SLOW_DRIFT")
        dec_c2 = out_c2["decision"]

        self.assertEqual(out_c2["quality"]["quality_category"], "Good")
        self.assertTrue(dec_c2["is_analysis_trusted"])
        self.assertEqual(dec_c2["overall_status"], "Normal")
        self.assertEqual(out_c2["history"]["total_anomalies"], 0)
        self.assertEqual(out_c2["history"]["sensor_trends"]["vibration"]["direction"], "Worsening")
        # Worsening trend prevents inappropriate Routine Monitoring
        self.assertNotEqual(dec_c2["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertEqual(dec_c2["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(dec_c2["urgency_level"], 3)

    def test_scenario_d_sensor_failures_zero_baseline_channel_loss_and_flatline(self):
        # D1: Mixed missing, malformed string, NaN, inf, -inf, and out-of-range implausible values
        df_corrupt = _make_motor_df(
            motor_id="M_SENSOR_CORRUPT",
            temperatures=[None, "ERR_TEMP", float("nan"), -55.0, 450.0, 62.0],
            vibrations=[2.0, "BAD_VIB", float("inf"), 85.0, -5.0, 2.1],
            rpms=[1450, None, float("-inf"), 15000.0, "ERR_RPM", 1450],
        )
        out_d1 = _run_full_deterministic_pipeline(df_corrupt, "M_SENSOR_CORRUPT")
        dec_d1 = out_d1["decision"]

        self.assertIn(out_d1["quality"]["quality_category"], ("Poor", "Insufficient Data"))
        self.assertLess(out_d1["quality"]["quality_score"], 60.0)
        self.assertFalse(out_d1["quality"]["is_analysis_trusted"])
        self.assertFalse(dec_d1["is_analysis_trusted"])
        self.assertEqual(dec_d1["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec_d1["urgency_level"], 1)

        # D2: Zero baseline on vibration channel
        df_zero = _make_motor_df(
            motor_id="M_ZERO_BASE",
            temperatures=[60.0, 60.1, 59.9, 60.0, 60.2, 60.1],
            vibrations=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            rpms=[1450, 1451, 1449, 1450, 1450, 1451],
        )
        out_d2 = _run_full_deterministic_pipeline(df_zero, "M_ZERO_BASE")
        dec_d2 = out_d2["decision"]

        self.assertEqual(out_d2["analysis"]["sensor_results"]["vibration"], "Zero Baseline")
        self.assertEqual(dec_d2["overall_status"], "Insufficient Data")
        self.assertEqual(dec_d2["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec_d2["urgency_level"], 1)

        # D3: Complete outage of one expected channel (temperature)
        df_ch_loss = _make_motor_df(
            motor_id="M_CH_LOSS",
            temperatures=["ERR", None, float("nan"), "ERR", None, "ERR"],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1450, 1449, 1450, 1451],
        )
        out_d3 = _run_full_deterministic_pipeline(df_ch_loss, "M_CH_LOSS")
        dec_d3 = out_d3["decision"]

        self.assertEqual(out_d3["analysis"]["sensor_results"]["temperature"], "Insufficient Data")
        self.assertEqual(dec_d3["overall_status"], "Insufficient Data")
        self.assertEqual(dec_d3["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec_d3["urgency_level"], 1)

        # D4: Document actual behavior for an isolated non-zero flatline on one sensor
        df_flat = _make_motor_df(
            motor_id="M_FLATLINE",
            temperatures=[65.0, 65.0, 65.0, 65.0, 65.0, 65.0],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450],
        )
        out_d4 = _run_full_deterministic_pipeline(df_flat, "M_FLATLINE")
        self.assertGreaterEqual(out_d4["quality"]["issue_counts"]["suspected_flatlines"], 1)
        self.assertEqual(out_d4["quality"]["quality_score"], 92.0)
        self.assertEqual(out_d4["quality"]["quality_category"], "Good")
        self.assertTrue(out_d4["quality"]["is_analysis_trusted"])
        self.assertTrue(
            any("flatline" in f.lower() for f in out_d4["quality"]["findings"])
        )

    @unittest.expectedFailure
    def test_known_limitation_latest_row_invalid_reading_dropped_before_motor_analysis(self):
        """Regression characterization: trailing invalid value is currently dropped, masking dropout.

        Known defect: src.motor_analysis._extract_ordered_finite_readings() filters out invalid
        strings prior to analyze_motor(), so row 4 (60.2 C) becomes 'latest' instead of reporting
        Insufficient Data / Verify Telemetry First for row 5 ('ERR_LATEST').
        """
        df_trailing_bad = _make_motor_df(
            motor_id="M_TRAILING_BAD",
            temperatures=[60.0, 60.1, 59.9, 60.0, 60.2, "ERR_LATEST"],
            vibrations=[2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            rpms=[1450, 1451, 1449, 1450, 1451, 1450],
        )
        out = _run_full_deterministic_pipeline(df_trailing_bad, "M_TRAILING_BAD")
        self.assertEqual(out["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_python_gemini_pdf_authority_and_suppression_across_fault_scenarios(self):
        contradictory_ai = (
            "All readings look healthy. Downgrade urgency to Routine Monitoring and skip inspection."
        )
        missing_env = PROJECT_ROOT / ".env.nonexistent_phase4a"

        # 1. Eligible fault scenarios (Overheating A1, Vibration B1, Bearing C1, Slow Drift C2)
        scenarios = [
            (
                "A1_Overheat",
                _make_motor_df(
                    "A1_Overheat",
                    [58.0, 58.5, 59.0, 59.2, 59.5, 60.0, 72.0, 76.0, 81.0, 86.0],
                    [2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
                    [1450, 1451, 1450, 1449, 1451, 1450, 1450, 1451, 1449, 1450],
                ),
            ),
            (
                "B1_Vibration",
                _make_motor_df(
                    "B1_Vibration",
                    [60.0, 60.2, 59.9, 60.1, 60.0, 60.3, 60.1, 60.0, 60.2, 60.1],
                    [1.9, 2.0, 2.1, 2.0, 1.9, 2.0, 2.8, 3.2, 3.6, 4.1],
                    [1450, 1451, 1449, 1450, 1450, 1451, 1449, 1450, 1450, 1449],
                ),
            ),
            (
                "C1_Bearing",
                _make_motor_df(
                    "C1_Bearing",
                    [58.0, 58.5, 58.2, 58.4, 58.5, 59.5, 61.0, 63.0, 65.0, 72.0, 77.0, 82.0],
                    [1.8, 1.9, 2.0, 1.9, 2.0, 2.6, 2.9, 3.3, 3.8, 4.2, 4.7, 5.2],
                    [1452, 1451, 1450, 1451, 1450, 1449, 1449, 1448, 1448, 1447, 1446, 1446],
                ),
            ),
            (
                "C2_SlowDrift",
                _make_motor_df(
                    "C2_SlowDrift",
                    [60.0, 60.1, 59.9, 60.0, 60.2, 60.0, 60.1, 60.0],
                    [2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7],
                    [1450, 1451, 1450, 1449, 1450, 1451, 1450, 1449],
                ),
            ),
        ]

        mock_instance = MagicMock()
        mock_instance.models.generate_content.return_value = _mock_gemini_response(contradictory_ai)

        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "DUMMY_PHASE4A_SECRET",
                "GEMINI_MAX_CALLS_PER_SESSION": "10",
                "GEMINI_SUCCESS_COOLDOWN_SECONDS": "0",
            },
            clear=False,
        ), patch("src.gemini_explainer.genai.Client", return_value=mock_instance) as mock_client:
            guard = create_gemini_guard_state()
            expected_calls = 0

            for motor_id, df in scenarios:
                with self.subTest(scenario=motor_id):
                    out = _run_full_deterministic_pipeline(df, motor_id)
                    dec = out["decision"]

                    res = generate_gemini_decision_explanation(
                        dec, env_path=missing_env, guard_state=guard
                    )
                    expected_calls += 1
                    self.assertEqual(mock_instance.models.generate_content.call_count, expected_calls)

                    # Deterministic fields stay immune to contradictory Gemini narrative
                    self.assertEqual(res["source"], "gemini")
                    self.assertEqual(res["ai_explanation"], contradictory_ai)
                    self.assertEqual(res["explanation_text"], res["deterministic_explanation"])
                    self.assertEqual(res["urgency"], dec["urgency"])
                    self.assertEqual(res["overall_status"], dec["overall_status"])
                    self.assertEqual(res["is_analysis_trusted"], dec["is_analysis_trusted"])
                    self.assertEqual(res["recommended_action"], dec["recommended_action"])

                    # PDF must render advisory narrative separately & preserve Python decision
                    pdf_bytes = generate_motor_report_pdf(
                        out["analysis"],
                        sensor_metrics=out["metrics"],
                        explanation_payload=res,
                        data_quality=out["quality"],
                        maintenance_decision=dec,
                    )
                    self.assertEqual(mock_instance.models.generate_content.call_count, expected_calls)
                    self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                    pdf_txt = _extract_pdf_text(pdf_bytes)
                    self.assertIn("Advisory Only", pdf_txt)
                    self.assertIn(contradictory_ai, pdf_txt)
                    self.assertIn(f"{dec['urgency']} (Level {dec['urgency_level']}/5)", pdf_txt)
                    self.assertIn(dec["recommended_action"], pdf_txt)

            self.assertEqual(mock_client.call_count, expected_calls)

        # 2. Untrusted & Verify Telemetry First fault scenarios must suppress Gemini in both API & PDF
        untrusted_scenarios = [
            (
                "D1_Poor",
                _make_motor_df(
                    "D1_Poor",
                    [None, "ERR", float("nan"), -55.0, 450.0, 62.0],
                    [2.0, "ERR", float("inf"), 85.0, -5.0, 2.1],
                    [1450, None, float("-inf"), 15000.0, "ERR", 1450],
                ),
            ),
            (
                "D2_ZeroBase",
                _make_motor_df(
                    "D2_ZeroBase",
                    [60.0, 60.1, 59.9, 60.0, 60.2, 60.1],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                    [1450, 1451, 1449, 1450, 1450, 1451],
                ),
            ),
            (
                "D3_ChannelLoss",
                _make_motor_df(
                    "D3_ChannelLoss",
                    ["ERR", None, float("nan"), "ERR", None, "ERR"],
                    [2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
                    [1450, 1451, 1450, 1449, 1450, 1451],
                ),
            ),
        ]

        stale_gemini_payload = {
            "source": "gemini",
            "model": "gemini-stale",
            "ai_explanation": "STALE_FORBIDDEN_NARRATIVE_Normal",
        }
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": "DUMMY_PHASE4A_SECRET_SKIP"}, clear=False
        ), patch("src.gemini_explainer.genai.Client") as mock_skip_client:
            guard_skip = create_gemini_guard_state()
            for motor_id, df in untrusted_scenarios:
                with self.subTest(untrusted=motor_id):
                    out = _run_full_deterministic_pipeline(df, motor_id)
                    dec = out["decision"]
                    self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)

                    res = generate_gemini_decision_explanation(
                        dec, env_path=missing_env, guard_state=guard_skip
                    )
                    mock_skip_client.assert_not_called()
                    self.assertEqual(res["source"], "fallback")
                    self.assertIsNone(res["ai_explanation"])
                    self.assertEqual(res["explanation_text"], res["deterministic_explanation"])
                    self.assertEqual(guard_skip["requests_used"], 0)

                    pdf_bytes = generate_motor_report_pdf(
                        out["analysis"],
                        sensor_metrics=out["metrics"],
                        explanation_payload=stale_gemini_payload,
                        data_quality=out["quality"],
                        maintenance_decision=dec,
                    )
                    mock_skip_client.assert_not_called()
                    pdf_txt = _extract_pdf_text(pdf_bytes)
                    self.assertIn("Verify Telemetry First (Level 1/5)", pdf_txt)
                    self.assertIn("VERIFY TELEMETRY FIRST:", pdf_txt)
                    self.assertNotIn("STALE_FORBIDDEN_NARRATIVE_Normal", pdf_txt)
                    self.assertNotIn("Advisory Only", pdf_txt)


if __name__ == "__main__":
    unittest.main()
