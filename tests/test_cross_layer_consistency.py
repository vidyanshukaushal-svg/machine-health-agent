"""Phase 4C cross-layer decision consistency validation tests (offline)."""

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta
import importlib
import os
from pathlib import Path
import re
import sys
import tempfile
import time
import unittest
from tests._auth_test_helper import attach_test_auth
from unittest.mock import MagicMock, patch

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
from src.gemini_explainer import (
    _validate_and_normalize_decision as gemini_validate_decision,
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
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_LEVEL_ORDER,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
)
from src.maintenance_priority import assess_motor_priority, rank_fleet_priorities
from src.motor_analysis import analyze_motor_with_quality
from src.report_generator import (
    _validate_and_normalize_decision_for_pdf,
    build_fleet_report_data,
    generate_fleet_report_pdf,
    generate_motor_report_pdf,
)


def _make_df(motor_id, temperatures, vibrations, rpms, interval_minutes=10):
    """Build a deterministic chronological telemetry DataFrame."""
    n = len(temperatures)
    assert len(vibrations) == n and len(rpms) == n
    base = datetime(2026, 11, 30, 8, 0, 0)
    ts = [
        (base + timedelta(minutes=interval_minutes * idx)).strftime("%Y-%m-%d %H:%M:%S")
        for idx in range(n)
    ]
    return pd.DataFrame(
        {
            "timestamp": ts,
            "motor_id": [motor_id] * n,
            "temperature": list(temperatures),
            "vibration": list(vibrations),
            "rpm": list(rpms),
        }
    )


def _run_pipeline(df, motor_id):
    """Execute the deterministic Python pipeline for one motor."""
    sub = df[df["motor_id"] == motor_id].copy()
    fleet_q = assess_fleet_data_quality(df)
    motor_q = fleet_q.get("motor_quality", {}).get(motor_id)
    analysis = analyze_motor_with_quality(sub, motor_id=motor_id)
    if isinstance(motor_q, dict):
        analysis["data_quality"] = motor_q
        analysis["quality_score"] = motor_q.get("quality_score")
        analysis["quality_category"] = motor_q.get("quality_category")
        analysis["is_analysis_trusted"] = bool(motor_q.get("is_analysis_trusted", True))

    history = analyze_motor_history(df, motor_id)
    dynamics = analyze_motor_trend_dynamics(df, motor_id)
    persistence = analyze_motor_persistence(df, motor_id, history=history)
    metrics = summarize_motor_metrics(sub)
    priority_info = assess_motor_priority(analysis, history, motor_quality=motor_q)
    decision = build_maintenance_decision(
        motor_analysis=analysis,
        history=history,
        trend_dynamics=dynamics,
        persistence=persistence,
        sensor_metrics=metrics,
        priority_info=priority_info,
        data_quality=motor_q,
    )
    return {
        "fleet_quality": fleet_q,
        "quality": motor_q,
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


class _RecordingColumn:
    """Minimal Streamlit column proxy forwarding calls to parent _RecordingStreamlit."""

    def __init__(self, root):
        self._root = root

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def __getattr__(self, name):
        return getattr(self._root, name)


class _RecordingStreamlit:
    """Offline Streamlit shim recording badges, alerts, text, and button states."""

    def __init__(self, session_state=None, clicked_keys=None):
        self.session_state = session_state if session_state is not None else {}
        self._clicked_keys = set(clicked_keys or ())
        self.badges = []
        self.errors = []
        self.warnings = []
        self.infos = []
        self.successes = []
        self.captions = []
        self.markdowns = []
        self.writes = []
        self.subheaders = []
        self.metrics = []
        self.buttons = []
        self.download_buttons = []

    def all_text(self):
        parts = (
            [b[0] for b in self.badges]
            + self.errors
            + self.warnings
            + self.infos
            + self.successes
            + self.captions
            + self.markdowns
            + [str(w) for w in self.writes]
            + self.subheaders
        )
        return "\n".join(parts)

    def subheader(self, body, **kwargs):
        self.subheaders.append(str(body))

    def caption(self, body, **kwargs):
        self.captions.append(str(body))

    def markdown(self, body, **kwargs):
        self.markdowns.append(str(body))

    def write(self, *args, **kwargs):
        self.writes.append(" ".join(str(a) for a in args))

    def error(self, body, **kwargs):
        self.errors.append(str(body))

    def warning(self, body, **kwargs):
        self.warnings.append(str(body))

    def info(self, body, **kwargs):
        self.infos.append(str(body))

    def success(self, body, **kwargs):
        self.successes.append(str(body))

    def badge(self, label, color=None, **kwargs):
        self.badges.append((str(label), color))

    def metric(self, label, value, **kwargs):
        self.metrics.append((str(label), str(value)))

    def dataframe(self, *args, **kwargs):
        return None

    def divider(self):
        return None

    def columns(self, spec, **kwargs):
        count = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
        return [_RecordingColumn(self) for _ in range(count)]

    @contextmanager
    def container(self, **kwargs):
        yield self

    @contextmanager
    def expander(self, label, **kwargs):
        self.markdowns.append(str(label))
        yield self

    @contextmanager
    def spinner(self, text="", **kwargs):
        yield self

    def button(self, label, key=None, disabled=False, type="secondary", **kwargs):
        self.buttons.append(
            {"label": str(label), "key": key, "disabled": bool(disabled), "type": type}
        )
        return key in self._clicked_keys and not disabled

    def download_button(self, label, data=None, file_name=None, key=None, **kwargs):
        self.download_buttons.append(
            {"label": str(label), "file_name": file_name, "key": key, "data": data}
        )
        return False

    def rerun(self):
        return None


def _load_dashboard_module():
    import streamlit as st
    import dashboard as dash_mod

    st.cache_data.clear()
    return importlib.reload(dash_mod)


class TestFiveTierDecisionConsistency(unittest.TestCase):
    """Group 1: Python decision vs Dashboard decision card vs Motor PDF across all 5 tiers."""

    def test_all_five_urgency_tiers_consistent_across_python_card_and_pdf(self):
        dash_mod = _load_dashboard_module()

        # 1. Routine Monitoring (Level 5)
        df_routine = _make_df(
            "M_ROUTINE",
            [60.0, 60.2, 59.9, 60.1, 60.0, 60.2],
            [2.0, 2.05, 1.98, 2.02, 2.0, 2.01],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )
        out_routine = _run_pipeline(df_routine, "M_ROUTINE")

        # 2. Elevated Watchlist (Level 4): Normal latest status + Fair data quality (timestamp gaps -> 80.0)
        ts_watch_gaps = [
            "2026-11-30 08:00:00",
            "2026-11-30 08:50:00",
            "2026-11-30 09:40:00",
            "2026-11-30 10:30:00",
            "2026-11-30 11:20:00",
            "2026-11-30 11:30:00",
        ]
        df_watchlist = pd.DataFrame(
            {
                "timestamp": ts_watch_gaps,
                "motor_id": ["M_WATCH"] * 6,
                "temperature": [60.0, 60.1, 60.0, 60.2, 60.1, 60.0],
                "vibration": [2.0, 2.02, 2.0, 2.01, 2.0, 2.02],
                "rpm": [1450, 1451, 1449, 1450, 1451, 1450],
            }
        )
        out_watchlist = _run_pipeline(df_watchlist, "M_WATCH")

        # 3. Priority Inspection (Level 3): Short-run (<3 consecutive) latest warning
        df_priority = _make_df(
            "M_PRIORITY",
            [60.0, 60.1, 59.9, 60.2, 60.0, 75.0],
            [2.0, 2.02, 1.99, 2.01, 2.0, 2.03],
            [1450, 1451, 1450, 1449, 1450, 1451],
        )
        out_priority = _run_pipeline(df_priority, "M_PRIORITY")

        # 4. Urgent Review (Level 2): Persistent >=3 consecutive anomalies + Critical
        df_urgent = _make_df(
            "M_URGENT",
            [60.0, 60.1, 60.2, 76.0, 81.0, 86.0],
            [2.0, 2.01, 2.02, 2.8, 3.2, 3.7],
            [1450, 1451, 1450, 1450, 1449, 1450],
        )
        out_urgent = _run_pipeline(df_urgent, "M_URGENT")

        # 5. Verify Telemetry First (Level 1): Untrusted / missing channel / zero baseline
        df_verify = _make_df(
            "M_VERIFY",
            [60.0, 60.1, 60.2, 60.0, 60.1, 60.2],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )
        out_verify = _run_pipeline(df_verify, "M_VERIFY")

        expected_tiers = [
            ("M_ROUTINE", out_routine, URGENCY_ROUTINE_MONITORING, 5, True),
            ("M_WATCH", out_watchlist, URGENCY_ELEVATED_WATCHLIST, 4, True),
            ("M_PRIORITY", out_priority, URGENCY_PRIORITY_INSPECTION, 3, True),
            ("M_URGENT", out_urgent, URGENCY_URGENT_REVIEW, 2, True),
            ("M_VERIFY", out_verify, URGENCY_VERIFY_TELEMETRY, 1, False),
        ]

        for motor_id, out, exp_urg, exp_lvl, exp_trusted in expected_tiers:
            with self.subTest(motor_id=motor_id, urgency=exp_urg):
                dec = out["decision"]
                self.assertEqual(dec["motor_id"], motor_id)
                self.assertEqual(dec["urgency"], exp_urg)
                self.assertEqual(dec["urgency_level"], exp_lvl)
                self.assertEqual(dec["is_analysis_trusted"], exp_trusted)

                # Dashboard Decision Card layer
                fake_st = _RecordingStreamlit()
                with patch.object(dash_mod, "st", fake_st):
                    dash_mod.render_maintenance_decision_card(motor_id, dec)
                card_text = fake_st.all_text()
                self.assertEqual(fake_st.errors, [])
                self.assertIn(f"Urgency: {exp_urg} (Level {exp_lvl})", card_text)
                self.assertIn(dec["recommended_action"], card_text)
                expected_trust_label = "Analysis Trust: Trusted" if exp_trusted else "Analysis Trust: UNTRUSTED"
                self.assertIn(expected_trust_label, card_text)
                if exp_urg == URGENCY_VERIFY_TELEMETRY:
                    self.assertTrue(any("Verify Telemetry First" in w for w in fake_st.warnings))

                # PDF Report layer (mock Gemini to verify zero API calls)
                with patch("google.genai.Client") as mock_genai:
                    pdf_bytes = generate_motor_report_pdf(
                        out["analysis"],
                        sensor_metrics=out["metrics"],
                        data_quality=out["quality"],
                        maintenance_decision=dec,
                    )
                    mock_genai.assert_not_called()
                pdf_txt = _extract_pdf_text(pdf_bytes)
                self.assertIn(motor_id, pdf_txt)
                self.assertIn(f"{exp_urg} (Level {exp_lvl}/5)", pdf_txt)
                self.assertIn(dec["recommended_action"], pdf_txt)
                self.assertIn("Trusted" if exp_trusted else "UNTRUSTED", pdf_txt)


class TestDecisionValidatorParity(unittest.TestCase):
    """Group 2: Compare validation rules across Dashboard, PDF, and Gemini validators."""

    @staticmethod
    def _valid_fixture():
        df = _make_df(
            "M_VAL",
            [60.0, 60.2, 60.1, 60.0, 60.2, 60.1],
            [2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )
        return _run_pipeline(df, "M_VAL")["decision"]

    def _run_three_validators(self, dash_mod, payload):
        d_ok = dash_mod._is_valid_decision_payload(payload)
        p_norm, p_err = _validate_and_normalize_decision_for_pdf(payload)
        _, g_err = gemini_validate_decision(payload)
        return d_ok, (p_norm is not None, p_err), (g_err is None, g_err)

    def test_missing_fields_and_invalid_urgency_combinations_rejected_by_all(self):
        dash_mod = _load_dashboard_module()
        base = self._valid_fixture()

        missing_motor = deepcopy(base)
        del missing_motor["motor_id"]

        missing_action = deepcopy(base)
        missing_action["recommended_action"] = "   "

        bad_urg = deepcopy(base)
        bad_urg["urgency"] = "NotARealUrgency"

        mismatch_lvl = deepcopy(base)
        mismatch_lvl["urgency"] = URGENCY_ROUTINE_MONITORING
        mismatch_lvl["urgency_level"] = 2

        bool_lvl = deepcopy(base)
        bool_lvl["urgency_level"] = True

        for name, payload in (
            ("missing_motor", missing_motor),
            ("missing_action", missing_action),
            ("bad_urg", bad_urg),
            ("mismatch_lvl", mismatch_lvl),
            ("bool_lvl", bool_lvl),
        ):
            with self.subTest(case=name):
                d_ok, (p_ok, _), (g_ok, _) = self._run_three_validators(dash_mod, payload)
                self.assertFalse(d_ok)
                self.assertFalse(p_ok)
                self.assertFalse(g_ok)

    def test_document_observed_validator_divergence_on_trust_and_nested_items(self):
        dash_mod = _load_dashboard_module()
        base = self._valid_fixture()

        # Case A: Trusted=True combined with Poor quality category
        poor_trusted = deepcopy(base)
        poor_trusted["is_analysis_trusted"] = True
        poor_trusted["data_quality_category"] = "Poor"

        # Case B: Trusted=True combined with quality score < 60
        low_score_trusted = deepcopy(base)
        low_score_trusted["is_analysis_trusted"] = True
        low_score_trusted["data_quality_score"] = 45.0

        # Case C: Malformed inspection_checklist dict missing priority/check/trigger_reason
        bad_checklist = deepcopy(base)
        bad_checklist["inspection_checklist"] = [{"category": "OnlyCategory"}]

        # Case D: Malformed reasoning item (non-string entry)
        bad_reasoning = deepcopy(base)
        bad_reasoning["reasoning"] = ["Valid entry", 12345]

        for name, payload in (
            ("poor_trusted", poor_trusted),
            ("low_score_trusted", low_score_trusted),
            ("bad_checklist", bad_checklist),
            ("bad_reasoning", bad_reasoning),
        ):
            with self.subTest(case=name):
                d_ok, (p_ok, _), (g_ok, _) = self._run_three_validators(dash_mod, payload)
                # Phase 4F.2: Dashboard, PDF, and Gemini all reject contradictory trust and malformed items
                self.assertFalse(d_ok)
                self.assertFalse(p_ok)
                self.assertFalse(g_ok)

    def test_validator_parity_on_trust_and_nested_element_validation(self):
        # Dashboard validator rejects contradictory Poor/low-score trust and malformed nested elements.
        dash_mod = _load_dashboard_module()
        poor_trusted = deepcopy(self._valid_fixture())
        poor_trusted["is_analysis_trusted"] = True
        poor_trusted["data_quality_category"] = "Poor"
        poor_trusted["data_quality_score"] = 45.0

        d_ok = dash_mod._is_valid_decision_payload(poor_trusted)
        p_norm, _ = _validate_and_normalize_decision_for_pdf(poor_trusted)
        _, g_err = gemini_validate_decision(poor_trusted)
        self.assertEqual(d_ok, p_norm is not None)
        self.assertEqual(d_ok, g_err is None)


class TestMotorIdentityProtection(unittest.TestCase):
    """Group 3: Cross-motor identity mismatch between target motor and supplied decision."""

    @staticmethod
    def _two_motors():
        df1 = _make_df(
            "Motor_01",
            [60.0, 60.1, 60.2, 76.0, 81.0, 86.0],
            [2.0, 2.01, 2.02, 2.8, 3.2, 3.7],
            [1450, 1451, 1450, 1450, 1449, 1450],
        )
        df2 = _make_df(
            "Motor_02",
            [60.0, 60.1, 59.9, 60.2, 60.0, 60.1],
            [2.0, 2.02, 2.0, 2.01, 2.0, 2.01],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )
        return _run_pipeline(df1, "Motor_01"), _run_pipeline(df2, "Motor_02")

    def test_motor_id_mismatch_rejected_by_dashboard_decision_card(self):
        # render_maintenance_decision_card("Motor_02", dec_m1) verifies decision["motor_id"] == selected_motor.
        dash_mod = _load_dashboard_module()
        out1, _ = self._two_motors()
        fake_st = _RecordingStreamlit()
        with patch.object(dash_mod, "st", fake_st):
            dash_mod.render_maintenance_decision_card("Motor_02", out1["decision"])

        self.assertTrue(fake_st.errors)
        self.assertNotIn(out1["decision"]["recommended_action"], fake_st.all_text())

    def test_motor_id_mismatch_rejected_by_motor_pdf(self):
        # generate_motor_report_pdf(analysis_m2, maintenance_decision=dec_m1) rejects mismatched motor_id.
        out1, out2 = self._two_motors()
        with patch("google.genai.Client"):
            pdf_bytes = generate_motor_report_pdf(
                out2["analysis"],
                sensor_metrics=out2["metrics"],
                data_quality=out2["quality"],
                maintenance_decision=out1["decision"],
            )
        txt = _extract_pdf_text(pdf_bytes)
        self.assertIn("Deterministic decision details unavailable", txt)
        self.assertNotIn("Urgent Review (Level 2/5)", txt)


class TestMissingDecisionFailClosed(unittest.TestCase):
    """Group 4: Missing decision (None) behavior across Card, Insights, PDF Sec 1c & Sec 5."""

    def test_missing_decision_card_and_pdf_section_1c_show_unavailable_notice(self):
        dash_mod = _load_dashboard_module()
        df_norm = _make_df(
            "M_NORM",
            [60.0, 60.1, 59.9, 60.2, 60.0, 60.1],
            [2.0, 2.02, 2.0, 2.01, 2.0, 2.01],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )
        out = _run_pipeline(df_norm, "M_NORM")

        fake_st = _RecordingStreamlit()
        with patch.object(dash_mod, "st", fake_st):
            dash_mod.render_maintenance_decision_card("M_NORM", None)
        card_text = fake_st.all_text()
        self.assertTrue(fake_st.errors)
        self.assertIn("unavailable or invalid", card_text)
        self.assertNotIn("Continue routine monitoring", card_text)

        stale_gemini = {
            "source": "gemini",
            "model": "gemini-mock",
            "ai_explanation": "STALE_GEMINI_TEXT",
        }
        with patch("google.genai.Client"):
            pdf_bytes = generate_motor_report_pdf(
                out["analysis"],
                sensor_metrics=out["metrics"],
                explanation_payload=stale_gemini,
                maintenance_decision=None,
            )
        pdf_txt = _extract_pdf_text(pdf_bytes)
        self.assertIn("Deterministic decision details unavailable", pdf_txt)
        self.assertNotIn("STALE_GEMINI_TEXT", pdf_txt)
        self.assertNotIn("Advisory Only", pdf_txt)

    def test_missing_decision_must_not_fall_back_to_routine_action_in_insights_and_pdf(self):
        # Option A: When maintenance_decision=None, AI Insights and PDF fail closed without routine clearance.
        dash_mod = _load_dashboard_module()
        df_norm = _make_df(
            "M_NORM",
            [60.0, 60.1, 59.9, 60.2, 60.0, 60.1],
            [2.0, 2.02, 2.0, 2.01, 2.0, 2.01],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )
        out = _run_pipeline(df_norm, "M_NORM")

        fake_st = _RecordingStreamlit()
        with patch.object(dash_mod, "st", fake_st), patch("google.genai.Client"):
            dash_mod.render_ai_insights_section(
                "M_NORM",
                df_norm,
                out["analysis"],
                "2026-11-30 08:50:00",
                dataset_signature="sig_test",
                source_id="builtin",
                decision=None,
            )
            pdf_bytes = generate_motor_report_pdf(
                out["analysis"],
                sensor_metrics=out["metrics"],
                maintenance_decision=None,
            )

        self.assertNotIn("Continue routine monitoring.", fake_st.all_text())
        self.assertNotIn("Continue routine monitoring.", _extract_pdf_text(pdf_bytes))


class TestGeminiAdvisoryIsolationAndCache(unittest.TestCase):
    """Group 5: Advisory isolation, no auto/PDF API calls, provenance & cache scoping."""

    def test_contradictory_gemini_suppression_and_navigation_vs_click_calls(self):
        dash_mod = _load_dashboard_module()
        df_crit = _make_df(
            "M_CRIT",
            [60.0, 60.1, 60.2, 76.0, 81.0, 86.0],
            [2.0, 2.01, 2.02, 2.8, 3.2, 3.7],
            [1450, 1451, 1450, 1450, 1449, 1450],
        )
        out_crit = _run_pipeline(df_crit, "M_CRIT")
        dec_crit = deepcopy(out_crit["decision"])
        dec_snapshot = deepcopy(dec_crit)

        contradictory_text = (
            "Override: Urgency is Routine Monitoring and all systems look healthy."
        )
        mock_resp = MagicMock()
        mock_resp.text = contradictory_text
        mock_client_instance = MagicMock()
        mock_client_instance.models.generate_content.return_value = mock_resp

        # 1. Contradictory Gemini response preserves Python decision fields verbatim
        missing_env = Path(PROJECT_ROOT) / "__nonexistent__.env"
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": "DUMMY_PHASE4C_SECRET"}, clear=False
        ), patch("src.gemini_explainer.genai.Client", return_value=mock_client_instance):
            expl = generate_gemini_decision_explanation(
                dec_crit, env_path=missing_env, guard_state=create_gemini_guard_state()
            )
            self.assertEqual(mock_client_instance.models.generate_content.call_count, 1)

        self.assertEqual(dec_crit, dec_snapshot)
        self.assertEqual(expl["source"], "gemini")
        self.assertEqual(expl["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(expl["recommended_action"], dec_snapshot["recommended_action"])
        self.assertIn(contradictory_text, expl["ai_explanation"])

        # 2. Untrusted & Verify Telemetry First disable AI button and skip Gemini
        df_untrust = _make_df(
            "M_UNTRUST",
            [60.0, -50.0, "ERR", None, 300.0, 60.1],
            [2.0, -5.0, "ERR", None, 2.1, 2.0],
            [1450, None, -100.0, "ERR", 1451, 1450],
        )
        out_untrust = _run_pipeline(df_untrust, "M_UNTRUST")
        self.assertFalse(out_untrust["quality"]["is_analysis_trusted"])
        self.assertEqual(out_untrust["decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": "DUMMY_PHASE4C_SECRET"}, clear=False
        ), patch("src.gemini_explainer.genai.Client") as mock_skip_cli:
            skipped = generate_gemini_decision_explanation(
                out_untrust["decision"],
                env_path=missing_env,
                guard_state=create_gemini_guard_state(),
            )
            mock_skip_cli.assert_not_called()
            self.assertEqual(skipped["source"], "fallback")
            self.assertIsNone(skipped["ai_explanation"])

            fake_st = _RecordingStreamlit()
            with patch.object(dash_mod, "st", fake_st):
                dash_mod.render_ai_insights_section(
                    "M_UNTRUST",
                    df_untrust,
                    out_untrust["analysis"],
                    "2026-11-30 08:50:00",
                    dataset_signature="sig_untrust",
                    source_id="builtin",
                    decision=out_untrust["decision"],
                )
            self.assertTrue(fake_st.buttons[0]["disabled"])
            self.assertNotIn("Advisory Only", fake_st.all_text())

        # 3. Dashboard navigation triggers 0 Gemini calls; explicit button click triggers 1; PDF triggers 0
        from streamlit.testing.v1 import AppTest

        mock_nav_instance = MagicMock()
        mock_nav_instance.models.generate_content.return_value.text = "Advisory note."
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": "DUMMY_PHASE4C_SECRET"}, clear=False
        ), patch("google.genai.Client", return_value=mock_nav_instance) as mock_nav_cli:
            at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at).close)
            at.run()
            at.sidebar.radio[0].set_value("Motor Analytics").run()
            at.sidebar.radio[0].set_value("Sensor Trends").run()
            at.sidebar.radio[0].set_value("Motor Analytics").run()
            self.assertEqual(mock_nav_cli.call_count, 0)

            ai_btn = next(b for b in at.button if b.key == "ai_btn_builtin_Motor_01")
            ai_btn.click().run()
            self.assertEqual(mock_nav_cli.call_count, 1)

            # PDF generation triggers zero extra Gemini calls
            m1_df = _make_df(
                "Motor_01",
                [60.0, 60.1, 60.2, 60.0, 60.1, 60.2],
                [2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
                [1450, 1451, 1449, 1450, 1451, 1450],
            )
            out_m1 = _run_pipeline(m1_df, "Motor_01")
            generate_motor_report_pdf(
                out_m1["analysis"],
                sensor_metrics=out_m1["metrics"],
                explanation_payload=expl,
                maintenance_decision=out_m1["decision"],
            )
            self.assertEqual(mock_nav_cli.call_count, 1)

    def test_stale_gemini_cache_when_decision_changes_under_same_dataset_signature(self):
        # ai_explanations cache key includes _decision_payload_signature(decision) and verifies provenance.
        dash_mod = _load_dashboard_module()
        df_prio = _make_df(
            "Motor_01",
            [60.0, 60.1, 59.9, 60.2, 60.0, 75.0],
            [2.0, 2.02, 1.99, 2.01, 2.0, 2.03],
            [1450, 1451, 1450, 1449, 1450, 1451],
        )
        out_prio = _run_pipeline(df_prio, "Motor_01")
        dec_prio = out_prio["decision"]
        self.assertEqual(dec_prio["urgency"], URGENCY_PRIORITY_INSPECTION)

        # Pre-existing cached Gemini narrative produced for a DIFFERENT motor/urgency under same sig
        stale_other = {
            "motor_id": "Motor_99",
            "urgency": URGENCY_ROUTINE_MONITORING,
            "source": "gemini",
            "model": "gemini-mock",
            "ai_explanation": "STALE_OTHER_URGENCY_AND_MOTOR_NARRATIVE",
        }
        sig = "builtin::same_sig"
        fake_st = _RecordingStreamlit(
            session_state={"ai_explanations": {f"motor::{sig}::Motor_01": stale_other}}
        )
        with patch.object(dash_mod, "st", fake_st), patch("google.genai.Client"):
            dash_mod.render_ai_insights_section(
                "Motor_01",
                df_prio,
                out_prio["analysis"],
                "2026-11-30 08:50:00",
                dataset_signature=sig,
                source_id="builtin",
                decision=dec_prio,
            )
            pdf_bytes = generate_motor_report_pdf(
                out_prio["analysis"],
                sensor_metrics=out_prio["metrics"],
                explanation_payload=stale_other,
                maintenance_decision=dec_prio,
            )

        self.assertNotIn("STALE_OTHER_URGENCY_AND_MOTOR_NARRATIVE", fake_st.all_text())
        self.assertNotIn("STALE_OTHER_URGENCY_AND_MOTOR_NARRATIVE", _extract_pdf_text(pdf_bytes))


class TestTrustStatePresentation(unittest.TestCase):
    """Group 6: Untrusted telemetry and Poor quality presentation parity."""

    def test_poor_data_quality_conflicting_with_trusted_decision_in_pdf(self):
        df = _make_df(
            "M_Q_CONFLICT",
            [60.0, 60.1, 60.2, 76.0, 81.0, 86.0],
            [2.0, 2.01, 2.02, 2.8, 3.2, 3.7],
            [1450, 1451, 1450, 1450, 1449, 1450],
        )
        out = _run_pipeline(df, "M_Q_CONFLICT")
        trusted_dec = out["decision"]
        poor_q = {
            "quality_score": 35.0,
            "quality_category": "Poor",
            "is_analysis_trusted": False,
            "trust_summary": "Corrupted telemetry channels.",
            "findings": ["Repeated sensor failures."],
        }
        gemini_payload = {
            "source": "gemini",
            "model": "gemini-mock",
            "ai_explanation": "SHOULD_BE_SUPPRESSED",
        }
        with patch("google.genai.Client") as mock_cli:
            pdf_bytes = generate_motor_report_pdf(
                out["analysis"],
                sensor_metrics=out["metrics"],
                explanation_payload=gemini_payload,
                data_quality=poor_q,
                maintenance_decision=trusted_dec,
            )
            mock_cli.assert_not_called()
        txt = _extract_pdf_text(pdf_bytes)
        self.assertIn("UNTRUSTED ANALYSIS WARNING", txt)
        self.assertNotIn("SHOULD_BE_SUPPRESSED", txt)
        self.assertNotIn("Advisory Only", txt)
        # Note: Section 1c still displays the supplied decision's urgency from Python decision dict
        self.assertIn("Urgent Review (Level 2/5)", txt)

    def test_untrusted_decision_with_non_verify_urgency_banner_parity(self):
        # Dashboard renders an explicit untrusted error banner whenever is_analysis_trusted=False.
        dash_mod = _load_dashboard_module()
        df = _make_df(
            "M_UNTRUST_BADGE",
            [60.0, 60.1, 60.2, 60.0, 60.1, 60.2],
            [2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )
        out = _run_pipeline(df, "M_UNTRUST_BADGE")
        dec = deepcopy(out["decision"])
        dec["is_analysis_trusted"] = False
        dec["urgency"] = URGENCY_ROUTINE_MONITORING
        dec["urgency_level"] = URGENCY_LEVEL_ORDER[URGENCY_ROUTINE_MONITORING]

        fake_st = _RecordingStreamlit()
        with patch.object(dash_mod, "st", fake_st):
            dash_mod.render_maintenance_decision_card("M_UNTRUST_BADGE", dec)

        # Desired parity with PDF Sec 1c (L700-708): visible warning/error whenever is_analysis_trusted=False
        self.assertTrue(fake_st.warnings or fake_st.errors)


class TestFleetLevelConsistency(unittest.TestCase):
    """Group 7: Document motor-level decision vs Fleet Overview / Priority Queue / Fleet PDF."""

    def test_fair_quality_zero_anomalies_and_persistent_warning_fleet_comparison(self):
        # Scenario 1: Fair quality (~80.0 due to 1 implausible reading? No, keep gaps so motor_analysis normal:
        # 4 timestamp gaps -> -20.0 -> 80.0 Fair, 0 anomalies)
        ts_gaps = [
            "2026-11-30 08:00:00",
            "2026-11-30 08:50:00",  # gap 1
            "2026-11-30 09:40:00",  # gap 2
            "2026-11-30 10:30:00",  # gap 3
            "2026-11-30 11:20:00",  # gap 4
            "2026-11-30 11:30:00",
        ]
        df_fair = pd.DataFrame(
            {
                "timestamp": ts_gaps,
                "motor_id": ["M_FAIR_CLEAN"] * 6,
                "temperature": [60.0, 60.1, 60.0, 60.2, 60.1, 60.0],
                "vibration": [2.0, 2.02, 2.0, 2.01, 2.0, 2.02],
                "rpm": [1450, 1451, 1449, 1450, 1451, 1450],
            }
        )

        # Scenario 2: Warning status + Persistent Warning (>=3 consecutive anomalies)
        # on 1 sensor (temperature), 1 worsening sensor (< 2), and 3 historical anomalies (< 5).
        df_warn_pers = _make_df(
            "M_WARN_PERS",
            [60.0, 60.1, 60.0, 76.0, 80.0, 84.0],
            [2.0, 2.02, 2.01, 2.0, 2.02, 2.01],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )

        fleet_df = pd.concat([df_fair, df_warn_pers], ignore_index=True)
        fleet_q = assess_fleet_data_quality(fleet_df)
        out_fair = _run_pipeline(fleet_df, "M_FAIR_CLEAN")
        out_warn = _run_pipeline(fleet_df, "M_WARN_PERS")

        # Motor-level deterministic decisions
        self.assertEqual(out_fair["quality"]["quality_category"], "Fair")
        self.assertEqual(out_fair["quality"]["quality_score"], 80.0)
        self.assertEqual(out_fair["decision"]["urgency"], URGENCY_ELEVATED_WATCHLIST)

        self.assertEqual(out_warn["analysis"]["overall_status"], "Warning")
        self.assertEqual(out_warn["decision"]["persistence_status"], "Persistent Warning")
        self.assertEqual(out_warn["history"]["total_anomalies"], 3)
        self.assertEqual(out_warn["decision"]["urgency"], URGENCY_URGENT_REVIEW)

        # Fleet Priority Queue & Fleet PDF behavior (intentionally coarse legacy triage)
        queue = rank_fleet_priorities(fleet_df, fleet_quality=fleet_q)
        by_id = {item["motor_id"]: item for item in queue}
        self.assertEqual(by_id["M_FAIR_CLEAN"]["priority_category"], "Routine Monitoring")
        self.assertEqual(by_id["M_WARN_PERS"]["priority_category"], "Medium Priority")

        fleet_data = build_fleet_report_data(
            fleet_df,
            motor_analyses={
                "M_FAIR_CLEAN": out_fair["analysis"],
                "M_WARN_PERS": out_warn["analysis"],
            },
            priority_queue=queue,
            fleet_quality=fleet_q,
        )
        with patch("google.genai.Client"):
            fleet_pdf = generate_fleet_report_pdf(fleet_data)
        fleet_txt = _extract_pdf_text(fleet_pdf)
        self.assertIn("M_FAIR_CLEAN", fleet_txt)
        self.assertIn("Routine Monitoring", fleet_txt)
        self.assertIn("M_WARN_PERS", fleet_txt)
        self.assertIn("Medium Priority", fleet_txt)


class TestCrossLayerCacheInvalidation(unittest.TestCase):
    """Group 8: Dataset replacement, decision-signature PDF cache, and in-place mutation."""

    def test_dataset_replacement_and_decision_change_invalidate_caches(self):
        dash_mod = _load_dashboard_module()
        import streamlit as st
        import src.report_generator as rg

        csv_dirty = (
            "timestamp,motor_id,temperature,vibration,rpm\n"
            "2026-11-30 08:00:00,U_CACHE,60.0,2.0,1450\n"
            "2026-11-30 08:10:00,U_CACHE,-50.0,-5.0,1451\n"
            "2026-11-30 08:20:00,U_CACHE,ERR_T1,ERR_V1,ERR_R1\n"
            "2026-11-30 08:30:00,U_CACHE,ERR_T2,ERR_V2,ERR_R2\n"
            "2026-11-30 08:40:00,U_CACHE,60.1,2.0,1450\n"
        ).encode("utf-8")
        val = validate_and_load_uploaded_csv(csv_dirty, "cache_test.csv")
        raw_df = val["raw_df"]
        findings = build_audit_findings_table(raw_df, val["fleet_quality"])
        sugs = generate_correction_suggestions(raw_df, val["fleet_quality"], findings)
        approvals = {
            s["suggestion_id"]: {
                "approved": True,
                "approved_value": {"temperature": "60.1", "vibration": "2.05", "rpm": "1450"}[
                    s["column"]
                ],
            }
            for s in sugs
            if s["column"] in ("temperature", "vibration", "rpm")
        }
        applied = apply_approved_corrections(raw_df, sugs, approvals)
        ws = {
            "fingerprint": "fp_cache_test",
            "is_valid": True,
            "validation": val,
            "error": None,
            "metadata": val["metadata"],
            "raw_df": raw_df,
            "initial_fleet_quality": val["fleet_quality"],
            "initial_findings": findings,
            "initial_suggestions": sugs,
            "current_findings": findings,
            "current_suggestions": sugs,
            "reviewed_df": applied["reviewed_df"],
            "reviewed_fleet_quality": applied["reviewed_fleet_quality"],
            "audit_trail": applied["audit_trail"],
        }

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "google.genai.Client"
        ) as mock_cli, patch.object(
            dash_mod,
            "generate_motor_report_pdf",
            wraps=rg.generate_motor_report_pdf,
        ) as spy_pdf:
            st.cache_data.clear()
            st.session_state["_active_bundle_cache"] = {}
            tmp_csv = Path(tmpdir) / "builtin.csv"
            tmp_csv.write_text(
                "timestamp,motor_id,temperature,vibration,rpm\n"
                "2026-11-30 08:00:00,U_CACHE,60.0,2.0,1450\n"
                "2026-11-30 08:10:00,U_CACHE,60.1,2.0,1451\n"
                "2026-11-30 08:20:00,U_CACHE,60.2,2.1,1450\n",
                encoding="utf-8",
            )
            b_raw = dash_mod.resolve_active_dataset_bundle(
                "Uploaded Raw Dataset", data_path=tmp_csv, workspace=ws
            )
            b_rev = dash_mod.resolve_active_dataset_bundle(
                "User-Reviewed Dataset", data_path=tmp_csv, workspace=ws
            )
            self.assertNotEqual(b_raw["dataset_signature"], b_rev["dataset_signature"])

            # Builtin replacement invalidates bundle cache cleanly
            b1 = dash_mod.resolve_active_dataset_bundle(
                "Built-in Sample Dataset", data_path=tmp_csv, workspace=ws
            )
            time.sleep(0.05)
            tmp_csv.write_text(
                "timestamp,motor_id,temperature,vibration,rpm\n"
                "2026-11-30 08:00:00,U_CACHE,60.0,2.0,1450\n"
                "2026-11-30 08:10:00,U_CACHE,60.1,2.0,1451\n"
                "2026-11-30 08:20:00,U_CACHE,85.0,2.1,1450\n"
                "2026-11-30 08:30:00,U_CACHE,88.0,2.1,1450\n",
                encoding="utf-8",
            )
            b2 = dash_mod.resolve_active_dataset_bundle(
                "Built-in Sample Dataset", data_path=tmp_csv, workspace=ws
            )
            self.assertNotEqual(b1["dataset_signature"], b2["dataset_signature"])

            # PDF cache invalidates when decision changes under the same dataset_signature
            out_a = _run_pipeline(b1["analytics_df"], "U_CACHE")
            dec_a = out_a["decision"]
            dec_b = deepcopy(dec_a)
            dec_b["urgency"] = URGENCY_PRIORITY_INSPECTION
            dec_b["urgency_level"] = URGENCY_LEVEL_ORDER[URGENCY_PRIORITY_INSPECTION]

            dl_a = dash_mod.build_motor_pdf_download_fn(
                "U_CACHE",
                out_a["analysis"],
                out_a["metrics"],
                None,
                None,
                b1["dataset_label"],
                b1["dataset_signature"],
                maintenance_decision=dec_a,
            )
            dl_b = dash_mod.build_motor_pdf_download_fn(
                "U_CACHE",
                out_a["analysis"],
                out_a["metrics"],
                None,
                None,
                b1["dataset_label"],
                b1["dataset_signature"],
                maintenance_decision=dec_b,
            )
            bytes_a1 = dl_a()
            bytes_a2 = dl_a()
            bytes_b = dl_b()
            self.assertEqual(bytes_a1, bytes_a2)
            self.assertEqual(spy_pdf.call_count, 2)
            self.assertIn("Priority Inspection (Level 3/5)", _extract_pdf_text(bytes_b))
            mock_cli.assert_not_called()

    def test_in_place_dataframe_mutation_causes_stale_bundle_cache(self):
        # _build_bundle_cache_key() includes content signature so in-place mutations invalidate cache.
        dash_mod = _load_dashboard_module()
        import streamlit as st

        csv_ok = (
            "timestamp,motor_id,temperature,vibration,rpm\n"
            "2026-11-30 08:00:00,U_MUT,60.0,2.0,1450\n"
            "2026-11-30 08:10:00,U_MUT,60.1,2.1,1451\n"
            "2026-11-30 08:20:00,U_MUT,60.2,2.0,1449\n"
            "2026-11-30 08:30:00,U_MUT,60.1,2.1,1450\n"
        ).encode("utf-8")
        val = validate_and_load_uploaded_csv(csv_ok, "mutate.csv")
        ws = {
            "fingerprint": "fp_inplace",
            "is_valid": True,
            "validation": val,
            "error": None,
            "metadata": val["metadata"],
            "raw_df": val["raw_df"],
            "initial_fleet_quality": None,
            "reviewed_df": None,
            "audit_trail": [],
        }

        st.session_state["_active_bundle_cache"] = {}
        b_before = dash_mod.resolve_active_dataset_bundle("Uploaded Raw Dataset", workspace=ws)
        ws["raw_df"].loc[3, "temperature"] = "89.0"
        b_after = dash_mod.resolve_active_dataset_bundle("Uploaded Raw Dataset", workspace=ws)
        self.assertNotEqual(b_before["dataset_signature"], b_after["dataset_signature"])


class TestPhase4F2ReviewHardening(unittest.TestCase):
    """Regression tests for F-01 (type-aware DF signature), F-02 (strict Gemini provenance), F-03 (threshold hardening)."""

    def test_f01_type_aware_dataframe_signature_distinguishes_collisions(self):
        dash_mod = _load_dashboard_module()

        # 1. NaN / NaT vs empty string
        df_nan = pd.DataFrame({"a": [float("nan")], "ts": [pd.NaT]})
        df_empty_str = pd.DataFrame({"a": [""], "ts": [""]})
        self.assertNotEqual(
            dash_mod._compute_dataframe_signature(df_nan),
            dash_mod._compute_dataframe_signature(df_empty_str),
        )

        # 2. Integer 1 vs string "1" vs bool True
        df_int = pd.DataFrame({"v": pd.Series([1], dtype="object")})
        df_str = pd.DataFrame({"v": pd.Series(["1"], dtype="object")})
        df_bool = pd.DataFrame({"v": pd.Series([True], dtype="object")})
        sig_int = dash_mod._compute_dataframe_signature(df_int)
        sig_str = dash_mod._compute_dataframe_signature(df_str)
        sig_bool = dash_mod._compute_dataframe_signature(df_bool)
        self.assertEqual(len({sig_int, sig_str, sig_bool}), 3)

        # 3. Empty DataFrames with different columns or dtypes
        df_e1 = pd.DataFrame({"a": pd.Series([], dtype="float64")})
        df_e2 = pd.DataFrame({"a": pd.Series([], dtype="object")})
        df_e3 = pd.DataFrame({"b": pd.Series([], dtype="float64")})
        self.assertEqual(
            len(
                {
                    dash_mod._compute_dataframe_signature(df_e1),
                    dash_mod._compute_dataframe_signature(df_e2),
                    dash_mod._compute_dataframe_signature(df_e3),
                }
            ),
            3,
        )

    def test_f02_strict_gemini_provenance_in_dashboard_and_pdf(self):
        dash_mod = _load_dashboard_module()
        df = _make_df(
            "Motor_01",
            [60.0, 60.1, 60.2, 60.0, 60.1, 60.2],
            [2.0, 2.1, 2.0, 2.1, 2.0, 2.1],
            [1450, 1451, 1449, 1450, 1451, 1450],
        )
        out = _run_pipeline(df, "Motor_01")
        dec = out["decision"]
        dec_sig = dash_mod._decision_payload_signature(dec)
        sig = "sig_prov"
        cache_key = f"motor::{sig}::Motor_01::{dec_sig}"

        bad_cases = [
            ("missing_motor", {"source": "gemini", "urgency": dec["urgency"], "ai_explanation": "BAD_MISSING_MOTOR"}),
            ("missing_urgency", {"source": "gemini", "motor_id": "Motor_01", "ai_explanation": "BAD_MISSING_URGENCY"}),
            ("malformed_motor", {"source": "gemini", "motor_id": 123, "urgency": dec["urgency"], "ai_explanation": "BAD_MAL_MOTOR"}),
            ("mismatch_motor", {"source": "gemini", "motor_id": "Motor_99", "urgency": dec["urgency"], "ai_explanation": "BAD_MISMATCH_MOTOR"}),
            ("mismatch_urgency", {"source": "gemini", "motor_id": "Motor_01", "urgency": URGENCY_URGENT_REVIEW, "ai_explanation": "BAD_MISMATCH_URGENCY"}),
        ]
        for label, bad_payload in bad_cases:
            with self.subTest(case=label):
                fake_st = _RecordingStreamlit(session_state={"ai_explanations": {cache_key: bad_payload}})
                with patch.object(dash_mod, "st", fake_st), patch("google.genai.Client"):
                    dash_mod.render_ai_insights_section(
                        "Motor_01",
                        df,
                        out["analysis"],
                        "2026-11-30 08:50:00",
                        dataset_signature=sig,
                        source_id="builtin",
                        decision=dec,
                    )
                    pdf_bytes = generate_motor_report_pdf(
                        out["analysis"],
                        sensor_metrics=out["metrics"],
                        explanation_payload=bad_payload,
                        maintenance_decision=dec,
                    )
                self.assertNotIn(bad_payload["ai_explanation"], fake_st.all_text())
                self.assertNotIn(bad_payload["ai_explanation"], _extract_pdf_text(pdf_bytes))

        # Valid provenance renders cleanly in both Dashboard and PDF
        good_payload = {
            "source": "gemini",
            "motor_id": "Motor_01",
            "urgency": dec["urgency"],
            "model": "gemini-mock",
            "ai_explanation": "VALID_GEMINI_PROVENANCE_TEXT",
        }
        fake_st_ok = _RecordingStreamlit(session_state={"ai_explanations": {cache_key: good_payload}})
        with patch.object(dash_mod, "st", fake_st_ok), patch("google.genai.Client"):
            dash_mod.render_ai_insights_section(
                "Motor_01",
                df,
                out["analysis"],
                "2026-11-30 08:50:00",
                dataset_signature=sig,
                source_id="builtin",
                decision=dec,
            )
            pdf_ok = generate_motor_report_pdf(
                out["analysis"],
                sensor_metrics=out["metrics"],
                explanation_payload=good_payload,
                maintenance_decision=dec,
            )
        self.assertIn("VALID_GEMINI_PROVENANCE_TEXT", fake_st_ok.all_text())
        self.assertIn("VALID_GEMINI_PROVENANCE_TEXT", _extract_pdf_text(pdf_ok))

    def test_f03_validate_decision_payload_rejects_invalid_fair_min_threshold(self):
        from src.maintenance_decision import validate_decision_payload

        valid_dec = TestDecisionValidatorParity._valid_fixture()
        for bad_thresh in (
            float("nan"),
            float("inf"),
            float("-inf"),
            10**10000,
            -0.1,
            100.1,
            "60",
            True,
            False,
            None,
        ):
            with self.subTest(fair_min_threshold=bad_thresh):
                ok, err = validate_decision_payload(valid_dec, fair_min_threshold=bad_thresh)
                self.assertFalse(ok)
                self.assertIn("fair_min_threshold", err)


class TestPhase4F4RecoveryMetadataAndCrossLayerParity(unittest.TestCase):
    """F-15, F-16, F-17, F-18: Canonical recovery validation & cross-layer parity."""

    @staticmethod
    def _valid_recovery():
        return {
            "required_clean_streak": 12,
            "consecutive_clean_observations": 12,
            "max_clean_streak_observed": 12,
            "recovery_achieved": True,
            "latest_observation_valid": True,
            "current_freshness_valid": True,
            "historical_penalties_released": True,
            "last_reset_reason": "timestamp_gap",
            "recovery_required_for_trust": True,
            "recovery_required_for_penalty_release": True,
            "provisional_trailing_flatline_active": False,
        }

    def test_f16_validate_recovery_metadata_fail_closed_cases(self):
        from src.maintenance_decision import (
            URGENCY_VERIFY_TELEMETRY,
            build_maintenance_decision,
            validate_recovery_metadata,
        )

        valid_rec = self._valid_recovery()
        self.assertEqual(validate_recovery_metadata(valid_rec), (True, None))

        bad_cases = [
            ("missing_dict", None),
            ("non_dict", ["not", "a", "dict"]),
            ("missing_field", {k: v for k, v in valid_rec.items() if k != "latest_observation_valid"}),
            ("bool_as_str", {**valid_rec, "recovery_achieved": "True"}),
            ("negative_consec", {**valid_rec, "consecutive_clean_observations": -1, "recovery_achieved": False, "historical_penalties_released": False}),
            ("zero_required", {**valid_rec, "required_clean_streak": 0}),
            ("consec_gt_max", {**valid_rec, "consecutive_clean_observations": 13, "max_clean_streak_observed": 12}),
            ("achieved_lt_req", {**valid_rec, "consecutive_clean_observations": 11}),
            ("achieved_latest_invalid", {**valid_rec, "latest_observation_valid": False}),
            ("released_without_achieved", {**valid_rec, "recovery_achieved": False, "historical_penalties_released": True}),
            ("invalid_reset_reason", {**valid_rec, "last_reset_reason": "unknown_reason"}),
            ("provisional_while_achieved", {**valid_rec, "provisional_trailing_flatline_active": True}),
            ("released_without_eligible", {**valid_rec, "recovery_required_for_penalty_release": False, "historical_penalties_released": True}),
        ]

        base_analysis = {
            "motor_id": "M_F16",
            "overall_status": "Normal",
            "reading_count": 20,
            "sensor_results": {"temperature": "Normal Behaviour", "vibration": "Normal Behaviour", "rpm": "Normal Behaviour"},
        }
        for label, bad_rec in bad_cases:
            with self.subTest(case=label):
                ok, _ = validate_recovery_metadata(bad_rec)
                self.assertFalse(ok)
                dec = build_maintenance_decision(
                    base_analysis,
                    history={"motor_id": "M_F16", "reading_count": 20, "total_anomalies": 0},
                    persistence={"overall_persistence_status": "No Persistent Warning", "sensor_persistence": {}},
                    data_quality={
                        "quality_score": 95.0,
                        "quality_category": "Good",
                        "is_analysis_trusted": True,
                        "issue_counts": {"implausible_readings": 1, "freshness_stale": 0},
                        "recovery": bad_rec,
                    },
                )
                self.assertFalse(dec["is_analysis_trusted"])
                self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_f17_full_quality_report_missing_recovery_fails_closed_vs_legacy_wrapper(self):
        from src.maintenance_decision import (
            URGENCY_ROUTINE_MONITORING,
            URGENCY_VERIFY_TELEMETRY,
            build_maintenance_decision,
            build_maintenance_decision_legacy_compat,
        )

        analysis = {
            "motor_id": "M_F17",
            "overall_status": "Normal",
            "reading_count": 20,
            "sensor_results": {"temperature": "Normal Behaviour", "vibration": "Normal Behaviour", "rpm": "Normal Behaviour"},
        }
        hist = {"motor_id": "M_F17", "reading_count": 20, "total_anomalies": 0}
        pers = {"overall_persistence_status": "No Persistent Warning", "sensor_persistence": {}}
        full_dq_missing_rec = {
            "quality_score": 95.0,
            "quality_category": "Good",
            "is_analysis_trusted": True,
            "issue_counts": {"implausible_readings": 0, "freshness_stale": 0},
        }

        dec_prod = build_maintenance_decision(analysis, history=hist, persistence=pers, data_quality=full_dq_missing_rec)
        self.assertFalse(dec_prod["is_analysis_trusted"])
        self.assertEqual(dec_prod["urgency"], URGENCY_VERIFY_TELEMETRY)

        partial_dq = {"quality_score": 95.0, "quality_category": "Good", "is_analysis_trusted": True}
        dec_prod_partial = build_maintenance_decision(analysis, history=hist, persistence=pers, data_quality=partial_dq)
        self.assertFalse(dec_prod_partial["is_analysis_trusted"])
        self.assertEqual(dec_prod_partial["urgency"], URGENCY_VERIFY_TELEMETRY)

        dec_legacy = build_maintenance_decision_legacy_compat(
            analysis, history=hist, persistence=pers, data_quality=partial_dq
        )
        self.assertTrue(dec_legacy["is_analysis_trusted"])
        self.assertEqual(dec_legacy["urgency"], URGENCY_ROUTINE_MONITORING)


if __name__ == "__main__":
    unittest.main()
