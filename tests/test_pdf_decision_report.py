"""Unit & cache tests for V1.3 Phase 3B deterministic decision integration into Motor PDF."""

from copy import deepcopy
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_sensor_data
from src.data_quality import assess_fleet_data_quality
from src.gemini_explainer import summarize_motor_metrics
from src.historical_monitoring import (
    analyze_motor_history,
    analyze_motor_persistence,
    analyze_motor_trend_dynamics,
)
from src.maintenance_decision import (
    DECISION_DISCLAIMER,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
    build_maintenance_decision_legacy_compat,
)
from src.maintenance_priority import assess_motor_priority
from src.motor_analysis import analyze_motor_with_quality
from src.report_generator import _safe_text, generate_motor_report_pdf


def _extract_pdf_text(pdf_bytes):
    """Extract literal text runs from an uncompressed ReportLab PDF stream."""
    chunks = re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", pdf_bytes)
    text_parts = []
    for raw in chunks:
        decoded = (
            raw.replace(rb"\\", b"\\")
            .replace(rb"\(", b"(")
            .replace(rb"\)", b")")
            .decode("latin-1", errors="replace")
        )
        text_parts.append(decoded)
    return " ".join(text_parts)


def _build_motor_artifacts(motor_id="Motor_02"):
    df = load_sensor_data(PROJECT_ROOT / "data" / "motor_sensor_data.csv")
    fq = assess_fleet_data_quality(df)
    mq = fq.get("motor_quality", {}).get(motor_id)
    sub = df[df["motor_id"] == motor_id].sort_values("timestamp")
    analysis = analyze_motor_with_quality(sub, motor_id=motor_id)
    if isinstance(mq, dict):
        analysis["data_quality"] = mq
        analysis["quality_score"] = mq.get("quality_score")
        analysis["quality_category"] = mq.get("quality_category")
        analysis["is_analysis_trusted"] = bool(mq.get("is_analysis_trusted", True))
    hist = analyze_motor_history(df, motor_id)
    dyn = analyze_motor_trend_dynamics(df, motor_id)
    pers = analyze_motor_persistence(df, motor_id, history=hist)
    metrics = summarize_motor_metrics(sub)
    prio = assess_motor_priority(analysis, hist, motor_quality=mq)
    decision = build_maintenance_decision(
        analysis, hist, dyn, pers, sensor_metrics=metrics, priority_info=prio
    )
    return analysis, metrics, decision


class TestPDFDecisionReport(unittest.TestCase):
    """Comprehensive tests for V1.3 Phase 3B Motor PDF deterministic decision integration."""

    def test_complete_deterministic_decision_urgency_and_action_rendering(self):
        analysis, metrics, decision = _build_motor_artifacts("Motor_02")
        self.assertEqual(decision["urgency"], URGENCY_URGENT_REVIEW)

        with patch("google.genai.Client") as mock_client:
            pdf_bytes = generate_motor_report_pdf(
                analysis,
                sensor_metrics=metrics,
                maintenance_decision=decision,
            )
            mock_client.assert_not_called()

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        txt = _extract_pdf_text(pdf_bytes)
        self.assertIn("Deterministic Maintenance Decision", txt)
        self.assertIn("Urgent Review (Level 2/5)", txt)
        self.assertIn("Critical", txt)
        self.assertIn("Persistent Warning (temperature, vibration)", txt)
        self.assertIn(decision["recommended_action"], txt)
        self.assertIn(decision["deterministic_summary"][:60], txt)
        self.assertIn("simulated demonstration data", txt)
        # Checklist item rendered
        self.assertIn(decision["inspection_checklist"][0]["category"], txt)

    def test_persistence_escalation_overrides_legacy_baseline_recommendation(self):
        # Latest motor_analysis is Normal (legacy baseline recommends routine monitoring),
        # while historical persistence escalates build_maintenance_decision to Priority Inspection.
        analysis = {
            "motor_name": "Motor_ESC",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
            "quality_score": 95.0,
            "quality_category": "Good",
        }
        decision = build_maintenance_decision_legacy_compat(
            analysis,
            history={
                "motor_id": "Motor_ESC",
                "reading_count": 10,
                "total_anomalies": 3,
                "anomaly_counts_by_sensor": {"temperature": 0, "vibration": 3, "rpm": 0},
                "sensor_trends": {"vibration": {"direction": "Stable"}},
            },
            persistence={
                "motor_id": "Motor_ESC",
                "reading_count": 10,
                "required_count": 3,
                "has_persistent_warning": True,
                "overall_persistence_status": "Persistent Warning",
                "persistent_sensors": ["vibration"],
                "sensor_persistence": {
                    "vibration": {
                        "is_persistent": True,
                        "current_consecutive_anomalies": 0,
                        "max_consecutive_anomalies": 3,
                        "required_count": 3,
                    }
                },
            },
        )
        self.assertEqual(decision["urgency"], URGENCY_PRIORITY_INSPECTION)

        with patch("google.genai.Client") as mock_client:
            pdf_bytes = generate_motor_report_pdf(analysis, maintenance_decision=decision)
            mock_client.assert_not_called()

        txt = _extract_pdf_text(pdf_bytes)
        self.assertIn("Priority Inspection (Level 3/5)", txt)
        self.assertIn(decision["recommended_action"], txt)
        self.assertIn("Conflicting Evidence / Uncertainty:", txt)
        # Legacy "Continue routine scheduled monitoring" must NOT compete with escalated decision action
        self.assertNotIn("Continue routine scheduled monitoring", txt)

    def test_verify_telemetry_first_and_untrusted_decision_rendering(self):
        untrusted_analysis = {
            "motor_name": "Motor_BadQual",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": False,
            "quality_score": 32.0,
            "quality_category": "Poor",
        }
        untrusted_decision = build_maintenance_decision(
            untrusted_analysis,
            history={"motor_id": "Motor_BadQual", "reading_count": 8},
        )
        self.assertEqual(untrusted_decision["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertFalse(untrusted_decision["is_analysis_trusted"])

        with patch("google.genai.Client") as mock_client:
            pdf_bytes = generate_motor_report_pdf(
                untrusted_analysis,
                maintenance_decision=untrusted_decision,
            )
            mock_client.assert_not_called()

        txt = _extract_pdf_text(pdf_bytes)
        self.assertIn("Verify Telemetry First (Level 1/5)", txt)
        self.assertIn("VERIFY TELEMETRY FIRST:", txt)
        self.assertIn("UNTRUSTED", txt)
        self.assertIn(untrusted_decision["recommended_action"], txt)
        self.assertNotIn("Continue routine scheduled monitoring", txt)

    def test_missing_and_invalid_decisions_fail_closed_and_preserve_legacy_callers(self):
        analysis, _, valid_decision = _build_motor_artifacts("Motor_01")

        # 1. Missing decision (legacy 1-arg caller)
        with patch("google.genai.Client") as mock_client:
            legacy_pdf = generate_motor_report_pdf(analysis)
            mock_client.assert_not_called()
        legacy_txt = _extract_pdf_text(legacy_pdf)
        self.assertIn("Deterministic decision details unavailable", legacy_txt)
        self.assertIn("no authoritative maintenance decision or maintenance clearance is being asserted", legacy_txt)
        self.assertIn("Authoritative decision object was not supplied by caller", legacy_txt)
        self.assertIn("Authoritative deterministic maintenance decision is unavailable or failed validation", legacy_txt)
        self.assertNotIn("Continue routine monitoring.", legacy_txt)
        self.assertNotIn("Legacy single-point telemetry guidance", legacy_txt)

        # 2. Malformed / contradictory supplied decisions must fail closed without Normal clearance
        bad_bool_lvl = deepcopy(valid_decision)
        bad_bool_lvl["urgency_level"] = True

        wrong_lvl = deepcopy(valid_decision)
        wrong_lvl["urgency"] = URGENCY_URGENT_REVIEW
        wrong_lvl["urgency_level"] = 5

        bad_urg = deepcopy(valid_decision)
        bad_urg["urgency"] = "Ignore Alarms"

        bad_trust_type = deepcopy(valid_decision)
        bad_trust_type["is_analysis_trusted"] = "True"

        contra_trust = deepcopy(valid_decision)
        contra_trust["is_analysis_trusted"] = True
        contra_trust["data_quality_category"] = "Poor"
        contra_trust["data_quality_score"] = 25.0

        bad_evidence_type = deepcopy(valid_decision)
        bad_evidence_type["evidence"] = "not-a-list"

        bad_chk_dict = deepcopy(valid_decision)
        bad_chk_dict["inspection_checklist"] = [{"category": "OnlyCategory"}]

        missing_req = deepcopy(valid_decision)
        missing_req.pop("reasoning")

        for idx, malformed in enumerate(
            [
                {},
                "not-a-dict",
                bad_bool_lvl,
                wrong_lvl,
                bad_urg,
                bad_trust_type,
                contra_trust,
                bad_evidence_type,
                bad_chk_dict,
                missing_req,
            ]
        ):
            with self.subTest(case=idx), patch("google.genai.Client") as mock_client:
                pdf_bytes = generate_motor_report_pdf(analysis, maintenance_decision=malformed)
                mock_client.assert_not_called()
            txt = _extract_pdf_text(pdf_bytes)
            self.assertIn("Deterministic decision details unavailable", txt)
            self.assertIn("no authoritative maintenance decision or maintenance clearance is being asserted", txt)
            self.assertNotIn("Routine Monitoring", txt)
            self.assertNotIn("Continue routine scheduled monitoring", txt)

    def test_empty_evidence_and_empty_checklist_render_safely(self):
        analysis, _, valid_decision = _build_motor_artifacts("Motor_03")
        dec = deepcopy(valid_decision)
        dec["evidence"] = []
        dec["inspection_checklist"] = []

        pdf_bytes = generate_motor_report_pdf(analysis, maintenance_decision=dec)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        txt = _extract_pdf_text(pdf_bytes)
        self.assertIn("Priority Inspection (Level 3/5)", txt)
        self.assertIn("No supporting evidence items supplied.", txt)
        self.assertIn("No inspection checklist steps supplied.", txt)

    def test_xml_control_chars_whitespace_nan_and_infinity_handling(self):
        # _safe_text directly
        self.assertEqual(_safe_text("hello\x00\x07\x1b<world>&1"), "hello&lt;world&gt;&amp;1")
        self.assertEqual(_safe_text("   \t\x00  ", default="Fallback"), "Fallback")
        self.assertEqual(_safe_text(float("nan"), default="N/A"), "N/A")
        self.assertEqual(_safe_text(float("inf"), default="N/A"), "N/A")
        self.assertEqual(_safe_text(float("-inf"), default="N/A"), "N/A")

        analysis, metrics, valid_decision = _build_motor_artifacts("Motor_02")
        dirty_decision = deepcopy(valid_decision)
        dirty_decision["deterministic_summary"] = "Check\x00 & verify\x07 <sensor> drift\x1b cleanly."
        dirty_decision["evidence"] = ["Obs\x00: vibration\x0b high & rising <warning>."]

        dirty_metrics = deepcopy(metrics)
        dirty_metrics["temperature"]["latest"] = float("inf")
        dirty_metrics["vibration"]["pct_deviation"] = float("nan")
        dirty_stats = {"avg_temperature": float("nan"), "max_temperature": float("inf")}

        pdf_bytes = generate_motor_report_pdf(
            analysis,
            sensor_metrics=dirty_metrics,
            motor_stats=dirty_stats,
            maintenance_decision=dirty_decision,
        )
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        txt = _extract_pdf_text(pdf_bytes)
        self.assertIn("Check & verify", txt)
        self.assertIn("drift cleanly.", txt)
        self.assertIn("Temperature N/A", txt)
        self.assertIn("3.23 mm/s N/A N/A", txt)
        self.assertIsNone(re.search(r"\binf\b", txt.lower()))
        self.assertIsNone(re.search(r"\bnan\b", txt.lower()))

        # Non-finite data_quality_score inside maintenance_decision fails closed cleanly
        nan_score_dec = deepcopy(valid_decision)
        nan_score_dec["data_quality_score"] = float("nan")
        inf_score_dec = deepcopy(valid_decision)
        inf_score_dec["data_quality_score"] = float("inf")
        for bad_score_dec in (nan_score_dec, inf_score_dec):
            bad_pdf = generate_motor_report_pdf(analysis, maintenance_decision=bad_score_dec)
            self.assertIn("Deterministic decision details unavailable", _extract_pdf_text(bad_pdf))

    def test_dashboard_decision_cache_signature_invalidation_and_lazy_builds(self):
        import importlib
        import streamlit as st
        import src.report_generator as rg
        import dashboard as dash_mod

        st.cache_data.clear()
        analysis_1, metrics_1, decision_1 = _build_motor_artifacts("Motor_01")
        analysis_2, metrics_2, decision_2 = _build_motor_artifacts("Motor_02")

        # Decision payload signature reacts to any field mutation and handles non-finite safely
        sig_1 = dash_mod._decision_payload_signature(decision_1)
        sig_1_again = dash_mod._decision_payload_signature(deepcopy(decision_1))
        self.assertEqual(sig_1, sig_1_again)

        changed_dec = deepcopy(decision_1)
        changed_dec["urgency"] = URGENCY_PRIORITY_INSPECTION
        changed_dec["urgency_level"] = 3
        self.assertNotEqual(sig_1, dash_mod._decision_payload_signature(changed_dec))

        changed_chk = deepcopy(decision_1)
        changed_chk["inspection_checklist"] = []
        self.assertNotEqual(sig_1, dash_mod._decision_payload_signature(changed_chk))
        self.assertEqual(dash_mod._decision_payload_signature(None), "none")
        self.assertTrue(
            dash_mod._decision_payload_signature({"data_quality_score": float("nan")}).startswith(
                "unknown:"
            )
        )

        with patch("google.genai.Client") as mock_genai, patch(
            "src.report_generator.generate_motor_report_pdf",
            wraps=rg.generate_motor_report_pdf,
        ) as spy_pdf:
            dash_mod = importlib.reload(dash_mod)
            st.cache_data.clear()

            dl_m1 = dash_mod.build_motor_pdf_download_fn(
                "Motor_01",
                analysis_1,
                metrics_1,
                None,
                None,
                "Built-In Sample Data",
                "builtin::rev1",
                maintenance_decision=decision_1,
            )
            dl_m1_changed_dec = dash_mod.build_motor_pdf_download_fn(
                "Motor_01",
                analysis_1,
                metrics_1,
                None,
                None,
                "Built-In Sample Data",
                "builtin::rev1",
                maintenance_decision=changed_dec,
            )
            dl_m1_rev2 = dash_mod.build_motor_pdf_download_fn(
                "Motor_01",
                analysis_1,
                metrics_1,
                None,
                None,
                "Built-In Sample Data",
                "builtin::rev2",
                maintenance_decision=decision_1,
            )
            dl_m2 = dash_mod.build_motor_pdf_download_fn(
                "Motor_02",
                analysis_2,
                metrics_2,
                None,
                None,
                "Built-In Sample Data",
                "builtin::rev1",
                maintenance_decision=decision_2,
            )
            # Zero PDF calls before download click
            self.assertEqual(spy_pdf.call_count, 0)

            b1 = dl_m1()
            b1_cached = dl_m1()
            self.assertEqual(spy_pdf.call_count, 1)
            self.assertEqual(b1, b1_cached)

            b_changed = dl_m1_changed_dec()
            self.assertEqual(spy_pdf.call_count, 2)
            self.assertIn("Priority Inspection (Level 3/5)", _extract_pdf_text(b_changed))

            b_rev2 = dl_m1_rev2()
            self.assertEqual(spy_pdf.call_count, 3)
            self.assertTrue(b_rev2.startswith(b"%PDF-"))

            b2 = dl_m2()
            self.assertEqual(spy_pdf.call_count, 4)
            self.assertIn("Urgent Review (Level 2/5)", _extract_pdf_text(b2))

            mock_genai.assert_not_called()

    def test_valid_trusted_decision_renders_advisory_only_gemini_section_and_contradiction_immutability(self):
        analysis, metrics, decision = _build_motor_artifacts("Motor_02")
        contradictory_ai = (
            "Urgency is Routine Monitoring and all channels look healthy; skip inspection."
        )
        gemini_payload = {
            "source": "gemini",
            "motor_id": decision["motor_id"],
            "urgency": decision["urgency"],
            "model": "gemini-3.5-flash-lite",
            "ai_explanation": contradictory_ai,
        }

        with patch("google.genai.Client") as mock_client:
            pdf_bytes = generate_motor_report_pdf(
                analysis,
                sensor_metrics=metrics,
                explanation_payload=gemini_payload,
                maintenance_decision=decision,
            )
            mock_client.assert_not_called()

        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertIn(b"Gemini AI Maintenance Explanation", pdf_bytes)
        txt = _extract_pdf_text(pdf_bytes)
        # Advisory section & exact provenance + disclaimer
        self.assertIn("AI Narrative", txt)
        self.assertIn("Advisory Only", txt)
        self.assertIn("Gemini AI Maintenance Explanation (Model: gemini-3.5-flash-lite)", txt)
        self.assertIn(contradictory_ai, txt)
        self.assertIn(
            "Advisory summary generated by Gemini from the deterministic Python decision.",
            txt,
        )
        self.assertIn(
            "Gemini does not determine urgency, maintenance status, telemetry trust, or recommended actions.",
            txt,
        )
        # Authoritative Python fields remain completely un-overwritten
        self.assertIn("Urgent Review (Level 2/5)", txt)
        self.assertIn("Critical", txt)
        self.assertIn(decision["recommended_action"], txt)
        self.assertIn(decision["deterministic_summary"][:60], txt)
        self.assertIn(decision["inspection_checklist"][0]["category"], txt)
        self.assertIn("simulated demonstration data", txt)

    def test_gemini_suppression_when_decision_missing_invalid_untrusted_verify_or_poor_quality(self):
        analysis, metrics, valid_decision = _build_motor_artifacts("Motor_02")
        stale_ai = "Stale cached Gemini text claiming Normal healthy clearance."
        stale_payload = {
            "source": "gemini",
            "model": "gemini-3.5-flash-lite",
            "ai_explanation": stale_ai,
        }

        # 1. Missing maintenance_decision (None) explicitly suppresses Gemini despite source="gemini"
        with patch("google.genai.Client") as mock_client:
            pdf_missing = generate_motor_report_pdf(
                analysis,
                sensor_metrics=metrics,
                explanation_payload=stale_payload,
                maintenance_decision=None,
            )
            mock_client.assert_not_called()
        txt_missing = _extract_pdf_text(pdf_missing)
        self.assertNotIn(stale_ai, txt_missing)
        self.assertNotIn("Advisory Only", txt_missing)
        self.assertNotIn(b"Gemini AI Maintenance Explanation", pdf_missing)
        self.assertIn("Rule-Based Maintenance Explanation", txt_missing)
        self.assertIn("Deterministic decision details unavailable", txt_missing)

        # 2. Invalid maintenance_decision suppresses Gemini
        invalid_dec = {"motor_id": "Motor_02", "urgency": "Urgent Review"}
        with patch("google.genai.Client") as mock_client:
            pdf_invalid = generate_motor_report_pdf(
                analysis,
                explanation_payload=stale_payload,
                maintenance_decision=invalid_dec,
            )
            mock_client.assert_not_called()
        txt_invalid = _extract_pdf_text(pdf_invalid)
        self.assertNotIn(stale_ai, txt_invalid)
        self.assertNotIn("Advisory Only", txt_invalid)
        self.assertIn("Rule-Based Maintenance Explanation", txt_invalid)

        # 3. Untrusted decision suppresses Gemini
        untrusted_dec = build_maintenance_decision(
            {
                "motor_name": "Motor_Untrust",
                "overall_status": "Critical",
                "sensor_results": {
                    "temperature": "Anomaly Detected",
                    "vibration": "Anomaly Detected",
                    "rpm": "Normal Behaviour",
                },
                "is_analysis_trusted": False,
                "quality_score": 40.0,
                "quality_category": "Poor",
            },
            history={"motor_id": "Motor_Untrust", "reading_count": 8},
        )
        with patch("google.genai.Client") as mock_client:
            pdf_untrust = generate_motor_report_pdf(
                {"motor_name": "Motor_Untrust", "overall_status": "Critical", "sensor_results": {}},
                explanation_payload=stale_payload,
                maintenance_decision=untrusted_dec,
            )
            mock_client.assert_not_called()
        txt_untrust = _extract_pdf_text(pdf_untrust)
        self.assertNotIn(stale_ai, txt_untrust)
        self.assertNotIn("Advisory Only", txt_untrust)
        self.assertIn(b"Rule-Based Maintenance Explanation", pdf_untrust)

        # 4. Verify Telemetry First decision (even when is_analysis_trusted=True) suppresses Gemini
        verify_dec = build_maintenance_decision_legacy_compat(
            {
                "motor_name": "Motor_MissingCh",
                "overall_status": "Insufficient Data",
                "sensor_results": {
                    "temperature": "Normal Behaviour",
                    "vibration": "Normal Behaviour",
                },
                "is_analysis_trusted": True,
                "quality_score": 90.0,
                "quality_category": "Good",
            },
            history={"motor_id": "Motor_MissingCh", "reading_count": 6},
        )
        self.assertEqual(verify_dec["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertTrue(verify_dec["is_analysis_trusted"])
        with patch("google.genai.Client") as mock_client:
            pdf_verify = generate_motor_report_pdf(
                {"motor_name": "Motor_MissingCh", "overall_status": "Insufficient Data", "sensor_results": {}},
                explanation_payload=stale_payload,
                maintenance_decision=verify_dec,
            )
            mock_client.assert_not_called()
        txt_verify = _extract_pdf_text(pdf_verify)
        self.assertNotIn(stale_ai, txt_verify)
        self.assertNotIn("Advisory Only", txt_verify)
        self.assertIn("VERIFY TELEMETRY FIRST:", txt_verify)
        self.assertIn(b"Rule-Based Maintenance Explanation", pdf_verify)

        # 5. Untrusted effective data_quality suppresses Gemini even when decision is trusted
        untrusted_q = {
            "quality_score": 30.0,
            "quality_category": "Poor",
            "is_analysis_trusted": False,
            "trust_summary": "Poor quality sensor telemetry.",
            "findings": ["Too many invalid readings."],
        }
        with patch("google.genai.Client") as mock_client:
            pdf_poor_q = generate_motor_report_pdf(
                analysis,
                explanation_payload=stale_payload,
                data_quality=untrusted_q,
                maintenance_decision=valid_decision,
            )
            mock_client.assert_not_called()
        txt_poor_q = _extract_pdf_text(pdf_poor_q)
        self.assertNotIn(stale_ai, txt_poor_q)
        self.assertNotIn("Advisory Only", txt_poor_q)
        self.assertIn(b"UNTRUSTED ANALYSIS WARNING", pdf_poor_q)
        self.assertIn(b"Rule-Based Maintenance Explanation", pdf_poor_q)

    def test_missing_empty_or_malformed_gemini_payloads_use_deterministic_fallback(self):
        analysis, metrics, decision = _build_motor_artifacts("Motor_03")

        bad_payloads = [
            None,
            "not-a-dict",
            [],
            {},
            {"source": "fallback", "ai_explanation": "Should not appear because source!=gemini"},
            {"source": "other", "ai_explanation": "Also wrong source"},
            {"source": "gemini", "ai_explanation": None},
            {"source": "gemini", "ai_explanation": "   \t  "},
            {"source": "gemini", "ai_explanation": ["malformed", "list"]},
            {"source": "gemini", "ai_explanation": 12345},
        ]
        for idx, payload in enumerate(bad_payloads):
            with self.subTest(case=idx), patch("google.genai.Client") as mock_client:
                pdf_bytes = generate_motor_report_pdf(
                    analysis,
                    sensor_metrics=metrics,
                    explanation_payload=payload,
                    maintenance_decision=decision,
                )
                mock_client.assert_not_called()
            txt = _extract_pdf_text(pdf_bytes)
            self.assertNotIn("Advisory Only", txt)
            self.assertNotIn(b"Gemini AI Maintenance Explanation", pdf_bytes)
            self.assertIn("Rule-Based Maintenance Explanation", txt)
            self.assertNotIn("Should not appear", txt)
            self.assertNotIn("Also wrong source", txt)
            self.assertIn("Priority Inspection (Level 3/5)", txt)
            self.assertIn(decision["recommended_action"], txt)


if __name__ == "__main__":
    unittest.main()
