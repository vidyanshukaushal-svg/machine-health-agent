"""Regression tests for V1.3 Phase 4D.2 fail-closed decision hardening (F-01 & F-03)."""

from copy import deepcopy
from pathlib import Path
import re
import sys
import unittest
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.maintenance_decision import (
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_LEVEL_ORDER,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
    build_maintenance_decision_legacy_compat,
)
from src.report_generator import _format_safe_decision_error, generate_motor_report_pdf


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


def _valid_trusted_decision(motor_id="Motor_Valid"):
    analysis = {
        "motor_name": motor_id,
        "overall_status": "Normal",
        "sensor_results": {
            "temperature": "Normal Behaviour",
            "vibration": "Normal Behaviour",
            "rpm": "Normal Behaviour",
        },
        "is_analysis_trusted": True,
        "quality_score": 96.0,
        "quality_category": "Good",
    }
    history = {
        "motor_id": motor_id,
        "reading_count": 10,
        "total_anomalies": 0,
        "anomaly_counts_by_sensor": {"temperature": 0, "vibration": 0, "rpm": 0},
        "sensor_trends": {
            "temperature": {"direction": "Stable"},
            "vibration": {"direction": "Stable"},
            "rpm": {"direction": "Stable"},
        },
    }
    persistence = {
        "has_persistent_warning": False,
        "overall_persistence_status": "No Persistent Warning",
        "persistent_sensors": [],
    }
    decision = build_maintenance_decision_legacy_compat(analysis, history=history, persistence=persistence)
    return analysis, decision


def _base_normal_analysis(motor_name="M_F01"):
    return {
        "motor_name": motor_name,
        "overall_status": "Normal",
        "sensor_results": {
            "temperature": "Normal Behaviour",
            "vibration": "Normal Behaviour",
            "rpm": "Normal Behaviour",
        },
    }


def _clean_history(motor_id="M_F01", reading_count=10):
    return {
        "motor_id": motor_id,
        "reading_count": reading_count,
        "total_anomalies": 0,
        "anomaly_counts_by_sensor": {"temperature": 0, "vibration": 0, "rpm": 0},
        "sensor_trends": {
            "temperature": {"direction": "Stable"},
            "vibration": {"direction": "Stable"},
            "rpm": {"direction": "Stable"},
        },
    }


def _clean_persistence():
    return {
        "has_persistent_warning": False,
        "overall_persistence_status": "No Persistent Warning",
        "persistent_sensors": [],
    }


class TestFailClosedQualityMetadataF01(unittest.TestCase):
    """F-01: Missing quality metadata must fail closed without fabricating scores/categories."""

    def test_all_quality_metadata_absent_fails_closed_without_fabrication(self):
        for status in ("Normal", "Warning", "Critical"):
            analysis = _base_normal_analysis(f"M_ABSENT_{status}")
            analysis["overall_status"] = status
            if status in ("Warning", "Critical"):
                analysis["sensor_results"]["temperature"] = "Anomaly Detected"
            if status == "Critical":
                analysis["sensor_results"]["vibration"] = "Anomaly Detected"

            dec = build_maintenance_decision(
                analysis,
                history=_clean_history(analysis["motor_name"]),
                persistence=_clean_persistence(),
            )
            with self.subTest(status=status):
                self.assertFalse(dec["is_analysis_trusted"])
                self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)
                self.assertEqual(dec["urgency_level"], 1)
                self.assertIsNone(dec["data_quality_score"])
                self.assertIsNone(dec["data_quality_category"])

                ev_text = "\n".join(dec["evidence"])
                rs_text = "\n".join(dec["reasoning"])
                self.assertIn("quality metadata unavailable", ev_text.lower())
                self.assertIn("data-quality metadata", rs_text.lower())
                self.assertIn("not supplied", rs_text.lower())
                self.assertIn("data-quality metadata", dec["deterministic_summary"].lower())

                # Checklist must explain missing quality metadata truthfully and NEVER label it Poor
                self.assertTrue(dec["inspection_checklist"])
                first_step = dec["inspection_checklist"][0]
                self.assertEqual(first_step["category"], "Telemetry Verification")
                self.assertEqual(first_step["priority"], "Required First")
                self.assertIn("quality metadata unavailable", first_step["trigger_reason"].lower())
                self.assertNotIn("(Poor)", first_step["trigger_reason"])
                self.assertNotIn("Poor", first_step["trigger_reason"])

    def test_explicit_none_quality_fields_also_fail_closed(self):
        analysis = _base_normal_analysis("M_NONE_FIELDS")
        analysis["quality_score"] = None
        analysis["quality_category"] = None

        dec = build_maintenance_decision(
            analysis,
            history=_clean_history("M_NONE_FIELDS"),
            persistence=_clean_persistence(),
            data_quality={"quality_score": None, "quality_category": None},
        )
        self.assertFalse(dec["is_analysis_trusted"])
        self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec["urgency_level"], 1)
        self.assertIsNone(dec["data_quality_score"])
        self.assertIsNone(dec["data_quality_category"])

    def test_explicit_true_with_valid_supported_metadata_preserves_behaviour(self):
        # 1. Explicit True + Good legacy partial metadata (via explicit legacy wrapper) -> Routine Monitoring
        analysis_full = _base_normal_analysis("M_EXP_TRUE_FULL")
        dec_full = build_maintenance_decision_legacy_compat(
            analysis_full,
            history=_clean_history("M_EXP_TRUE_FULL"),
            persistence=_clean_persistence(),
            data_quality={"quality_score": 95.0, "quality_category": "Good", "is_analysis_trusted": True},
        )
        self.assertTrue(dec_full["is_analysis_trusted"])
        self.assertEqual(dec_full["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertEqual(dec_full["data_quality_score"], 95.0)
        self.assertEqual(dec_full["data_quality_category"], "Good")

        # Production build_maintenance_decision() rejects partial metadata lacking recovery
        dec_prod_full = build_maintenance_decision(
            analysis_full,
            history=_clean_history("M_EXP_TRUE_FULL"),
            persistence=_clean_persistence(),
            data_quality={"quality_score": 95.0, "quality_category": "Good", "is_analysis_trusted": True},
        )
        self.assertFalse(dec_prod_full["is_analysis_trusted"])
        self.assertEqual(dec_prod_full["urgency"], URGENCY_VERIFY_TELEMETRY)

        # 2. Explicit True alone (partial metadata via explicit legacy wrapper)
        analysis_partial = _base_normal_analysis("M_EXP_TRUE_ONLY")
        analysis_partial["is_analysis_trusted"] = True
        dec_partial = build_maintenance_decision_legacy_compat(
            analysis_partial,
            history=_clean_history("M_EXP_TRUE_ONLY"),
            persistence=_clean_persistence(),
        )
        self.assertTrue(dec_partial["is_analysis_trusted"])
        self.assertEqual(dec_partial["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertIsNone(dec_partial["data_quality_score"])
        self.assertIsNone(dec_partial["data_quality_category"])

    def test_explicit_false_remains_untrusted(self):
        analysis = _base_normal_analysis("M_EXP_FALSE")
        dec = build_maintenance_decision(
            analysis,
            history=_clean_history("M_EXP_FALSE"),
            persistence=_clean_persistence(),
            data_quality={"quality_score": 96.0, "quality_category": "Good", "is_analysis_trusted": False},
        )
        self.assertFalse(dec["is_analysis_trusted"])
        self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec["urgency_level"], 1)

        # Explicit False without score/category also stays untrusted and never labeled Poor
        dec_bare = build_maintenance_decision(
            analysis,
            history=_clean_history("M_EXP_FALSE"),
            persistence=_clean_persistence(),
            data_quality={"is_analysis_trusted": False},
        )
        self.assertFalse(dec_bare["is_analysis_trusted"])
        self.assertEqual(dec_bare["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertNotIn("(Poor)", dec_bare["inspection_checklist"][0]["trigger_reason"])

    def test_score_only_and_category_only_partial_metadata_preserve_behaviour(self):
        analysis = _base_normal_analysis("M_PARTIAL")
        hist = _clean_history("M_PARTIAL")
        pers = _clean_persistence()

        # Score-only >= 85 -> Good / Trusted / Routine Monitoring (legacy wrapper)
        dec_good_score = build_maintenance_decision_legacy_compat(
            analysis, history=hist, persistence=pers, data_quality={"quality_score": 91.0}
        )
        self.assertTrue(dec_good_score["is_analysis_trusted"])
        self.assertEqual(dec_good_score["data_quality_category"], "Good")
        self.assertEqual(dec_good_score["urgency"], URGENCY_ROUTINE_MONITORING)

        # Production entry point rejects score-only partial mock without recovery
        dec_prod_partial = build_maintenance_decision(
            analysis, history=hist, persistence=pers, data_quality={"quality_score": 91.0}
        )
        self.assertFalse(dec_prod_partial["is_analysis_trusted"])
        self.assertEqual(dec_prod_partial["urgency"], URGENCY_VERIFY_TELEMETRY)

        # Score-only 60..84 -> Fair / Trusted / Elevated Watchlist (legacy wrapper)
        dec_fair_score = build_maintenance_decision_legacy_compat(
            analysis, history=hist, persistence=pers, data_quality={"quality_score": 74.0}
        )
        self.assertTrue(dec_fair_score["is_analysis_trusted"])
        self.assertEqual(dec_fair_score["data_quality_category"], "Fair")
        self.assertEqual(dec_fair_score["urgency"], URGENCY_ELEVATED_WATCHLIST)

        # Score-only < 60 -> Poor / Untrusted / Verify Telemetry First
        dec_low_score = build_maintenance_decision(
            analysis, history=hist, persistence=pers, data_quality={"quality_score": 59.9}
        )
        self.assertFalse(dec_low_score["is_analysis_trusted"])
        self.assertEqual(dec_low_score["data_quality_category"], "Poor")
        self.assertEqual(dec_low_score["urgency"], URGENCY_VERIFY_TELEMETRY)

        # Category-only Good -> Trusted / Routine Monitoring (legacy wrapper)
        dec_cat_good = build_maintenance_decision_legacy_compat(
            analysis, history=hist, persistence=pers, data_quality={"quality_category": "Good"}
        )
        self.assertTrue(dec_cat_good["is_analysis_trusted"])
        self.assertIsNone(dec_cat_good["data_quality_score"])
        self.assertEqual(dec_cat_good["data_quality_category"], "Good")
        self.assertEqual(dec_cat_good["urgency"], URGENCY_ROUTINE_MONITORING)

        # Category-only Fair -> Trusted / Elevated Watchlist (legacy wrapper)
        dec_cat_fair = build_maintenance_decision_legacy_compat(
            analysis, history=hist, persistence=pers, data_quality={"quality_category": "Fair"}
        )
        self.assertTrue(dec_cat_fair["is_analysis_trusted"])
        self.assertIsNone(dec_cat_fair["data_quality_score"])
        self.assertEqual(dec_cat_fair["urgency"], URGENCY_ELEVATED_WATCHLIST)

    def test_malformed_poor_and_insufficient_quality_metadata_fail_closed(self):
        analysis = _base_normal_analysis("M_MAL_POOR")
        hist = _clean_history("M_MAL_POOR")
        pers = _clean_persistence()

        for bad_trust in ("True", "False", 1, 0, None, ["yes"]):
            dec = build_maintenance_decision(
                analysis,
                history=hist,
                persistence=pers,
                data_quality={"quality_score": 95.0, "quality_category": "Good", "is_analysis_trusted": bad_trust},
            )
            with self.subTest(bad_trust=bad_trust):
                self.assertFalse(dec["is_analysis_trusted"])
                self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)
                self.assertTrue(any("Malformed trust flag" in c for c in dec["conflicting_evidence"]))

        for bad_cat in ("Poor", "Insufficient Data"):
            dec = build_maintenance_decision(
                analysis,
                history=hist,
                persistence=pers,
                data_quality={"quality_category": bad_cat, "is_analysis_trusted": True},
            )
            with self.subTest(bad_cat=bad_cat):
                self.assertFalse(dec["is_analysis_trusted"])
                self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)
                self.assertEqual(dec["data_quality_category"], bad_cat)


class TestPDFFailClosedDecisionF03(unittest.TestCase):
    """F-03: Invalid supplied PDF decision renders explicit sanitized error without fallback clearance."""

    def test_invalid_supplied_decisions_surface_sanitized_reason_and_suppress_gemini(self):
        analysis, valid_dec = _valid_trusted_decision("Motor_F03")
        stale_gemini = {
            "source": "gemini",
            "model": "gemini-3.5-flash-lite",
            "ai_explanation": "UNSAFE_STALE_GEMINI_CLEARANCE_TEXT",
        }

        contra_trust = deepcopy(valid_dec)
        contra_trust["is_analysis_trusted"] = True
        contra_trust["data_quality_category"] = "Poor"
        contra_trust["data_quality_score"] = 30.0

        nan_score = deepcopy(valid_dec)
        nan_score["data_quality_score"] = float("nan")

        inf_score = deepcopy(valid_dec)
        inf_score["data_quality_score"] = float("inf")

        unsafe_urg = deepcopy(valid_dec)
        unsafe_urg["urgency"] = "<script>alert('SECRET_LEAK')</script>\x00"

        unsafe_cat = deepcopy(valid_dec)
        unsafe_cat["data_quality_category"] = "<b>BOGUS_CAT_PAYLOAD</b>\x07"

        cases = [
            ("empty_dict", {}, "decision payload must be a non-empty dictionary"),
            ("non_dict", "not-a-dict", "decision payload must be a non-empty dictionary"),
            ("contradictory_trust", contra_trust, "contradictory is_analysis_trusted=True"),
            ("nan_score", nan_score, "must be None or finite 0-100"),
            ("inf_score", inf_score, "must be None or finite 0-100"),
            ("unsafe_urgency", unsafe_urg, "unrecognized urgency value"),
            ("unsafe_category", unsafe_cat, "unrecognized data_quality_category value"),
        ]

        for label, bad_payload, expected_reason_fragment in cases:
            with self.subTest(case=label), patch("google.genai.Client") as mock_client:
                pdf_bytes = generate_motor_report_pdf(
                    analysis,
                    explanation_payload=stale_gemini,
                    maintenance_decision=bad_payload,
                )
                mock_client.assert_not_called()

            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            txt = _extract_pdf_text(pdf_bytes)
            self.assertIn("Deterministic decision details unavailable", txt)
            self.assertIn("no authoritative maintenance decision or maintenance clearance is being asserted", txt)
            self.assertIn("Supplied decision payload failed structural or consistency validation", txt)
            self.assertIn(expected_reason_fragment, txt)
            self.assertIn("Rule-Based Maintenance Explanation", txt)
            self.assertIn("Authoritative decision summary unavailable (supplied decision failed validation)", txt)
            self.assertNotIn("Summary based on deterministic threshold checks:", txt)
            self.assertNotIn("UNSAFE_STALE_GEMINI_CLEARANCE_TEXT", txt)
            self.assertNotIn("Advisory Only", txt)
            self.assertNotIn("Continue routine monitoring.", txt)
            self.assertNotIn("Routine Monitoring", txt)
            self.assertNotIn("SECRET_LEAK", txt)
            self.assertNotIn("BOGUS_CAT_PAYLOAD", txt)

    def test_error_reason_sanitization_and_truncation_helper(self):
        long_reason = "missing <unsafe> & control\x00\x07 chars: " + ("x" * 250)
        bounded = _format_safe_decision_error(long_reason, max_chars=80)
        self.assertIn("&lt;unsafe&gt; &amp; control", bounded)
        self.assertNotIn("\x00", bounded)
        self.assertNotIn("\x07", bounded)
        self.assertTrue(bounded.endswith("..."))
        self.assertLessEqual(len(bounded), 90)

        # Even if validator is mocked to return an XML-dirty/long error, PDF renders safely
        analysis, _ = _valid_trusted_decision("Motor_MockErr")
        with patch(
            "src.report_generator._validate_and_normalize_decision_for_pdf",
            return_value=(None, "bad <tag> & detail\x00 " + ("Z" * 240)),
        ), patch("google.genai.Client") as mock_client:
            pdf_bytes = generate_motor_report_pdf(analysis, maintenance_decision={"stub": 1})
            mock_client.assert_not_called()
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        txt = _extract_pdf_text(pdf_bytes)
        self.assertRegex(txt, r"bad\s*<\s*tag\s*>\s*&\s*detail")
        self.assertIn("...", txt)

    def test_omitted_and_explicit_none_fail_closed_and_valid_unchanged(self):
        analysis, valid_dec = _valid_trusted_decision("Motor_Legacy")

        # 1. Omitted decision fails closed under Option A (no legacy routine clearance)
        with patch("google.genai.Client") as mock_client:
            pdf_omitted = generate_motor_report_pdf(analysis)
            mock_client.assert_not_called()
        txt_omitted = _extract_pdf_text(pdf_omitted)
        self.assertIn("Deterministic decision details unavailable", txt_omitted)
        self.assertIn("no authoritative maintenance decision or maintenance clearance is being asserted", txt_omitted)
        self.assertIn("Authoritative deterministic maintenance decision was not supplied", txt_omitted)
        self.assertNotIn("Continue routine monitoring.", txt_omitted)
        self.assertNotIn("Legacy single-point telemetry guidance shown above", txt_omitted)

        # 2. Explicit None fails closed identically
        with patch("google.genai.Client") as mock_client:
            pdf_none = generate_motor_report_pdf(analysis, maintenance_decision=None)
            mock_client.assert_not_called()
        txt_none = _extract_pdf_text(pdf_none)
        self.assertIn("Deterministic decision details unavailable", txt_none)
        self.assertIn("no authoritative maintenance decision or maintenance clearance is being asserted", txt_none)
        self.assertNotIn("Continue routine monitoring.", txt_none)
        self.assertNotIn("Legacy single-point telemetry guidance shown above", txt_none)

        # 3. Valid decision renders unchanged authoritative PDF section (with optional Gemini advisory)
        gemini_ok = {
            "source": "gemini",
            "motor_id": valid_dec["motor_id"],
            "urgency": valid_dec["urgency"],
            "model": "gemini-3.5-flash-lite",
            "ai_explanation": "All channels remain within normal simulated bounds.",
        }
        with patch("google.genai.Client") as mock_client:
            pdf_valid = generate_motor_report_pdf(
                analysis,
                explanation_payload=gemini_ok,
                maintenance_decision=valid_dec,
            )
            mock_client.assert_not_called()
        txt_valid = _extract_pdf_text(pdf_valid)
        self.assertIn("Routine Monitoring (Level 5/5)", txt_valid)
        self.assertIn("AI Narrative", txt_valid)
        self.assertIn("All channels remain within normal simulated bounds.", txt_valid)
        self.assertNotIn("Deterministic decision details unavailable", txt_valid)


if __name__ == "__main__":
    unittest.main()
