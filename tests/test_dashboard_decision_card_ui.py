"""Focused Streamlit AppTest checks for V1.3 Phase 2 Step 2B decision card UI."""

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


def _build_audit_workspace(csv_bytes, filename, fingerprint):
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


class TestDashboardDecisionCardUI(unittest.TestCase):
    """Verify deterministic Maintenance Decision Card rendering and failure safety."""

    def test_normal_decisions_render_fields_before_ai_and_zero_gemini_calls(self):
        from streamlit.testing.v1 import AppTest

        with patch("google.genai.Client") as mock_client:
            at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at).close)
            at.run()
            self.assertFalse(at.exception)

            for page in ("Motor Analytics", "Sensor Trends", "Dataset", "Overview", "Motor Analytics"):
                at.sidebar.radio[0].set_value(page).run()
                self.assertFalse(at.exception)
            mock_client.assert_not_called()

            # Motor_01: Routine Monitoring / Normal
            at.selectbox(key="analytics_motor").select("Motor_01").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 0)
            m1_subheaders = [s.value for s in at.subheader]
            self.assertIn("Maintenance Decision", m1_subheaders)
            self.assertLess(
                m1_subheaders.index("Maintenance Decision"),
                m1_subheaders.index("AI Maintenance Insights"),
            )
            m1_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Deterministic Explanation", m1_md)
            self.assertIn("Recommended Action:", m1_md)
            self.assertIn("Supporting Evidence:", m1_md)
            self.assertIn("Continue routine scheduled monitoring", m1_md)
            m1_captions = "\n".join(c.value for c in at.caption)
            self.assertIn("Authoritative maintenance decision generated deterministically by Python rules", m1_captions)
            self.assertIn("Analysis Trust: Trusted", m1_captions)

            # Motor_02: Urgent Review / Critical with persistent warnings
            at.selectbox(key="analytics_motor").select("Motor_02").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 0)
            m2_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Schedule prompt human engineering inspection", m2_md)
            self.assertIn("Persistence: Persistent Warning", "\n".join(c.value for c in at.caption))
            m2_detail = next(
                v for k, v in at.session_state["_motor_detail_cache"].items() if k.endswith("::Motor_02")
            )
            self.assertEqual(m2_detail["decision"]["urgency"], "Urgent Review")
            self.assertEqual(m2_detail["decision"]["overall_status"], "Critical")

            # Motor_03: Priority Inspection / Warning
            at.selectbox(key="analytics_motor").select("Motor_03").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.error), 0)
            m3_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("Schedule timely technician inspection", m3_md)
            mock_client.assert_not_called()

    def test_verify_telemetry_first_renders_distinctly_for_untrusted_and_history_failure(self):
        from streamlit.testing.v1 import AppTest

        # 1. Genuine Verify Telemetry First from untrusted upload (low quality score / single reading)
        untrusted_csv = (
            "timestamp,motor_id,temperature,vibration,rpm\n"
            "2026-11-30 08:00:00,M_BAD,ERR_1,ERR_2,ERR_3\n"
        ).encode("utf-8")
        with patch("google.genai.Client") as mock_client:
            at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at).close)
            at.run()
            at.session_state["data_audit_workspace"] = _build_audit_workspace(
                untrusted_csv, "untrusted_decision.csv", "fp_step2b_untrusted"
            )
            at.run()
            next(
                s for s in at.sidebar.selectbox if s.key == "active_analytics_dataset_selector"
            ).select("Uploaded Raw Dataset").run()
            at.sidebar.radio[0].set_value("Motor Analytics").run()
            self.assertFalse(at.exception)
            mock_client.assert_not_called()

            warn_texts = "\n".join(w.value for w in at.warning)
            self.assertIn("Verify Telemetry First:", warn_texts)
            err_texts = "\n".join(e.value for e in at.error)
            self.assertNotIn("Deterministic maintenance decision is unavailable or invalid", err_texts)
            md_text = "\n".join(m.value for m in at.markdown)
            self.assertIn("Verify raw sensor telemetry", md_text)

        # 2. Genuine Verify Telemetry First fallback when analyze_motor_history fails
        with patch("google.genai.Client") as mock_client, patch(
            "src.historical_monitoring.analyze_motor_history",
            side_effect=RuntimeError("simulated_history_crash_secret"),
        ):
            at_hist = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at_hist).close)
            at_hist.run()
            at_hist.sidebar.radio[0].set_value("Motor Analytics").run()
            self.assertFalse(at_hist.exception)
            mock_client.assert_not_called()

            warn_texts = "\n".join(w.value for w in at_hist.warning)
            self.assertIn("Verify Telemetry First:", warn_texts)
            err_texts = "\n".join(e.value for e in at_hist.error)
            self.assertNotIn("Deterministic maintenance decision is unavailable or invalid", err_texts)
            self.assertNotIn("simulated_history_crash_secret", err_texts)

    def test_unavailable_and_malformed_decision_never_appear_healthy(self):
        from streamlit.testing.v1 import AppTest

        for patch_kwargs, case_label in (
            ({"return_value": None}, "none_decision"),
            (
                {"return_value": {"motor_id": "Motor_01", "overall_status": "Normal"}},
                "malformed_decision",
            ),
            ({"side_effect": RuntimeError("decision_engine_failure_secret")}, "exception_decision"),
        ):
            with self.subTest(case=case_label), patch("google.genai.Client") as mock_client, patch(
                "src.maintenance_decision.build_maintenance_decision",
                **patch_kwargs,
            ):
                at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
                self.addCleanup(attach_test_auth(at).close)
                at.run()
                at.sidebar.radio[0].set_value("Motor Analytics").run()
                self.assertFalse(at.exception)
                mock_client.assert_not_called()

                err_texts = "\n".join(e.value for e in at.error)
                self.assertIn(
                    "Deterministic maintenance decision is unavailable or invalid for Motor_01",
                    err_texts,
                )
                self.assertIn("no healthy status or maintenance clearance is assumed", err_texts)
                self.assertNotIn("decision_engine_failure_secret", err_texts)
                # Ensure card did NOT render Routine Monitoring or deterministic explanation from invalid payload
                md_text = "\n".join(m.value for m in at.markdown)
                self.assertNotIn("Continue routine scheduled monitoring", md_text)
                self.assertNotIn("Deterministic Explanation", md_text)
                # Distinguish from Verify Telemetry First callout
                warn_texts = "\n".join(w.value for w in at.warning)
                self.assertNotIn("Verify Telemetry First:", warn_texts)


if __name__ == "__main__":
    unittest.main()
