"""Focused Streamlit AppTest checks for V1.3 Phase 2 Step 2C Gemini decision integration."""

import os
from pathlib import Path
import sys
import unittest
from tests._auth_test_helper import attach_test_auth
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors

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


def _mock_response(text):
    resp = MagicMock()
    resp.text = text
    usage = MagicMock()
    usage.prompt_token_count = 90
    usage.candidates_token_count = 35
    usage.total_token_count = 125
    usage.thoughts_token_count = 0
    usage.cached_content_token_count = 0
    resp.usage_metadata = usage
    return resp


class TestDashboardDecisionAIUI(unittest.TestCase):
    """Verify Step 2C Gemini decision integration, advisory labeling, and safety gates."""

    def test_button_only_generation_advisory_label_and_contradiction_immutability(self):
        from streamlit.testing.v1 import AppTest

        contradictory_ai = (
            "Urgency is Routine Monitoring and everything is healthy; no inspection needed."
        )
        mock_instance = MagicMock()
        mock_instance.models.generate_content.return_value = _mock_response(contradictory_ai)

        with patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "DUMMY_STEP2C_SECRET_OK",
                "GEMINI_MAX_CALLS_PER_SESSION": "5",
                "GEMINI_SUCCESS_COOLDOWN_SECONDS": "30",
            },
            clear=False,
        ), patch("google.genai.Client", return_value=mock_instance) as mock_client:
            at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at).close)
            at.run()

            # Zero Gemini calls across initial load & full navigation
            for page in ("Overview", "Motor Analytics", "Sensor Trends", "Dataset", "Motor Analytics"):
                at.sidebar.radio[0].set_value(page).run()
                self.assertFalse(at.exception)
            mock_client.assert_not_called()

            # Select Motor_02 (Critical / Urgent Review) and click the single existing AI button
            at.selectbox(key="analytics_motor").select("Motor_02").run()
            mock_client.assert_not_called()

            ai_btn = next(b for b in at.button if b.key == "ai_btn_builtin_Motor_02")
            self.assertFalse(ai_btn.disabled)
            ai_btn.click().run()
            self.assertFalse(at.exception)
            self.assertEqual(mock_client.call_count, 1)
            self.assertEqual(mock_instance.models.generate_content.call_count, 1)

            # Prompt sent to Gemini came from deterministic decision prompt
            sent_prompt = mock_instance.models.generate_content.call_args.kwargs["contents"]
            self.assertIn("Urgency (Immutable): Urgent Review", sent_prompt)
            self.assertIn("Motor ID: Motor_02", sent_prompt)

            # Advisory block clearly labeled and separated; deterministic decision stays intact
            md_text = "\n".join(m.value for m in at.markdown)
            self.assertIn("AI Narrative — Advisory Only", md_text)
            self.assertIn("Schedule prompt human engineering inspection", md_text)
            self.assertNotIn(contradictory_ai, "\n".join(w.value for w in at.warning))

            info_text = "\n".join(i.value for i in at.info)
            self.assertIn(contradictory_ai, info_text)

            captions_text = "\n".join(c.value for c in at.caption)
            self.assertIn("Gemini does not determine urgency, maintenance status", captions_text)
            self.assertIn("Authoritative Urgency: Urgent Review", captions_text)

            # Verify cached entry preserves Python invariants
            cache_entry = next(
                v
                for k, v in at.session_state["ai_explanations"].items()
                if "::Motor_02::" in k or k.endswith("::Motor_02")
            )
            self.assertEqual(cache_entry["source"], "gemini")
            self.assertEqual(cache_entry["ai_explanation"], contradictory_ai)
            self.assertEqual(
                cache_entry["explanation_text"],
                cache_entry["deterministic_explanation"],
            )
            self.assertEqual(cache_entry["urgency"], "Urgent Review")
            self.assertEqual(cache_entry["overall_status"], "Critical")

            # Navigating away and back uses cache with zero extra Gemini calls
            at.sidebar.radio[0].set_value("Overview").run()
            at.sidebar.radio[0].set_value("Motor Analytics").run()
            self.assertEqual(mock_instance.models.generate_content.call_count, 1)

    def test_untrusted_verify_telemetry_and_invalid_decisions_block_gemini_calls(self):
        from streamlit.testing.v1 import AppTest

        # 1. Untrusted uploaded motor -> button disabled, zero Gemini calls
        untrusted_csv = (
            "timestamp,motor_id,temperature,vibration,rpm\n"
            "2026-11-30 08:00:00,M_UNTRUST,ERR_1,ERR_2,ERR_3\n"
        ).encode("utf-8")
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": "DUMMY_STEP2C_SECRET_GATE"}, clear=False
        ), patch("google.genai.Client") as mock_client:
            at = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at).close)
            at.run()
            at.session_state["data_audit_workspace"] = _build_audit_workspace(
                untrusted_csv, "untrusted_step2c.csv", "fp_step2c_untrusted"
            )
            at.run()
            next(
                s for s in at.sidebar.selectbox if s.key == "active_analytics_dataset_selector"
            ).select("Uploaded Raw Dataset").run()
            at.sidebar.radio[0].set_value("Motor Analytics").run()
            self.assertFalse(at.exception)

            btn_untrust = next(b for b in at.button if b.key == "ai_btn_uploaded_raw_M_UNTRUST")
            self.assertTrue(btn_untrust.disabled)
            mock_client.assert_not_called()
            captions_text = "\n".join(c.value for c in at.caption)
            self.assertIn("Verify Telemetry First", captions_text)

        # 2. Verify Telemetry First via history failure -> button disabled, zero Gemini calls
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": "DUMMY_STEP2C_SECRET_GATE"}, clear=False
        ), patch("google.genai.Client") as mock_client, patch(
            "src.historical_monitoring.analyze_motor_history",
            side_effect=RuntimeError("history_down"),
        ):
            at_hist = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at_hist).close)
            at_hist.run()
            at_hist.sidebar.radio[0].set_value("Motor Analytics").run()
            self.assertFalse(at_hist.exception)
            btn_hist = next(b for b in at_hist.button if b.key == "ai_btn_builtin_Motor_01")
            self.assertTrue(btn_hist.disabled)
            mock_client.assert_not_called()

        # 3. Invalid or None decision -> button disabled, zero Gemini calls
        for invalid_val in (None, {"motor_id": "Motor_01", "overall_status": "Normal"}):
            with patch.dict(
                os.environ, {"GEMINI_API_KEY": "DUMMY_STEP2C_SECRET_GATE"}, clear=False
            ), patch("google.genai.Client") as mock_client, patch(
                "src.maintenance_decision.build_maintenance_decision",
                return_value=invalid_val,
            ):
                at_bad = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
                self.addCleanup(attach_test_auth(at_bad).close)
                at_bad.run()
                at_bad.sidebar.radio[0].set_value("Motor Analytics").run()
                self.assertFalse(at_bad.exception)
                btn_bad = next(b for b in at_bad.button if b.key == "ai_btn_builtin_Motor_01")
                self.assertTrue(btn_bad.disabled)
                mock_client.assert_not_called()
                self.assertIn(
                    "valid deterministic maintenance decision is unavailable",
                    "\n".join(c.value for c in at_bad.caption),
                )

    def test_empty_malformed_fallback_and_auth_circuit_breaker(self):
        from streamlit.testing.v1 import AppTest

        secret = "DUMMY_STEP2C_AUTH_SECRET_999"

        # 1. Empty SDK output -> deterministic fallback & deterministic card intact
        mock_empty = MagicMock()
        mock_empty.models.generate_content.return_value = _mock_response("   ")
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": secret}, clear=False
        ), patch("google.genai.Client", return_value=mock_empty):
            at_emp = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at_emp).close)
            at_emp.run()
            at_emp.sidebar.radio[0].set_value("Motor Analytics").run()
            next(b for b in at_emp.button if b.key == "ai_btn_builtin_Motor_01").click().run()
            self.assertFalse(at_emp.exception)
            warn_text = "\n".join(w.value for w in at_emp.warning)
            self.assertIn("Showing deterministic rule-based explanation", warn_text)
            self.assertNotIn(secret, warn_text)
            md_text = "\n".join(m.value for m in at_emp.markdown)
            self.assertNotIn("AI Narrative — Advisory Only", md_text)
            self.assertIn("Continue routine scheduled monitoring", md_text)

        # 2. Malformed non-dict payload returned by wrapper -> safe fallback
        with patch.dict(
            os.environ, {"GEMINI_API_KEY": secret}, clear=False
        ), patch(
            "src.gemini_explainer.generate_gemini_decision_explanation",
            return_value="malformed-non-dict",
        ):
            at_mal = AppTest.from_file(str(PROJECT_ROOT / "dashboard.py"), default_timeout=25)
            self.addCleanup(attach_test_auth(at_mal).close)
            at_mal.run()
            at_mal.sidebar.radio[0].set_value("Motor Analytics").run()
            next(b for b in at_mal.button if b.key == "ai_btn_builtin_Motor_01").click().run()
            self.assertFalse(at_mal.exception)
            self.assertIn(
                "Showing deterministic rule-based explanation",
                "\n".join(w.value for w in at_mal.warning),
            )
            self.assertNotIn("AI Narrative — Advisory Only", "\n".join(m.value for m in at_mal.markdown))

        # 3. HTTP 401 and 403 auth circuit breaker opens cleanly without leaking API secret
        for status_code in (401, 403):
            with self.subTest(status_code=status_code):
                mock_auth = MagicMock()
                mock_auth.models.generate_content.side_effect = genai_errors.APIError(
                    status_code,
                    {"error": {"message": f"invalid key {secret}", "status": "PERMISSION_DENIED"}},
                )
                with patch.dict(
                    os.environ,
                    {"GEMINI_API_KEY": secret, "GEMINI_MAX_CALLS_PER_SESSION": "4"},
                    clear=False,
                ), patch("google.genai.Client", return_value=mock_auth) as mock_client:
                    at_auth = AppTest.from_file(
                        str(PROJECT_ROOT / "dashboard.py"), default_timeout=25
                    )
                    self.addCleanup(attach_test_auth(at_auth).close)
                    at_auth.run()
                    at_auth.sidebar.radio[0].set_value("Motor Analytics").run()
                    next(
                        b for b in at_auth.button if b.key == "ai_btn_builtin_Motor_01"
                    ).click().run()
                    self.assertFalse(at_auth.exception)
                    self.assertEqual(mock_client.call_count, 1)

                    err_text = "\n".join(e.value for e in at_auth.error)
                    self.assertIn("authentication or permissions failed", err_text.lower())
                    self.assertNotIn(secret, err_text)
                    self.assertNotIn(secret, "\n".join(w.value for w in at_auth.warning))
                    self.assertTrue(
                        next(b for b in at_auth.button if b.key == "ai_btn_builtin_Motor_01").disabled
                    )
                    gs = at_auth.session_state["gemini_guard_state"]
                    self.assertTrue(gs["circuit_breaker_open"])
                    self.assertEqual(gs["circuit_breaker_reason"], "auth")
                    self.assertEqual(gs["requests_used"], 1)
                    # Deterministic decision remains visible
                    self.assertIn(
                        "Continue routine scheduled monitoring",
                        "\n".join(m.value for m in at_auth.markdown),
                    )


if __name__ == "__main__":
    unittest.main()
