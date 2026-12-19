"""Unit tests for V1.3 Phase 1 Deterministic Maintenance Decision Engine."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

import pandas as pd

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
    LOTO_SAFETY_REMINDER,
    URGENCY_ELEVATED_WATCHLIST,
    URGENCY_LEVEL_ORDER,
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_URGENT_REVIEW,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
    build_maintenance_decision_legacy_compat,
)
from src.maintenance_priority import assess_motor_priority
from src.motor_analysis import analyze_motor_with_quality


REQUIRED_OUTPUT_KEYS = {
    "motor_id",
    "overall_status",
    "urgency",
    "urgency_level",
    "is_analysis_trusted",
    "data_quality_score",
    "data_quality_category",
    "persistence_status",
    "persistent_sensors",
    "detected_pattern",
    "recommended_action",
    "deterministic_summary",
    "evidence",
    "reasoning",
    "conflicting_evidence",
    "inspection_checklist",
    "service_context",
    "disclaimer",
}


def _run_pipeline_inputs(df, motor_id, quality_report=None):
    """Run existing read-only pipeline modules to assemble decision inputs cleanly."""
    sub = df[df["motor_id"] == motor_id].sort_values("timestamp")
    fq = quality_report or assess_fleet_data_quality(df)
    mq = fq.get("motor_quality", {}).get(motor_id)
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
    return analysis, hist, dyn, pers, metrics, prio


class TestMaintenanceDecisionEngine(unittest.TestCase):
    """Comprehensive tests covering all 15 V1.3 Phase 1 requirements."""

    def test_builtin_motors_01_02_03_classifications_and_evidence(self):
        df = load_sensor_data(PROJECT_ROOT / "data" / "motor_sensor_data.csv")
        fq = assess_fleet_data_quality(df)

        # 1. Motor_01: Normal, 0 anomalies -> Routine Monitoring
        a1, h1, d1, p1, m1, pr1 = _run_pipeline_inputs(df, "Motor_01", fq)
        dec1 = build_maintenance_decision(a1, h1, d1, p1, sensor_metrics=m1, priority_info=pr1)
        self.assertTrue(REQUIRED_OUTPUT_KEYS.issubset(dec1.keys()))
        self.assertEqual(dec1["motor_id"], "Motor_01")
        self.assertEqual(dec1["overall_status"], "Normal")
        self.assertEqual(dec1["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertEqual(dec1["urgency_level"], 5)
        self.assertEqual(dec1["persistence_status"], "No Persistent Warning")
        self.assertEqual(dec1["conflicting_evidence"], [])

        # 2. Motor_02: Critical, persistent temp & vibration -> Urgent Review
        a2, h2, d2, p2, m2, pr2 = _run_pipeline_inputs(df, "Motor_02", fq)
        dec2 = build_maintenance_decision(a2, h2, d2, p2, sensor_metrics=m2, priority_info=pr2)
        self.assertEqual(dec2["motor_id"], "Motor_02")
        self.assertEqual(dec2["overall_status"], "Critical")
        self.assertEqual(dec2["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(dec2["urgency_level"], 2)
        self.assertEqual(dec2["persistence_status"], "Persistent Warning")
        self.assertEqual(dec2["persistent_sensors"], ["temperature", "vibration"])
        self.assertIn("thermal_vibration", dec2["detected_pattern"])
        ev_text = "\n".join(dec2["evidence"])
        self.assertIn("latest=84.6 °C", ev_text)
        self.assertIn("pct_deviation=24.27%", ev_text)
        self.assertIn("latest=5.3 mm/s", ev_text)
        self.assertIn("consecutive_streak=4 current / 4 max", ev_text)
        self.assertIn("consecutive_streak=7 current / 7 max", ev_text)

        # 3. Motor_03: Warning, short-run vibration spike -> Priority Inspection
        a3, h3, d3, p3, m3, pr3 = _run_pipeline_inputs(df, "Motor_03", fq)
        dec3 = build_maintenance_decision(a3, h3, d3, p3, sensor_metrics=m3, priority_info=pr3)
        self.assertEqual(dec3["motor_id"], "Motor_03")
        self.assertEqual(dec3["overall_status"], "Warning")
        self.assertEqual(dec3["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(dec3["urgency_level"], 3)
        self.assertEqual(dec3["persistence_status"], "No Persistent Warning")
        self.assertEqual(dec3["detected_pattern"], "short_run_vibration_spike")
        self.assertTrue(
            any("2 current / 2 max" in line for line in dec3["evidence"])
        )

    def test_warning_with_persistence_ranks_above_warning_without_persistence(self):
        base_analysis = {
            "motor_name": "M_WARN",
            "overall_status": "Warning",
            "sensor_results": {
                "temperature": "Anomaly Detected",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
            "quality_score": 100.0,
            "quality_category": "Good",
        }
        hist_short = {
            "motor_id": "M_WARN",
            "total_anomalies": 1,
            "anomaly_counts_by_sensor": {"temperature": 1, "vibration": 0, "rpm": 0},
            "sensor_trends": {"temperature": {"direction": "Worsening"}},
        }
        pers_short = {
            "has_persistent_warning": False,
            "overall_persistence_status": "No Persistent Warning",
            "persistent_sensors": [],
            "sensor_persistence": {
                "temperature": {"is_persistent": False, "current_consecutive_anomalies": 1, "max_consecutive_anomalies": 1, "required_count": 3}
            },
        }
        pers_long = {
            "has_persistent_warning": True,
            "overall_persistence_status": "Persistent Warning",
            "persistent_sensors": ["temperature"],
            "sensor_persistence": {
                "temperature": {"is_persistent": True, "current_consecutive_anomalies": 3, "max_consecutive_anomalies": 3, "required_count": 3}
            },
        }

        dec_short = build_maintenance_decision_legacy_compat(base_analysis, history=hist_short, persistence=pers_short)
        dec_pers = build_maintenance_decision_legacy_compat(base_analysis, history=hist_short, persistence=pers_long)
        self.assertEqual(dec_pers["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(dec_short["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertLess(dec_pers["urgency_level"], dec_short["urgency_level"])

    def test_untrusted_insufficient_and_zero_baseline_trigger_verify_telemetry_first(self):
        # 5. Untrusted telemetry (Poor quality) even with Critical raw readings
        untrusted_analysis = {
            "motor_name": "M_POOR",
            "overall_status": "Critical",
            "sensor_results": {
                "temperature": "Anomaly Detected",
                "vibration": "Anomaly Detected",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": False,
            "quality_score": 42.0,
            "quality_category": "Poor",
        }
        dec_untrusted = build_maintenance_decision_legacy_compat(untrusted_analysis)
        self.assertEqual(dec_untrusted["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec_untrusted["urgency_level"], 1)
        self.assertFalse(dec_untrusted["is_analysis_trusted"])
        self.assertTrue(any("UNTRUSTED" in e or "Poor" in e for e in dec_untrusted["conflicting_evidence"]))
        self.assertEqual(dec_untrusted["inspection_checklist"][0]["category"], "Telemetry Verification")

        # 6. Insufficient Data
        ins_analysis = {
            "motor_name": "M_INS",
            "overall_status": "Insufficient Data",
            "sensor_results": {
                "temperature": "Insufficient Data",
                "vibration": "Anomaly Detected",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
        }
        dec_ins = build_maintenance_decision_legacy_compat(ins_analysis)
        self.assertEqual(dec_ins["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec_ins["detected_pattern"], "insufficient_telemetry")
        self.assertTrue(any("Incomplete channel coverage" in c for c in dec_ins["conflicting_evidence"]))

        # 7. Zero Baseline
        zero_analysis = {
            "motor_name": "M_ZERO",
            "overall_status": "Insufficient Data",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Zero Baseline",
            },
            "is_analysis_trusted": True,
        }
        dec_zero = build_maintenance_decision_legacy_compat(zero_analysis)
        self.assertEqual(dec_zero["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec_zero["detected_pattern"], "zero_baseline_telemetry")
        self.assertTrue(any("Zero Baseline" in item["trigger_reason"] for item in dec_zero["inspection_checklist"]))

    def test_recovered_historical_persistence_and_elevated_watchlist(self):
        # 8. Normal latest reading, but historical Persistent Warning occurred and reset
        normal_analysis = {
            "motor_name": "M_RECOV",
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
        hist_rec = {
            "motor_id": "M_RECOV",
            "total_anomalies": 3,
            "anomaly_counts_by_sensor": {"temperature": 0, "vibration": 3, "rpm": 0},
            "sensor_trends": {"vibration": {"direction": "Stable"}},
        }
        pers_rec = {
            "has_persistent_warning": True,
            "overall_persistence_status": "Persistent Warning",
            "persistent_sensors": ["vibration"],
            "sensor_persistence": {
                "vibration": {"is_persistent": True, "current_consecutive_anomalies": 0, "max_consecutive_anomalies": 3, "required_count": 3}
            },
        }
        dec_rec = build_maintenance_decision_legacy_compat(normal_analysis, history=hist_rec, persistence=pers_rec)
        self.assertEqual(dec_rec["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(dec_rec["detected_pattern"], "recovered_historical_persistence")
        self.assertTrue(any("Persistent Warning" in c and "Normal" in c for c in dec_rec["conflicting_evidence"]))
        self.assertTrue(any(item["category"] == "Historical Streak Follow-Up" for item in dec_rec["inspection_checklist"]))

        # Also verify Normal + non-persistent historical anomaly -> Elevated Watchlist
        pers_non = {"has_persistent_warning": False, "overall_persistence_status": "No Persistent Warning", "persistent_sensors": []}
        hist_minor = {"motor_id": "M_RECOV", "total_anomalies": 1, "anomaly_counts_by_sensor": {"vibration": 1}, "sensor_trends": {"vibration": {"direction": "Stable"}}}
        dec_watch = build_maintenance_decision_legacy_compat(normal_analysis, history=hist_minor, persistence=pers_non)
        self.assertEqual(dec_watch["urgency"], URGENCY_ELEVATED_WATCHLIST)

    def test_improving_trend_conflicting_with_critical_status(self):
        # 9. Improving trend must NEVER clear Critical active status
        crit_analysis = {
            "motor_name": "M_CRIT_IMP",
            "overall_status": "Critical",
            "sensor_results": {
                "temperature": "Anomaly Detected",
                "vibration": "Anomaly Detected",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
        }
        hist_imp = {
            "motor_id": "M_CRIT_IMP",
            "total_anomalies": 4,
            "sensor_trends": {
                "temperature": {"direction": "Improving"},
                "vibration": {"direction": "Stable"},
                "rpm": {"direction": "Stable"},
            },
        }
        dec = build_maintenance_decision_legacy_compat(crit_analysis, history=hist_imp)
        self.assertEqual(dec["urgency"], URGENCY_URGENT_REVIEW)
        self.assertTrue(any("Improving trend" in c and "Critical" in c for c in dec["conflicting_evidence"]))

    def test_missing_optional_inputs_missing_evidence_and_malformed_inputs(self):
        # 10 & 11. Minimal analysis only (missing history, dynamics, persistence, metrics) — no fabricated numbers
        minimal = {
            "motor_name": "M_MIN",
            "overall_status": "Warning",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Anomaly Detected",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
        }
        dec_min = build_maintenance_decision_legacy_compat(minimal)
        self.assertEqual(dec_min["urgency"], URGENCY_PRIORITY_INSPECTION)
        ev_str = "\n".join(dec_min["evidence"])
        self.assertNotIn("latest=", ev_str)
        self.assertNotIn("pct_deviation=", ev_str)

        # 12. Malformed / None inputs degrade safely without raising
        for bad in (None, "not-a-dict", [], 123):
            dec_bad = build_maintenance_decision_legacy_compat(
                bad,
                history=bad,
                trend_dynamics=bad,
                persistence=bad,
                sensor_metrics=bad,
                priority_info=bad,
                data_quality=bad,
                service_records=bad,
            )
            self.assertEqual(dec_bad["urgency"], URGENCY_VERIFY_TELEMETRY)
            self.assertEqual(dec_bad["motor_id"], "Unknown Motor")
            self.assertFalse(dec_bad["service_context"]["records_supplied"])

    def test_checklist_structure_ordering_cautious_language_safety_and_disclaimer(self):
        df = load_sensor_data(PROJECT_ROOT / "data" / "motor_sensor_data.csv")
        a2, h2, d2, p2, m2, pr2 = _run_pipeline_inputs(df, "Motor_02")
        dec2 = build_maintenance_decision(a2, h2, d2, p2, sensor_metrics=m2, priority_info=pr2)

        # 13. Checklist ordering, required fields, LOTO reminder, cautious wording, disclaimer
        checklist = dec2["inspection_checklist"]
        self.assertGreaterEqual(len(checklist), 3)
        self.assertEqual(checklist[0]["category"], "Technician Safety Reminder")
        self.assertEqual(checklist[0]["priority"], "Required First")
        self.assertIn("lock-out/tag-out", checklist[0]["check"].lower())
        self.assertIn("not a complete safety procedure", checklist[0]["check"].lower())
        self.assertEqual(checklist[0]["check"], LOTO_SAFETY_REMINDER)

        for item in checklist:
            self.assertEqual(set(item.keys()), {"category", "priority", "check", "trigger_reason"})
            lowered = item["check"].lower()
            self.assertNotIn("bearing failure", lowered)
            self.assertNotIn("has failed", lowered)
            self.assertNotIn("remaining useful life", lowered)

        # Disclaimer meets all 5 required honesty elements
        disc_lower = dec2["disclaimer"].lower()
        self.assertEqual(dec2["disclaimer"], DECISION_DISCLAIMER)
        self.assertIn("prototype decision-support", disc_lower)
        self.assertIn("illustrative", disc_lower)
        self.assertIn("oem", disc_lower)
        self.assertIn("remaining useful life (rul)", disc_lower)
        self.assertIn("do not establish confirmed mechanical faults", disc_lower)

    def test_service_context_default_and_deterministic_repeatability(self):
        df = load_sensor_data(PROJECT_ROOT / "data" / "motor_sensor_data.csv")
        fq = assess_fleet_data_quality(df)
        inputs = _run_pipeline_inputs(df, "Motor_02", fq)

        # 14. Default service_records=None context
        dec_a = build_maintenance_decision(*inputs[:4], sensor_metrics=inputs[4], priority_info=inputs[5])
        self.assertEqual(dec_a["service_context"]["records_supplied"], False)
        self.assertEqual(dec_a["service_context"]["record_count"], 0)
        self.assertIsNone(dec_a["service_context"]["last_service_date"])
        self.assertTrue(len(dec_a["service_context"]["notes"]) >= 1)

        # 15. Strict determinism: repeated calls produce identical dicts
        dec_b = build_maintenance_decision(*inputs[:4], sensor_metrics=inputs[4], priority_info=inputs[5])
        self.assertEqual(dec_a, dec_b)

        # Verify monotonic urgency precedence ordering constant
        self.assertEqual(
            [URGENCY_VERIFY_TELEMETRY, URGENCY_URGENT_REVIEW, URGENCY_PRIORITY_INSPECTION, URGENCY_ELEVATED_WATCHLIST, URGENCY_ROUTINE_MONITORING],
            sorted(URGENCY_LEVEL_ORDER.keys(), key=lambda k: URGENCY_LEVEL_ORDER[k]),
        )

    def test_missing_expected_sensor_channels_trigger_verify_telemetry_first(self):
        # Missing vibration or missing rpm must never classify as Routine Monitoring
        for missing_sensor, present in (
            ("vibration", {"temperature": "Normal Behaviour", "rpm": "Normal Behaviour"}),
            ("rpm", {"temperature": "Normal Behaviour", "vibration": "Normal Behaviour"}),
        ):
            partial = {
                "motor_name": "M_PARTIAL",
                "overall_status": "Normal",
                "sensor_results": present,
                "is_analysis_trusted": True,
            }
            dec = build_maintenance_decision_legacy_compat(partial)
            self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)
            self.assertEqual(dec["detected_pattern"], "incomplete_channel_coverage")
            self.assertTrue(any(missing_sensor in r for r in dec["reasoning"]))
            self.assertTrue(any(missing_sensor in e for e in dec["evidence"]))
            self.assertTrue(any(missing_sensor in item["check"] for item in dec["inspection_checklist"]))

    def test_quality_score_without_category_and_contradictory_or_string_trust_flags(self):
        # Low quality score (< 60.0 fair_min) without quality_category -> Poor & Verify Telemetry First
        low_score_only = {
            "motor_name": "M_LOWSCORE",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
        }
        dec_low = build_maintenance_decision(low_score_only, data_quality={"quality_score": 45.0})
        self.assertEqual(dec_low["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertFalse(dec_low["is_analysis_trusted"])
        self.assertEqual(dec_low["data_quality_category"], "Poor")

        # Contradictory Poor category + explicit is_analysis_trusted=True -> fail closed & log conflict
        dec_contra = build_maintenance_decision(
            low_score_only,
            data_quality={"quality_score": 45.0, "quality_category": "Poor", "is_analysis_trusted": True},
        )
        self.assertEqual(dec_contra["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertFalse(dec_contra["is_analysis_trusted"])
        self.assertTrue(any("Contradictory quality metadata" in c for c in dec_contra["conflicting_evidence"]))

        # String boolean values ("False", "True") must never be treated as trusted booleans via bool(str)
        for str_bool in ("False", "True", "false"):
            dec_str = build_maintenance_decision(
                low_score_only,
                data_quality={"quality_score": 95.0, "quality_category": "Good", "is_analysis_trusted": str_bool},
            )
            self.assertEqual(dec_str["urgency"], URGENCY_VERIFY_TELEMETRY)
            self.assertFalse(dec_str["is_analysis_trusted"])
            self.assertTrue(any("Malformed trust flag" in c for c in dec_str["conflicting_evidence"]))

    def test_infinity_and_malformed_counts_never_crash_or_fabricate_zeros(self):
        analysis = {
            "motor_name": "M_INF",
            "overall_status": "Warning",
            "sensor_results": {
                "temperature": "Anomaly Detected",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
        }
        hist_malformed = {
            "motor_id": "M_INF",
            "total_anomalies": float("inf"),
            "anomaly_counts_by_sensor": {
                "temperature": -float("inf"),
                "vibration": "bad_count",
                "rpm": float("nan"),
            },
            "sensor_trends": {"temperature": {"direction": "Worsening"}},
        }
        pers_malformed = {
            "has_persistent_warning": False,
            "required_count": float("inf"),
            "sensor_persistence": {
                "temperature": {
                    "is_persistent": False,
                    "current_consecutive_anomalies": float("inf"),
                    "max_consecutive_anomalies": "invalid",
                }
            },
        }
        dec = build_maintenance_decision_legacy_compat(analysis, history=hist_malformed, persistence=pers_malformed)
        self.assertEqual(dec["urgency"], URGENCY_PRIORITY_INSPECTION)
        ev_text = "\n".join(dec["evidence"])
        self.assertIn("unavailable anomaly event(s)", ev_text)
        self.assertIn("historical_anomalies=unavailable", ev_text)
        self.assertIn("consecutive_streak=unavailable current / unavailable max", ev_text)
        self.assertNotIn("historical_anomalies=0", ev_text)
        self.assertNotIn("0 anomaly event(s)", ev_text)

    def test_recovered_persistence_alongside_another_active_anomaly_preserved(self):
        # Vibration is actively Warning, while Temperature previously hit Persistent Warning then reset to 0
        analysis = {
            "motor_name": "M_MIX_REC",
            "overall_status": "Warning",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Anomaly Detected",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
        }
        pers = {
            "has_persistent_warning": True,
            "persistent_sensors": ["temperature"],
            "sensor_persistence": {
                "temperature": {"is_persistent": True, "current_consecutive_anomalies": 0, "max_consecutive_anomalies": 3, "required_count": 3},
                "vibration": {"is_persistent": False, "current_consecutive_anomalies": 1, "max_consecutive_anomalies": 1, "required_count": 3},
            },
        }
        dec = build_maintenance_decision_legacy_compat(analysis, persistence=pers)
        self.assertEqual(dec["urgency"], URGENCY_URGENT_REVIEW)
        self.assertTrue(any("Earlier persistent streak on temperature reset/recovered" in c for c in dec["conflicting_evidence"]))

    def test_persistent_without_detail_unknown_channel_reasoning_and_immutability(self):
        # Persistent warning without per-sensor breakdown + Normal latest -> specific reasoning & non-empty checklist
        normal_analysis = {
            "motor_name": "M_NODETAIL",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
        }
        pers_nodetail = {"has_persistent_warning": True, "overall_persistence_status": "Persistent Warning"}
        dec_nd = build_maintenance_decision_legacy_compat(normal_analysis, persistence=pers_nodetail)
        self.assertEqual(dec_nd["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertTrue(len(dec_nd["inspection_checklist"]) >= 2)  # LOTO + Persistent Anomaly Follow-Up
        self.assertIn("historical Persistent Warning flag", dec_nd["reasoning"][0])

        # Normal + worsening vibration only -> reasoning accurately cites worsening trend (not generic persistence)
        hist_worsen = {"sensor_trends": {"vibration": {"direction": "Worsening"}}}
        dec_w = build_maintenance_decision_legacy_compat(normal_analysis, history=hist_worsen)
        self.assertEqual(dec_w["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertIn("worsening sensor trend(s)", dec_w["reasoning"][0])
        self.assertNotIn("recovered historical persistence", dec_w["reasoning"][0])

        # Unknown abnormal channel included with required expected channels -> generic inspection + LOTO
        aux_analysis = {
            "motor_name": "M_AUX",
            "overall_status": "Warning",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
                "bearing_acoustic": "Anomaly Detected",
            },
            "is_analysis_trusted": True,
        }
        dec_aux = build_maintenance_decision_legacy_compat(aux_analysis)
        self.assertEqual(dec_aux["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(dec_aux["inspection_checklist"][0]["category"], "Technician Safety Reminder")
        self.assertTrue(any("bearing_acoustic" in item["check"] for item in dec_aux["inspection_checklist"]))

        # Verify every non-routine decision returns a non-empty checklist and never mutates caller dicts
        df = load_sensor_data(PROJECT_ROOT / "data" / "motor_sensor_data.csv")
        fq = assess_fleet_data_quality(df)
        inputs = _run_pipeline_inputs(df, "Motor_02", fq)
        snapshots = deepcopy(inputs)
        dec2 = build_maintenance_decision(*inputs[:4], sensor_metrics=inputs[4], priority_info=inputs[5])
        self.assertEqual(inputs, snapshots)
        for non_routine_dec in (dec_nd, dec_w, dec_aux, dec2):
            self.assertNotEqual(non_routine_dec["urgency"], URGENCY_ROUTINE_MONITORING)
            self.assertGreater(len(non_routine_dec["inspection_checklist"]), 0)

    def test_reading_count_validation_zero_one_two_missing_malformed_and_infinite(self):
        normal_analysis = {
            "motor_name": "M_RC",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
            "quality_score": 100.0,
            "quality_category": "Good",
        }
        clean_pers = {
            "has_persistent_warning": False,
            "overall_persistence_status": "No Persistent Warning",
            "persistent_sensors": [],
        }

        # 1, 2 & 6. Normal status with all 3 sensors Normal but reading_count 0 or 1 -> Verify Telemetry First
        for count in (0, 1):
            hist = {"motor_id": "M_RC", "reading_count": count, "total_anomalies": 0}
            dec = build_maintenance_decision_legacy_compat(normal_analysis, history=hist, persistence=clean_pers)
            self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)
            self.assertEqual(dec["detected_pattern"], "insufficient_reading_count")
            ev_text = "\n".join(dec["evidence"])
            rs_text = "\n".join(dec["reasoning"])
            self.assertIn(f"Historical reading count: {count}", ev_text)
            self.assertIn("minimum 2", ev_text)
            self.assertIn(f"reading count is {count}", rs_text)
            self.assertTrue(
                any(
                    f"reading count ({count})" in c and "Normal" in c
                    for c in dec["conflicting_evidence"]
                )
            )
            self.assertTrue(
                any(item["category"] == "Telemetry Verification" for item in dec["inspection_checklist"])
            )

        # 3. Reading count of two or more -> preserves Routine Monitoring for clean Normal motor
        for count in (2, 10):
            hist = {"motor_id": "M_RC", "reading_count": count, "total_anomalies": 0}
            dec = build_maintenance_decision_legacy_compat(normal_analysis, history=hist, persistence=clean_pers)
            self.assertEqual(dec["urgency"], URGENCY_ROUTINE_MONITORING)
            self.assertIn(f"Historical reading count: {count}", "\n".join(dec["evidence"]))

        # 4. Missing reading count -> unavailable (not invented), Normal cannot grant Routine Monitoring
        dec_missing = build_maintenance_decision_legacy_compat(
            normal_analysis,
            history={"motor_id": "M_RC", "total_anomalies": 0},
            persistence=clean_pers,
        )
        self.assertNotEqual(dec_missing["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertEqual(dec_missing["urgency"], URGENCY_ELEVATED_WATCHLIST)
        self.assertEqual(dec_missing["detected_pattern"], "reading_count_unavailable")
        self.assertIn("Historical reading count: unavailable", "\n".join(dec_missing["evidence"]))
        self.assertIn("reading count is unavailable", "\n".join(dec_missing["reasoning"]))

        # 5. Malformed, negative, bool, NaN, and infinite reading counts -> unavailable (no crash, no 0)
        for bad_count in ("bad_count", -3, True, 1.5, float("nan"), float("inf"), -float("inf")):
            dec_bad = build_maintenance_decision_legacy_compat(
                normal_analysis,
                history={"motor_id": "M_RC", "reading_count": bad_count, "total_anomalies": 0},
                persistence=clean_pers,
            )
            self.assertNotEqual(dec_bad["urgency"], URGENCY_ROUTINE_MONITORING)
            self.assertEqual(dec_bad["urgency"], URGENCY_ELEVATED_WATCHLIST)
            ev_text = "\n".join(dec_bad["evidence"])
            rs_text = "\n".join(dec_bad["reasoning"])
            self.assertIn("Historical reading count: unavailable", ev_text)
            self.assertNotIn("Historical reading count: 0", ev_text)
            self.assertNotIn("Historical reading count: 2", ev_text)
            self.assertIn("reading count is unavailable", rs_text)

    def test_custom_persistence_threshold_four_propagates_to_all_explanations(self):
        # Single-channel persistent temperature with custom required_count=4 -> Urgent Review
        warn_temp = {
            "motor_name": "M_T4",
            "overall_status": "Warning",
            "sensor_results": {
                "temperature": "Anomaly Detected",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
            "quality_score": 100.0,
            "quality_category": "Good",
        }
        hist4 = {
            "motor_id": "M_T4",
            "reading_count": 10,
            "total_anomalies": 4,
            "anomaly_counts_by_sensor": {"temperature": 4, "vibration": 0, "rpm": 0},
            "sensor_trends": {"temperature": {"direction": "Worsening"}},
        }
        pers4 = {
            "motor_id": "M_T4",
            "reading_count": 10,
            "required_count": 4,
            "has_persistent_warning": True,
            "overall_persistence_status": "Persistent Warning",
            "persistent_sensors": ["temperature"],
            "sensor_persistence": {
                "temperature": {
                    "is_persistent": True,
                    "current_consecutive_anomalies": 4,
                    "max_consecutive_anomalies": 4,
                    "required_count": 4,
                }
            },
        }
        dec4 = build_maintenance_decision_legacy_compat(warn_temp, history=hist4, persistence=pers4)
        self.assertEqual(dec4["urgency"], URGENCY_URGENT_REVIEW)
        ev4 = "\n".join(dec4["evidence"])
        rs4 = "\n".join(dec4["reasoning"])
        chk4 = "\n".join(item["trigger_reason"] for item in dec4["inspection_checklist"])
        self.assertIn("(threshold 4)", ev4)
        self.assertNotIn("(threshold 3)", ev4)
        self.assertIn("4 consecutive", rs4)
        self.assertNotIn(">= 3", rs4)
        self.assertIn(">= 4 consecutive readings", chk4)
        self.assertNotIn(">= 3", chk4)

        # Active Warning with streak=3 below custom threshold 4 -> Priority Inspection citing >=4
        pers4_short = {
            "motor_id": "M_T4",
            "reading_count": 10,
            "required_count": 4,
            "has_persistent_warning": False,
            "overall_persistence_status": "No Persistent Warning",
            "persistent_sensors": [],
            "sensor_persistence": {
                "temperature": {
                    "is_persistent": False,
                    "current_consecutive_anomalies": 3,
                    "max_consecutive_anomalies": 3,
                    "required_count": 4,
                }
            },
        }
        dec4_short = build_maintenance_decision_legacy_compat(warn_temp, history=hist4, persistence=pers4_short)
        self.assertEqual(dec4_short["urgency"], URGENCY_PRIORITY_INSPECTION)
        rs4_short = "\n".join(dec4_short["reasoning"])
        self.assertIn(">=4 consecutive", rs4_short)
        self.assertNotIn(">=3 consecutive", rs4_short)

        # Recovered Normal persistence with custom threshold 4 -> checklist & reasoning cite 4, not 3
        normal_motor = {
            "motor_name": "M_T4_REC",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
        }
        pers4_rec = {
            "motor_id": "M_T4_REC",
            "reading_count": 10,
            "required_count": 4,
            "has_persistent_warning": True,
            "overall_persistence_status": "Persistent Warning",
            "persistent_sensors": ["temperature"],
            "sensor_persistence": {
                "temperature": {
                    "is_persistent": True,
                    "current_consecutive_anomalies": 0,
                    "max_consecutive_anomalies": 4,
                    "required_count": 4,
                }
            },
        }
        dec4_rec = build_maintenance_decision_legacy_compat(normal_motor, history=hist4, persistence=pers4_rec)
        self.assertEqual(dec4_rec["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertIn("4 consecutive", "\n".join(dec4_rec["reasoning"]))
        self.assertNotIn("3 consecutive", "\n".join(dec4_rec["reasoning"]))
        self.assertIn(
            ">= 4 consecutive",
            "\n".join(item["trigger_reason"] for item in dec4_rec["inspection_checklist"]),
        )
        self.assertNotIn(
            ">= 3",
            "\n".join(item["trigger_reason"] for item in dec4_rec["inspection_checklist"]),
        )

    def test_recovered_persistence_requires_max_ge_required_and_current_lt_required(self):
        normal_motor = {
            "motor_name": "M_REC_RULE",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
            "quality_score": 100.0,
            "quality_category": "Good",
        }
        hist = {
            "motor_id": "M_REC_RULE",
            "reading_count": 10,
            "total_anomalies": 5,
            "anomaly_counts_by_sensor": {"vibration": 5},
            "sensor_trends": {"vibration": {"direction": "Stable"}},
        }

        # 1. Required 3, current 4, max 5 -> active qualifying persistence, NOT recovered
        pers_active = {
            "reading_count": 10,
            "required_count": 3,
            "has_persistent_warning": True,
            "overall_persistence_status": "Persistent Warning",
            "persistent_sensors": ["vibration"],
            "sensor_persistence": {
                "vibration": {
                    "is_persistent": True,
                    "current_consecutive_anomalies": 4,
                    "max_consecutive_anomalies": 5,
                    "required_count": 3,
                }
            },
        }
        dec_active = build_maintenance_decision_legacy_compat(normal_motor, history=hist, persistence=pers_active)
        self.assertEqual(dec_active["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(dec_active["detected_pattern"], "flagged_historical_persistence")
        self.assertFalse(any("reset/recovered" in c for c in dec_active["conflicting_evidence"]))
        self.assertFalse(
            any(item["category"] == "Historical Streak Follow-Up" for item in dec_active["inspection_checklist"])
        )
        self.assertTrue(
            any(item["category"] == "Persistent Anomaly Follow-Up" for item in dec_active["inspection_checklist"])
        )

        # 2 & 3. Required 3, current 2 (or 0), max 5 -> recovered historical persistence
        for curr in (2, 0):
            pers_rec = {
                "reading_count": 10,
                "required_count": 3,
                "has_persistent_warning": True,
                "overall_persistence_status": "Persistent Warning",
                "persistent_sensors": ["vibration"],
                "sensor_persistence": {
                    "vibration": {
                        "is_persistent": True,
                        "current_consecutive_anomalies": curr,
                        "max_consecutive_anomalies": 5,
                        "required_count": 3,
                    }
                },
            }
            dec_rec = build_maintenance_decision_legacy_compat(normal_motor, history=hist, persistence=pers_rec)
            self.assertEqual(dec_rec["urgency"], URGENCY_PRIORITY_INSPECTION)
            self.assertEqual(dec_rec["detected_pattern"], "recovered_historical_persistence")
            self.assertTrue(any("reset/recovered" in c for c in dec_rec["conflicting_evidence"]))
            self.assertTrue(
                any(item["category"] == "Historical Streak Follow-Up" for item in dec_rec["inspection_checklist"])
            )

        # 4. Invalid or missing streak counts -> no fabricated recovery
        invalid_streaks = (
            {"is_persistent": True, "current_consecutive_anomalies": None, "max_consecutive_anomalies": 5, "required_count": 3},
            {"is_persistent": True, "current_consecutive_anomalies": "bad", "max_consecutive_anomalies": 5, "required_count": 3},
            {"is_persistent": True, "current_consecutive_anomalies": 0, "max_consecutive_anomalies": None, "required_count": 3},
            {"is_persistent": True, "current_consecutive_anomalies": 0, "max_consecutive_anomalies": float("inf"), "required_count": 3},
        )
        for sp_bad in invalid_streaks:
            pers_bad = {
                "reading_count": 10,
                "required_count": 3,
                "has_persistent_warning": True,
                "overall_persistence_status": "Persistent Warning",
                "persistent_sensors": ["vibration"],
                "sensor_persistence": {"vibration": sp_bad},
            }
            dec_bad = build_maintenance_decision_legacy_compat(normal_motor, history=hist, persistence=pers_bad)
            self.assertNotEqual(dec_bad["detected_pattern"], "recovered_historical_persistence")
            self.assertFalse(any("reset/recovered" in c for c in dec_bad["conflicting_evidence"]))
            self.assertFalse(
                any(item["category"] == "Historical Streak Follow-Up" for item in dec_bad["inspection_checklist"])
            )

    def test_quality_category_normalization_bounds_and_contradictions(self):
        normal_motor = {
            "motor_name": "M_Q",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
        }
        valid_hist = {"motor_id": "M_Q", "reading_count": 10, "total_anomalies": 0}
        clean_pers = {"has_persistent_warning": False, "overall_persistence_status": "No Persistent Warning", "persistent_sensors": []}

        # Lowercase & whitespace recognized categories
        dec_good = build_maintenance_decision_legacy_compat(
            normal_motor,
            history=valid_hist,
            persistence=clean_pers,
            data_quality={"quality_category": "  gOoD  ", "quality_score": 95.0},
        )
        self.assertEqual(dec_good["data_quality_category"], "Good")
        self.assertTrue(dec_good["is_analysis_trusted"])
        self.assertEqual(dec_good["urgency"], URGENCY_ROUTINE_MONITORING)

        dec_fair = build_maintenance_decision_legacy_compat(
            normal_motor,
            history=valid_hist,
            persistence=clean_pers,
            data_quality={"quality_category": "  FAIR ", "quality_score": 72.0},
        )
        self.assertEqual(dec_fair["data_quality_category"], "Fair")
        self.assertTrue(dec_fair["is_analysis_trusted"])
        self.assertEqual(dec_fair["urgency"], URGENCY_ELEVATED_WATCHLIST)

        for cat_in, expected_cat in (
            ("  poor ", "Poor"),
            ("  insufficient   data  ", "Insufficient Data"),
        ):
            dec_untrusted_cat = build_maintenance_decision(
                normal_motor,
                history=valid_hist,
                persistence=clean_pers,
                data_quality={"quality_category": cat_in},
            )
            self.assertEqual(dec_untrusted_cat["data_quality_category"], expected_cat)
            self.assertFalse(dec_untrusted_cat["is_analysis_trusted"])
            self.assertEqual(dec_untrusted_cat["urgency"], URGENCY_VERIFY_TELEMETRY)

        # Unknown / blank categories -> conservatively untrusted
        for unknown_cat in ("Excellent", "   ", 123):
            dec_unk = build_maintenance_decision(
                normal_motor,
                history=valid_hist,
                persistence=clean_pers,
                data_quality={"quality_category": unknown_cat, "quality_score": 95.0, "is_analysis_trusted": True},
            )
            self.assertFalse(dec_unk["is_analysis_trusted"])
            self.assertIsNone(dec_unk["data_quality_category"])
            self.assertEqual(dec_unk["urgency"], URGENCY_VERIFY_TELEMETRY)
            self.assertTrue(dec_unk["conflicting_evidence"])

        # Out-of-range, negative, >100, NaN, and infinite scores -> never Good, always untrusted
        for bad_score in (-1.0, -50, 100.1, 150.0, float("nan"), float("inf"), -float("inf")):
            dec_bad_score = build_maintenance_decision(
                normal_motor,
                history=valid_hist,
                persistence=clean_pers,
                data_quality={"quality_score": bad_score, "is_analysis_trusted": True},
            )
            self.assertFalse(dec_bad_score["is_analysis_trusted"])
            self.assertIsNone(dec_bad_score["data_quality_score"])
            self.assertNotEqual(dec_bad_score["data_quality_category"], "Good")
            self.assertEqual(dec_bad_score["urgency"], URGENCY_VERIFY_TELEMETRY)
            self.assertTrue(dec_bad_score["conflicting_evidence"])

        # Contradictory score vs category vs trust flag
        dec_conflict = build_maintenance_decision(
            normal_motor,
            history=valid_hist,
            persistence=clean_pers,
            data_quality={"quality_category": "good", "quality_score": 40.0, "is_analysis_trusted": True},
        )
        self.assertFalse(dec_conflict["is_analysis_trusted"])
        self.assertEqual(dec_conflict["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertTrue(any("Contradictory quality metadata" in c for c in dec_conflict["conflicting_evidence"]))

    def test_persistence_status_reconciliation_and_contradictions(self):
        warn_motor = {
            "motor_name": "M_PERS_STATUS",
            "overall_status": "Warning",
            "sensor_results": {
                "temperature": "Anomaly Detected",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
            "quality_score": 100.0,
            "quality_category": "Good",
        }
        hist_w = {"motor_id": "M_PERS_STATUS", "reading_count": 10, "total_anomalies": 3}

        # 1. Status-only "Persistent Warning" (including whitespace/case) must not be ignored
        dec_status_only = build_maintenance_decision_legacy_compat(
            warn_motor,
            history=hist_w,
            persistence={"overall_persistence_status": "  persistent warning  "},
        )
        self.assertEqual(dec_status_only["persistence_status"], "Persistent Warning")
        self.assertEqual(dec_status_only["persistent_sensors"], [])
        self.assertEqual(dec_status_only["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(dec_status_only["detected_pattern"], "persistent_thermal_drift")

        # Status-only on Normal motor must trigger Priority Inspection & not fabricate recovery or sensors
        normal_motor = {
            "motor_name": "M_PERS_NORM",
            "overall_status": "Normal",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
            "quality_score": 100.0,
            "quality_category": "Good",
        }
        hist_n = {"motor_id": "M_PERS_NORM", "reading_count": 10, "total_anomalies": 0}
        dec_norm_status_only = build_maintenance_decision_legacy_compat(
            normal_motor,
            history=hist_n,
            persistence={"overall_persistence_status": "Persistent Warning"},
        )
        self.assertEqual(dec_norm_status_only["persistence_status"], "Persistent Warning")
        self.assertEqual(dec_norm_status_only["persistent_sensors"], [])
        self.assertEqual(dec_norm_status_only["urgency"], URGENCY_PRIORITY_INSPECTION)
        self.assertEqual(dec_norm_status_only["detected_pattern"], "flagged_historical_persistence")

        # 2. Consistent "No Persistent Warning" preserved cleanly
        dec_no_pers = build_maintenance_decision_legacy_compat(
            normal_motor,
            history=hist_n,
            persistence={
                "overall_persistence_status": "  no persistent warning ",
                "has_persistent_warning": False,
                "persistent_sensors": [],
            },
        )
        self.assertEqual(dec_no_pers["persistence_status"], "No Persistent Warning")
        self.assertEqual(dec_no_pers["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertEqual(dec_no_pers["conflicting_evidence"], [])

        # 3. Contradictory persistence fields -> preserved conservatively + contradiction exposed
        for bad_pers in (
            {"has_persistent_warning": False, "overall_persistence_status": "Persistent Warning"},
            {"has_persistent_warning": True, "overall_persistence_status": "No Persistent Warning"},
            {"has_persistent_warning": False, "persistent_sensors": ["vibration"]},
        ):
            dec_contra = build_maintenance_decision_legacy_compat(warn_motor, history=hist_w, persistence=bad_pers)
            self.assertEqual(dec_contra["persistence_status"], "Persistent Warning")
            self.assertEqual(dec_contra["urgency"], URGENCY_URGENT_REVIEW)
            self.assertTrue(
                any("Contradictory persistence" in c for c in dec_contra["conflicting_evidence"])
            )

        # 4. Malformed overall_persistence_status on Normal motor -> exposed & blocks Routine Monitoring
        dec_mal_pers = build_maintenance_decision_legacy_compat(
            normal_motor,
            history=hist_n,
            persistence={"overall_persistence_status": "BogusStatus"},
        )
        self.assertEqual(dec_mal_pers["persistence_status"], "Unknown / Malformed")
        self.assertNotEqual(dec_mal_pers["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertEqual(dec_mal_pers["urgency"], URGENCY_ELEVATED_WATCHLIST)
        self.assertTrue(
            any("Unrecognized 'overall_persistence_status'" in c for c in dec_mal_pers["conflicting_evidence"])
        )

    def test_status_only_persistence_with_active_temp_anomaly_includes_generic_followup(self):
        warn_temp = {
            "motor_name": "M_TEMP_PERS_NODETAIL",
            "overall_status": "Warning",
            "sensor_results": {
                "temperature": "Anomaly Detected",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "is_analysis_trusted": True,
            "quality_score": 100.0,
            "quality_category": "Good",
        }
        hist = {"motor_id": "M_TEMP_PERS_NODETAIL", "reading_count": 10, "total_anomalies": 3}
        dec = build_maintenance_decision_legacy_compat(
            warn_temp,
            history=hist,
            persistence={"overall_persistence_status": "Persistent Warning"},
        )
        self.assertEqual(dec["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(dec["persistence_status"], "Persistent Warning")
        self.assertEqual(dec["persistent_sensors"], [])

        checklist = dec["inspection_checklist"]
        thermal_items = [item for item in checklist if item["category"] == "Thermal & Cooling Inspection"]
        followup_items = [item for item in checklist if item["category"] == "Persistent Anomaly Follow-Up"]
        self.assertEqual(len(thermal_items), 1)
        self.assertEqual(len(followup_items), 1)

        followup = followup_items[0]
        self.assertNotIn("temperature", followup["check"].lower())
        self.assertNotIn("temperature", followup["trigger_reason"].lower())
        self.assertIn("without per-sensor breakdown", followup["trigger_reason"].lower())


if __name__ == "__main__":
    unittest.main()
