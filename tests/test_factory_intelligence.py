"""Phase 2C.1 tests for pure Unified Multi-Asset Factory Intelligence orchestration."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.asset_registry import MOTOR_SPEC, PUMP_SPEC
from src.factory_intelligence import (
    analyze_registered_asset,
    build_factory_intelligence_summary,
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


def _ts(n: int, start: str = "2026-12-01 08:00:00", step_min: int = 10) -> list[str]:
    base = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    return [(base + timedelta(minutes=step_min * i)).strftime("%Y-%m-%d %H:%M:%S") for i in range(n)]


def _motor_df(motor_id: str = "Unit_01", n: int = 14, *, warning: bool = False) -> pd.DataFrame:
    temps = [60.0 + 0.1 * (i % 3) for i in range(n)]
    if warning:
        temps[-1] = 88.0
    return pd.DataFrame(
        {
            "timestamp": _ts(n),
            "motor_id": [motor_id] * n,
            "temperature": temps,
            "vibration": [2.0 + 0.03 * (i % 3) for i in range(n)],
            "rpm": [1450.0 + (i % 3) for i in range(n)],
        }
    )


def _pump_df(pump_id: str = "Unit_01", n: int = 14, *, critical: bool = False) -> pd.DataFrame:
    bearing = [58.0 + 0.1 * (i % 3) for i in range(n)]
    vib = [2.1 + 0.03 * (i % 3) for i in range(n)]
    if critical:
        bearing[-3:] = [95.0, 96.0, 97.0]
        vib[-3:] = [5.5, 5.6, 5.7]
    return pd.DataFrame(
        {
            "timestamp": _ts(n),
            "pump_id": [pump_id] * n,
            "flow_rate": [120.0 + 0.4 * (i % 4) for i in range(n)],
            "discharge_pressure": [8.5 + 0.05 * (i % 3) for i in range(n)],
            "suction_pressure": [1.8 + 0.03 * (i % 3) for i in range(n)],
            "bearing_temperature": bearing,
            "vibration": vib,
        }
    )


def _synthetic_entry(
    *,
    asset_type: str,
    asset_id: str,
    overall_status: str,
    is_trusted: bool,
    urgency: str | None,
    quality_score: float = 95.0,
    with_recovery: bool = True,
) -> dict:
    dq = {
        "asset_type": asset_type,
        "quality_score": quality_score,
        "quality_category": "Good" if is_trusted else "Poor",
        "is_analysis_trusted": is_trusted,
        "timestamp_integrity": {"integrity_passed": is_trusted},
    }
    if with_recovery:
        dq["recovery"] = {
            "recovery_required_for_trust": False,
            "recovery_achieved": True,
            "historical_penalties_released": True,
            "clean_observations_since_last_issue": 14,
            "required_clean_observations": 12,
        }
    dec = None
    if urgency is not None:
        channels = PUMP_SPEC.sensor_channels if asset_type == "pump" else MOTOR_SPEC.sensor_channels
        sensor_results = {ch: "Normal Behaviour" for ch in channels}
        if urgency == URGENCY_URGENT_REVIEW:
            sensor_results[channels[0]] = "Anomaly Detected"
            sensor_results[channels[1]] = "Anomaly Detected"
        elif urgency == URGENCY_PRIORITY_INSPECTION:
            sensor_results[channels[0]] = "Anomaly Detected"

        pers_status = "Persistent Warning" if urgency == URGENCY_URGENT_REVIEW else "No Persistent Warning"
        hist_anomalies = 3 if urgency == URGENCY_ELEVATED_WATCHLIST else (2 if urgency == URGENCY_URGENT_REVIEW else 0)
        dec = build_maintenance_decision(
            motor_analysis={
                "asset_type": asset_type,
                "asset_id": asset_id,
                "motor_id": asset_id,
                "overall_status": overall_status,
                "reading_count": 14,
                "sensor_results": sensor_results,
            },
            history={"asset_id": asset_id, "reading_count": 14, "total_anomalies": hist_anomalies},
            persistence={"overall_persistence_status": pers_status, "sensor_persistence": {}},
            data_quality=dq,
            asset_type=asset_type,
            expected_sensors=channels,
        )
    return {
        "asset_type": asset_type,
        "asset_display_name": "Industrial Pump" if asset_type == "pump" else "Electric Motor",
        "asset_id": asset_id,
        "overall_status": overall_status,
        "is_analysis_trusted": is_trusted,
        "data_quality": dq,
        "maintenance_decision": dec,
        "raw_analysis": {"asset_type": asset_type, "asset_id": asset_id, "overall_status": overall_status},
    }


class TestPhase2C1FactoryIntelligence(unittest.TestCase):
    """Verify canonical dispatch, unified contracts, fleet summary, and maintenance queue."""

    def test_motor_and_pump_dispatch_contracts_isolation_and_non_mutation(self):
        df_m = pd.concat([_motor_df("Motor_A", 14), _motor_df("Motor_B", 14, warning=True)], ignore_index=True)
        orig_m = df_m.copy(deep=True)
        res_m = analyze_registered_asset("motor", df_m, asset_id="Motor_A")
        pd.testing.assert_frame_equal(df_m, orig_m)

        self.assertEqual(
            set(res_m.keys()),
            {
                "asset_type",
                "asset_display_name",
                "asset_id",
                "overall_status",
                "is_analysis_trusted",
                "data_quality",
                "maintenance_decision",
                "raw_analysis",
            },
        )
        self.assertEqual(res_m["asset_type"], "motor")
        self.assertEqual(res_m["asset_display_name"], MOTOR_SPEC.display_name)
        self.assertEqual(res_m["asset_id"], "Motor_A")
        self.assertEqual(res_m["overall_status"], "Normal")
        self.assertTrue(res_m["is_analysis_trusted"])
        self.assertEqual(res_m["raw_analysis"]["motor_name"], "Motor_A")
        self.assertEqual(set(res_m["raw_analysis"]["sensor_results"].keys()), set(MOTOR_SPEC.sensor_channels))

        df_p = pd.concat([_pump_df("Pump_A", 14), _pump_df("Pump_B", 14, critical=True)], ignore_index=True)
        orig_p = df_p.copy(deep=True)
        res_p = analyze_registered_asset("pump", df_p, asset_id="Pump_B")
        pd.testing.assert_frame_equal(df_p, orig_p)

        self.assertEqual(res_p["asset_type"], "pump")
        self.assertEqual(res_p["asset_display_name"], PUMP_SPEC.display_name)
        self.assertEqual(res_p["asset_id"], "Pump_B")
        self.assertEqual(res_p["overall_status"], "Critical")
        self.assertTrue(res_p["is_analysis_trusted"])
        self.assertEqual(res_p["maintenance_decision"]["urgency"], URGENCY_URGENT_REVIEW)
        self.assertEqual(set(res_p["raw_analysis"]["sensor_results"].keys()), set(PUMP_SPEC.sensor_channels))

    def test_unknown_type_missing_id_empty_df_and_ambiguous_df_fail_closed(self):
        with self.assertRaises(ValueError):
            analyze_registered_asset("compressor", _motor_df("M1"))

        empty_res = analyze_registered_asset("pump", pd.DataFrame(), asset_id="Pump_Empty")
        self.assertEqual(empty_res["overall_status"], "Insufficient Data")
        self.assertFalse(empty_res["is_analysis_trusted"])
        self.assertEqual(empty_res["maintenance_decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

        missing_id_res = analyze_registered_asset("motor", _motor_df("M1"), asset_id="   ")
        self.assertIsNone(missing_id_res["asset_id"])
        self.assertEqual(missing_id_res["raw_analysis"]["motor_name"], "Unknown Motor")
        self.assertEqual(missing_id_res["overall_status"], "Insufficient Data")
        self.assertFalse(missing_id_res["is_analysis_trusted"])

        ambiguous_df = pd.concat([_pump_df("P1"), _pump_df("P2")], ignore_index=True)
        ambig_res = analyze_registered_asset("pump", ambiguous_df, asset_id=None)
        self.assertIsNone(ambig_res["asset_id"])
        self.assertEqual(ambig_res["raw_analysis"]["pump_id"], "Unknown Pump")
        self.assertEqual(ambig_res["overall_status"], "Insufficient Data")
        self.assertFalse(ambig_res["is_analysis_trusted"])

    def test_summary_preserves_composite_identities_duplicates_and_decision_fallback(self):
        motor_same_id = analyze_registered_asset("motor", _motor_df("Unit_01", 14))
        pump_same_id = analyze_registered_asset("pump", _pump_df("Unit_01", 14, critical=True))

        # Trusted motor bundle without top-level maintenance_decision uses builder fallback
        motor_no_dec = dict(motor_same_id)
        motor_no_dec["maintenance_decision"] = None
        motor_no_dec["raw_analysis"] = {
            k: v for k, v in motor_same_id["raw_analysis"].items() if k != "maintenance_decision"
        }

        summary = build_factory_intelligence_summary(
            [motor_same_id, pump_same_id, motor_no_dec],
            motor_decision_builder=lambda mid, raw: build_maintenance_decision(
                motor_analysis=raw,
                history=raw.get("history"),
                persistence=raw.get("persistence"),
                data_quality=raw.get("data_quality"),
                asset_type="motor",
                expected_sensors=MOTOR_SPEC.sensor_channels,
            ),
        )
        self.assertEqual(summary["total_assets"], 3)
        self.assertEqual(summary["condition_counts"]["Normal"], 2)
        self.assertEqual(summary["condition_counts"]["Critical"], 1)
        self.assertEqual(summary["trusted_count"], 3)
        self.assertEqual(summary["untrusted_count"], 0)
        self.assertTrue(summary["has_duplicate_identities"])
        self.assertEqual(summary["duplicate_identities"], [("motor", "Unit_01")])
        self.assertIn(("motor", "Unit_01"), summary["assets_by_key"])
        self.assertIn(("pump", "Unit_01"), summary["assets_by_key"])

    def test_maintenance_queue_orders_all_five_tiers_and_fails_closed(self):
        # 1. Routine Monitoring (trusted normal motor)
        m_routine = analyze_registered_asset("motor", _motor_df("M_Routine", 14))

        # 2. Elevated Watchlist (trusted pump with historical anomaly + normal latest state)
        df_watch = _pump_df("P_Watch", 16)
        df_watch.loc[3, "bearing_temperature"] = 78.0
        p_watch = analyze_registered_asset("pump", df_watch, asset_id="P_Watch")

        # 3. Priority Inspection (trusted Warning motor)
        m_priority = analyze_registered_asset("motor", _motor_df("M_Priority", 14, warning=True))

        # 4. Urgent Review (trusted Critical persistent pump)
        p_urgent = analyze_registered_asset("pump", _pump_df("P_Urgent", 14, critical=True))

        # 5. Untrusted telemetry (invalid latest timestamp)
        df_untrusted = _pump_df("P_Untrusted", 14)
        df_untrusted.loc[13, "timestamp"] = "INVALID_TS"
        p_untrusted = analyze_registered_asset("pump", df_untrusted, asset_id="P_Untrusted")

        # 6. Missing maintenance decision
        m_no_dec = analyze_registered_asset("motor", _motor_df("M_NoDecision", 14))
        m_no_dec["maintenance_decision"] = None
        m_no_dec["raw_analysis"] = {
            k: v for k, v in m_no_dec["raw_analysis"].items() if k != "maintenance_decision"
        }

        # 7. Missing recovery metadata
        p_no_rec = analyze_registered_asset("pump", _pump_df("P_NoRecovery", 14))
        p_no_rec["data_quality"] = {k: v for k, v in p_no_rec["data_quality"].items() if k != "recovery"}

        summary = build_factory_intelligence_summary(
            [m_routine, p_watch, m_priority, p_urgent, p_untrusted, m_no_dec, p_no_rec]
        )
        q = summary["maintenance_queue"]
        self.assertEqual(len(q), 7)
        # First 3 must all be Verify Telemetry First (untrusted / missing decision / missing recovery)
        self.assertEqual([r["urgency"] for r in q[:3]], [URGENCY_VERIFY_TELEMETRY] * 3)
        self.assertEqual({r["asset_id"] for r in q[:3]}, {"P_Untrusted", "M_NoDecision", "P_NoRecovery"})
        self.assertEqual([r["asset_id"] for r in q[3:]], ["P_Urgent", "M_Priority", "P_Watch", "M_Routine"])
        self.assertEqual(
            [r["urgency"] for r in q[3:]],
            [
                URGENCY_URGENT_REVIEW,
                URGENCY_PRIORITY_INSPECTION,
                URGENCY_ELEVATED_WATCHLIST,
                URGENCY_ROUTINE_MONITORING,
            ],
        )

    def test_unidentified_assets_remain_separate_untrusted_and_not_duplicates(self):
        m_unk1 = analyze_registered_asset("motor", _motor_df("M1"), asset_id=None)
        # Force missing-ID motor via blank asset_id
        m_unk1 = analyze_registered_asset("motor", _motor_df("M1"), asset_id=" ")
        m_unk2 = analyze_registered_asset("motor", _motor_df("M2"), asset_id="")
        p_unk1 = analyze_registered_asset("pump", _pump_df("P1"), asset_id="   ")
        p_unk2 = analyze_registered_asset("pump", _pump_df("P2"), asset_id=None)
        # Note: single-pump df with asset_id=None resolves P2; use ambiguous df for unidentified pump
        p_unk2 = analyze_registered_asset(
            "pump", pd.concat([_pump_df("P2"), _pump_df("P3")], ignore_index=True), asset_id=None
        )
        m_valid_1 = analyze_registered_asset("motor", _motor_df("Motor_Dup", 14))
        m_valid_2 = analyze_registered_asset("motor", _motor_df("Motor_Dup", 14))

        summary = build_factory_intelligence_summary(
            [m_unk1, m_unk2, p_unk1, p_unk2, m_valid_1, m_valid_2]
        )
        self.assertEqual(summary["total_assets"], 6)
        self.assertEqual(summary["unidentified_count"], 4)
        self.assertEqual(len(summary["unidentified_assets"]), 4)
        self.assertEqual(summary["duplicate_identities"], [("motor", "Motor_Dup")])
        self.assertNotIn(("motor", None), summary["assets_by_key"])
        self.assertNotIn(("pump", None), summary["assets_by_key"])
        self.assertEqual(summary["untrusted_count"], 4)
        self.assertEqual(summary["trusted_count"], 2)

        unid_queue = [r for r in summary["maintenance_queue"] if r["asset_id"] is None]
        self.assertEqual(len(unid_queue), 4)
        for row in unid_queue:
            self.assertFalse(row["is_analysis_trusted"])
            self.assertEqual(row["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(
            [r["asset_label"] for r in unid_queue],
            ["Unknown Motor", "Unknown Motor", "Unknown Pump", "Unknown Pump"],
        )

    def test_maintenance_queue_sorting_with_none_and_string_asset_ids(self):
        m_unid = analyze_registered_asset("motor", _motor_df("M_Tmp", 14), asset_id="  ")
        m_ident = analyze_registered_asset("motor", pd.DataFrame(), asset_id="Motor_01")

        # Align quality_score, trust, and urgency so sorting exercises the asset_id tie-breaker
        self.assertIsNone(m_unid["asset_id"])
        self.assertEqual(m_ident["asset_id"], "Motor_01")
        self.assertFalse(m_unid["is_analysis_trusted"])
        self.assertFalse(m_ident["is_analysis_trusted"])
        self.assertEqual(
            m_unid["data_quality"]["quality_score"],
            m_ident["data_quality"]["quality_score"],
        )

        summary_a = build_factory_intelligence_summary([m_unid, m_ident])
        summary_b = build_factory_intelligence_summary([m_ident, m_unid])
        q_a = summary_a["maintenance_queue"]
        q_b = summary_b["maintenance_queue"]

        self.assertEqual(len(q_a), 2)
        self.assertEqual(q_a, q_b)
        self.assertIsNone(q_a[0]["asset_id"])
        self.assertEqual(q_a[1]["asset_id"], "Motor_01")
        self.assertFalse(q_a[0]["is_analysis_trusted"])
        self.assertEqual(q_a[0]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_bundle_adapter_dashboard_and_reporting_parity(self):
        from src.factory_dashboard_views import build_factory_overview_summary
        from src.factory_intelligence import build_factory_summary_from_bundles
        from src.report_generator import build_factory_report_data

        m_unit = analyze_registered_asset("motor", _motor_df("Unit_01", 14))
        m_warn = analyze_registered_asset("motor", _motor_df("Motor_Warn", 14, warning=True))
        m_unk = analyze_registered_asset("motor", _motor_df("M_Tmp", 14), asset_id=" ")
        p_unit = analyze_registered_asset("pump", _pump_df("Unit_01", 14, critical=True))
        p_unk = analyze_registered_asset("pump", _pump_df("P_Tmp", 14), asset_id=None)
        # Use ambiguous df so p_unk has asset_id=None
        p_unk = analyze_registered_asset(
            "pump", pd.concat([_pump_df("P_A"), _pump_df("P_B")], ignore_index=True), asset_id=None
        )

        motor_bundle = {
            "error": None,
            "motor_analyses": {
                "Unit_01": m_unit["raw_analysis"],
                "Motor_Warn": m_warn["raw_analysis"],
                "": m_unk["raw_analysis"],
            },
        }
        pump_bundle = {
            "error": None,
            "pump_analyses": {
                "Unit_01": p_unit["raw_analysis"],
                None: p_unk["raw_analysis"],
            },
        }

        core = build_factory_summary_from_bundles(motor_bundle, pump_bundle)
        ui = build_factory_overview_summary(motor_bundle, pump_bundle)
        rep = build_factory_report_data(motor_bundle, pump_bundle)

        self.assertEqual(ui["total_assets"], core["total_assets"])
        self.assertEqual(rep["total_assets"], core["total_assets"])
        self.assertEqual(ui["total_motors"], 3)
        self.assertEqual(rep["motor_count"], 3)
        self.assertEqual(ui["total_pumps"], 2)
        self.assertEqual(rep["pump_count"], 2)
        self.assertEqual(ui["condition_counts"], core["condition_counts"])
        self.assertEqual(rep["condition_counts"], core["condition_counts"])
        self.assertEqual(ui["trusted_count"], core["trusted_count"])
        self.assertEqual(rep["trusted_count"], core["trusted_count"])
        self.assertEqual(ui["untrusted_count"], core["untrusted_count"])
        self.assertEqual(rep["untrusted_count"], core["untrusted_count"])
        self.assertEqual(ui["urgency_counts"], core["urgency_counts"])
        self.assertEqual(rep["urgency_counts"], core["urgency_counts"])
        self.assertEqual(core["unidentified_count"], 2)
        self.assertEqual(core["duplicate_identities"], [])

        # Existing maintenance_decision fallback works even when motor_decision_builder=None
        self.assertEqual(ui["urgency_counts"][URGENCY_ROUTINE_MONITORING], 1)
        self.assertEqual(ui["urgency_counts"][URGENCY_PRIORITY_INSPECTION], 1)
        self.assertEqual(ui["urgency_counts"][URGENCY_URGENT_REVIEW], 1)
        self.assertEqual(ui["urgency_counts"][URGENCY_VERIFY_TELEMETRY], 2)

        # Empty motor and pump bundles
        empty_ui = build_factory_overview_summary({"error": None, "motor_analyses": {}}, None)
        empty_rep = build_factory_report_data({"error": None, "motor_analyses": {}}, None)
        self.assertEqual(empty_ui["total_assets"], 0)
        self.assertEqual(empty_rep["total_assets"], 0)
        self.assertEqual(empty_ui["condition_counts"], empty_rep["condition_counts"])
        self.assertEqual(empty_ui["urgency_counts"], empty_rep["urgency_counts"])


if __name__ == "__main__":
    unittest.main()
