"""Phase 2B tests for pump shared data-quality, timestamp integrity, and recovery contracts."""

from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.asset_registry import PUMP_SPEC
from src.maintenance_decision import (
    URGENCY_ROUTINE_MONITORING,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
    validate_decision_payload,
)
from src.pump_analysis import analyze_single_pump


def _make_ts(n, start="2026-12-01 08:00:00", step_min=10):
    base = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    return [
        (base + timedelta(minutes=step_min * i)).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n)
    ]


def _make_pump_df(n=14, pump_id="Pump_Q1"):
    return pd.DataFrame(
        {
            "timestamp": _make_ts(n),
            "pump_id": [pump_id] * n,
            "flow_rate": [120.0 + 0.5 * (i % 4) for i in range(n)],
            "discharge_pressure": [8.5 + 0.1 * (i % 3) for i in range(n)],
            "suction_pressure": [1.8 + 0.05 * (i % 3) for i in range(n)],
            "bearing_temperature": [58.0 + 0.2 * (i % 4) for i in range(n)],
            "vibration": [2.1 + 0.04 * (i % 3) for i in range(n)],
        }
    )


class TestPumpQualityAndDecisionSafeguards(unittest.TestCase):
    """Verify pump telemetry respects all shared Phase 4F.3/4F.4 safety invariants."""

    def test_invalid_latest_timestamp_blocks_trust_and_fails_closed(self):
        df = _make_pump_df(14, "Pump_BadTS")
        df.loc[13, "timestamp"] = "INVALID_TS"
        res = analyze_single_pump(df, pump_id="Pump_BadTS")
        self.assertFalse(res["timestamp_integrity"]["integrity_passed"])
        self.assertFalse(res["data_quality"]["is_analysis_trusted"])
        self.assertEqual(res["overall_status"], "Insufficient Data")
        self.assertEqual(res["maintenance_decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_pump_12_observation_recovery_restores_trust_and_preserves_findings(self):
        df = _make_pump_df(14, "Pump_Rec")
        df.loc[0, "suction_pressure"] = -5.0  # implausible -> 13 clean rows follow (>= 12)
        res = analyze_single_pump(df, pump_id="Pump_Rec")
        dq = res["data_quality"]
        self.assertEqual(dq["issue_counts"]["implausible_readings"], 1)
        self.assertTrue(dq["recovery"]["recovery_achieved"])
        self.assertTrue(dq["recovery"]["historical_penalties_released"])
        self.assertTrue(dq["is_analysis_trusted"])
        self.assertEqual(res["maintenance_decision"]["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertEqual(validate_decision_payload(res["maintenance_decision"]), (True, None))

        # 11 clean rows after implausible reading must remain Untrusted
        df_11 = _make_pump_df(12, "Pump_Rec11")
        df_11.loc[0, "suction_pressure"] = -5.0
        res_11 = analyze_single_pump(df_11, pump_id="Pump_Rec11")
        self.assertFalse(res_11["data_quality"]["recovery"]["recovery_achieved"])
        self.assertFalse(res_11["data_quality"]["is_analysis_trusted"])
        self.assertEqual(res_11["maintenance_decision"]["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_missing_recovery_metadata_fails_closed_for_pump_decision(self):
        pump_analysis = {
            "asset_type": "pump",
            "pump_id": "Pump_NoRec",
            "overall_status": "Normal",
            "reading_count": 14,
            "sensor_results": {ch: "Normal Behaviour" for ch in PUMP_SPEC.sensor_channels},
        }
        dec = build_maintenance_decision(
            motor_analysis=pump_analysis,
            history={"asset_id": "Pump_NoRec", "reading_count": 14, "total_anomalies": 0},
            persistence={"overall_persistence_status": "No Persistent Warning", "sensor_persistence": {}},
            data_quality={
                "asset_type": "pump",
                "quality_score": 100.0,
                "quality_category": "Good",
                "is_analysis_trusted": True,
            },
            asset_type="pump",
            expected_sensors=PUMP_SPEC.sensor_channels,
        )
        self.assertFalse(dec["is_analysis_trusted"])
        self.assertEqual(dec["urgency"], URGENCY_VERIFY_TELEMETRY)
        self.assertEqual(dec["asset_id"], "Pump_NoRec")


if __name__ == "__main__":
    unittest.main()
