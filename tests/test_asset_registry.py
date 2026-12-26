"""Phase 2A tests for src/asset_registry.py and parameterized quality/decision schemas."""

from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.asset_registry import (
    ASSET_REGISTRY,
    MOTOR_SPEC,
    PUMP_SPEC,
    AssetSpec,
    _validate_asset_spec,
    build_quality_config_for_asset,
    get_asset_spec,
    list_registered_asset_types,
    normalize_asset_id_frame,
)
from src.data_quality import assess_asset_data_quality, assess_motor_data_quality
from src.maintenance_decision import (
    URGENCY_PRIORITY_INSPECTION,
    URGENCY_ROUTINE_MONITORING,
    URGENCY_VERIFY_TELEMETRY,
    build_maintenance_decision,
    validate_decision_payload,
)


def _make_timestamps(n, start="2026-12-01 08:00:00", step_min=10):
    base = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    return [
        (base + timedelta(minutes=step_min * i)).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n)
    ]


def _make_pump_df(n=14, pump_id="Pump_01"):
    return pd.DataFrame(
        {
            "timestamp": _make_timestamps(n),
            "pump_id": [pump_id] * n,
            "flow_rate": [120.0 + 0.5 * (i % 4) for i in range(n)],
            "discharge_pressure": [8.5 + 0.1 * (i % 3) for i in range(n)],
            "suction_pressure": [1.8 + 0.05 * (i % 3) for i in range(n)],
            "bearing_temperature": [58.0 + 0.2 * (i % 4) for i in range(n)],
            "vibration": [2.2 + 0.05 * (i % 3) for i in range(n)],
        }
    )


class TestAssetRegistryAndParameterization(unittest.TestCase):
    """Verify immutable registry contracts and backward-compatible schema parameterization."""

    def test_registered_specs_and_immutability(self):
        self.assertEqual(list_registered_asset_types(), ("motor", "pump"))
        self.assertEqual(get_asset_spec("MOTOR"), MOTOR_SPEC)
        self.assertEqual(get_asset_spec(" pump "), PUMP_SPEC)

        self.assertEqual(MOTOR_SPEC.id_column, "motor_id")
        self.assertEqual(MOTOR_SPEC.sensor_channels, ("temperature", "vibration", "rpm"))

        self.assertEqual(PUMP_SPEC.id_column, "pump_id")
        self.assertEqual(
            PUMP_SPEC.sensor_channels,
            (
                "flow_rate",
                "discharge_pressure",
                "suction_pressure",
                "bearing_temperature",
                "vibration",
            ),
        )

        with self.assertRaises(FrozenInstanceError):
            PUMP_SPEC.id_column = "other_id"
        with self.assertRaises(TypeError):
            ASSET_REGISTRY["compressor"] = PUMP_SPEC
        with self.assertRaises(TypeError):
            PUMP_SPEC.plausibility_limits["flow_rate"] = (0.0, 999.0)
        with self.assertRaises(ValueError):
            get_asset_spec("turbine")

        # Mutating source dicts/lists after custom AssetSpec creation must not affect spec
        src_bounds = [0.0, 250.0]
        src_limits = {"flow_rate": src_bounds}
        src_units = {"flow_rate": "m3/h"}
        src_dev = {"flow_rate": 20.0}
        src_flat = {"flow_rate": 5}
        src_prov = {"flow_rate": 3}
        src_spike_pct = {"flow_rate": 35.0}
        src_spike_delta = {"flow_rate": 10.0}
        custom_spec = _validate_asset_spec(
            AssetSpec(
                asset_type="pump_custom",
                display_name="Custom Pump",
                id_column="pump_id",
                sensor_channels=("flow_rate",),
                channel_units=src_units,
                plausibility_limits=src_limits,
                deviation_thresholds_pct=src_dev,
                flatline_min_consecutive=src_flat,
                provisional_flatline_min_consecutive=src_prov,
                spike_thresholds_pct=src_spike_pct,
                spike_min_absolute_delta=src_spike_delta,
                default_data_path="data/pump_sensor_data.csv",
            )
        )
        src_bounds[1] = 9999.0
        src_limits["flow_rate"] = (0.0, 9999.0)
        src_units["flow_rate"] = "BAD"
        self.assertEqual(custom_spec.plausibility_limits["flow_rate"], (0.0, 250.0))
        self.assertIsInstance(custom_spec.plausibility_limits["flow_rate"], tuple)
        self.assertEqual(custom_spec.channel_units["flow_rate"], "m3/h")

    def test_validate_asset_spec_rejects_invalid_configs(self):
        with self.assertRaises(ValueError):
            _validate_asset_spec(
                AssetSpec(
                    asset_type="pump",
                    display_name="Bad Pump",
                    id_column="pump_id",
                    sensor_channels=("flow_rate",),
                    channel_units=PUMP_SPEC.channel_units,
                    plausibility_limits={"flow_rate": (100.0, 10.0)},
                    deviation_thresholds_pct=PUMP_SPEC.deviation_thresholds_pct,
                    flatline_min_consecutive=PUMP_SPEC.flatline_min_consecutive,
                    provisional_flatline_min_consecutive=PUMP_SPEC.provisional_flatline_min_consecutive,
                    spike_thresholds_pct=PUMP_SPEC.spike_thresholds_pct,
                    spike_min_absolute_delta=PUMP_SPEC.spike_min_absolute_delta,
                    default_data_path="data/pump_sensor_data.csv",
                )
            )

        with self.assertRaises(ValueError):
            _validate_asset_spec(
                AssetSpec(
                    asset_type="pump",
                    display_name="Bad Prov",
                    id_column="pump_id",
                    sensor_channels=("flow_rate",),
                    channel_units=PUMP_SPEC.channel_units,
                    plausibility_limits=PUMP_SPEC.plausibility_limits,
                    deviation_thresholds_pct=PUMP_SPEC.deviation_thresholds_pct,
                    flatline_min_consecutive={"flow_rate": 5},
                    provisional_flatline_min_consecutive={"flow_rate": 5},
                    spike_thresholds_pct=PUMP_SPEC.spike_thresholds_pct,
                    spike_min_absolute_delta=PUMP_SPEC.spike_min_absolute_delta,
                    default_data_path="data/pump_sensor_data.csv",
                )
            )

    def test_normalize_asset_id_frame_preserves_input_and_contracts(self):
        df_pump = _make_pump_df(4, pump_id=" Pump_A ")
        orig_cols = list(df_pump.columns)
        norm = normalize_asset_id_frame(df_pump, "pump")
        self.assertEqual(list(df_pump.columns), orig_cols)
        self.assertIn("asset_id", norm.columns)
        self.assertEqual(norm["asset_id"].tolist(), ["Pump_A"] * 4)

    def test_motor_backward_compatibility_matches_assess_motor_data_quality(self):
        df_motor = pd.DataFrame(
            {
                "timestamp": _make_timestamps(6),
                "motor_id": ["Motor_01"] * 6,
                "temperature": [60.0, 60.2, 59.9, 60.1, 60.0, 60.2],
                "vibration": [2.0, 2.04, 1.98, 2.02, 2.0, 2.01],
                "rpm": [1450, 1451, 1449, 1450, 1451, 1450],
            }
        )
        q_direct = assess_motor_data_quality(df_motor, motor_id="Motor_01")
        q_asset = assess_asset_data_quality(df_motor, asset_type="motor", asset_id="Motor_01")
        # Documented metadata additions on asset-aware wrapper only:
        self.assertEqual(q_asset["asset_type"], "motor")
        self.assertEqual(q_asset["asset_id"], "Motor_01")
        q_asset_trimmed = {k: v for k, v in q_asset.items() if k not in ("asset_type", "asset_id")}
        self.assertEqual(q_asset_trimmed, q_direct)

    def test_pump_data_quality_recovery_and_decision_parameterization(self):
        df_pump = _make_pump_df(14, pump_id="Pump_01")
        # Row 0 implausible suction_pressure (-5.0 < -0.5), followed by 13 clean rows (>= 12)
        df_pump.loc[0, "suction_pressure"] = -5.0
        q_pump = assess_asset_data_quality(df_pump, asset_type="pump", asset_id="Pump_01")
        self.assertEqual(q_pump["asset_type"], "pump")
        self.assertEqual(q_pump["asset_id"], "Pump_01")
        self.assertEqual(q_pump["issue_counts"]["implausible_readings"], 1)
        self.assertTrue(q_pump["recovery"]["recovery_achieved"])
        self.assertTrue(q_pump["recovery"]["historical_penalties_released"])
        self.assertEqual(q_pump["quality_score"], 100.0)
        self.assertTrue(q_pump["is_analysis_trusted"])

        pump_analysis = {
            "asset_type": "pump",
            "pump_id": "Pump_01",
            "overall_status": "Normal",
            "reading_count": 14,
            "sensor_results": {ch: "Normal Behaviour" for ch in PUMP_SPEC.sensor_channels},
        }
        hist = {"asset_id": "Pump_01", "reading_count": 14, "total_anomalies": 0}
        pers = {"overall_persistence_status": "No Persistent Warning", "sensor_persistence": {}}
        dec_ok = build_maintenance_decision(
            pump_analysis, history=hist, persistence=pers, data_quality=q_pump
        )
        self.assertEqual(dec_ok["motor_id"], "Pump_01")
        self.assertEqual(dec_ok["asset_id"], "Pump_01")
        self.assertEqual(dec_ok["asset_type"], "pump")
        self.assertEqual(dec_ok["urgency"], URGENCY_ROUTINE_MONITORING)
        self.assertEqual(validate_decision_payload(dec_ok), (True, None))

        # Missing one expected pump channel -> Verify Telemetry First
        incomplete_analysis = dict(pump_analysis)
        incomplete_analysis["sensor_results"] = {
            ch: "Normal Behaviour"
            for ch in PUMP_SPEC.sensor_channels
            if ch != "suction_pressure"
        }
        dec_missing_ch = build_maintenance_decision(
            incomplete_analysis, history=hist, persistence=pers, data_quality=q_pump
        )
        self.assertEqual(dec_missing_ch["urgency"], URGENCY_VERIFY_TELEMETRY)

        # Active warning on discharge_pressure with trusted pump telemetry -> Priority Inspection
        warn_analysis = dict(pump_analysis)
        warn_analysis["overall_status"] = "Warning"
        warn_analysis["sensor_results"] = {
            **{ch: "Normal Behaviour" for ch in PUMP_SPEC.sensor_channels},
            "discharge_pressure": "Anomaly Detected",
        }
        dec_warn = build_maintenance_decision(
            warn_analysis, history=hist, persistence=pers, data_quality=q_pump
        )
        self.assertEqual(dec_warn["urgency"], URGENCY_PRIORITY_INSPECTION)

    def test_pump_recovery_and_timestamp_integrity_safeguards_fail_closed(self):
        # 1. Production build_maintenance_decision() rejects pump payload missing recovery metadata
        pump_analysis = {
            "asset_type": "pump",
            "pump_id": "Pump_Safeguard",
            "overall_status": "Normal",
            "reading_count": 14,
            "sensor_results": {ch: "Normal Behaviour" for ch in PUMP_SPEC.sensor_channels},
        }
        hist = {"asset_id": "Pump_Safeguard", "reading_count": 14, "total_anomalies": 0}
        pers = {"overall_persistence_status": "No Persistent Warning", "sensor_persistence": {}}
        dec_no_rec = build_maintenance_decision(
            pump_analysis,
            history=hist,
            persistence=pers,
            data_quality={"asset_type": "pump", "quality_score": 100.0, "quality_category": "Good", "is_analysis_trusted": True},
        )
        self.assertFalse(dec_no_rec["is_analysis_trusted"])
        self.assertEqual(dec_no_rec["urgency"], URGENCY_VERIFY_TELEMETRY)

        # 2. Invalid latest timestamp after 13 clean pump rows blocks recovery & trust
        df_bad_ts = _make_pump_df(14, pump_id="Pump_BadTS")
        df_bad_ts.loc[13, "timestamp"] = "BAD_TIMESTAMP"
        q_bad_ts = assess_asset_data_quality(df_bad_ts, asset_type="pump", asset_id="Pump_BadTS")
        self.assertFalse(q_bad_ts["timestamp_integrity"]["integrity_passed"])
        self.assertFalse(q_bad_ts["recovery"]["recovery_achieved"])
        self.assertFalse(q_bad_ts["is_analysis_trusted"])
        dec_bad_ts = build_maintenance_decision(
            pump_analysis, history=hist, persistence=pers, data_quality=q_bad_ts
        )
        self.assertEqual(dec_bad_ts["urgency"], URGENCY_VERIFY_TELEMETRY)

        # 3. Missing pump_id resolves conservatively without inventing an ID
        missing_id_analysis = {
            "asset_type": "pump",
            "overall_status": "Normal",
            "reading_count": 14,
            "sensor_results": {ch: "Normal Behaviour" for ch in PUMP_SPEC.sensor_channels},
        }
        dec_no_id = build_maintenance_decision(
            missing_id_analysis,
            history={"reading_count": 14, "total_anomalies": 0},
            persistence=pers,
            data_quality=q_bad_ts,
        )
        self.assertEqual(dec_no_id["asset_id"], "Unknown Pump")
        self.assertEqual(dec_no_id["urgency"], URGENCY_VERIFY_TELEMETRY)

    def test_direct_asset_spec_enforces_invariants_and_immutability(self):
        with self.assertRaises(ValueError):
            AssetSpec(
                asset_type="pump",
                display_name="Bad Direct Pump",
                id_column="pump_id",
                sensor_channels=("flow_rate", "flow_rate"),
                channel_units={"flow_rate": "m³/h"},
                plausibility_limits={"flow_rate": (0.0, 500.0)},
                deviation_thresholds_pct={"flow_rate": 20.0},
                flatline_min_consecutive={"flow_rate": 5},
                provisional_flatline_min_consecutive={"flow_rate": 3},
                spike_thresholds_pct={"flow_rate": 35.0},
                spike_min_absolute_delta={"flow_rate": 10.0},
                default_data_path="data/pump_sensor_data.csv",
            )

        direct_spec = AssetSpec(
            asset_type="custom_pump",
            display_name="Valid Direct Pump",
            id_column="pump_id",
            sensor_channels=["flow_rate"],
            channel_units={"flow_rate": "m³/h"},
            plausibility_limits={"flow_rate": [0.0, 500.0]},
            deviation_thresholds_pct={"flow_rate": 20.0},
            flatline_min_consecutive={"flow_rate": 5},
            provisional_flatline_min_consecutive={"flow_rate": 3},
            spike_thresholds_pct={"flow_rate": 35.0},
            spike_min_absolute_delta={"flow_rate": 10.0},
            default_data_path="data/pump_sensor_data.csv",
        )
        self.assertEqual(direct_spec.sensor_channels, ("flow_rate",))
        with self.assertRaises(FrozenInstanceError):
            direct_spec.id_column = "other"
        with self.assertRaises(TypeError):
            direct_spec.channel_units["flow_rate"] = "L/s"

    def test_normalize_asset_id_frame_missing_and_whitespace_handling(self):
        df = pd.DataFrame(
            {
                "timestamp": _make_timestamps(6),
                "pump_id": [" Pump_01 ", None, float("nan"), pd.NA, pd.NaT, "   "],
                "flow_rate": [120.0] * 6,
            }
        )
        orig_values = df["pump_id"].tolist()
        norm = normalize_asset_id_frame(df, "pump")
        self.assertEqual(norm["asset_id"].tolist(), ["Pump_01", None, None, None, None, None])
        self.assertEqual(norm["pump_id"].tolist(), ["Pump_01", None, None, None, None, None])
        self.assertEqual(df["pump_id"].tolist()[:2], orig_values[:2])

    def test_build_quality_config_for_asset_overrides_and_invalid_input(self):
        cfg = build_quality_config_for_asset(
            "pump",
            overrides={"flatline_min_consecutive": {"flow_rate": 7}},
        )
        self.assertEqual(cfg["flatline_min_consecutive"]["flow_rate"], 7)
        self.assertEqual(PUMP_SPEC.flatline_min_consecutive["flow_rate"], 5)

        with self.assertRaises(TypeError):
            build_quality_config_for_asset("pump", overrides="invalid_overrides")


if __name__ == "__main__":
    unittest.main()
