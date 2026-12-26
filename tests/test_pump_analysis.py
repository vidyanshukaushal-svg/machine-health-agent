"""Phase 2B tests for pump loading, schema, statistics, analysis, and visualization."""

from datetime import datetime, timedelta
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.asset_registry import PUMP_SPEC
from src.pump_analysis import (
    analyze_pump_fleet,
    analyze_single_pump,
    load_pump_sensor_data,
)
from src.pump_statistics import (
    calculate_pump_statistics_from_df,
    calculate_pump_statistics_table_from_df,
)
from src.pump_visualization import create_pump_charts_from_df


def _make_ts(n, start="2026-12-01 08:00:00", step_min=10):
    base = datetime.strptime(start, "%Y-%m-%d %H:%M:%S")
    return [
        (base + timedelta(minutes=step_min * i)).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n)
    ]


def _make_clean_pump_df(pump_id="Pump_A", n=14):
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


class TestPumpLoadingStatisticsAndAnalysis(unittest.TestCase):
    """Validate pump CSV loading, independent statistics, fleet isolation, and charts."""

    def test_load_default_simulated_pump_dataset_and_analyze_scenarios(self):
        csv_path = PROJECT_ROOT / PUMP_SPEC.default_data_path
        df = load_pump_sensor_data(csv_path, strict=True)
        self.assertEqual(sorted(df["pump_id"].unique().tolist()), ["Pump_01", "Pump_02", "Pump_03"])

        fleet = analyze_pump_fleet(df)
        self.assertEqual(set(fleet.keys()), {"Pump_01", "Pump_02", "Pump_03"})

        p1 = fleet["Pump_01"]
        self.assertEqual(p1["asset_type"], "pump")
        self.assertEqual(p1["pump_id"], "Pump_01")
        self.assertEqual(p1["overall_status"], "Normal")
        self.assertTrue(p1["data_quality"]["is_analysis_trusted"])
        self.assertEqual(p1["maintenance_decision"]["urgency"], "Routine Monitoring")

        # Pump_02: rising bearing_temperature + vibration
        p2 = fleet["Pump_02"]
        self.assertEqual(p2["overall_status"], "Critical")
        self.assertEqual(p2["sensor_results"]["bearing_temperature"], "Anomaly Detected")
        self.assertEqual(p2["sensor_results"]["vibration"], "Anomaly Detected")
        self.assertEqual(p2["persistence_results"]["overall_persistence_status"], "Persistent Warning")
        self.assertEqual(p2["maintenance_decision"]["urgency"], "Urgent Review")

        # Pump_03: reduced flow_rate & suction/discharge pressure drop
        p3 = fleet["Pump_03"]
        self.assertEqual(p3["overall_status"], "Critical")
        self.assertEqual(p3["sensor_results"]["flow_rate"], "Anomaly Detected")
        self.assertEqual(p3["sensor_results"]["suction_pressure"], "Anomaly Detected")
        self.assertEqual(p3["persistence_results"]["overall_persistence_status"], "Persistent Warning")
        self.assertEqual(p3["maintenance_decision"]["urgency"], "Urgent Review")

    def test_missing_required_columns_and_invalid_numeric_handled_safely(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad_pump.csv"
            bad_csv.write_text("timestamp,pump_id,flow_rate\n2026-12-01 08:00:00,P1,120.0\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_pump_sensor_data(bad_csv, strict=True)

            dirty_csv = Path(tmpdir) / "dirty_pump.csv"
            dirty_csv.write_text(
                "timestamp,pump_id,flow_rate,discharge_pressure,suction_pressure,bearing_temperature,vibration\n"
                "2026-12-01 08:00:00,P1,120.0,8.5,1.8,58.0,2.1\n"
                "2026-12-01 08:10:00,P1,BAD_NUM,8.5,1.8,58.0,2.1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_pump_sensor_data(dirty_csv, strict=True)
            raw_df = load_pump_sensor_data(dirty_csv, strict=False)
            self.assertEqual(len(raw_df), 2)

    def test_pump_isolation_statistics_and_empty_handling(self):
        df_a = _make_clean_pump_df("Pump_A", 10)
        df_b = _make_clean_pump_df("Pump_B", 10)
        df_b["flow_rate"] = [250.0 + i for i in range(10)]
        df_b["bearing_temperature"] = df_b["bearing_temperature"].astype(object)
        df_b.loc[2, "bearing_temperature"] = "ERR"
        df_b.loc[3, "vibration"] = float("inf")
        combined = pd.concat([df_a, df_b], ignore_index=True)

        stats = calculate_pump_statistics_from_df(combined)
        self.assertEqual(set(stats.keys()), {"Pump_A", "Pump_B"})
        self.assertAlmostEqual(stats["Pump_A"]["flow_rate"]["mean"], 120.65, places=2)
        self.assertEqual(stats["Pump_B"]["bearing_temperature"]["valid_count"], 9)
        self.assertEqual(stats["Pump_B"]["bearing_temperature"]["missing_or_invalid_count"], 1)
        self.assertEqual(stats["Pump_B"]["vibration"]["valid_count"], 9)

        table = calculate_pump_statistics_table_from_df(combined)
        self.assertEqual(len(table), 10)

        # Empty DataFrame safety
        self.assertEqual(calculate_pump_statistics_from_df(pd.DataFrame()), {})
        empty_res = analyze_single_pump(pd.DataFrame(), pump_id="Pump_Empty")
        self.assertEqual(empty_res["overall_status"], "Insufficient Data")
        self.assertEqual(empty_res["maintenance_decision"]["urgency"], "Verify Telemetry First")

    def test_pump_visualization_five_channels_and_empty_safety(self):
        df = _make_clean_pump_df("Pump_V1", 8)
        fleet = analyze_pump_fleet(df)
        figs = create_pump_charts_from_df(df, analysis_results=fleet)
        self.assertEqual(set(figs.keys()), set(PUMP_SPEC.sensor_channels))
        for ch, fig in figs.items():
            self.assertIn(PUMP_SPEC.channel_units[ch], fig.layout.yaxis.title.text)

        empty_figs = create_pump_charts_from_df(pd.DataFrame())
        self.assertEqual(set(empty_figs.keys()), set(PUMP_SPEC.sensor_channels))

    def test_out_of_order_shuffling_preserves_trends_persistence_statistics_and_isolation(self):
        csv_path = PROJECT_ROOT / PUMP_SPEC.default_data_path
        df_sorted = load_pump_sensor_data(csv_path, strict=True)
        # Re-read raw string timestamps to compare sorted vs shuffled identically
        df_sorted["timestamp"] = df_sorted["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        df_shuffled = df_sorted.sample(frac=1.0, random_state=42).reset_index(drop=True)

        fleet_sorted = analyze_pump_fleet(df_sorted)
        fleet_shuffled = analyze_pump_fleet(df_shuffled)

        self.assertEqual(set(fleet_sorted.keys()), set(fleet_shuffled.keys()))
        for pid in ("Pump_01", "Pump_02", "Pump_03"):
            self.assertEqual(fleet_shuffled[pid]["overall_status"], fleet_sorted[pid]["overall_status"])
            self.assertEqual(fleet_shuffled[pid]["sensor_results"], fleet_sorted[pid]["sensor_results"])
            self.assertEqual(fleet_shuffled[pid]["persistence_results"], fleet_sorted[pid]["persistence_results"])
            self.assertEqual(fleet_shuffled[pid]["statistics"], fleet_sorted[pid]["statistics"])
            self.assertEqual(
                fleet_shuffled[pid]["maintenance_decision"]["urgency"],
                fleet_sorted[pid]["maintenance_decision"]["urgency"],
            )
            for ch in PUMP_SPEC.sensor_channels:
                self.assertEqual(
                    fleet_shuffled[pid]["trend_results"][ch]["direction"],
                    fleet_sorted[pid]["trend_results"][ch]["direction"],
                )

        # Latest valid reading must follow latest valid timestamp, not arrival order
        df_ooo = _make_clean_pump_df("Pump_Latest", 4)
        df_ooo["bearing_temperature"] = [55.0, 56.0, 57.0, 72.5]
        # Reverse row order so 72.5 (10:30 -> 08:30) is at row 0
        df_rev = df_ooo.iloc[::-1].reset_index(drop=True)
        stats_rev = calculate_pump_statistics_from_df(df_rev)
        self.assertEqual(stats_rev["Pump_Latest"]["bearing_temperature"]["latest_valid_reading"], 72.5)

        # Invalid latest timestamp must yield latest_valid_reading=None and fail closed
        df_bad_ts = _make_clean_pump_df("Pump_BadLatest", 6)
        df_bad_ts.loc[5, "timestamp"] = "NOT_A_TS"
        stats_bad = calculate_pump_statistics_from_df(df_bad_ts)
        self.assertIsNone(stats_bad["Pump_BadLatest"]["bearing_temperature"]["latest_valid_reading"])
        res_bad = analyze_single_pump(df_bad_ts, pump_id="Pump_BadLatest")
        self.assertFalse(res_bad["data_quality"]["is_analysis_trusted"])
        self.assertEqual(res_bad["trend_results"]["bearing_temperature"]["direction"], "Insufficient Data")
        self.assertEqual(res_bad["persistence_results"]["overall_persistence_status"], "No Persistent Warning")

    def test_missing_pump_identifiers_and_non_mutation(self):
        from src.pump_analysis import _resolve_pump_id

        df_missing = pd.DataFrame(
            {
                "timestamp": _make_ts(5),
                "pump_id": [None, float("nan"), pd.NA, pd.NaT, "   "],
                "flow_rate": [120.0] * 5,
                "discharge_pressure": [8.5] * 5,
                "suction_pressure": [1.8] * 5,
                "bearing_temperature": [58.0] * 5,
                "vibration": [2.1] * 5,
            }
        )
        orig_ids = df_missing["pump_id"].tolist()
        self.assertEqual(_resolve_pump_id(df_missing, None), "Unknown Pump")
        self.assertEqual(_resolve_pump_id(df_missing, "  "), "Unknown Pump")
        self.assertEqual(analyze_pump_fleet(df_missing), {})
        self.assertEqual(df_missing["pump_id"].tolist()[:2], orig_ids[:2])

        df_mixed = _make_clean_pump_df(" Pump_Real ", 6)
        df_mixed["pump_id"] = df_mixed["pump_id"].astype(object)
        df_mixed.loc[0, "pump_id"] = pd.NA
        df_mixed.loc[1, "pump_id"] = pd.NaT
        fleet = analyze_pump_fleet(df_mixed)
        self.assertEqual(set(fleet.keys()), {"Pump_Real"})

    def test_load_pump_sensor_data_asset_id_and_conflict_rejection(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            asset_csv = Path(tmpdir) / "asset_id_pump.csv"
            asset_csv.write_text(
                "timestamp,asset_id,flow_rate,discharge_pressure,suction_pressure,bearing_temperature,vibration\n"
                "2026-12-01 08:10:00, Pump_X ,121.0,8.6,1.8,58.2,2.1\n"
                "2026-12-01 08:00:00, Pump_X ,120.0,8.5,1.8,58.0,2.1\n",
                encoding="utf-8",
            )
            loaded = load_pump_sensor_data(asset_csv, strict=True)
            self.assertEqual(loaded["pump_id"].tolist(), ["Pump_X", "Pump_X"])
            self.assertEqual(loaded["asset_id"].tolist(), ["Pump_X", "Pump_X"])
            self.assertEqual(loaded["flow_rate"].tolist(), [120.0, 121.0])

            no_id_csv = Path(tmpdir) / "no_id.csv"
            no_id_csv.write_text(
                "timestamp,flow_rate,discharge_pressure,suction_pressure,bearing_temperature,vibration\n"
                "2026-12-01 08:00:00,120.0,8.5,1.8,58.0,2.1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_pump_sensor_data(no_id_csv, strict=True)

            conflict_csv = Path(tmpdir) / "conflict_id.csv"
            conflict_csv.write_text(
                "timestamp,pump_id,asset_id,flow_rate,discharge_pressure,suction_pressure,bearing_temperature,vibration\n"
                "2026-12-01 08:00:00,Pump_A,Pump_B,120.0,8.5,1.8,58.0,2.1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_pump_sensor_data(conflict_csv, strict=True)

    def test_analyze_single_pump_reuses_chronological_prep_with_identical_results(self):
        from unittest.mock import patch
        import src.pump_analysis as pa

        df = _make_clean_pump_df("Pump_Prep", 14)
        baseline = analyze_single_pump(df, pump_id="Pump_Prep")
        with patch.object(pa, "prepare_chronological_records", wraps=pa.prepare_chronological_records) as spy_prep:
            reused = analyze_single_pump(df, pump_id="Pump_Prep")
            self.assertEqual(spy_prep.call_count, 1)
        self.assertEqual(reused["overall_status"], baseline["overall_status"])
        self.assertEqual(reused["sensor_results"], baseline["sensor_results"])
        self.assertEqual(reused["maintenance_decision"], baseline["maintenance_decision"])

    def test_pump_visualization_mixed_format_and_invalid_timestamps(self):
        df = pd.DataFrame(
            {
                "timestamp": [
                    "2026-12-01T08:20:00.250000",
                    "BAD_TS",
                    "2026-12-01 08:00:00",
                    "2026-12-01 08:10:00",
                ],
                "pump_id": ["Pump_V2"] * 4,
                "flow_rate": [122.0, 999.0, 120.0, 121.0],
                "discharge_pressure": [8.7, 9.9, 8.5, 8.6],
                "suction_pressure": [1.9, 2.5, 1.8, 1.85],
                "bearing_temperature": [58.4, 90.0, 58.0, 58.2],
                "vibration": [2.2, 9.0, 2.1, 2.15],
            }
        )
        figs = create_pump_charts_from_df(df)
        flow_trace = figs["flow_rate"].data[0]
        self.assertEqual(list(flow_trace.y), [120.0, 121.0, 122.0])


if __name__ == "__main__":
    unittest.main()
