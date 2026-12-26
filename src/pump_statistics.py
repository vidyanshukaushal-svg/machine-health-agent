"""Per-pump and per-sensor statistical summaries for Industrial Pump telemetry.

Computes independent statistics over valid finite readings without mutating
caller DataFrames and handles empty, missing, and invalid inputs safely.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from src.asset_registry import PUMP_SPEC, resolve_asset_id_column
from src.timestamp_utils import prepare_chronological_records


def _coerce_finite_series(series: pd.Series) -> pd.Series:
    """Coerce a Series to finite floats, converting non-numeric/inf values to NaN."""
    coerced = pd.to_numeric(series, errors="coerce")
    return coerced.where(~coerced.isin([float("inf"), float("-inf")]), float("nan"))


def calculate_pump_statistics_from_df(
    df: pd.DataFrame,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute per-pump, per-sensor statistics from an in-memory DataFrame.

    Returns ``{pump_id: {channel: {mean, median, min, max, std, latest_valid_reading,
    observation_count, valid_count, missing_or_invalid_count, availability_pct, unit}}}``.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        return {}

    id_col = resolve_asset_id_column(df, "pump")
    if id_col not in df.columns:
        return {}

    work = df.copy(deep=True)
    work = work[work[id_col].notna()].copy()
    work[id_col] = work[id_col].astype(str).str.strip()
    work = work[work[id_col] != ""].copy()
    if work.empty:
        return {}

    channels = PUMP_SPEC.sensor_channels
    units = PUMP_SPEC.channel_units
    results: dict[str, dict[str, dict[str, Any]]] = {}

    for pump_id in sorted(work[id_col].unique().tolist()):
        sub = work[work[id_col] == pump_id]
        obs_count = int(len(sub))
        pump_stats: dict[str, dict[str, Any]] = {}

        prep = (
            prepare_chronological_records(sub, numeric_columns=channels)
            if "timestamp" in sub.columns
            else None
        )
        ts_meta = prep.get("timestamp_meta") if isinstance(prep, dict) else None
        ordered_records = prep.get("ordered_records", []) if isinstance(prep, dict) else []
        ts_valid_for_latest = bool(
            isinstance(ts_meta, dict)
            and ts_meta.get("integrity_passed") is True
            and ordered_records
        )

        for ch in channels:
            unit = units[ch]
            if ch not in sub.columns:
                pump_stats[ch] = {
                    "mean": None,
                    "median": None,
                    "min": None,
                    "max": None,
                    "std": None,
                    "latest_valid_reading": None,
                    "observation_count": obs_count,
                    "valid_count": 0,
                    "missing_or_invalid_count": obs_count,
                    "availability_pct": 0.0,
                    "unit": unit,
                }
                continue

            numeric = _coerce_finite_series(sub[ch])
            valid = numeric.dropna()
            valid_count = int(len(valid))
            missing_count = obs_count - valid_count
            avail_pct = round((valid_count / obs_count) * 100.0, 2) if obs_count > 0 else 0.0

            if valid_count == 0:
                pump_stats[ch] = {
                    "mean": None,
                    "median": None,
                    "min": None,
                    "max": None,
                    "std": None,
                    "latest_valid_reading": None,
                    "observation_count": obs_count,
                    "valid_count": 0,
                    "missing_or_invalid_count": missing_count,
                    "availability_pct": avail_pct,
                    "unit": unit,
                }
            else:
                std_val = round(float(valid.std(ddof=1)), 4) if valid_count >= 2 else 0.0
                latest_val = None
                if ts_valid_for_latest:
                    for rec in reversed(ordered_records):
                        if rec.get("is_conflicting", False):
                            continue
                        cand = rec["sensors"].get(ch)
                        if cand is not None:
                            latest_val = round(float(cand), 4)
                            break
                pump_stats[ch] = {
                    "mean": round(float(valid.mean()), 4),
                    "median": round(float(valid.median()), 4),
                    "min": round(float(valid.min()), 4),
                    "max": round(float(valid.max()), 4),
                    "std": std_val,
                    "latest_valid_reading": latest_val,
                    "observation_count": obs_count,
                    "valid_count": valid_count,
                    "missing_or_invalid_count": missing_count,
                    "availability_pct": avail_pct,
                    "unit": unit,
                }

        results[pump_id] = pump_stats

    return results


def calculate_pump_statistics_table_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten per-pump statistics into a tabular DataFrame (one row per pump_id/sensor)."""
    columns = [
        "pump_id",
        "sensor",
        "unit",
        "observation_count",
        "valid_count",
        "missing_or_invalid_count",
        "availability_pct",
        "mean",
        "median",
        "min",
        "max",
        "std",
        "latest_valid_reading",
    ]
    nested = calculate_pump_statistics_from_df(df)
    rows = []
    for pump_id, ch_map in nested.items():
        for sensor, stats in ch_map.items():
            rows.append({"pump_id": pump_id, "sensor": sensor, **stats})
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns)


def calculate_pump_statistics(file_path: str | Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load pump telemetry CSV and compute per-pump, per-sensor statistics."""
    df = pd.read_csv(file_path)
    return calculate_pump_statistics_from_df(df)
