"""Motor-wise sensor summary statistics for the Machine Health Intelligence Agent.

Provides both file-path loading (backward-compatible) and in-memory
DataFrame statistics computation with safe numeric coercion and blank-ID filtering.
"""

from pathlib import Path
import sys

import pandas as pd

# Allow running this module directly (python src/motor_statistics.py) as well
# as via package import (from src.motor_statistics import ...)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import NUMERIC_COLUMNS, load_sensor_data

STATISTICS_COLUMNS = [
    "motor_id",
    "avg_temperature",
    "max_temperature",
    "avg_vibration",
    "max_vibration",
    "avg_rpm",
    "min_rpm",
    "max_rpm",
]


def calculate_motor_statistics_from_df(df):
    """Compute per-motor summary statistics from an in-memory DataFrame without mutating it."""
    if not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns:
        return pd.DataFrame(columns=STATISTICS_COLUMNS)

    work = df.copy(deep=True)
    # Ignore NaN/None and blank whitespace-only motor IDs safely
    work = work[work["motor_id"].notna()].copy()
    work["motor_id"] = work["motor_id"].astype(str).str.strip()
    work = work[work["motor_id"] != ""].copy()

    if work.empty:
        return pd.DataFrame(columns=STATISTICS_COLUMNS)

    for col in NUMERIC_COLUMNS:
        if col in work.columns:
            coerced = pd.to_numeric(work[col], errors="coerce")
            work[col] = coerced.where(~coerced.isin([float("inf"), float("-inf")]), float("nan"))
        else:
            work[col] = float("nan")

    stats_df = (
        work.groupby("motor_id", as_index=False, sort=True)
        .agg(
            avg_temperature=("temperature", "mean"),
            max_temperature=("temperature", "max"),
            avg_vibration=("vibration", "mean"),
            max_vibration=("vibration", "max"),
            avg_rpm=("rpm", "mean"),
            min_rpm=("rpm", "min"),
            max_rpm=("rpm", "max"),
        )
    )

    for col in ["avg_temperature", "avg_vibration", "avg_rpm"]:
        stats_df[col] = pd.to_numeric(stats_df[col], errors="coerce").round(2)

    return stats_df[STATISTICS_COLUMNS]


def calculate_motor_statistics(file_path):
    """Return a DataFrame with one summary statistics row per motor_id."""
    df = load_sensor_data(file_path)
    return calculate_motor_statistics_from_df(df)


if __name__ == "__main__":
    csv_path = PROJECT_ROOT / "data" / "motor_sensor_data.csv"
    motor_stats = calculate_motor_statistics(csv_path)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    print("=== Motor-Wise Sensor Statistics ===")
    print(motor_stats)
    print()
    print("Total motor rows:", len(motor_stats))
