"""CSV data loader for the Machine Health Intelligence Agent.

Reads motor sensor CSV files into a validated, type-converted, and sorted
Pandas DataFrame ready for downstream analysis.
"""

from pathlib import Path
import pandas as pd

REQUIRED_COLUMNS = ["timestamp", "motor_id", "temperature", "vibration", "rpm"]
NUMERIC_COLUMNS = ["temperature", "vibration", "rpm"]


def load_sensor_data(file_path):
    """Load, validate, convert, and sort motor sensor readings from a CSV file."""
    # Read the CSV file into a Pandas DataFrame
    df = pd.read_csv(file_path)

    # Verify that every required column is present
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in CSV: {missing_columns}")

    # Convert timestamp strings into real datetime objects
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Failed to convert 'timestamp' to datetime: {exc}") from exc

    if df["timestamp"].isna().any():
        raise ValueError("Column 'timestamp' contains missing or invalid dates.")

    # Convert sensor columns into numeric values (int/float)
    for col in NUMERIC_COLUMNS:
        try:
            df[col] = pd.to_numeric(df[col], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Failed to convert column '{col}' to numeric: {exc}") from exc

        if df[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing or non-numeric values.")

    # Sort chronologically within each motor so history slices stay in time order
    df = df.sort_values(by=["motor_id", "timestamp"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    default_csv = Path(__file__).resolve().parent.parent / "data" / "motor_sensor_data.csv"
    sensor_df = load_sensor_data(default_csv)

    print("=== First Five Rows ===")
    print(sensor_df.head())
    print()
    print("Total rows:", len(sensor_df))
    print("Unique motor IDs:", sensor_df["motor_id"].unique().tolist())
    print()
    print("=== Column Data Types ===")
    print(sensor_df.dtypes)
