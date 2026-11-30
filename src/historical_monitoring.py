"""Historical machine monitoring and anomaly timeline for the Machine Health Agent.

Reuses existing anomaly detection and health classification modules to track
per-timestamp sensor anomalies, trend directions, and status progression.
All outputs are demonstration analytics, not validated failure predictions.
"""

import math
import pandas as pd

from src.anomaly_detection import detect_percentage_anomaly
from src.motor_health import analyze_motor_health
from src.persistence_detection import detect_persistent_warning
from src.sensor_analysis import calculate_average, calculate_percentage_deviation
from src.trend_detection import analyze_channel_dynamics

# Existing demonstration percentage thresholds (kept consistent with src.motor_analysis)
DEFAULT_THRESHOLDS = {
    "temperature": 15,
    "vibration": 20,
    "rpm": 5,
}

TREND_MIN_READINGS = 4
DEFAULT_PERSISTENCE_REQUIRED_COUNT = 3


def _parse_finite_float(item):
    """Return finite float value for one item, or None if bool/missing/non-finite."""
    if isinstance(item, bool) or item is None:
        return None
    try:
        num = float(item)
    except (TypeError, ValueError):
        return None
    if math.isfinite(num):
        return num
    return None


def _extract_valid_floats(values):
    """Return finite float values from an iterable, safely skipping invalid items."""
    valid = []
    for item in values:
        num = _parse_finite_float(item)
        if num is not None:
            valid.append(num)
    return valid


def _prepare_motor_dataframe(motor_df):
    """Copy, validate timestamps, and chronologically sort a motor DataFrame."""
    if motor_df is None or not isinstance(motor_df, pd.DataFrame) or motor_df.empty:
        return pd.DataFrame()
    if "timestamp" not in motor_df.columns:
        return pd.DataFrame()

    work = motor_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.dropna(subset=["timestamp"])
    if work.empty:
        return pd.DataFrame()

    # Use mergesort so duplicate timestamps keep their original arrival order
    work = work.sort_values(by="timestamp", kind="mergesort").reset_index(drop=True)
    return work


def _valid_prefix_for_row(work, row_idx, sensor_name):
    """Return valid numeric readings from row 0..row_idx if row_idx itself is valid."""
    if sensor_name not in work.columns:
        return []

    raw_current = work.iloc[row_idx][sensor_name]
    if _parse_finite_float(raw_current) is None:
        return []

    raw_slice = work.iloc[: row_idx + 1][sensor_name].tolist()
    return _extract_valid_floats(raw_slice)


def _scan_incremental_history(work, thresholds, include_status_history=True):
    """Scan a chronologically prepared motor DataFrame in O(N) using running baselines.

    Uses left-to-right summation identical to Python's sum() so prior averages,
    zero-baseline handling, rounded % deviations, and anomaly triggers match the
    expanding-prefix baseline calculation bit-for-bit.
    """
    row_count = len(work)
    if row_count == 0:
        return [], []

    timestamps = work["timestamp"].tolist()
    motor_ids = work["motor_id"].tolist() if "motor_id" in work.columns else None
    sensor_specs = list(thresholds.items())
    sensor_columns = {
        sensor_name: (work[sensor_name].tolist() if sensor_name in work.columns else None)
        for sensor_name, _ in sensor_specs
    }

    # Seed running sums with int 0 identically to Python sum() left-to-right accumulation
    running_sums = {sensor_name: 0 for sensor_name, _ in sensor_specs}
    valid_counts = {sensor_name: 0 for sensor_name, _ in sensor_specs}

    timeline = []
    status_history = [] if include_status_history else None

    for row_idx in range(row_count):
        timestamp = timestamps[row_idx]
        motor_id = motor_ids[row_idx] if motor_ids is not None else "Unknown Motor"

        if row_idx == 0:
            if include_status_history:
                status_history.append(
                    {
                        "timestamp": timestamp,
                        "overall_status": analyze_motor_health(
                            {sensor_name: "Insufficient Data" for sensor_name, _ in sensor_specs}
                        ),
                        "sensor_results": {
                            sensor_name: "Insufficient Data" for sensor_name, _ in sensor_specs
                        },
                    }
                )
            for sensor_name, _ in sensor_specs:
                values = sensor_columns[sensor_name]
                curr_val = _parse_finite_float(values[0]) if values is not None else None
                if curr_val is not None:
                    running_sums[sensor_name] = running_sums[sensor_name] + curr_val
                    valid_counts[sensor_name] += 1
            continue

        row_sensor_results = {} if include_status_history else None
        for sensor_name, threshold in sensor_specs:
            values = sensor_columns[sensor_name]
            curr_val = _parse_finite_float(values[row_idx]) if values is not None else None
            if curr_val is None:
                sensor_status = "Insufficient Data"
            else:
                prior_count = valid_counts[sensor_name]
                if prior_count < 1:
                    sensor_status = "Insufficient Data"
                else:
                    prior_avg = running_sums[sensor_name] / prior_count
                    if prior_avg == 0:
                        sensor_status = "Zero Baseline"
                    else:
                        deviation = curr_val - prior_avg
                        pct_dev = round((abs(deviation) / abs(prior_avg)) * 100, 2)
                        if pct_dev >= threshold:
                            sensor_status = "Anomaly Detected"
                            timeline.append(
                                {
                                    "timestamp": timestamp,
                                    "motor_id": motor_id,
                                    "sensor": sensor_name,
                                    "reading": round(curr_val, 2),
                                    "pct_deviation": pct_dev,
                                    "threshold": threshold,
                                }
                            )
                        else:
                            sensor_status = "Normal Behaviour"

                running_sums[sensor_name] = running_sums[sensor_name] + curr_val
                valid_counts[sensor_name] += 1

            if include_status_history:
                row_sensor_results[sensor_name] = sensor_status

        if include_status_history:
            status_history.append(
                {
                    "timestamp": timestamp,
                    "overall_status": analyze_motor_health(row_sensor_results),
                    "sensor_results": row_sensor_results,
                }
            )

    return timeline, (status_history if status_history is not None else [])


def build_anomaly_timeline(motor_df, thresholds=None):
    """Build a chronological list of anomaly events for a single motor DataFrame.

    Never classifies the first reading as an anomaly because no prior baseline exists.
    """
    active_thresholds = thresholds if isinstance(thresholds, dict) else DEFAULT_THRESHOLDS
    work = _prepare_motor_dataframe(motor_df)
    if len(work) < 2:
        return []

    timeline, _ = _scan_incremental_history(
        work, active_thresholds, include_status_history=False
    )
    return timeline


def assess_sensor_trend(readings, sensor_name, tolerance=0.05):
    """Assess whether a sensor series is Worsening, Improving, or Stable.

    For temperature and vibration, higher recent averages indicate worsening stress.
    For RPM, compares the magnitude of deviation from the earlier baseline rather
    than raw direction so both surges and drops count as worsening drift.
    """
    valid = _extract_valid_floats(readings if readings is not None else [])
    if len(valid) < TREND_MIN_READINGS:
        return {
            "sensor": sensor_name,
            "direction": "Insufficient Data",
            "earlier_avg": None,
            "recent_avg": None,
            "change_ratio": None,
        }

    midpoint = len(valid) // 2
    earlier = valid[:midpoint]
    recent = valid[midpoint:]

    earlier_avg = calculate_average(earlier)
    recent_avg = calculate_average(recent)

    if sensor_name == "rpm":
        baseline = earlier_avg
        if baseline == 0:
            earlier_mag = calculate_average([abs(v) for v in earlier])
            recent_mag = calculate_average([abs(v) for v in recent])
            if recent_mag > earlier_mag:
                direction = "Worsening"
            else:
                direction = "Stable"
            return {
                "sensor": sensor_name,
                "direction": direction,
                "earlier_avg": round(earlier_avg, 2),
                "recent_avg": round(recent_avg, 2),
                "change_ratio": None,
            }

        earlier_dev = calculate_average([abs(v - baseline) / abs(baseline) for v in earlier])
        recent_dev = calculate_average([abs(v - baseline) / abs(baseline) for v in recent])
        dev_change = recent_dev - earlier_dev

        if dev_change > tolerance:
            direction = "Worsening"
        elif dev_change < -tolerance:
            direction = "Improving"
        else:
            direction = "Stable"

        return {
            "sensor": sensor_name,
            "direction": direction,
            "earlier_avg": round(earlier_avg, 2),
            "recent_avg": round(recent_avg, 2),
            "change_ratio": round(dev_change, 4),
        }

    # Temperature and vibration: higher values indicate worsening conditions
    if earlier_avg == 0:
        if recent_avg > 0:
            direction = "Worsening"
        elif recent_avg < 0:
            direction = "Improving"
        else:
            direction = "Stable"
        return {
            "sensor": sensor_name,
            "direction": direction,
            "earlier_avg": round(earlier_avg, 2),
            "recent_avg": round(recent_avg, 2),
            "change_ratio": None,
        }

    relative_change = (recent_avg - earlier_avg) / abs(earlier_avg)
    if relative_change > tolerance:
        direction = "Worsening"
    elif relative_change < -tolerance:
        direction = "Improving"
    else:
        direction = "Stable"

    return {
        "sensor": sensor_name,
        "direction": direction,
        "earlier_avg": round(earlier_avg, 2),
        "recent_avg": round(recent_avg, 2),
        "change_ratio": round(relative_change, 4),
    }


def analyze_motor_history(df, motor_id, thresholds=None):
    """Compute historical anomaly timeline, trends, counts, and status progression."""
    active_thresholds = thresholds if isinstance(thresholds, dict) else DEFAULT_THRESHOLDS

    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns:
        motor_df = pd.DataFrame()
    else:
        motor_df = _prepare_motor_dataframe(df[df["motor_id"] == motor_id])

    timeline, status_history = _scan_incremental_history(
        motor_df, active_thresholds, include_status_history=True
    )

    anomaly_counts_by_sensor = {sensor: 0 for sensor in active_thresholds}
    for event in timeline:
        sensor = event["sensor"]
        anomaly_counts_by_sensor[sensor] = anomaly_counts_by_sensor.get(sensor, 0) + 1

    sensor_trends = {}
    for sensor in active_thresholds:
        readings = motor_df[sensor].tolist() if sensor in motor_df.columns else []
        sensor_trends[sensor] = assess_sensor_trend(readings, sensor)

    return {
        "motor_id": motor_id,
        "reading_count": len(motor_df),
        "timeline": timeline,
        "anomaly_counts_by_sensor": anomaly_counts_by_sensor,
        "total_anomalies": len(timeline),
        "sensor_trends": sensor_trends,
        "status_history": status_history,
    }


def analyze_motor_trend_dynamics(df, motor_id, thresholds=None):
    """Compute step rate of change, jump dynamics, and timestamp-spacing support per channel.

    Uses _prepare_motor_dataframe() for chronological sorting without changing
    the return schema of analyze_motor_history() or assess_sensor_trend().
    """
    active_thresholds = thresholds if isinstance(thresholds, dict) else DEFAULT_THRESHOLDS

    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns:
        motor_df = pd.DataFrame()
    else:
        motor_df = _prepare_motor_dataframe(df[df["motor_id"] == motor_id])

    timestamps = motor_df["timestamp"].tolist() if "timestamp" in motor_df.columns else None
    channel_dynamics = {}
    for sensor in active_thresholds:
        readings = motor_df[sensor].tolist() if sensor in motor_df.columns else []
        channel_dynamics[sensor] = analyze_channel_dynamics(readings, timestamps=timestamps)

    return {
        "motor_id": motor_id,
        "reading_count": len(motor_df),
        "channel_dynamics": channel_dynamics,
    }


def _validate_required_persistence_count(required_count):
    """Validate that required_count is a strictly positive integer (excluding bool)."""
    if isinstance(required_count, bool) or not isinstance(required_count, int) or required_count < 1:
        raise ValueError("required_count must be a positive integer")
    return required_count


def assess_persistence_from_history(
    history,
    required_count=DEFAULT_PERSISTENCE_REQUIRED_COUNT,
    thresholds=None,
):
    """Track consecutive 'Anomaly Detected' streaks independently per sensor from history."""
    req_count = _validate_required_persistence_count(required_count)
    active_thresholds = thresholds if isinstance(thresholds, dict) else DEFAULT_THRESHOLDS

    hist_dict = history if isinstance(history, dict) else {}
    raw_status_history = hist_dict.get("status_history")
    status_entries = raw_status_history if isinstance(raw_status_history, list) else []

    motor_id = hist_dict.get("motor_id") or "Unknown Motor"
    try:
        reading_count = int(hist_dict.get("reading_count", len(status_entries)))
    except (TypeError, ValueError):
        reading_count = len(status_entries)

    sensor_persistence = {}
    persistent_sensors = []

    for sensor in active_thresholds:
        sensor_statuses = []
        current_streak = 0
        max_streak = 0

        for entry in status_entries:
            sensor_results = entry.get("sensor_results") if isinstance(entry, dict) else None
            status_val = sensor_results.get(sensor) if isinstance(sensor_results, dict) else None
            sensor_statuses.append(status_val)

            if status_val == "Anomaly Detected":
                current_streak += 1
                if current_streak > max_streak:
                    max_streak = current_streak
            else:
                current_streak = 0

        verdict = detect_persistent_warning(sensor_statuses, required_count=req_count)
        is_persistent = verdict == "Persistent Warning"
        if is_persistent:
            persistent_sensors.append(sensor)

        sensor_persistence[sensor] = {
            "status": verdict,
            "is_persistent": is_persistent,
            "current_consecutive_anomalies": current_streak,
            "max_consecutive_anomalies": max_streak,
            "required_count": req_count,
        }

    has_persistent = len(persistent_sensors) > 0
    return {
        "motor_id": motor_id,
        "reading_count": reading_count,
        "required_count": req_count,
        "overall_persistence_status": (
            "Persistent Warning" if has_persistent else "No Persistent Warning"
        ),
        "has_persistent_warning": has_persistent,
        "persistent_sensors": persistent_sensors,
        "sensor_persistence": sensor_persistence,
    }


def analyze_motor_persistence(
    df,
    motor_id,
    required_count=DEFAULT_PERSISTENCE_REQUIRED_COUNT,
    thresholds=None,
    history=None,
):
    """Evaluate per-sensor consecutive anomaly persistence for one motor."""
    req_count = _validate_required_persistence_count(required_count)
    if isinstance(history, dict):
        hist_motor_id = history.get("motor_id")
        if (
            hist_motor_id is not None
            and str(hist_motor_id) != ""
            and motor_id is not None
            and str(motor_id) != ""
            and hist_motor_id != motor_id
        ):
            raise ValueError(
                f"Precomputed history motor_id '{hist_motor_id}' does not match requested motor_id '{motor_id}'."
            )
        resolved_history = history
    else:
        resolved_history = analyze_motor_history(df, motor_id, thresholds=thresholds)
    result = assess_persistence_from_history(
        resolved_history,
        required_count=req_count,
        thresholds=thresholds,
    )
    if result.get("motor_id") == "Unknown Motor" and motor_id:
        result["motor_id"] = motor_id
    return result
