"""Integrated motor analysis pipeline for the Machine Health Intelligence Agent.

Combines per-sensor percentage anomaly detection with overall motor health
classification into a single reusable analyze_motor() entry point.
"""

import math
import pandas as pd

from src.anomaly_detection import detect_percentage_anomaly
from src.data_quality import DEFAULT_QUALITY_CONFIG, assess_motor_data_quality
from src.motor_health import analyze_motor_health
from src.timestamp_utils import prepare_chronological_records


def _qualify_status_label(overall_status, data_quality):
    """Build a human-readable reliability label without altering overall_status."""
    if not isinstance(data_quality, dict):
        return overall_status
    if data_quality.get("is_analysis_trusted", True):
        return overall_status
    category = data_quality.get("quality_category", "Poor")
    return f"{overall_status} (Untrusted - {category} Data Quality)"


def analyze_motor(motor_data, print_report=True, data_quality=None):
    """Run modular anomaly detection and overall health classification for a motor."""
    motor_name = motor_data.get("motor_name", "Unknown Motor")

    # Demonstration percentage thresholds per sensor channel (not industrial limits)
    sensor_thresholds = {
        "temperature": 15,
        "vibration": 20,
        "rpm": 5,
    }

    # Step 1: Analyze each sensor independently using src.anomaly_detection
    sensor_results = {}
    for sensor_name, threshold in sensor_thresholds.items():
        readings = motor_data.get(sensor_name, [])
        sensor_results[sensor_name] = detect_percentage_anomaly(readings, threshold)

    # Step 2: Combine sensor statuses using src.motor_health
    overall_status = analyze_motor_health(sensor_results)

    # Step 3: Print a clear diagnostic report when requested
    if print_report:
        print()
        print("=== Exercise 34: Integrated Modular Motor Health Report ===")
        print("Motor Name    :", motor_name)
        for sensor_name, status in sensor_results.items():
            print(" ", sensor_name.capitalize(), ":", status)
        print("Overall Status:", overall_status)

    # Step 4: Return structured diagnostic summary for downstream tools or UI
    result = {
        "motor_name": motor_name,
        "sensor_results": sensor_results,
        "overall_status": overall_status,
    }
    if isinstance(data_quality, dict):
        result["data_quality"] = data_quality
        result["quality_score"] = data_quality.get("quality_score")
        result["quality_category"] = data_quality.get("quality_category")
        result["is_analysis_trusted"] = bool(data_quality.get("is_analysis_trusted", True))
        result["confidence_level"] = data_quality.get("confidence_level", "High")
        result["trust_summary"] = data_quality.get("trust_summary", "")
        result["qualified_status"] = _qualify_status_label(overall_status, data_quality)
    return result


def _parse_finite_float(val):
    """Return finite float if val is numeric and finite (excluding bool), else None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).strip()) if isinstance(val, str) else float(val)
    except (TypeError, ValueError):
        return None
    if math.isfinite(num):
        return num
    return None


def _is_within_bounds(num, plausibility_bounds):
    """Return True when num is within optional (low, high) plausibility bounds."""
    if plausibility_bounds is None:
        return True
    low, high = plausibility_bounds
    if low is not None and num < float(low):
        return False
    if high is not None and num > float(high):
        return False
    return True


def extract_ordered_channel_series(
    motor_df,
    sensor_name,
    plausibility_bounds=None,
    source_timezone=None,
):
    """Extract chronologically ordered finite readings and final-sample validity.

    Returns (readings, latest_is_valid) without mutating motor_df.
    Fails closed (latest_is_valid=False) if timestamps are all invalid, mixed
    naive/aware without source_timezone, latest arrival timestamp is invalid, or
    the latest chronological timestamp has conflicting duplicate values.
    """
    if not isinstance(motor_df, pd.DataFrame) or motor_df.empty or sensor_name not in motor_df.columns:
        return [], False

    if "timestamp" in motor_df.columns:
        prep = prepare_chronological_records(motor_df, source_timezone=source_timezone)
        ts_meta = prep["timestamp_meta"]
        ordered_records = prep["ordered_records"]
        if (
            ts_meta["all_invalid"]
            or not ts_meta["latest_arrival_valid"]
            or ts_meta["has_ambiguous_tz"]
            or prep["latest_timestamp_conflicting"]
            or not ordered_records
        ):
            readings = []
            for rec in ordered_records:
                if rec.get("is_conflicting_duplicate"):
                    continue
                num = rec["sensors"].get(sensor_name)
                if num is not None and _is_within_bounds(num, plausibility_bounds):
                    readings.append(num)
            return readings, False

        readings = []
        latest_is_valid = False
        last_idx = len(ordered_records) - 1
        for idx, rec in enumerate(ordered_records):
            if rec.get("is_conflicting_duplicate"):
                if idx == last_idx:
                    latest_is_valid = False
                    continue
                num = rec.get("trend_sensors", {}).get(sensor_name)
                if num is not None and _is_within_bounds(num, plausibility_bounds):
                    readings.append(num)
                continue
            num = rec["sensors"].get(sensor_name)
            is_valid = num is not None and _is_within_bounds(num, plausibility_bounds)
            if is_valid:
                readings.append(num)
            if idx == last_idx:
                latest_is_valid = is_valid
        return readings, latest_is_valid

    values = motor_df[sensor_name].tolist()
    if not values:
        return [], False

    readings = []
    latest_is_valid = False
    last_idx = len(values) - 1
    for idx, val in enumerate(values):
        num = _parse_finite_float(val)
        is_valid = num is not None and _is_within_bounds(num, plausibility_bounds)
        if is_valid:
            readings.append(num)
        if idx == last_idx:
            latest_is_valid = is_valid
    return readings, latest_is_valid


def _extract_ordered_finite_readings(motor_df, sensor_name):
    """Extract chronologically ordered finite readings without modifying motor_df."""
    readings, _ = extract_ordered_channel_series(motor_df, sensor_name)
    return readings


def apply_latest_validity_overrides(result, latest_valid_by_sensor, data_quality=None):
    """Mark any channel with an invalid/missing latest sample as Insufficient Data."""
    if not isinstance(result, dict) or not isinstance(latest_valid_by_sensor, dict):
        return result
    sensor_results = result.get("sensor_results")
    if not isinstance(sensor_results, dict):
        return result

    changed = False
    for sensor_name, is_valid in latest_valid_by_sensor.items():
        if not is_valid and sensor_name in sensor_results:
            if sensor_results[sensor_name] != "Insufficient Data":
                sensor_results[sensor_name] = "Insufficient Data"
                changed = True

    if changed:
        overall_status = analyze_motor_health(sensor_results)
        result["overall_status"] = overall_status
        if isinstance(data_quality, dict):
            result["qualified_status"] = _qualify_status_label(overall_status, data_quality)
    return result


def analyze_motor_with_quality(
    motor_df,
    motor_id=None,
    quality_config=None,
    reference_time=None,
    print_report=False,
):
    """Assess data quality first, then run deterministic motor health with trust metadata.

    Preserves the exact deterministic health result for traceability while keeping
    data quality separate and marking Poor/Insufficient Data results as untrusted.
    """
    quality = assess_motor_data_quality(
        motor_df,
        motor_id=motor_id,
        config=quality_config,
        reference_time=reference_time,
    )
    resolved_id = quality.get("motor_id", motor_id or "Unknown Motor")
    plausibility_limits = quality.get("plausibility_limits") or DEFAULT_QUALITY_CONFIG["plausibility_limits"]
    source_timezone = quality_config.get("source_timezone") if isinstance(quality_config, dict) else None
    payload = {"motor_name": resolved_id}
    latest_valid_by_sensor = {}
    for sensor_name in ("temperature", "vibration", "rpm"):
        readings, latest_valid = extract_ordered_channel_series(
            motor_df,
            sensor_name,
            plausibility_bounds=plausibility_limits.get(sensor_name),
            source_timezone=source_timezone,
        )
        payload[sensor_name] = readings
        latest_valid_by_sensor[sensor_name] = latest_valid

    result = analyze_motor(payload, print_report=print_report, data_quality=quality)
    return apply_latest_validity_overrides(result, latest_valid_by_sensor, data_quality=quality)
