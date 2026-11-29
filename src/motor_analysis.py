"""Integrated motor analysis pipeline for the Machine Health Intelligence Agent.

Combines per-sensor percentage anomaly detection with overall motor health
classification into a single reusable analyze_motor() entry point.
"""

import math
import pandas as pd

from src.anomaly_detection import detect_percentage_anomaly
from src.data_quality import assess_motor_data_quality
from src.motor_health import analyze_motor_health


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


def _extract_ordered_finite_readings(motor_df, sensor_name):
    """Extract chronologically ordered finite readings without modifying motor_df."""
    if not isinstance(motor_df, pd.DataFrame) or motor_df.empty or sensor_name not in motor_df.columns:
        return []

    work = motor_df.copy()
    if "timestamp" in work.columns:
        work["_parsed_ts"] = pd.to_datetime(work["timestamp"], errors="coerce")
        with_ts = work.dropna(subset=["_parsed_ts"])
        if not with_ts.empty:
            work = with_ts.sort_values(by="_parsed_ts", kind="mergesort")

    readings = []
    for val in work[sensor_name].tolist():
        if val is None or isinstance(val, bool):
            continue
        try:
            num = float(str(val).strip()) if isinstance(val, str) else float(val)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num):
            readings.append(num)
    return readings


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
    payload = {
        "motor_name": resolved_id,
        "temperature": _extract_ordered_finite_readings(motor_df, "temperature"),
        "vibration": _extract_ordered_finite_readings(motor_df, "vibration"),
        "rpm": _extract_ordered_finite_readings(motor_df, "rpm"),
    }
    return analyze_motor(payload, print_report=print_report, data_quality=quality)
