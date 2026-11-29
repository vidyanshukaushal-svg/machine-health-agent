"""Anomaly detection functions for the Machine Health Intelligence Agent.

Reuses baseline calculations from src.sensor_analysis to detect abnormal
sensor spikes and drops using either absolute or percentage thresholds.
"""

from src.sensor_analysis import calculate_deviation, calculate_percentage_deviation


def detect_deviation_anomaly(readings, threshold):
    """Detect whether the latest reading deviates from prior readings by > threshold."""
    # calculate_deviation() excludes readings[-1] and returns None if < 2 readings
    deviation = calculate_deviation(readings)
    if deviation is None:
        return "Insufficient Data"

    # abs() checks magnitude so both upward spikes and downward drops are caught
    if abs(deviation) > threshold:
        return "Anomaly Detected"
    return "Normal Behaviour"


def detect_percentage_anomaly(readings, threshold):
    """Detect whether percentage deviation from prior readings is >= threshold."""
    if len(readings) < 2:
        return "Insufficient Data"

    # With >= 2 readings, None from calculate_percentage_deviation() means a zero baseline
    percentage_deviation = calculate_percentage_deviation(readings)
    if percentage_deviation is None:
        return "Zero Baseline"

    if percentage_deviation >= threshold:
        return "Anomaly Detected"
    return "Normal Behaviour"
