
"""Trend detection functions for the Machine Health Intelligence Agent."""

import math
import pandas as pd

from src.timestamp_utils import normalize_timestamp_sequence, safe_elapsed_seconds


def _parse_finite_float(value):
    """Return a finite float if valid, otherwise None (rejects bool/None/NaN/Inf/str errors)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _extract_finite_readings(readings):
    """Extract finite numeric values safely while preserving sequence order."""
    if readings is None:
        return []
    cleaned = []
    for item in readings:
        num = _parse_finite_float(item)
        if num is not None:
            cleaned.append(num)
    return cleaned


def _align_valid_readings_and_timestamps(readings, timestamps=None):
    """Filter invalid readings safely while keeping paired timestamps aligned.

    If timestamps are omitted, returns (cleaned_readings, None).
    If timestamps are provided, rows where either the reading is non-finite or
    the timestamp fails parsing are dropped together, preserving chronological
    pair alignment.
    """
    if readings is None:
        return [], ([] if timestamps is not None else None)

    reading_list = list(readings)
    if timestamps is None:
        return _extract_finite_readings(reading_list), None

    ts_list = list(timestamps)
    pair_count = min(len(reading_list), len(ts_list))
    norm_meta = normalize_timestamp_sequence(ts_list[:pair_count])
    norm_ts = norm_meta["timestamps"]
    aligned_readings = []
    aligned_timestamps = []

    for idx in range(pair_count):
        num = _parse_finite_float(reading_list[idx])
        if num is None:
            continue
        ts_val = norm_ts[idx]
        if ts_val is None:
            continue
        aligned_readings.append(num)
        aligned_timestamps.append(ts_val)

    return aligned_readings, aligned_timestamps


def assess_timestamp_spacing(timestamps):
    """Check whether timestamps support time-normalized rates vs per-observation rates.

    Time-normalized rates (rate_per_minute / rate_per_hour) are flagged as
    supported only when timestamps contain at least 2 valid entries, have no
    duplicate timestamps (all dt > 0), and share equal spacing within tolerance.
    """
    if timestamps is None:
        return {
            "status": "unavailable",
            "is_equally_spaced": False,
            "supports_time_rate": False,
            "has_duplicates": False,
            "interval_seconds": None,
            "elapsed_seconds": None,
            "note": "Timestamps unavailable; rate reflects change per observation only.",
        }

    norm_meta = normalize_timestamp_sequence(timestamps)
    parsed = [ts for ts in norm_meta["timestamps"] if ts is not None]

    if len(parsed) < 2:
        return {
            "status": "insufficient_timestamps",
            "is_equally_spaced": False,
            "supports_time_rate": False,
            "has_duplicates": False,
            "interval_seconds": None,
            "elapsed_seconds": None,
            "note": "Fewer than 2 valid timestamps; rate reflects change per observation only.",
        }

    deltas = [
        safe_elapsed_seconds(parsed[idx], parsed[idx - 1])
        for idx in range(1, len(parsed))
    ]
    total_elapsed = safe_elapsed_seconds(parsed[-1], parsed[0])
    if any(dt is None for dt in deltas) or total_elapsed is None:
        return {
            "status": "incompatible_timestamps",
            "is_equally_spaced": False,
            "supports_time_rate": False,
            "has_duplicates": False,
            "interval_seconds": None,
            "elapsed_seconds": None,
            "note": "Incompatible or ambiguous timestamps; rate reflects per-observation step only.",
        }
    has_duplicates = any(dt == 0 for dt in deltas)
    has_negative = any(dt < 0 for dt in deltas)

    if has_negative:
        return {
            "status": "non_monotonic",
            "is_equally_spaced": False,
            "supports_time_rate": False,
            "has_duplicates": has_duplicates,
            "interval_seconds": None,
            "elapsed_seconds": round(total_elapsed, 2),
            "note": "Non-monotonic timestamps; rate reflects per-observation step only.",
        }

    if has_duplicates:
        return {
            "status": "duplicate_timestamps",
            "is_equally_spaced": False,
            "supports_time_rate": False,
            "has_duplicates": True,
            "interval_seconds": None,
            "elapsed_seconds": round(total_elapsed, 2),
            "note": "Duplicate timestamps detected; rate reflects per-observation step only.",
        }

    min_dt = min(deltas)
    max_dt = max(deltas)
    # Allow 1 millisecond floating/datetime precision tolerance
    is_equal = min_dt > 0 and (max_dt - min_dt) <= 1e-3
    if is_equal:
        interval_sec = round(sum(deltas) / len(deltas), 3)
        if interval_sec.is_integer():
            interval_sec = int(interval_sec)
        return {
            "status": "equally_spaced",
            "is_equally_spaced": True,
            "supports_time_rate": total_elapsed > 0,
            "has_duplicates": False,
            "interval_seconds": interval_sec,
            "elapsed_seconds": round(total_elapsed, 2),
            "note": f"Equally spaced ({interval_sec}s intervals).",
        }

    return {
        "status": "irregular",
        "is_equally_spaced": False,
        "supports_time_rate": False,
        "has_duplicates": False,
        "interval_seconds": None,
        "elapsed_seconds": round(total_elapsed, 2),
        "note": "Irregular sampling intervals; rate reflects change per observation only.",
    }


def detect_trend(readings):
    """Identify whether sensor readings are increasing, decreasing, or stable."""
    cleaned = _extract_finite_readings(readings)
    if len(cleaned) < 2:
        return "Insufficient Data"

    first_reading = cleaned[0]
    latest_reading = cleaned[-1]

    if latest_reading > first_reading:
        return "INCREASING"
    elif latest_reading < first_reading:
        return "DECREASING"
    else:
        return "STABLE"


def calculate_rate_of_change(readings):
    """Calculate average change per observation."""
    cleaned = _extract_finite_readings(readings)
    if len(cleaned) < 2:
        return None

    first_reading = cleaned[0]
    latest_reading = cleaned[-1]

    rate = (latest_reading - first_reading) / (len(cleaned) - 1)
    return round(rate, 2)


def calculate_maximum_jump(readings):
    """Find the largest positive change between consecutive readings."""
    cleaned = _extract_finite_readings(readings)
    if len(cleaned) < 2:
        return None

    jumps = []
    for i in range(1, len(cleaned)):
        jump = cleaned[i] - cleaned[i - 1]
        jumps.append(round(jump, 2))

    return max(jumps)


def calculate_maximum_absolute_jump(readings):
    """Find largest absolute consecutive step magnitude and downward drop magnitude."""
    cleaned = _extract_finite_readings(readings)
    if len(cleaned) < 2:
        return None, None

    diffs = [cleaned[i] - cleaned[i - 1] for i in range(1, len(cleaned))]
    max_abs = round(max(abs(d) for d in diffs), 2)
    min_diff = min(diffs)
    max_drop = round(abs(min_diff), 2) if min_diff < 0 else 0.0
    return max_abs, max_drop


def analyze_trend(readings):
    """Return a complete trend analysis for sensor readings."""
    cleaned = _extract_finite_readings(readings)
    if len(cleaned) < 2:
        return {
            "status": "Insufficient Data"
        }

    return {
        "direction": detect_trend(cleaned),
        "rate_of_change": calculate_rate_of_change(cleaned),
        "maximum_jump": calculate_maximum_jump(cleaned),
    }


def analyze_channel_dynamics(readings, timestamps=None):
    """Compute sanitized step rate, jump dynamics, and timestamp-spacing support.

    Preserves aligned (reading, timestamp) pairs when filtering dirty values and
    never labels per-observation change as a time-based rate unless timestamps
    are strictly valid, duplicate-free, and equally spaced.
    """
    aligned_readings, aligned_timestamps = _align_valid_readings_and_timestamps(
        readings, timestamps=timestamps
    )
    spacing = assess_timestamp_spacing(aligned_timestamps)

    if len(aligned_readings) < 2:
        return {
            "valid_count": len(aligned_readings),
            "direction": "Insufficient Data",
            "rate_per_observation": None,
            "rate_per_hour": None,
            "maximum_positive_jump": None,
            "maximum_absolute_jump": None,
            "maximum_drop": None,
            "timestamp_spacing": spacing,
        }

    rate_per_obs = calculate_rate_of_change(aligned_readings)
    max_pos_jump = calculate_maximum_jump(aligned_readings)
    max_abs_jump, max_drop = calculate_maximum_absolute_jump(aligned_readings)

    rate_per_hour = None
    if spacing["supports_time_rate"] and spacing["elapsed_seconds"]:
        elapsed_hours = spacing["elapsed_seconds"] / 3600.0
        if elapsed_hours > 0:
            rate_per_hour = round(
                (aligned_readings[-1] - aligned_readings[0]) / elapsed_hours, 2
            )

    return {
        "valid_count": len(aligned_readings),
        "direction": detect_trend(aligned_readings),
        "rate_per_observation": rate_per_obs,
        "rate_per_hour": rate_per_hour,
        "maximum_positive_jump": max_pos_jump,
        "maximum_absolute_jump": max_abs_jump,
        "maximum_drop": max_drop,
        "timestamp_spacing": spacing,
    }

