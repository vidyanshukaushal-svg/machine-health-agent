"""Historical machine monitoring and anomaly timeline for the Machine Health Agent.

Reuses existing anomaly detection and health classification modules to track
per-timestamp sensor anomalies, trend directions, and status progression.
All outputs are demonstration analytics, not validated failure predictions.
"""

import math
import pandas as pd

from src.anomaly_detection import detect_percentage_anomaly
from src.motor_health import analyze_motor_health
from src.persistence_detection import (
    UNKNOWN_PERSISTENCE_STATUSES,
    detect_persistent_warning,
)
from src.sensor_analysis import calculate_average, calculate_percentage_deviation
from src.timestamp_utils import (
    _is_aware_datetime,
    prepare_chronological_records,
    safe_elapsed_seconds,
)
from src.trend_detection import analyze_channel_dynamics

# Existing demonstration percentage thresholds (kept consistent with src.motor_analysis)
DEFAULT_THRESHOLDS = {
    "temperature": 15,
    "vibration": 20,
    "rpm": 5,
}

TREND_MIN_READINGS = 4
DEFAULT_PERSISTENCE_REQUIRED_COUNT = 3
DEFAULT_MAX_UNKNOWN_GAP_RECORDS = 1
DEFAULT_MAX_UNKNOWN_GAP_SECONDS = 1800.0

DEFAULT_ADAPTIVE_BASELINE_CONFIG = {
    "min_trusted_warmup_readings": 3,
    "recovery_confirm_count": 2,
    "adaptation_alpha": 0.10,
    "max_step_adaptation_pct": 2.0,
    "drift_warning_pct": 10.0,
}

DEFAULT_PLAUSIBILITY_LIMITS = {
    "temperature": (-20.0, 200.0),
    "vibration": (0.0, 50.0),
    "rpm": (0.0, 10000.0),
}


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


def _prepare_motor_records(motor_df, source_timezone=None):
    """Build chronologically ordered, duplicate-resolved records for a motor DataFrame."""
    return prepare_chronological_records(motor_df, source_timezone=source_timezone)


def _prepare_motor_dataframe(motor_df, source_timezone=None):
    """Copy, validate timestamps, and chronologically sort a motor DataFrame."""
    prep = _prepare_motor_records(motor_df, source_timezone=source_timezone)
    ordered_records = prep["ordered_records"]
    ts_meta = prep["timestamp_meta"]
    if not ordered_records or ts_meta["all_invalid"] or ts_meta["has_mixed_tz"]:
        return pd.DataFrame()

    rows = []
    for rec in ordered_records:
        row_dict = {
            "timestamp": rec["timestamp"],
            "motor_id": rec["motor_id"],
            "_is_conflicting_duplicate": rec.get("is_conflicting_duplicate", False),
        }
        for col, val in rec["sensors"].items():
            row_dict[col] = val
        for col, val in rec.get("trend_sensors", {}).items():
            row_dict[f"_trend_{col}"] = val
        rows.append(row_dict)
    return pd.DataFrame(rows)


def _valid_prefix_for_row(work, row_idx, sensor_name):
    """Return valid numeric readings from row 0..row_idx if row_idx itself is valid."""
    if sensor_name not in work.columns:
        return []

    raw_current = work.iloc[row_idx][sensor_name]
    if _parse_finite_float(raw_current) is None:
        return []

    raw_slice = work.iloc[: row_idx + 1][sensor_name].tolist()
    return _extract_valid_floats(raw_slice)


def _is_within_plausibility(val, bounds):
    if bounds is None:
        return True
    low, high = bounds
    if low is not None and val < float(low):
        return False
    if high is not None and val > float(high):
        return False
    return True


def _merge_adaptive_config(adaptive_config):
    cfg = dict(DEFAULT_ADAPTIVE_BASELINE_CONFIG)
    if isinstance(adaptive_config, dict):
        for key in cfg:
            if key in adaptive_config and adaptive_config[key] is not None:
                cfg[key] = adaptive_config[key]
    return cfg


def _new_sensor_baseline_state():
    return {
        "seeded": False,
        "baseline_value": None,
        "baseline_anchor": None,
        "warmup_samples": [],
        "confirmed_normal_count": 0,
        "warmup_complete": False,
        "in_recovery": False,
        "recovery_confirm_streak": 0,
        "recovery_unknown_gap_count": 0,
        "last_recovery_ts": None,
        "drift_paused": False,
        "drift_pct": 0.0,
    }


def _compute_trust_state(state):
    if state["drift_paused"]:
        return "drift_paused"
    if state["in_recovery"]:
        return "recovering"
    if not state["warmup_complete"]:
        return "warming_up"
    return "trusted"


def _reset_recovery_streak(state):
    state["recovery_confirm_streak"] = 0
    state["recovery_unknown_gap_count"] = 0
    state["last_recovery_ts"] = None


def _handle_recovery_unknown_gap(state, curr_ts, has_ambiguous_tz, max_gap_records, max_gap_seconds):
    if not state["in_recovery"]:
        return
    if state["recovery_confirm_streak"] == 0 or state["last_recovery_ts"] is None:
        _reset_recovery_streak(state)
        return
    if curr_ts is None or has_ambiguous_tz:
        _reset_recovery_streak(state)
        return

    dt = safe_elapsed_seconds(curr_ts, state["last_recovery_ts"])
    if dt is None or dt <= 0.0 or dt > max_gap_seconds:
        _reset_recovery_streak(state)
        return

    state["recovery_unknown_gap_count"] += 1
    if state["recovery_unknown_gap_count"] > max_gap_records:
        _reset_recovery_streak(state)


def _handle_recovery_normal(state, curr_ts, has_ambiguous_tz, cfg, max_gap_seconds):
    if curr_ts is None or has_ambiguous_tz or _is_aware_datetime(curr_ts) is None:
        _reset_recovery_streak(state)
        return

    if state["last_recovery_ts"] is not None:
        dt = safe_elapsed_seconds(curr_ts, state["last_recovery_ts"])
        if dt is None or dt <= 0.0 or dt > max_gap_seconds:
            _reset_recovery_streak(state)

    state["recovery_confirm_streak"] += 1
    state["recovery_unknown_gap_count"] = 0
    state["last_recovery_ts"] = curr_ts

    if state["recovery_confirm_streak"] >= int(cfg["recovery_confirm_count"]):
        state["in_recovery"] = False


def _apply_bounded_ema_update(state, val, cfg, review_ack):
    alpha = float(cfg["adaptation_alpha"])
    max_step_pct = float(cfg["max_step_adaptation_pct"])
    drift_warning_pct = float(cfg["drift_warning_pct"])

    base = state["baseline_value"]
    raw_step = alpha * (val - base)
    max_step = abs(base) * (max_step_pct / 100.0)
    if max_step > 0.0:
        step = max(-max_step, min(max_step, raw_step))
    else:
        step = 0.0
    state["baseline_value"] = base + step

    anchor = state["baseline_anchor"]
    if anchor is not None and anchor != 0:
        drift_pct = (abs(state["baseline_value"] - anchor) / abs(anchor)) * 100.0
        state["drift_pct"] = round(drift_pct, 4)
        if drift_pct >= drift_warning_pct:
            if review_ack == "reanchor_from_next_warmup":
                state["seeded"] = False
                state["baseline_value"] = None
                state["baseline_anchor"] = None
                state["warmup_samples"] = []
                state["confirmed_normal_count"] = 0
                state["warmup_complete"] = False
                state["drift_paused"] = False
                state["drift_pct"] = 0.0
            elif review_ack == "resume_existing_anchor":
                state["drift_paused"] = False
            else:
                state["drift_paused"] = True


def _resolve_review_ack(baseline_review_acknowledgment, sensor_name):
    if isinstance(baseline_review_acknowledgment, str):
        return baseline_review_acknowledgment
    if isinstance(baseline_review_acknowledgment, dict):
        if sensor_name in baseline_review_acknowledgment:
            return baseline_review_acknowledgment[sensor_name]
        return baseline_review_acknowledgment.get("action")
    return None


def _scan_incremental_history(
    work,
    thresholds,
    include_status_history=True,
    adaptive_config=None,
    baseline_review_acknowledgment=None,
    plausibility_limits=None,
    has_ambiguous_tz=False,
    max_unknown_gap_records=DEFAULT_MAX_UNKNOWN_GAP_RECORDS,
    max_unknown_gap_seconds=DEFAULT_MAX_UNKNOWN_GAP_SECONDS,
    return_baseline_state=False,
):
    """Scan a chronologically prepared motor DataFrame with Trusted Adaptive Baseline."""
    if work is None or not isinstance(work, pd.DataFrame) or work.empty:
        if return_baseline_state:
            return [], [], {s: _new_sensor_baseline_state() for s in thresholds}
        return [], []

    cfg = _merge_adaptive_config(adaptive_config)
    limits = plausibility_limits if isinstance(plausibility_limits, dict) else DEFAULT_PLAUSIBILITY_LIMITS
    row_count = len(work)
    timestamps = work["timestamp"].tolist()
    motor_ids = work["motor_id"].tolist() if "motor_id" in work.columns else None
    conflicting_flags = (
        work["_is_conflicting_duplicate"].tolist()
        if "_is_conflicting_duplicate" in work.columns
        else [False] * row_count
    )
    sensor_specs = list(thresholds.items())
    sensor_columns = {
        sensor_name: (work[sensor_name].tolist() if sensor_name in work.columns else None)
        for sensor_name, _ in sensor_specs
    }

    sensor_states = {sensor_name: _new_sensor_baseline_state() for sensor_name, _ in sensor_specs}
    timeline = []
    status_history = [] if include_status_history else None

    for row_idx in range(row_count):
        timestamp = timestamps[row_idx]
        motor_id = motor_ids[row_idx] if motor_ids is not None else "Unknown Motor"
        is_conflicting_dup = bool(conflicting_flags[row_idx])

        row_sensor_results = {} if include_status_history else None
        row_trust_states = {} if include_status_history else None

        for sensor_name, threshold in sensor_specs:
            state = sensor_states[sensor_name]
            values = sensor_columns[sensor_name]
            raw_val = values[row_idx] if values is not None else None

            if is_conflicting_dup:
                _handle_recovery_unknown_gap(
                    state, timestamp, has_ambiguous_tz, max_unknown_gap_records, max_unknown_gap_seconds
                )
                sensor_status = "Conflicting Duplicate"
                trust_state = _compute_trust_state(state)
            else:
                curr_val = _parse_finite_float(raw_val)
                is_plausible = (
                    curr_val is not None
                    and _is_within_plausibility(curr_val, limits.get(sensor_name))
                )

                if not state["seeded"]:
                    if not is_plausible:
                        sensor_status = "Insufficient Data"
                    else:
                        state["seeded"] = True
                        state["baseline_value"] = curr_val
                        state["baseline_anchor"] = None
                        state["warmup_samples"] = []
                        state["confirmed_normal_count"] = 0
                        state["warmup_complete"] = False
                        sensor_status = "Insufficient Data"
                    trust_state = _compute_trust_state(state)
                elif not is_plausible:
                    _handle_recovery_unknown_gap(
                        state, timestamp, has_ambiguous_tz, max_unknown_gap_records, max_unknown_gap_seconds
                    )
                    sensor_status = "Insufficient Data"
                    trust_state = _compute_trust_state(state)
                elif state["baseline_value"] == 0:
                    _handle_recovery_unknown_gap(
                        state, timestamp, has_ambiguous_tz, max_unknown_gap_records, max_unknown_gap_seconds
                    )
                    sensor_status = "Zero Baseline"
                    trust_state = _compute_trust_state(state)
                else:
                    baseline_val = state["baseline_value"]
                    deviation = curr_val - baseline_val
                    pct_dev = round((abs(deviation) / abs(baseline_val)) * 100, 2)
                    if pct_dev >= threshold:
                        sensor_status = "Anomaly Detected"
                        state["in_recovery"] = True
                        _reset_recovery_streak(state)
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
                        trust_state = _compute_trust_state(state)
                    else:
                        sensor_status = "Normal Behaviour"
                        was_trusted_before = _compute_trust_state(state) == "trusted"

                        if not state["warmup_complete"]:
                            state["warmup_samples"].append(curr_val)
                            state["confirmed_normal_count"] += 1
                            state["baseline_value"] = (
                                sum(state["warmup_samples"]) / len(state["warmup_samples"])
                            )
                            if state["confirmed_normal_count"] >= int(cfg["min_trusted_warmup_readings"]):
                                state["warmup_complete"] = True
                                state["baseline_anchor"] = state["baseline_value"]

                        if state["in_recovery"]:
                            _handle_recovery_normal(
                                state, timestamp, has_ambiguous_tz, cfg, max_unknown_gap_seconds
                            )

                        trust_state = _compute_trust_state(state)
                        if was_trusted_before and trust_state == "trusted" and not state["drift_paused"]:
                            review_ack = _resolve_review_ack(
                                baseline_review_acknowledgment, sensor_name
                            )
                            _apply_bounded_ema_update(state, curr_val, cfg, review_ack)
                            trust_state = _compute_trust_state(state)

            if include_status_history:
                row_sensor_results[sensor_name] = sensor_status
                row_trust_states[sensor_name] = trust_state

        if include_status_history:
            status_history.append(
                {
                    "timestamp": timestamp,
                    "overall_status": analyze_motor_health(row_sensor_results),
                    "sensor_results": row_sensor_results,
                    "sensor_trust_states": row_trust_states,
                }
            )

    if return_baseline_state:
        return timeline, (status_history if status_history is not None else []), sensor_states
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


def assess_sensor_trend(readings, sensor_name, tolerance=0.05, plausibility_limits=None):
    """Assess whether a sensor series is Worsening, Improving, or Stable.

    For temperature and vibration, higher recent averages indicate worsening stress.
    For RPM, compares the magnitude of deviation from the earlier baseline rather
    than raw direction so both surges and drops count as worsening drift.
    Physically implausible readings outside plausibility_limits are excluded so
    sensor glitches do not fabricate false worsening or improving trends.
    """
    valid = _extract_valid_floats(readings if readings is not None else [])
    limits = plausibility_limits if isinstance(plausibility_limits, dict) else DEFAULT_PLAUSIBILITY_LIMITS
    bounds = limits.get(sensor_name) if isinstance(limits, dict) else None
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2:
        low, high = bounds
        if low is not None and high is not None:
            valid = [v for v in valid if low <= v <= high]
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


def analyze_motor_history(
    df,
    motor_id,
    thresholds=None,
    source_timezone=None,
    adaptive_config=None,
    baseline_review_acknowledgment=None,
    plausibility_limits=None,
):
    """Compute historical anomaly timeline, trends, counts, baseline state, and status progression."""
    active_thresholds = thresholds if isinstance(thresholds, dict) else DEFAULT_THRESHOLDS

    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns:
        prep = _prepare_motor_records(pd.DataFrame(), source_timezone=source_timezone)
        motor_df = pd.DataFrame()
    else:
        filtered = df[df["motor_id"] == motor_id]
        prep = _prepare_motor_records(filtered, source_timezone=source_timezone)
        motor_df = _prepare_motor_dataframe(filtered, source_timezone=source_timezone)

    ts_meta = prep["timestamp_meta"]
    timeline, status_history, sensor_states = _scan_incremental_history(
        motor_df,
        active_thresholds,
        include_status_history=True,
        adaptive_config=adaptive_config,
        baseline_review_acknowledgment=baseline_review_acknowledgment,
        plausibility_limits=plausibility_limits,
        has_ambiguous_tz=ts_meta["has_ambiguous_tz"],
        return_baseline_state=True,
    )

    anomaly_counts_by_sensor = {sensor: 0 for sensor in active_thresholds}
    for event in timeline:
        sensor = event["sensor"]
        anomaly_counts_by_sensor[sensor] = anomaly_counts_by_sensor.get(sensor, 0) + 1

    limits = plausibility_limits if isinstance(plausibility_limits, dict) else DEFAULT_PLAUSIBILITY_LIMITS
    sensor_trends = {}
    for sensor in active_thresholds:
        trend_col = f"_trend_{sensor}"
        if trend_col in motor_df.columns:
            readings = motor_df[trend_col].tolist()
        elif sensor in motor_df.columns:
            readings = motor_df[sensor].tolist()
        else:
            readings = []
        sensor_trends[sensor] = assess_sensor_trend(
            readings, sensor, plausibility_limits=limits
        )

    baseline_state = {}
    any_drift_paused = False
    any_baseline_untrusted = False
    for sensor, state in sensor_states.items():
        trust_state = _compute_trust_state(state)
        if state["drift_paused"]:
            any_drift_paused = True
        if trust_state != "trusted":
            any_baseline_untrusted = True
        baseline_state[sensor] = {
            "seeded": state["seeded"],
            "baseline_value": round(state["baseline_value"], 4) if state["baseline_value"] is not None else None,
            "baseline_anchor": round(state["baseline_anchor"], 4) if state["baseline_anchor"] is not None else None,
            "confirmed_normal_count": state["confirmed_normal_count"],
            "warmup_complete": state["warmup_complete"],
            "in_recovery": state["in_recovery"],
            "recovery_confirm_streak": state["recovery_confirm_streak"],
            "recovery_unknown_gap_count": state["recovery_unknown_gap_count"],
            "drift_paused": state["drift_paused"],
            "drift_pct": state["drift_pct"],
            "baseline_trust_state": trust_state,
        }

    ts_integrity_out = dict(ts_meta)
    ts_integrity_out["latest_timestamp_conflicting"] = prep["latest_timestamp_conflicting"]
    ts_integrity_out["integrity_passed"] = not (
        ts_meta["all_invalid"]
        or (not ts_meta["latest_arrival_valid"])
        or ts_meta["has_ambiguous_tz"]
        or ts_meta["has_mixed_tz"]
        or ts_meta["invalid_source_timezone"]
        or prep["latest_timestamp_conflicting"]
    )

    return {
        "motor_id": motor_id,
        "reading_count": len(motor_df),
        "timeline": timeline,
        "anomaly_counts_by_sensor": anomaly_counts_by_sensor,
        "total_anomalies": len(timeline),
        "sensor_trends": sensor_trends,
        "status_history": status_history,
        "baseline_state": baseline_state,
        "any_drift_paused": any_drift_paused,
        "any_baseline_untrusted": any_baseline_untrusted,
        "timestamp_integrity": ts_integrity_out,
        "duplicate_summary": {
            "exact_duplicate_count": prep["exact_duplicate_count"],
            "conflicting_duplicate_groups": prep["conflicting_duplicate_groups"],
            "latest_timestamp_conflicting": prep["latest_timestamp_conflicting"],
        },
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
        filtered = df[df["motor_id"] == motor_id].copy()
        if "timestamp" in filtered.columns and not filtered.empty:
            from src.timestamp_utils import normalize_timestamp_sequence

            ts_meta = normalize_timestamp_sequence(filtered["timestamp"].tolist())
            filtered["_norm_ts"] = ts_meta["timestamps"]
            filtered = filtered.dropna(subset=["_norm_ts"])
            if not filtered.empty and not ts_meta["has_mixed_tz"]:
                filtered = filtered.sort_values(by="_norm_ts", kind="mergesort").reset_index(drop=True)
                filtered["timestamp"] = filtered["_norm_ts"]
                motor_df = filtered.drop(columns=["_norm_ts"])
            else:
                motor_df = pd.DataFrame()
        else:
            motor_df = pd.DataFrame()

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
    max_unknown_gap=DEFAULT_MAX_UNKNOWN_GAP_RECORDS,
    max_unknown_gap_seconds=DEFAULT_MAX_UNKNOWN_GAP_SECONDS,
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

    entry_timestamps = [
        entry.get("timestamp") if isinstance(entry, dict) else None
        for entry in status_entries
    ]
    has_any_timestamps = any(_is_aware_datetime(ts) is not None for ts in entry_timestamps)

    sensor_persistence = {}
    persistent_sensors = []

    for sensor in active_thresholds:
        sensor_statuses = []
        current_streak = 0
        max_streak = 0
        unknown_gap_count = 0
        last_anomaly_ts = None

        for idx, entry in enumerate(status_entries):
            sensor_results = entry.get("sensor_results") if isinstance(entry, dict) else None
            status_val = sensor_results.get(sensor) if isinstance(sensor_results, dict) else None
            sensor_statuses.append(status_val)
            curr_ts = entry_timestamps[idx]

            if status_val == "Anomaly Detected":
                if has_any_timestamps:
                    if _is_aware_datetime(curr_ts) is None:
                        current_streak = 0
                        unknown_gap_count = 0
                        last_anomaly_ts = None
                        continue
                    if last_anomaly_ts is not None:
                        dt = safe_elapsed_seconds(curr_ts, last_anomaly_ts)
                        if dt is None or dt <= 0.0 or dt > max_unknown_gap_seconds:
                            current_streak = 0
                            unknown_gap_count = 0
                            last_anomaly_ts = None
                current_streak += 1
                unknown_gap_count = 0
                last_anomaly_ts = curr_ts if has_any_timestamps else None
                if current_streak > max_streak:
                    max_streak = current_streak
            elif max_unknown_gap > 0 and status_val in UNKNOWN_PERSISTENCE_STATUSES:
                if current_streak == 0:
                    unknown_gap_count = 0
                    last_anomaly_ts = None
                else:
                    unknown_gap_count += 1
                    gap_exceeded = unknown_gap_count > max_unknown_gap
                    ts_invalid = False
                    if has_any_timestamps:
                        if _is_aware_datetime(curr_ts) is None or last_anomaly_ts is None:
                            ts_invalid = True
                        else:
                            dt = safe_elapsed_seconds(curr_ts, last_anomaly_ts)
                            if dt is None or dt <= 0.0 or dt > max_unknown_gap_seconds:
                                ts_invalid = True
                    if gap_exceeded or ts_invalid:
                        current_streak = 0
                        unknown_gap_count = 0
                        last_anomaly_ts = None
            else:
                current_streak = 0
                unknown_gap_count = 0
                last_anomaly_ts = None

        verdict = detect_persistent_warning(
            sensor_statuses,
            required_count=req_count,
            timestamps=(entry_timestamps if has_any_timestamps else None),
            max_unknown_gap=max_unknown_gap,
            max_unknown_gap_seconds=max_unknown_gap_seconds,
        )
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
