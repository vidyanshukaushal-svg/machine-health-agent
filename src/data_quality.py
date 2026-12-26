"""Modular Data Quality & Sensor Reliability Intelligence engine.

Inspects raw or structured sensor datasets BEFORE motor health conclusions are
trusted. All limits, thresholds, and scoring weights in DEFAULT_QUALITY_CONFIG
are illustrative demonstration settings, not validated industrial standards.

Design guarantees:
- Non-destructive: never modifies source CSV files and never deletes, replaces,
  or alters raw/suspicious readings.
- Transparent & deterministic: identical inputs and configuration always produce
  identical deductions, category caps, and scores with no double penalties.
- Honest uncertainty: distinguishes missing, invalid, duplicate, implausible,
  suspected flatline, suspected spike, and stale telemetry without turning poor
  data into a Critical failure diagnosis or false sensor failure claim.
"""

from copy import deepcopy
import math
import pandas as pd

from src.data_loader import NUMERIC_COLUMNS, REQUIRED_COLUMNS
from src.sensor_analysis import calculate_average, calculate_percentage_deviation
from src.timestamp_utils import normalize_timestamp_sequence, safe_elapsed_seconds

QUALITY_SETTINGS_DISCLAIMER = (
    "All plausibility limits, flatline/spike thresholds, staleness rules, and "
    "scoring weights are illustrative demonstration settings—not validated "
    "industrial sensor specifications or confirmed failure diagnostics."
)

# Illustrative demonstration configuration (configurable per call via config dict)
DEFAULT_QUALITY_CONFIG = {
    # Illustrative physical envelopes for simulated industrial motor sensors
    "plausibility_limits": {
        "temperature": (-20.0, 200.0),
        "vibration": (0.0, 50.0),
        "rpm": (0.0, 10000.0),
    },
    # Mark analysis untrusted whenever any reading falls outside plausibility_limits
    "untrust_on_implausible": True,
    # Configurable per-sensor minimum consecutive identical readings to flag
    # suspected flatline (does not classify stable varying readings as faulty)
    "flatline_min_consecutive": {
        "temperature": 5,
        "vibration": 5,
        "rpm": 5,
    },
    # Sensor-specific provisional trailing-flatline heuristics (recovery caution only)
    "provisional_flatline_min_consecutive": {
        "temperature": 3,
        "vibration": 2,
        "rpm": 4,
    },
    "provisional_flatline_tolerance": {
        "temperature": 0.0,
        "vibration": 0.0,
        "rpm": 0.0,
    },
    # Global consecutive clean observations required to release historical count penalties / trust
    "recovery_min_consecutive_clean_rows": 12,
    # Optional per-sensor value tolerance for consecutive identical checks
    "flatline_tolerance": {
        "temperature": 0.0,
        "vibration": 0.0,
        "rpm": 0.0,
    },
    # Isolated transient spike settings (must jump and revert vs. neighbors)
    "spike_thresholds_pct": {
        "temperature": 30.0,
        "vibration": 50.0,
        "rpm": 20.0,
    },
    "spike_min_absolute_delta": {
        "temperature": 10.0,
        "vibration": 2.0,
        "rpm": 100.0,
    },
    # Maximum consecutive points in a reverting in-bounds glitch burst
    "max_spike_burst_length": 3,
    # Independently configurable staleness / gap parameters
    "expected_sampling_interval_seconds": 600.0,
    "enable_gap_check": True,
    "max_timestamp_gap_multiplier": 3.0,
    "enable_freshness_check": True,
    "max_staleness_seconds": 3600.0,
    # Transparent deterministic 0-100 scoring weights and category caps
    "scoring": {
        "missing_rate_multiplier": 60.0,
        "missing_max_penalty": 30.0,
        "invalid_rate_multiplier": 80.0,
        "invalid_max_penalty": 30.0,
        "exact_duplicate_record_penalty": 4.0,
        "duplicate_timestamp_penalty": 8.0,
        "duplicates_max_penalty": 15.0,
        "implausible_penalty_per_reading": 15.0,
        "implausible_max_penalty": 35.0,
        "spike_penalty_per_event": 5.0,
        "spike_max_penalty": 15.0,
        "flatline_penalty_per_event": 8.0,
        "timestamp_gap_penalty_per_event": 5.0,
        "freshness_stale_penalty": 10.0,
        "stale_max_penalty": 20.0,
    },
    # Score-to-category thresholds
    "category_thresholds": {
        "good_min": 85.0,
        "fair_min": 60.0,
    },
    # Explicit source timezone for naive timestamps (None = preserve all-naive, fail closed on mixed aware/naive)
    "source_timezone": None,
    # Asset-type schema parameterization (defaults preserve Electric Motor behavior)
    "asset_type": "motor",
    "id_column": "motor_id",
    "sensor_channels": list(NUMERIC_COLUMNS),
}


def get_default_quality_config():
    """Return a deep copy of the illustrative default quality configuration."""
    return deepcopy(DEFAULT_QUALITY_CONFIG)


def _merge_config(user_config):
    """Merge partial user configuration overrides onto a copy of defaults."""
    merged = get_default_quality_config()
    if not isinstance(user_config, dict):
        return merged

    for key, val in user_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key].update(deepcopy(val))
        else:
            merged[key] = deepcopy(val)
    return merged


def _is_missing_value(value):
    """Return True only when a raw value represents missingness, not invalid text."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _parse_finite_float(value):
    """Parse value into a finite float, returning None if missing or non-numeric."""
    if _is_missing_value(value) or isinstance(value, bool):
        return None
    try:
        num = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def _parse_timestamp_value(value):
    """Parse a raw timestamp safely without raising, returning pd.Timestamp or None."""
    if _is_missing_value(value):
        return None
    try:
        ts = pd.to_datetime(value, errors="coerce")
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    return ts


def _format_raw_value(value):
    """Preserve raw values in inspectable display form without mutating data."""
    if _is_missing_value(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return value


def load_raw_sensor_data(file_path):
    """Load a CSV preserving raw strings so bad cells can be audited, not rejected.

    Unlike load_sensor_data(), this never coerces or drops invalid values. It
    raises ValueError only if required column headers are absent.
    """
    df = pd.read_csv(file_path, dtype=str, keep_default_na=False)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in CSV: {missing_columns}")
    return df


def _resolve_sensor_channels(config=None):
    """Return tuple of monitored sensor channel names from config or motor defaults."""
    if isinstance(config, dict):
        raw = config.get("sensor_channels")
        if isinstance(raw, (list, tuple)) and raw:
            cleaned = tuple(str(c).strip() for c in raw if isinstance(c, str) and c.strip())
            if cleaned:
                return cleaned
    return tuple(NUMERIC_COLUMNS)


def _resolve_id_column(config=None):
    """Return asset identifier column name from config or default 'motor_id'."""
    if isinstance(config, dict):
        raw = config.get("id_column")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return "motor_id"


def _classify_cells(work_df, source_timezone=None, sensor_channels=None, id_column="motor_id"):
    """Audit timestamp, asset identifier, and numeric sensor cells without mutating work_df.

    Each inspected cell falls into at most one state: valid, missing, or invalid
    (preventing double penalties between missingness and invalid values).
    """
    channels = tuple(sensor_channels) if sensor_channels else tuple(NUMERIC_COLUMNS)
    id_col = id_column if isinstance(id_column, str) and id_column.strip() else "motor_id"
    missing_items = []
    invalid_items = []
    parsed_rows = []

    has_ts_col = "timestamp" in work_df.columns
    ts_meta = (
        normalize_timestamp_sequence(
            work_df["timestamp"].tolist(), source_timezone=source_timezone
        )
        if has_ts_col
        else {
            "timestamps": [None] * len(work_df),
            "valid_count": 0,
            "total_count": len(work_df),
            "latest_arrival_valid": False,
            "all_invalid": True,
            "has_mixed_tz": False,
            "invalid_source_timezone": False,
            "has_ambiguous_tz": False,
            "ambiguous_or_nonexistent_count": 0,
            "tz_mode": "invalid",
        }
    )
    norm_timestamps = ts_meta["timestamps"]

    present_cols = [
        col for col in ["timestamp", id_col] + list(channels) if col in work_df.columns
    ]
    total_cells_checked = len(work_df) * len(present_cols)

    for row_pos, (orig_idx, row) in enumerate(work_df.iterrows()):
        row_record = {
            "row_index": orig_idx,
            "row_position": row_pos,
            "timestamp": None,
            "raw_timestamp": _format_raw_value(row["timestamp"])
            if has_ts_col
            else None,
            "motor_id": None,
            "sensors": {},
            "raw_sensors": {},
        }

        if has_ts_col:
            raw_ts = row["timestamp"]
            if _is_missing_value(raw_ts):
                missing_items.append(
                    {"row_index": orig_idx, "row_position": row_pos, "column": "timestamp", "raw_value": None}
                )
            else:
                ts_val = norm_timestamps[row_pos]
                if ts_val is None:
                    invalid_items.append(
                        {
                            "row_index": orig_idx,
                            "row_position": row_pos,
                            "column": "timestamp",
                            "raw_value": _format_raw_value(raw_ts),
                        }
                    )
                else:
                    row_record["timestamp"] = ts_val

        if id_col in work_df.columns:
            raw_mid = row[id_col]
            if _is_missing_value(raw_mid):
                missing_items.append(
                    {"row_index": orig_idx, "row_position": row_pos, "column": id_col, "raw_value": None}
                )
            else:
                row_record["motor_id"] = str(raw_mid).strip()

        for sensor in channels:
            if sensor not in work_df.columns:
                continue
            raw_val = row[sensor]
            row_record["raw_sensors"][sensor] = _format_raw_value(raw_val)
            if _is_missing_value(raw_val):
                missing_items.append(
                    {"row_index": orig_idx, "row_position": row_pos, "column": sensor, "raw_value": None}
                )
                row_record["sensors"][sensor] = None
            else:
                num_val = _parse_finite_float(raw_val)
                if num_val is None:
                    invalid_items.append(
                        {
                            "row_index": orig_idx,
                            "row_position": row_pos,
                            "column": sensor,
                            "raw_value": _format_raw_value(raw_val),
                        }
                    )
                    row_record["sensors"][sensor] = None
                else:
                    row_record["sensors"][sensor] = num_val

        parsed_rows.append(row_record)

    return {
        "total_cells_checked": total_cells_checked,
        "missing_items": missing_items,
        "invalid_items": invalid_items,
        "parsed_rows": parsed_rows,
        "timestamp_meta": ts_meta,
    }


def _check_duplicates(parsed_rows, sensor_channels=None):
    """Separate exact duplicate records from conflicting duplicate timestamps."""
    channels = tuple(sensor_channels) if sensor_channels else tuple(NUMERIC_COLUMNS)
    seen_exact = {}
    exact_duplicates = []
    non_exact_by_ts = {}

    for rec in parsed_rows:
        signature = (
            rec["motor_id"],
            rec["timestamp"].isoformat() if rec["timestamp"] is not None else rec["raw_timestamp"],
            tuple(
                (
                    sensor,
                    rec["sensors"].get(sensor)
                    if rec["sensors"].get(sensor) is not None
                    else f"RAW:{rec['raw_sensors'].get(sensor)}",
                )
                for sensor in channels
            ),
        )
        if signature in seen_exact:
            exact_duplicates.append(
                {
                    "row_index": rec["row_index"],
                    "row_position": rec["row_position"],
                    "first_row_index": seen_exact[signature],
                    "timestamp": rec["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
                    if rec["timestamp"] is not None
                    else rec["raw_timestamp"],
                    "detail": "Exact duplicate record across motor_id, timestamp, and sensor values.",
                }
            )
            continue

        seen_exact[signature] = rec["row_index"]
        if rec["timestamp"] is not None:
            non_exact_by_ts.setdefault(rec["timestamp"], []).append(rec)

    duplicate_timestamps = []
    for ts, group in non_exact_by_ts.items():
        if len(group) > 1:
            duplicate_timestamps.append(
                {
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "row_indices": [item["row_index"] for item in group],
                    "row_positions": [item["row_position"] for item in group],
                    "occurrence_count": len(group),
                    "detail": (
                        f"{len(group)} conflicting records share timestamp "
                        f"{ts.strftime('%Y-%m-%d %H:%M:%S')}."
                    ),
                }
            )

    return {
        "exact_duplicate_records": exact_duplicates,
        "duplicate_timestamps": duplicate_timestamps,
    }


def _build_chronological_valid_series(parsed_rows):
    """Order parsed rows chronologically when timestamps exist, preserving arrival order."""
    with_ts = [rec for rec in parsed_rows if rec["timestamp"] is not None]
    if with_ts:
        return sorted(with_ts, key=lambda rec: (rec["timestamp"], rec["row_position"]))
    return list(parsed_rows)


def _check_plausibility(ordered_rows, config, conflicting_timestamps=None, sensor_channels=None):
    """Flag physically implausible numeric values without altering or dropping them."""
    channels = tuple(sensor_channels) if sensor_channels else _resolve_sensor_channels(config)
    limits = config["plausibility_limits"]
    conflicting_set = set(conflicting_timestamps or ())
    implausible_items = []
    plausible_series_by_sensor = {sensor: [] for sensor in channels}

    for ordered_pos, rec in enumerate(ordered_rows):
        ts_str = (
            rec["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
            if rec["timestamp"] is not None
            else rec["raw_timestamp"]
        )
        is_conflicting_ts = bool(ts_str is not None and ts_str in conflicting_set)
        for sensor in channels:
            val = rec["sensors"].get(sensor)
            if val is None:
                continue
            bounds = limits.get(sensor)
            if bounds is not None:
                low, high = bounds
                if val < low or val > high:
                    implausible_items.append(
                        {
                            "row_index": rec["row_index"],
                            "row_position": rec["row_position"],
                            "timestamp": ts_str,
                            "sensor": sensor,
                            "raw_value": rec["raw_sensors"].get(sensor),
                            "numeric_value": val,
                            "illustrative_bounds": (low, high),
                            "detail": (
                                f"{sensor} reading {val} falls outside illustrative "
                                f"plausible range [{low}, {high}]."
                            ),
                        }
                    )
                    # Excluded from downstream spike/flatline checks to prevent double penalties
                    continue

            plausible_series_by_sensor[sensor].append(
                {
                    "row_index": rec["row_index"],
                    "row_position": rec["row_position"],
                    "ordered_pos": ordered_pos,
                    "is_conflicting": is_conflicting_ts,
                    "timestamp": rec["timestamp"],
                    "timestamp_str": ts_str,
                    "value": val,
                    "raw_value": rec["raw_sensors"].get(sensor),
                }
            )

    return implausible_items, plausible_series_by_sensor


def _check_sudden_spikes(plausible_series_by_sensor, config, timestamp_integrity_passed=True):
    """Detect isolated transient spikes and bounded reverting bursts.

    Sustained ramps, step changes, or latest fault escalations are intentionally NOT
    classified as glitch spikes. Flagged spikes are marked suspicious—never confirmed
    sensor failure.
    """
    pct_limits = config["spike_thresholds_pct"]
    min_abs_limits = config["spike_min_absolute_delta"]
    max_burst_len = int(config.get("max_spike_burst_length", 3))
    spikes = []

    for sensor, points in plausible_series_by_sensor.items():
        if len(points) < 3:
            continue

        pct_threshold = float(pct_limits.get(sensor, 30.0))
        min_delta = float(min_abs_limits.get(sensor, 0.0))
        flagged_indices = set()

        # Pass 1: Existing 1-step isolated transient spike detector
        for idx in range(1, len(points) - 1):
            prev_val = points[idx - 1]["value"]
            curr_val = points[idx]["value"]
            next_val = points[idx + 1]["value"]

            delta_prev = curr_val - prev_val
            delta_next = curr_val - next_val
            # Must jump in the same direction relative to BOTH immediate neighbors
            if delta_prev * delta_next <= 0:
                continue

            min_jump = min(abs(delta_prev), abs(delta_next))
            neighbor_spread = abs(next_val - prev_val)
            if min_jump < min_delta or neighbor_spread >= min_jump:
                continue

            neighbor_avg = calculate_average([prev_val, next_val])
            pct_dev = calculate_percentage_deviation([neighbor_avg, curr_val])
            if pct_dev is None or pct_dev < pct_threshold:
                continue

            flagged_indices.add(idx)
            spikes.append(
                {
                    "row_index": points[idx]["row_index"],
                    "row_position": points[idx]["row_position"],
                    "timestamp": points[idx]["timestamp_str"],
                    "sensor": sensor,
                    "raw_value": points[idx]["raw_value"],
                    "numeric_value": curr_val,
                    "neighbor_average": round(neighbor_avg, 4),
                    "percentage_deviation_from_neighbors": round(pct_dev, 2),
                    "classification": "suspicious_spike",
                    "detail": (
                        f"Suspected transient spike in {sensor} ({curr_val} vs neighbor "
                        f"avg {round(neighbor_avg, 2)}, {round(pct_dev, 1)}% shift) — "
                        "verify sensor wiring/transient event (not a confirmed failure)."
                    ),
                }
            )

        # Pass 2: Bounded reverting burst detector (2..max_burst_len consecutive points)
        if timestamp_integrity_passed is True and max_burst_len >= 2 and len(points) >= 4:
            start = 1
            while start <= len(points) - 3:
                if start in flagged_indices:
                    start += 1
                    continue

                matched = False
                max_len = min(max_burst_len, len(points) - 1 - start)
                for burst_len in range(max_len, 1, -1):
                    end = start + burst_len - 1
                    if any(k in flagged_indices for k in range(start - 1, end + 2)):
                        continue

                    expected_pos = list(
                        range(
                            points[start - 1]["ordered_pos"],
                            points[end + 1]["ordered_pos"] + 1,
                        )
                    )
                    actual_pos = [
                        points[k]["ordered_pos"] for k in range(start - 1, end + 2)
                    ]
                    if actual_pos != expected_pos:
                        continue
                    if any(points[k].get("is_conflicting") for k in range(start - 1, end + 2)):
                        continue

                    pre_val = points[start - 1]["value"]
                    post_val = points[end + 1]["value"]
                    neighbor_avg = calculate_average([pre_val, post_val])
                    neighbor_spread = abs(post_val - pre_val)

                    coherent = True
                    max_pct_dev = 0.0
                    for k in range(start, end + 1):
                        val_k = points[k]["value"]
                        dp = val_k - pre_val
                        dn = val_k - post_val
                        if dp * dn <= 0:
                            coherent = False
                            break
                        min_jump = min(abs(dp), abs(dn))
                        if min_jump < min_delta or neighbor_spread >= min_jump:
                            coherent = False
                            break
                        pct_dev = calculate_percentage_deviation([neighbor_avg, val_k])
                        if pct_dev is None or pct_dev < pct_threshold:
                            coherent = False
                            break
                        if pct_dev > max_pct_dev:
                            max_pct_dev = pct_dev

                    if coherent:
                        for k in range(start, end + 1):
                            flagged_indices.add(k)
                        burst_vals = [points[k]["value"] for k in range(start, end + 1)]
                        spikes.append(
                            {
                                "row_index": points[start]["row_index"],
                                "row_indices": [points[k]["row_index"] for k in range(start, end + 1)],
                                "row_position": points[start]["row_position"],
                                "row_positions": [points[k]["row_position"] for k in range(start, end + 1)],
                                "burst_length": burst_len,
                                "timestamp": points[start]["timestamp_str"],
                                "sensor": sensor,
                                "raw_value": points[start]["raw_value"],
                                "numeric_value": burst_vals[0],
                                "neighbor_average": round(neighbor_avg, 4),
                                "percentage_deviation_from_neighbors": round(max_pct_dev, 2),
                                "classification": "suspected_spike_burst",
                                "detail": (
                                    f"Suspected {burst_len}-point transient burst in {sensor} "
                                    f"({burst_vals} vs neighbor avg {round(neighbor_avg, 2)}, "
                                    f"up to {round(max_pct_dev, 1)}% shift) — "
                                    "verify sensor wiring/transient event (not a confirmed failure)."
                                ),
                            }
                        )
                        start = end + 1
                        matched = True
                        break
                if not matched:
                    start += 1

    return spikes


def _check_flatlines(plausible_series_by_sensor, config):
    """Flag runs of consecutive identical readings per configurable sensor thresholds.

    Normal low-noise variation is never treated as flatlined. Findings are reported
    strictly as 'suspected_flatline' for human verification.
    """
    min_consec_map = config["flatline_min_consecutive"]
    tol_map = config["flatline_tolerance"]
    flatlines = []

    for sensor, points in plausible_series_by_sensor.items():
        min_required = int(min_consec_map.get(sensor, 5))
        if min_required < 2 or len(points) < min_required:
            continue

        tolerance = float(tol_map.get(sensor, 0.0))
        run_start = 0

        for idx in range(1, len(points) + 1):
            in_run = (
                idx < len(points)
                and abs(points[idx]["value"] - points[run_start]["value"]) <= tolerance
            )
            if in_run:
                continue

            run_len = idx - run_start
            if run_len >= min_required:
                start_pt = points[run_start]
                end_pt = points[idx - 1]
                flatlines.append(
                    {
                        "sensor": sensor,
                        "consecutive_count": run_len,
                        "threshold_min_consecutive": min_required,
                        "repeated_value": start_pt["value"],
                        "start_timestamp": start_pt["timestamp_str"],
                        "end_timestamp": end_pt["timestamp_str"],
                        "row_positions": [pt["row_position"] for pt in points[run_start:idx]],
                        "classification": "suspected_flatline",
                        "detail": (
                            f"Suspected flatline in {sensor}: {run_len} consecutive identical "
                            f"readings at {start_pt['value']} ({start_pt['timestamp_str']} to "
                            f"{end_pt['timestamp_str']}) — verify frozen telemetry vs. steady load."
                        ),
                    }
                )
            run_start = idx

    return flatlines


TRUST_RECOVERY_REQUIRED_CATEGORIES = ("implausible_readings",)
PENALTY_RELEASE_CATEGORIES = (
    "implausible_readings",
    "timestamp_gaps",
    "suspected_flatlines",
    "sudden_spikes",
    "exact_duplicate_records",
    "duplicate_timestamps",
)
ALLOWED_RECOVERY_RESET_REASONS = frozenset({
    "no_data",
    "no_ordered_rows",
    "timestamp_integrity_failed",
    "conflicting_or_invalid_timestamp",
    "exact_duplicate_record",
    "missing_motor_id",
    "missing_sensor_channel",
    "suspected_flatline",
    "provisional_trailing_flatline",
    "sudden_spike_or_burst",
    "timestamp_gap",
    "missing_invalid_or_implausible_sensor",
    "current_freshness_stale",
})


def _resolve_provisional_threshold(raw_val, confirmed_min, default_val):
    """Validate sensor-specific provisional minimum length; disable if >= confirmed_min."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, int):
        val = default_val
    elif raw_val < 2:
        val = default_val
    else:
        val = raw_val
    if val >= confirmed_min:
        return None
    return val


def _resolve_provisional_tolerance(raw_val, default_val=0.0):
    """Validate sensor-specific provisional tolerance into a finite non-negative float."""
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return default_val
    try:
        val = float(raw_val)
    except (OverflowError, TypeError, ValueError):
        return default_val
    if not math.isfinite(val) or val < 0.0:
        return default_val
    return val


def _detect_provisional_trailing_flatlines(plausible_series_by_sensor, ordered_rows, config):
    """Identify unconfirmed trailing flatline runs anchored at the true chronological tail."""
    if not ordered_rows or len(ordered_rows) < 2:
        return set(), []

    latest_rec = ordered_rows[-1]
    latest_row_pos = latest_rec["row_position"]
    latest_ordered_pos = len(ordered_rows) - 1

    confirmed_map = config.get("flatline_min_consecutive", {})
    prov_min_map = config.get("provisional_flatline_min_consecutive", {})
    prov_tol_map = config.get("provisional_flatline_tolerance", {})
    fallback_tol_map = config.get("flatline_tolerance", {})
    default_prov_mins = {"temperature": 3, "vibration": 2, "rpm": 4}

    provisional_positions = set()
    provisional_details = []

    for sensor, points in plausible_series_by_sensor.items():
        if not points:
            continue
        confirmed_min = int(confirmed_map.get(sensor, 5))
        prov_min = _resolve_provisional_threshold(
            prov_min_map.get(sensor, default_prov_mins.get(sensor, 3)),
            confirmed_min,
            default_prov_mins.get(sensor, 3),
        )
        if prov_min is None:
            continue

        # Must match the true chronological tail of ordered_rows
        tail_pt = points[-1]
        if tail_pt["row_position"] != latest_row_pos or tail_pt["ordered_pos"] != latest_ordered_pos:
            continue

        tol = _resolve_provisional_tolerance(
            prov_tol_map.get(sensor, fallback_tol_map.get(sensor, 0.0)),
            0.0,
        )
        tail_val = tail_pt["value"]
        run_start = len(points) - 1
        while run_start > 0:
            prev_pt = points[run_start - 1]
            curr_pt = points[run_start]
            if curr_pt["ordered_pos"] - prev_pt["ordered_pos"] != 1:
                break
            if abs(prev_pt["value"] - tail_val) > tol:
                break
            run_start -= 1

        run_len = len(points) - run_start
        if prov_min <= run_len < confirmed_min:
            run_positions = [pt["row_position"] for pt in points[run_start:]]
            provisional_positions.update(run_positions)
            provisional_details.append(
                {
                    "sensor": sensor,
                    "trailing_count": run_len,
                    "provisional_threshold": prov_min,
                    "confirmed_threshold": confirmed_min,
                    "row_positions": run_positions,
                }
            )

    return provisional_positions, provisional_details


def _evaluate_global_recovery(
    ordered_rows,
    work_columns,
    active_config,
    timestamp_integrity_failed,
    conflicting_ts_strs,
    missing_or_invalid_row_positions,
    implausible_row_positions,
    exact_duplicate_row_positions,
    conflicting_duplicate_row_positions,
    flatline_row_positions,
    spike_row_positions,
    provisional_flatline_row_positions,
    issue_counts,
    freshness_finding,
):
    """Evaluate 12-observation global recovery, latest-row validity, and metadata invariants."""
    raw_req = active_config.get("recovery_min_consecutive_clean_rows", 12)
    required = (
        raw_req
        if isinstance(raw_req, int) and not isinstance(raw_req, bool) and raw_req >= 1
        else 12
    )

    recovery_required_for_trust = bool(
        active_config.get("untrust_on_implausible", True)
        and any(issue_counts.get(cat, 0) > 0 for cat in TRUST_RECOVERY_REQUIRED_CATEGORIES)
    )
    recovery_required_for_penalty_release = any(
        issue_counts.get(cat, 0) > 0 for cat in PENALTY_RELEASE_CATEGORIES
    )
    current_freshness_valid = bool(freshness_finding is None)
    provisional_active = bool(provisional_flatline_row_positions)

    if not ordered_rows:
        return {
            "required_clean_streak": required,
            "consecutive_clean_observations": 0,
            "max_clean_streak_observed": 0,
            "recovery_achieved": False,
            "latest_observation_valid": False,
            "current_freshness_valid": current_freshness_valid,
            "historical_penalties_released": False,
            "last_reset_reason": "timestamp_integrity_failed" if timestamp_integrity_failed else "no_ordered_rows",
            "recovery_required_for_trust": recovery_required_for_trust,
            "recovery_required_for_penalty_release": recovery_required_for_penalty_release,
            "provisional_trailing_flatline_active": False,
        }

    limits = active_config["plausibility_limits"]
    channels = _resolve_sensor_channels(active_config)
    id_col = _resolve_id_column(active_config)
    expected_interval = float(active_config["expected_sampling_interval_seconds"])
    max_gap = expected_interval * float(active_config["max_timestamp_gap_multiplier"])
    gap_enabled = bool(active_config["enable_gap_check"]) and expected_interval > 0
    has_all_channels = all(col in work_columns for col in channels)
    has_motor_id_col = id_col in work_columns

    gap_row_positions = set()
    if gap_enabled:
        for idx in range(1, len(ordered_rows)):
            prev_ts = ordered_rows[idx - 1]["timestamp"]
            curr_ts = ordered_rows[idx]["timestamp"]
            gap_sec = (
                safe_elapsed_seconds(curr_ts, prev_ts)
                if prev_ts is not None and curr_ts is not None
                else None
            )
            if gap_sec is None or gap_sec > max_gap:
                gap_row_positions.add(ordered_rows[idx]["row_position"])

    latest_rec = ordered_rows[-1]
    latest_row_pos = latest_rec["row_position"]
    latest_sensors_valid = bool(
        has_all_channels
        and (not has_motor_id_col or bool(latest_rec.get("motor_id")))
        and all(
            latest_rec["sensors"].get(sensor) is not None
            and (
                limits[sensor][0]
                <= latest_rec["sensors"][sensor]
                <= limits[sensor][1]
            )
            for sensor in channels
        )
    )
    latest_row_quality_valid = bool(
        latest_row_pos not in missing_or_invalid_row_positions
        and latest_row_pos not in implausible_row_positions
        and latest_row_pos not in exact_duplicate_row_positions
        and latest_row_pos not in conflicting_duplicate_row_positions
        and latest_row_pos not in gap_row_positions
        and latest_row_pos not in flatline_row_positions
        and latest_row_pos not in spike_row_positions
    )
    latest_observation_valid = bool(
        (not timestamp_integrity_failed)
        and latest_sensors_valid
        and current_freshness_valid
        and latest_row_quality_valid
    )

    streak = 0
    max_streak = 0
    last_reset_reason = None

    for rec in ordered_rows:
        row_pos = rec["row_position"]
        ts = rec["timestamp"]
        ts_str = ts.strftime("%Y-%m-%d %H:%M:%S") if ts is not None else None

        reset_reason = None
        if ts is None or ts_str in conflicting_ts_strs or row_pos in conflicting_duplicate_row_positions:
            reset_reason = "conflicting_or_invalid_timestamp"
        elif row_pos in exact_duplicate_row_positions:
            reset_reason = "exact_duplicate_record"
        elif has_motor_id_col and not rec.get("motor_id"):
            reset_reason = "missing_motor_id"
        elif not has_all_channels:
            reset_reason = "missing_sensor_channel"
        elif row_pos in flatline_row_positions:
            reset_reason = "suspected_flatline"
        elif row_pos in provisional_flatline_row_positions:
            reset_reason = "provisional_trailing_flatline"
        elif row_pos in spike_row_positions:
            reset_reason = "sudden_spike_or_burst"
        elif row_pos in gap_row_positions:
            reset_reason = "timestamp_gap"
        elif row_pos in missing_or_invalid_row_positions or row_pos in implausible_row_positions:
            reset_reason = "missing_invalid_or_implausible_sensor"
        else:
            for sensor in channels:
                val = rec["sensors"].get(sensor)
                low, high = limits[sensor]
                if val is None or not (low <= val <= high):
                    reset_reason = "missing_invalid_or_implausible_sensor"
                    break

        if reset_reason is not None:
            streak = 0
            last_reset_reason = reset_reason
        else:
            streak += 1
            if streak > max_streak:
                max_streak = streak

    if timestamp_integrity_failed:
        streak = 0
        last_reset_reason = "timestamp_integrity_failed"
    elif not current_freshness_valid:
        streak = 0
        last_reset_reason = "current_freshness_stale"

    recovery_achieved = bool(
        (not timestamp_integrity_failed)
        and current_freshness_valid
        and latest_observation_valid
        and (not provisional_active)
        and (streak >= required)
    )
    historical_penalties_released = bool(
        recovery_achieved and recovery_required_for_penalty_release
    )

    return {
        "required_clean_streak": required,
        "consecutive_clean_observations": streak,
        "max_clean_streak_observed": max_streak,
        "recovery_achieved": recovery_achieved,
        "latest_observation_valid": latest_observation_valid,
        "current_freshness_valid": current_freshness_valid,
        "historical_penalties_released": historical_penalties_released,
        "last_reset_reason": last_reset_reason,
        "recovery_required_for_trust": recovery_required_for_trust,
        "recovery_required_for_penalty_release": recovery_required_for_penalty_release,
        "provisional_trailing_flatline_active": provisional_active,
    }


def _check_staleness(ordered_rows, config, reference_time):
    """Evaluate timestamp gaps and dataset freshness independently.

    Freshness is ONLY evaluated when an explicit reference_time is supplied;
    never compares against current system clock automatically.
    """
    expected_interval = float(config["expected_sampling_interval_seconds"])
    gap_enabled = bool(config["enable_gap_check"])
    freshness_enabled = bool(config["enable_freshness_check"])

    unique_timestamps = sorted({rec["timestamp"] for rec in ordered_rows if rec["timestamp"] is not None})
    timestamp_gaps = []

    if gap_enabled and len(unique_timestamps) >= 2 and expected_interval > 0:
        max_gap = expected_interval * float(config["max_timestamp_gap_multiplier"])
        for idx in range(1, len(unique_timestamps)):
            gap_seconds = safe_elapsed_seconds(unique_timestamps[idx], unique_timestamps[idx - 1])
            if gap_seconds is not None and gap_seconds > max_gap:
                timestamp_gaps.append(
                    {
                        "from_timestamp": unique_timestamps[idx - 1].strftime("%Y-%m-%d %H:%M:%S"),
                        "to_timestamp": unique_timestamps[idx].strftime("%Y-%m-%d %H:%M:%S"),
                        "gap_seconds": round(gap_seconds, 1),
                        "threshold_seconds": round(max_gap, 1),
                        "detail": (
                            f"Timestamp gap of {round(gap_seconds / 60.0, 1)} min exceeds "
                            f"illustrative limit of {round(max_gap / 60.0, 1)} min."
                        ),
                    }
                )

    freshness_finding = None
    if not freshness_enabled:
        freshness_status = "disabled"
    elif reference_time is None:
        freshness_status = "not_checked_no_reference_time"
    else:
        parsed_ref = normalize_timestamp_sequence(
            [reference_time], source_timezone=config.get("source_timezone")
        )["timestamps"][0]
        if parsed_ref is None or not unique_timestamps:
            freshness_status = "not_checked_invalid_or_empty"
        else:
            latest_ts = unique_timestamps[-1]
            age_seconds = safe_elapsed_seconds(parsed_ref, latest_ts)
            max_staleness = float(config["max_staleness_seconds"])
            if age_seconds is None:
                freshness_status = "not_checked_invalid_or_empty"
            elif age_seconds > max_staleness:
                freshness_status = "checked_stale"
                freshness_finding = {
                    "latest_timestamp": latest_ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "reference_time": parsed_ref.strftime("%Y-%m-%d %H:%M:%S"),
                    "age_seconds": round(age_seconds, 1),
                    "threshold_seconds": round(max_staleness, 1),
                    "detail": (
                        f"Latest reading ({latest_ts.strftime('%Y-%m-%d %H:%M:%S')}) lags "
                        f"supplied reference time by {round(age_seconds / 60.0, 1)} min "
                        f"(limit: {round(max_staleness / 60.0, 1)} min)."
                    ),
                }
            else:
                freshness_status = "checked_fresh"

    return {
        "gap_check_enabled": gap_enabled,
        "freshness_check_enabled": freshness_enabled,
        "freshness_status": freshness_status,
        "timestamp_gaps": timestamp_gaps,
        "freshness_finding": freshness_finding,
    }


def _compute_score_and_breakdown(
    total_cells_checked,
    issue_counts,
    config,
    recovery_info=None,
):
    """Calculate transparent, capped deductions with zero double counting."""
    weights = config["scoring"]
    penalties_released = bool(
        isinstance(recovery_info, dict)
        and recovery_info.get("recovery_achieved") is True
        and recovery_info.get("historical_penalties_released") is True
    )
    release_suffix = " (released after verified recovery)" if penalties_released else ""

    missing_count = issue_counts["missing_cells"]
    invalid_count = issue_counts["invalid_cells"]

    missing_rate = (missing_count / total_cells_checked) if total_cells_checked > 0 else 0.0
    invalid_rate = (invalid_count / total_cells_checked) if total_cells_checked > 0 else 0.0

    missing_ded = round(
        min(weights["missing_max_penalty"], missing_rate * weights["missing_rate_multiplier"]),
        2,
    )
    invalid_ded = round(
        min(weights["invalid_max_penalty"], invalid_rate * weights["invalid_rate_multiplier"]),
        2,
    )

    dup_raw = (
        issue_counts["exact_duplicate_records"] * weights["exact_duplicate_record_penalty"]
        + issue_counts["duplicate_timestamps"] * weights["duplicate_timestamp_penalty"]
    )
    dup_ded = 0.0 if penalties_released else round(min(weights["duplicates_max_penalty"], dup_raw), 2)

    implausible_ded = (
        0.0
        if penalties_released
        else round(
            min(
                weights["implausible_max_penalty"],
                issue_counts["implausible_readings"] * weights["implausible_penalty_per_reading"],
            ),
            2,
        )
    )

    spike_ded = (
        0.0
        if penalties_released
        else round(
            min(
                weights["spike_max_penalty"],
                issue_counts["sudden_spikes"] * weights["spike_penalty_per_event"],
            ),
            2,
        )
    )

    hist_stale_raw = (
        0.0
        if penalties_released
        else (
            issue_counts["suspected_flatlines"] * weights["flatline_penalty_per_event"]
            + issue_counts["timestamp_gaps"] * weights["timestamp_gap_penalty_per_event"]
        )
    )
    current_stale_raw = weights["freshness_stale_penalty"] if issue_counts["freshness_stale"] > 0 else 0.0
    stale_ded = round(min(weights["stale_max_penalty"], hist_stale_raw + current_stale_raw), 2)

    breakdown = [
        {
            "category": "Missing Values",
            "issue_count": missing_count,
            "formula": f"min(cap, (missing / {total_cells_checked}) * {weights['missing_rate_multiplier']})",
            "deduction": missing_ded,
            "cap": weights["missing_max_penalty"],
        },
        {
            "category": "Invalid / Non-Numeric Values",
            "issue_count": invalid_count,
            "formula": f"min(cap, (invalid / {total_cells_checked}) * {weights['invalid_rate_multiplier']})",
            "deduction": invalid_ded,
            "cap": weights["invalid_max_penalty"],
        },
        {
            "category": "Duplicate Records & Timestamps",
            "issue_count": issue_counts["exact_duplicate_records"] + issue_counts["duplicate_timestamps"],
            "formula": (
                f"min(cap, exact*{weights['exact_duplicate_record_penalty']} + "
                f"conflicting_ts*{weights['duplicate_timestamp_penalty']}){release_suffix}"
            ),
            "deduction": dup_ded,
            "cap": weights["duplicates_max_penalty"],
        },
        {
            "category": "Physical Plausibility",
            "issue_count": issue_counts["implausible_readings"],
            "formula": f"min(cap, count * {weights['implausible_penalty_per_reading']}){release_suffix}",
            "deduction": implausible_ded,
            "cap": weights["implausible_max_penalty"],
        },
        {
            "category": "Suspected Transient Spikes",
            "issue_count": issue_counts["sudden_spikes"],
            "formula": f"min(cap, count * {weights['spike_penalty_per_event']}){release_suffix}",
            "deduction": spike_ded,
            "cap": weights["spike_max_penalty"],
        },
        {
            "category": "Suspected Flatlines & Staleness",
            "issue_count": (
                issue_counts["suspected_flatlines"]
                + issue_counts["timestamp_gaps"]
                + issue_counts["freshness_stale"]
            ),
            "formula": (
                f"min(cap, flatlines*{weights['flatline_penalty_per_event']} + "
                f"gaps*{weights['timestamp_gap_penalty_per_event']} + "
                f"stale_ref*{weights['freshness_stale_penalty']}){release_suffix}"
            ),
            "deduction": stale_ded,
            "cap": weights["stale_max_penalty"],
        },
    ]

    total_deduction = round(sum(item["deduction"] for item in breakdown), 2)
    score = round(max(0.0, 100.0 - total_deduction), 2)
    return score, total_deduction, breakdown


def assess_motor_data_quality(motor_df, motor_id=None, config=None, reference_time=None):
    """Audit sensor data reliability for a single motor without modifying raw inputs."""
    active_config = _merge_config(config)
    channels = _resolve_sensor_channels(active_config)
    id_col = _resolve_id_column(active_config)

    resolved_motor_id = str(motor_id) if motor_id else "Unknown Motor"
    if (
        not motor_id
        and isinstance(motor_df, pd.DataFrame)
        and not motor_df.empty
        and id_col in motor_df.columns
    ):
        non_empty_ids = [
            str(v).strip()
            for v in motor_df[id_col].tolist()
            if not _is_missing_value(v)
        ]
        if non_empty_ids:
            resolved_motor_id = non_empty_ids[0]

    if motor_df is None or not isinstance(motor_df, pd.DataFrame) or motor_df.empty:
        return {
            "motor_id": resolved_motor_id,
            "record_count": 0,
            "valid_timestamp_count": 0,
            "usable_sensor_channels": 0,
            "quality_score": 0.0,
            "total_deduction": 100.0,
            "quality_category": "Insufficient Data",
            "confidence_level": "Untrusted",
            "is_analysis_trusted": False,
            "trust_summary": (
                "Insufficient Data: no sensor records available; motor health results "
                "cannot be trusted."
            ),
            "issue_counts": {
                "missing_cells": 0,
                "invalid_cells": 0,
                "exact_duplicate_records": 0,
                "duplicate_timestamps": 0,
                "implausible_readings": 0,
                "sudden_spikes": 0,
                "suspected_flatlines": 0,
                "timestamp_gaps": 0,
                "freshness_stale": 0,
            },
            "score_breakdown": [],
            "findings": ["No sensor rows found for this motor."],
            "issue_details": {
                "missing": [],
                "invalid": [],
                "exact_duplicates": [],
                "duplicate_timestamps": [],
                "implausible": [],
                "spikes": [],
                "flatlines": [],
                "timestamp_gaps": [],
                "freshness_finding": None,
            },
            "freshness_check_status": "not_checked_no_data",
            "recovery": {
                "required_clean_streak": int(active_config.get("recovery_min_consecutive_clean_rows", 12)),
                "consecutive_clean_observations": 0,
                "max_clean_streak_observed": 0,
                "recovery_achieved": False,
                "latest_observation_valid": False,
                "current_freshness_valid": False,
                "historical_penalties_released": False,
                "last_reset_reason": "no_data",
                "recovery_required_for_trust": False,
                "recovery_required_for_penalty_release": False,
                "provisional_trailing_flatline_active": False,
            },
            "settings_disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    work_df = motor_df.copy()
    audit = _classify_cells(
        work_df,
        source_timezone=active_config.get("source_timezone"),
        sensor_channels=channels,
        id_column=id_col,
    )
    ts_meta = audit["timestamp_meta"]
    dup_info = _check_duplicates(audit["parsed_rows"], sensor_channels=channels)
    ordered_rows = _build_chronological_valid_series(audit["parsed_rows"])
    valid_ts_count = ts_meta["valid_count"]
    conflicting_ts_strs = {
        item["timestamp"] for item in dup_info["duplicate_timestamps"]
    }
    latest_valid_ts_str = (
        ordered_rows[-1]["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        if ordered_rows and ordered_rows[-1]["timestamp"] is not None
        else None
    )
    latest_timestamp_conflicting = bool(
        latest_valid_ts_str is not None and latest_valid_ts_str in conflicting_ts_strs
    )
    timestamp_integrity_failed = bool(
        (not ts_meta["latest_arrival_valid"])
        or ts_meta["all_invalid"]
        or ts_meta["has_mixed_tz"]
        or ts_meta["has_ambiguous_tz"]
        or ts_meta["invalid_source_timezone"]
        or latest_timestamp_conflicting
    )

    implausible_items, plausible_series = _check_plausibility(
        ordered_rows, active_config, conflicting_timestamps=conflicting_ts_strs, sensor_channels=channels
    )
    spike_items = _check_sudden_spikes(
        plausible_series,
        active_config,
        timestamp_integrity_passed=not timestamp_integrity_failed,
    )
    flatline_items = _check_flatlines(plausible_series, active_config)
    stale_info = _check_staleness(ordered_rows, active_config, reference_time)
    usable_channels = sum(
        1 for sensor in channels if len(plausible_series.get(sensor, [])) >= 2
    )

    issue_counts = {
        "missing_cells": len(audit["missing_items"]),
        "invalid_cells": len(audit["invalid_items"]),
        "exact_duplicate_records": len(dup_info["exact_duplicate_records"]),
        "duplicate_timestamps": len(dup_info["duplicate_timestamps"]),
        "implausible_readings": len(implausible_items),
        "sudden_spikes": len(spike_items),
        "suspected_flatlines": len(flatline_items),
        "timestamp_gaps": len(stale_info["timestamp_gaps"]),
        "freshness_stale": 1 if stale_info["freshness_finding"] is not None else 0,
    }

    missing_or_invalid_row_positions = {
        item["row_position"]
        for item in (audit["missing_items"] + audit["invalid_items"])
        if "row_position" in item
    }
    implausible_row_positions = {
        item["row_position"]
        for item in implausible_items
        if "row_position" in item
    }
    exact_duplicate_row_positions = {
        item["row_position"]
        for item in dup_info["exact_duplicate_records"]
        if "row_position" in item
    }
    conflicting_duplicate_row_positions = {
        rp
        for item in dup_info["duplicate_timestamps"]
        for rp in item.get("row_positions", ())
    }
    flatline_row_positions = {
        rp
        for item in flatline_items
        for rp in item.get("row_positions", ())
    }
    spike_row_positions = set()
    for item in spike_items:
        if "row_position" in item and isinstance(item["row_position"], int):
            spike_row_positions.add(item["row_position"])
        for rp in item.get("row_positions", ()):
            if isinstance(rp, int):
                spike_row_positions.add(rp)

    provisional_flatline_row_positions, _ = _detect_provisional_trailing_flatlines(
        plausible_series, ordered_rows, active_config
    )

    recovery_info = _evaluate_global_recovery(
        ordered_rows=ordered_rows,
        work_columns=set(work_df.columns),
        active_config=active_config,
        timestamp_integrity_failed=timestamp_integrity_failed,
        conflicting_ts_strs=conflicting_ts_strs,
        missing_or_invalid_row_positions=missing_or_invalid_row_positions,
        implausible_row_positions=implausible_row_positions,
        exact_duplicate_row_positions=exact_duplicate_row_positions,
        conflicting_duplicate_row_positions=conflicting_duplicate_row_positions,
        flatline_row_positions=flatline_row_positions,
        spike_row_positions=spike_row_positions,
        provisional_flatline_row_positions=provisional_flatline_row_positions,
        issue_counts=issue_counts,
        freshness_finding=stale_info["freshness_finding"],
    )

    pre_release_score, _, _ = _compute_score_and_breakdown(
        audit["total_cells_checked"],
        issue_counts,
        active_config,
        recovery_info=None,
    )
    score, total_deduction, breakdown = _compute_score_and_breakdown(
        audit["total_cells_checked"],
        issue_counts,
        active_config,
        recovery_info=recovery_info,
    )

    # Fewer than 2 plausible readings on all channels means health baseline cannot be formed
    if usable_channels == 0 or len(work_df) < 2:
        quality_category = "Insufficient Data"
    elif score >= active_config["category_thresholds"]["good_min"]:
        quality_category = "Good"
    elif score >= active_config["category_thresholds"]["fair_min"]:
        quality_category = "Fair"
    else:
        quality_category = "Poor"

    untrusted_due_to_implausible = bool(
        recovery_info["recovery_required_for_trust"]
        and (not recovery_info["recovery_achieved"])
    )
    score_below_fair_before_release = pre_release_score < active_config["category_thresholds"]["fair_min"]
    recovery_blocked_by_provisional = bool(
        recovery_info["provisional_trailing_flatline_active"]
        and (recovery_info["recovery_required_for_trust"] or score_below_fair_before_release)
    )
    is_trusted = bool(
        (quality_category in ("Good", "Fair"))
        and (not untrusted_due_to_implausible)
        and (not timestamp_integrity_failed)
        and recovery_info["latest_observation_valid"]
        and (not recovery_blocked_by_provisional)
    )
    if not is_trusted:
        confidence_level = "Untrusted"
    elif quality_category == "Good":
        confidence_level = "High"
    else:
        confidence_level = "Moderate"

    findings = []
    if issue_counts["missing_cells"]:
        findings.append(
            f"Detected {issue_counts['missing_cells']} missing cell(s) across sensor/metadata columns."
        )
    if issue_counts["invalid_cells"]:
        findings.append(
            f"Detected {issue_counts['invalid_cells']} invalid or non-numeric entry/entries."
        )
    if issue_counts["exact_duplicate_records"]:
        findings.append(
            f"Detected {issue_counts['exact_duplicate_records']} exact duplicate record(s)."
        )
    if issue_counts["duplicate_timestamps"]:
        findings.append(
            f"Detected {issue_counts['duplicate_timestamps']} conflicting duplicate timestamp group(s)."
        )
    for item in implausible_items:
        findings.append(item["detail"])
    for item in spike_items:
        findings.append(item["detail"])
    for item in flatline_items:
        findings.append(item["detail"])
    for item in stale_info["timestamp_gaps"]:
        findings.append(item["detail"])
    if stale_info["freshness_finding"] is not None:
        findings.append(stale_info["freshness_finding"]["detail"])

    if ts_meta["has_mixed_tz"]:
        findings.append(
            "Mixed timezone-aware and timezone-naive timestamps detected with unknown source_timezone; failing closed."
        )
    elif ts_meta["invalid_source_timezone"]:
        findings.append("Configured source_timezone is invalid; failing closed.")
    elif ts_meta["all_invalid"]:
        findings.append("All timestamps are missing or invalid; chronological state cannot be trusted.")
    elif not ts_meta["latest_arrival_valid"]:
        findings.append(
            "Latest arrival packet has a missing, invalid, or ambiguous timestamp; failing closed."
        )
    if ts_meta["ambiguous_or_nonexistent_count"]:
        findings.append(
            f"Detected {ts_meta['ambiguous_or_nonexistent_count']} ambiguous or nonexistent DST timestamp(s)."
        )
    if latest_timestamp_conflicting:
        findings.append(
            "Latest chronological timestamp has conflicting duplicate records; failing closed."
        )

    if not findings:
        findings.append(
            "All checked telemetry checks passed (no missing, invalid, duplicate, "
            "implausible, spike, or flatline issues detected)."
        )

    if timestamp_integrity_failed and quality_category in ("Good", "Fair") and not untrusted_due_to_implausible:
        trust_summary = (
            f"{quality_category} data quality (score {score}/100), but motor health analysis is UNTRUSTED: "
            "timestamp integrity or latest-packet duplicate conflict check failed. Verify Telemetry First."
        )
    elif untrusted_due_to_implausible and quality_category in ("Good", "Fair"):
        trust_summary = (
            f"{quality_category} data quality (score {score}/100), but motor health analysis is UNTRUSTED: "
            f"detected {issue_counts['implausible_readings']} physically implausible reading(s) outside "
            "configured plausibility limits. Verify raw sensor telemetry before acting on health status."
        )
    elif (not is_trusted) and quality_category in ("Good", "Fair"):
        trust_summary = (
            f"{quality_category} data quality (score {score}/100), but motor health analysis is UNTRUSTED: "
            "latest observation or current freshness/recovery gate failed. Verify Telemetry First."
        )
    elif quality_category == "Good" and recovery_info["historical_penalties_released"]:
        trust_summary = (
            f"Good data quality (score {score}/100): historical quality issues occurred, "
            f"but effective penalties and trust were restored after "
            f"{recovery_info['consecutive_clean_observations']} consecutive clean observations."
        )
    elif quality_category == "Good":
        trust_summary = (
            f"Good data quality (score {score}/100): telemetry checks support deterministic "
            "motor health analysis."
        )
    elif quality_category == "Fair":
        trust_summary = (
            f"Fair data quality (score {score}/100): analysis is usable with caution; review "
            "flagged quality warnings alongside motor health findings."
        )
    elif quality_category == "Poor":
        trust_summary = (
            f"Poor data quality (score {score}/100): motor health analysis is UNTRUSTED. "
            "Verify raw sensor data before acting on health status or priority."
        )
    else:
        trust_summary = (
            f"Insufficient Data (score {score}/100): motor health analysis is UNTRUSTED "
            "because too few valid/plausible readings exist for baseline comparison."
        )

    return {
        "motor_id": resolved_motor_id,
        "record_count": len(work_df),
        "valid_timestamp_count": valid_ts_count,
        "usable_sensor_channels": usable_channels,
        "quality_score": score,
        "total_deduction": total_deduction,
        "quality_category": quality_category,
        "confidence_level": confidence_level,
        "is_analysis_trusted": is_trusted,
        "trust_summary": trust_summary,
        "issue_counts": issue_counts,
        "score_breakdown": breakdown,
        "findings": findings,
        "issue_details": {
            "missing": audit["missing_items"],
            "invalid": audit["invalid_items"],
            "exact_duplicates": dup_info["exact_duplicate_records"],
            "duplicate_timestamps": dup_info["duplicate_timestamps"],
            "implausible": implausible_items,
            "spikes": spike_items,
            "flatlines": flatline_items,
            "timestamp_gaps": stale_info["timestamp_gaps"],
            "freshness_finding": stale_info["freshness_finding"],
        },
        "freshness_check_status": stale_info["freshness_status"],
        "recovery": recovery_info,
        "timestamp_integrity": {
            "latest_arrival_valid": ts_meta["latest_arrival_valid"],
            "all_invalid": ts_meta["all_invalid"],
            "has_mixed_tz": ts_meta["has_mixed_tz"],
            "has_ambiguous_tz": ts_meta["has_ambiguous_tz"],
            "ambiguous_or_nonexistent_count": ts_meta["ambiguous_or_nonexistent_count"],
            "latest_timestamp_conflicting": latest_timestamp_conflicting,
            "tz_mode": ts_meta["tz_mode"],
            "integrity_passed": not timestamp_integrity_failed,
        },
        "plausibility_limits": deepcopy(active_config["plausibility_limits"]),
        "settings_disclaimer": QUALITY_SETTINGS_DISCLAIMER,
    }


def assess_asset_data_quality(
    asset_df,
    asset_type="motor",
    asset_id=None,
    config=None,
    reference_time=None,
):
    """Asset-aware data-quality assessment delegating to the asset_registry schema."""
    from src.asset_registry import build_quality_config_for_asset, resolve_asset_id_column

    asset_cfg = build_quality_config_for_asset(asset_type, overrides=config)
    resolved_id_col = resolve_asset_id_column(asset_df, asset_type)
    asset_cfg["id_column"] = resolved_id_col
    report = assess_motor_data_quality(
        asset_df,
        motor_id=asset_id,
        config=asset_cfg,
        reference_time=reference_time,
    )
    report["asset_type"] = asset_cfg["asset_type"]
    report["asset_id"] = report["motor_id"]
    return report


def assess_fleet_data_quality(df, config=None, reference_time=None):
    """Run per-motor and fleet-wide data quality assessment without altering df."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or "motor_id" not in df.columns:
        return {
            "total_motors": 0,
            "trusted_motor_count": 0,
            "untrusted_motor_count": 0,
            "fleet_average_score": 0.0,
            "fleet_quality_category": "Insufficient Data",
            "motor_quality": {},
            "summary_rows": [],
            "settings_disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    work = df.copy()
    motor_ids = sorted(
        {
            str(mid).strip()
            for mid in work["motor_id"].tolist()
            if not _is_missing_value(mid)
        }
    )

    if not motor_ids:
        return {
            "total_motors": 0,
            "trusted_motor_count": 0,
            "untrusted_motor_count": 0,
            "fleet_average_score": 0.0,
            "fleet_quality_category": "Insufficient Data",
            "motor_quality": {},
            "summary_rows": [],
            "settings_disclaimer": QUALITY_SETTINGS_DISCLAIMER,
        }

    motor_quality = {}
    summary_rows = []
    scores = []
    trusted_count = 0

    for mid in motor_ids:
        motor_slice = work[work["motor_id"].astype(str).str.strip() == mid].copy()
        report = assess_motor_data_quality(
            motor_slice,
            motor_id=mid,
            config=config,
            reference_time=reference_time,
        )
        motor_quality[mid] = report
        scores.append(report["quality_score"])
        if report["is_analysis_trusted"]:
            trusted_count += 1

        counts = report["issue_counts"]
        summary_rows.append(
            {
                "Motor ID": mid,
                "Records": report["record_count"],
                "Quality Score": report["quality_score"],
                "Quality Category": report["quality_category"],
                "Analysis Trust": "Trusted" if report["is_analysis_trusted"] else "Untrusted",
                "Missing": counts["missing_cells"],
                "Invalid": counts["invalid_cells"],
                "Duplicates": counts["exact_duplicate_records"] + counts["duplicate_timestamps"],
                "Implausible": counts["implausible_readings"],
                "Spikes": counts["sudden_spikes"],
                "Flatline/Stale": (
                    counts["suspected_flatlines"]
                    + counts["timestamp_gaps"]
                    + counts["freshness_stale"]
                ),
            }
        )

    avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0
    categories = [rep["quality_category"] for rep in motor_quality.values()]
    if "Insufficient Data" in categories and trusted_count == 0:
        fleet_cat = "Insufficient Data"
    elif "Poor" in categories or "Insufficient Data" in categories:
        fleet_cat = "Attention Needed"
    elif "Fair" in categories:
        fleet_cat = "Fair"
    else:
        fleet_cat = "Good"

    return {
        "total_motors": len(motor_ids),
        "trusted_motor_count": trusted_count,
        "untrusted_motor_count": len(motor_ids) - trusted_count,
        "fleet_average_score": avg_score,
        "fleet_quality_category": fleet_cat,
        "motor_quality": motor_quality,
        "summary_rows": summary_rows,
        "settings_disclaimer": QUALITY_SETTINGS_DISCLAIMER,
    }
