"""Shared timestamp integrity, UTC normalization, and duplicate resolution helpers.

Implements deterministic, fail-closed timestamp handling for Phase 4E.3:
- All-naive timestamps retain naive chronological ordering and wall-clock elapsed time.
- All-aware timestamps normalize to UTC.
- Explicit source_timezone localizes naive timestamps (failing closed on DST
  ambiguous/nonexistent times) and normalizes to UTC.
- Mixed aware/naive timestamps without source_timezone fail closed.
- Exact duplicate records collapse downstream while preserving raw evidence counts.
- Conflicting duplicate timestamps emit at most one ambiguous observation for
  persistence/baseline and median per-sensor values for trend analysis.
"""

from datetime import datetime, timezone, tzinfo
import math
from statistics import median
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd


DEFAULT_NUMERIC_COLUMNS = ("temperature", "vibration", "rpm")


def _is_missing_scalar(value):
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
    if isinstance(value, bool) or _is_missing_scalar(value):
        return None
    try:
        num = float(str(value).strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _is_aware_datetime(ts):
    """Return True if ts is a timezone-aware datetime (utcoffset() is not None),
    False if naive datetime, or None if not a valid datetime object.
    """
    if not isinstance(ts, datetime):
        return None
    try:
        if pd.isna(ts):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return ts.utcoffset() is not None
    except (TypeError, ValueError, OverflowError):
        return None


def safe_elapsed_seconds(curr_ts, prev_ts):
    """Compute physical elapsed seconds between two compatible timestamps.

    - Validates both inputs are valid datetime objects via utcoffset().
    - Rejects mixed aware/naive timestamps (returns None).
    - Converts both aware timestamps to timezone.utc before subtraction so DST
      transitions yield true physical elapsed seconds.
    - Preserves direct subtraction for two naive timestamps.
    - Returns None on any invalid conversion, subtraction error, or non-finite result.
    """
    curr_aware = _is_aware_datetime(curr_ts)
    prev_aware = _is_aware_datetime(prev_ts)
    if curr_aware is None or prev_aware is None:
        return None
    if curr_aware != prev_aware:
        return None

    try:
        if curr_aware:
            curr_cmp = curr_ts.astimezone(timezone.utc)
            prev_cmp = prev_ts.astimezone(timezone.utc)
            elapsed = (curr_cmp - prev_cmp).total_seconds()
        else:
            elapsed = (curr_ts - prev_ts).total_seconds()
    except (TypeError, ValueError, OverflowError):
        return None

    if not math.isfinite(elapsed):
        return None
    return elapsed


def resolve_source_timezone(source_timezone):
    """Resolve source_timezone into (tzinfo_or_None, is_invalid_config)."""
    if source_timezone is None:
        return None, False
    if isinstance(source_timezone, tzinfo):
        return source_timezone, False
    if isinstance(source_timezone, str):
        tz_name = source_timezone.strip()
        if not tz_name:
            return None, False
        if tz_name.upper() in ("UTC", "Z"):
            return timezone.utc, False
        try:
            return ZoneInfo(tz_name), False
        except (ZoneInfoNotFoundError, KeyError, ValueError):
            return None, True
    return None, True


def _parse_single_timestamp(raw_value):
    """Parse one raw timestamp value into pd.Timestamp or None without raising."""
    if _is_missing_scalar(raw_value):
        return None
    if isinstance(raw_value, pd.Timestamp):
        return None if pd.isna(raw_value) else raw_value
    try:
        ts = pd.to_datetime(raw_value, errors="coerce")
    except (TypeError, ValueError):
        return None
    if pd.isna(ts) or not isinstance(ts, datetime):
        return None
    return pd.Timestamp(ts)


def normalize_timestamp_sequence(raw_timestamps, source_timezone=None):
    """Parse and normalize a sequence of raw timestamps according to Phase 4E.3 policy."""
    raw_list = list(raw_timestamps) if raw_timestamps is not None else []
    tz, invalid_tz = resolve_source_timezone(source_timezone)

    parsed = [_parse_single_timestamp(item) for item in raw_list]
    awareness = [_is_aware_datetime(ts) for ts in parsed]

    has_naive = any(flag is False for flag in awareness)
    has_aware = any(flag is True for flag in awareness)
    has_mixed_tz = (source_timezone is None) and has_naive and has_aware

    if invalid_tz or has_mixed_tz:
        return {
            "timestamps": [None] * len(raw_list),
            "valid_count": 0,
            "total_count": len(raw_list),
            "latest_arrival_valid": False,
            "all_invalid": True,
            "has_mixed_tz": has_mixed_tz,
            "invalid_source_timezone": invalid_tz,
            "has_ambiguous_tz": True,
            "ambiguous_or_nonexistent_count": 0,
            "tz_mode": "ambiguous",
        }

    normalized = []
    ambiguous_or_nonexistent_count = 0

    for ts, is_aware in zip(parsed, awareness):
        if ts is None or is_aware is None:
            normalized.append(None)
            continue

        if tz is not None:
            if not is_aware:
                try:
                    localized = pd.Timestamp(ts).tz_localize(
                        tz, ambiguous="NaT", nonexistent="NaT"
                    )
                except (TypeError, ValueError):
                    normalized.append(None)
                    ambiguous_or_nonexistent_count += 1
                    continue
                if pd.isna(localized):
                    normalized.append(None)
                    ambiguous_or_nonexistent_count += 1
                    continue
                try:
                    normalized.append(localized.tz_convert(timezone.utc))
                except (TypeError, ValueError):
                    normalized.append(None)
                    ambiguous_or_nonexistent_count += 1
            else:
                try:
                    normalized.append(pd.Timestamp(ts.astimezone(timezone.utc)))
                except (TypeError, ValueError):
                    normalized.append(None)
                    ambiguous_or_nonexistent_count += 1
        elif is_aware:
            try:
                normalized.append(pd.Timestamp(ts.astimezone(timezone.utc)))
            except (TypeError, ValueError):
                normalized.append(None)
                ambiguous_or_nonexistent_count += 1
        else:
            normalized.append(pd.Timestamp(ts))

    valid_count = sum(1 for item in normalized if item is not None)
    latest_arrival_valid = bool(normalized) and (normalized[-1] is not None)
    all_invalid = valid_count == 0
    has_ambiguous_tz = ambiguous_or_nonexistent_count > 0

    if valid_count == 0:
        tz_mode = "invalid"
    elif tz is not None or has_aware:
        tz_mode = "utc"
    else:
        tz_mode = "naive"

    return {
        "timestamps": normalized,
        "valid_count": valid_count,
        "total_count": len(raw_list),
        "latest_arrival_valid": latest_arrival_valid,
        "all_invalid": all_invalid,
        "has_mixed_tz": False,
        "invalid_source_timezone": False,
        "has_ambiguous_tz": has_ambiguous_tz,
        "ambiguous_or_nonexistent_count": ambiguous_or_nonexistent_count,
        "tz_mode": tz_mode,
    }


def _row_signature(rec, numeric_columns):
    ts = rec["timestamp"]
    ts_key = ts.isoformat() if ts is not None else f"RAW:{rec['raw_timestamp']}"
    return (
        rec["motor_id"],
        ts_key,
        tuple(
            (
                col,
                rec["sensors"].get(col)
                if rec["sensors"].get(col) is not None
                else f"RAW:{rec['raw_sensors'].get(col)}",
            )
            for col in numeric_columns
        ),
    )


def prepare_chronological_records(
    df,
    source_timezone=None,
    numeric_columns=DEFAULT_NUMERIC_COLUMNS,
):
    """Build chronologically ordered, duplicate-resolved records for a motor DataFrame."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {
            "ordered_records": [],
            "invalid_timestamp_records": [],
            "exact_duplicate_count": 0,
            "conflicting_duplicate_groups": 0,
            "latest_timestamp_conflicting": False,
            "timestamp_meta": {
                "latest_arrival_valid": False,
                "all_invalid": True,
                "has_mixed_tz": False,
                "invalid_source_timezone": False,
                "has_ambiguous_tz": False,
                "ambiguous_or_nonexistent_count": 0,
                "tz_mode": "invalid",
                "valid_count": 0,
                "total_count": 0,
                "latest_timestamp_conflicting": False,
                "integrity_passed": False,
            },
        }

    if "timestamp" not in df.columns:
        return {
            "ordered_records": [],
            "invalid_timestamp_records": [],
            "exact_duplicate_count": 0,
            "conflicting_duplicate_groups": 0,
            "latest_timestamp_conflicting": False,
            "timestamp_meta": {
                "latest_arrival_valid": False,
                "all_invalid": True,
                "has_mixed_tz": False,
                "invalid_source_timezone": False,
                "has_ambiguous_tz": False,
                "ambiguous_or_nonexistent_count": 0,
                "tz_mode": "invalid",
                "valid_count": 0,
                "total_count": len(df),
                "latest_timestamp_conflicting": False,
                "integrity_passed": False,
            },
        }

    ts_meta = normalize_timestamp_sequence(
        df["timestamp"].tolist(), source_timezone=source_timezone
    )
    norm_timestamps = ts_meta["timestamps"]

    parsed_rows = []
    for row_pos, (orig_idx, row) in enumerate(df.iterrows()):
        raw_motor = row.get("motor_id") if "motor_id" in df.columns else None
        motor_id = None if _is_missing_scalar(raw_motor) else str(raw_motor).strip()
        sensors = {}
        raw_sensors = {}
        for col in numeric_columns:
            raw_val = row.get(col) if col in df.columns else None
            raw_sensors[col] = None if _is_missing_scalar(raw_val) else raw_val
            sensors[col] = _parse_finite_float(raw_val)
        parsed_rows.append(
            {
                "row_index": orig_idx,
                "row_position": row_pos,
                "motor_id": motor_id,
                "raw_timestamp": row.get("timestamp"),
                "timestamp": norm_timestamps[row_pos],
                "sensors": sensors,
                "raw_sensors": raw_sensors,
            }
        )

    valid_rows = [rec for rec in parsed_rows if rec["timestamp"] is not None]
    invalid_rows = [rec for rec in parsed_rows if rec["timestamp"] is None]
    sorted_valid = sorted(valid_rows, key=lambda rec: (rec["timestamp"], rec["row_position"]))

    # Collapse exact duplicates while preserving conflicting groups
    seen_exact = set()
    deduped_exact = []
    exact_duplicate_count = 0
    for rec in sorted_valid:
        sig = _row_signature(rec, numeric_columns)
        if sig in seen_exact:
            exact_duplicate_count += 1
            continue
        seen_exact.add(sig)
        deduped_exact.append(rec)

    # Group by normalized timestamp to detect conflicting duplicates
    grouped_by_ts = {}
    ordered_ts_keys = []
    for rec in deduped_exact:
        ts_key = rec["timestamp"]
        if ts_key not in grouped_by_ts:
            grouped_by_ts[ts_key] = []
            ordered_ts_keys.append(ts_key)
        grouped_by_ts[ts_key].append(rec)

    ordered_records = []
    conflicting_duplicate_groups = 0
    latest_timestamp_conflicting = False

    for idx, ts_key in enumerate(ordered_ts_keys):
        group = grouped_by_ts[ts_key]
        is_last = idx == len(ordered_ts_keys) - 1
        if len(group) == 1:
            rec = dict(group[0])
            rec["is_conflicting_duplicate"] = False
            rec["trend_sensors"] = dict(rec["sensors"])
            ordered_records.append(rec)
        else:
            conflicting_duplicate_groups += 1
            if is_last:
                latest_timestamp_conflicting = True
            trend_sensors = {}
            for col in numeric_columns:
                vals = [
                    item["sensors"][col]
                    for item in group
                    if item["sensors"].get(col) is not None
                ]
                trend_sensors[col] = float(median(vals)) if vals else None
            ordered_records.append(
                {
                    "row_index": group[-1]["row_index"],
                    "row_position": group[-1]["row_position"],
                    "motor_id": group[-1]["motor_id"],
                    "raw_timestamp": group[-1]["raw_timestamp"],
                    "timestamp": ts_key,
                    "sensors": {col: None for col in numeric_columns},
                    "raw_sensors": dict(group[-1]["raw_sensors"]),
                    "is_conflicting_duplicate": True,
                    "conflicting_count": len(group),
                    "trend_sensors": trend_sensors,
                }
            )

    ts_meta["latest_timestamp_conflicting"] = latest_timestamp_conflicting
    ts_meta["integrity_passed"] = bool(
        ordered_records
        and ts_meta["latest_arrival_valid"]
        and (not ts_meta["all_invalid"])
        and (not ts_meta["has_mixed_tz"])
        and (not ts_meta["has_ambiguous_tz"])
        and (not ts_meta["invalid_source_timezone"])
        and (not latest_timestamp_conflicting)
    )

    return {
        "ordered_records": ordered_records,
        "invalid_timestamp_records": invalid_rows,
        "exact_duplicate_count": exact_duplicate_count,
        "conflicting_duplicate_groups": conflicting_duplicate_groups,
        "latest_timestamp_conflicting": latest_timestamp_conflicting,
        "timestamp_meta": ts_meta,
    }
