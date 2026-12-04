
"""Persistence detection for the Machine Health Intelligence Agent."""

from src.timestamp_utils import _is_aware_datetime, safe_elapsed_seconds


UNKNOWN_PERSISTENCE_STATUSES = {
    "Insufficient Data",
    "Zero Baseline",
    "Conflicting Duplicate",
}


def detect_persistent_warning(
    statuses,
    required_count=3,
    timestamps=None,
    max_unknown_gap=0,
    max_unknown_gap_seconds=1800.0,
):
    """Detect consecutive abnormal readings with optional bounded unknown-gap support.

    Direct callers omitting max_unknown_gap preserve strict consecutive behavior
    (max_unknown_gap=0). When max_unknown_gap > 0, up to max_unknown_gap
    unknown observations may preserve an active streak provided elapsed time
    (when timestamps are supplied) is valid, strictly positive, and within
    max_unknown_gap_seconds.
    """
    if isinstance(required_count, bool) or not isinstance(required_count, int) or required_count < 1:
        raise ValueError("required_count must be a positive integer at least 1")
    if isinstance(max_unknown_gap, bool) or not isinstance(max_unknown_gap, int) or max_unknown_gap < 0:
        raise ValueError("max_unknown_gap must be a non-negative integer")

    if not statuses:
        return "No Persistent Warning"

    ts_list = list(timestamps) if timestamps is not None else None
    consecutive_count = 0
    unknown_gap_count = 0
    last_anomaly_ts = None

    for idx, status in enumerate(statuses):
        curr_ts = ts_list[idx] if (ts_list is not None and idx < len(ts_list)) else None

        if status == "Anomaly Detected":
            if ts_list is not None:
                if _is_aware_datetime(curr_ts) is None:
                    consecutive_count = 0
                    unknown_gap_count = 0
                    last_anomaly_ts = None
                    continue
                if last_anomaly_ts is not None:
                    dt = safe_elapsed_seconds(curr_ts, last_anomaly_ts)
                    if dt is None or dt <= 0.0 or dt > max_unknown_gap_seconds:
                        consecutive_count = 0
                        unknown_gap_count = 0
                        last_anomaly_ts = None
            consecutive_count += 1
            unknown_gap_count = 0
            last_anomaly_ts = curr_ts if ts_list is not None else None

        elif max_unknown_gap > 0 and status in UNKNOWN_PERSISTENCE_STATUSES:
            if consecutive_count == 0:
                unknown_gap_count = 0
                last_anomaly_ts = None
            else:
                unknown_gap_count += 1
                gap_exceeded = unknown_gap_count > max_unknown_gap
                ts_invalid = False
                if ts_list is not None:
                    if _is_aware_datetime(curr_ts) is None or last_anomaly_ts is None:
                        ts_invalid = True
                    else:
                        dt = safe_elapsed_seconds(curr_ts, last_anomaly_ts)
                        if dt is None or dt <= 0.0 or dt > max_unknown_gap_seconds:
                            ts_invalid = True
                if gap_exceeded or ts_invalid:
                    consecutive_count = 0
                    unknown_gap_count = 0
                    last_anomaly_ts = None

        else:
            consecutive_count = 0
            unknown_gap_count = 0
            last_anomaly_ts = None

        if consecutive_count >= required_count:
            return "Persistent Warning"

    return "No Persistent Warning"

