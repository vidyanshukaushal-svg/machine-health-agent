
"""Persistence detection for the Machine Health Intelligence Agent."""


def detect_persistent_warning(statuses, required_count=3):
    """Detect consecutive abnormal readings."""

    if isinstance(required_count, bool) or not isinstance(required_count, int) or required_count < 1:
        raise ValueError("required_count must be a positive integer at least 1")

    if not statuses:
        return "No Persistent Warning"

    consecutive_count = 0

    for status in statuses:
        if status == "Anomaly Detected":
            consecutive_count += 1
        else:
            consecutive_count = 0

        if consecutive_count >= required_count:
            return "Persistent Warning"

    return "No Persistent Warning"

