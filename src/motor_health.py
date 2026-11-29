"""Overall motor health classification for the Machine Health Intelligence Agent.

Combines per-sensor anomaly detection statuses into a single motor-level
health verdict using clear demonstration rules.
"""


def analyze_motor_health(sensor_results):
    """Classify overall motor health from a dictionary of per-sensor statuses."""
    # Rule 6: Input must be a non-empty dictionary
    if not isinstance(sensor_results, dict) or not sensor_results:
        return "Insufficient Data"

    statuses = list(sensor_results.values())
    allowed_statuses = {"Normal Behaviour", "Anomaly Detected"}

    # Rules 1 & 5: Insufficient Data, Zero Baseline, or any unknown status
    # prevents a reliable overall classification
    for status in statuses:
        if status in {"Insufficient Data", "Zero Baseline"}:
            return "Insufficient Data"
        if status not in allowed_statuses:
            return "Insufficient Data"

    # Count how many sensors flagged an anomaly
    anomaly_count = statuses.count("Anomaly Detected")

    # Rule 2: Two or more sensor anomalies -> Critical
    if anomaly_count >= 2:
        return "Critical"

    # Rule 3: Exactly one sensor anomaly -> Warning
    if anomaly_count == 1:
        return "Warning"

    # Rule 4: Every sensor reported Normal Behaviour -> Normal
    return "Normal"
