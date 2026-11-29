"""Deterministic maintenance priority and fleet ranking engine.

Combines current deterministic motor health analysis with historical anomaly
monitoring to classify and rank motors transparently for human review.
Never calls Gemini, never invents failure probabilities, and never overrides
deterministic sensor statuses.
"""

import pandas as pd

from src.data_quality import assess_fleet_data_quality
from src.historical_monitoring import _prepare_motor_dataframe, analyze_motor_history
from src.motor_analysis import analyze_motor, analyze_motor_with_quality

# Lower integer = higher urgency in fleet triage ranking
PRIORITY_TIER_ORDER = {
    "High Priority": 0,
    "Medium Priority": 1,
    "Insufficient Data": 2,
    "Routine Monitoring": 3,
}

PRIORITY_ACTIONS = {
    "High Priority": (
        "Schedule prompt human maintenance review and inspect affected channels "
        "before making continued operation decisions."
    ),
    "Medium Priority": (
        "Schedule a timely technician inspection and monitor contributing sensor "
        "trends closely (subject to human review)."
    ),
    "Insufficient Data": (
        "Collect valid sensor readings across all channels before relying on a "
        "motor health assessment (subject to human review)."
    ),
    "Routine Monitoring": (
        "Continue routine scheduled monitoring with periodic human review."
    ),
}

PRIORITY_DISCLAIMER = (
    "Priority categories are evidence-based triage aids derived from simulated "
    "thresholds for human review—not a failure probability or confirmed diagnosis."
)


def _unique_ordered(items):
    """Return unique items while preserving first-seen order."""
    seen = set()
    ordered = []
    for item in items:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def assess_motor_priority(motor_analysis, motor_history, motor_quality=None):
    """Classify maintenance priority for one motor from combined deterministic evidence."""
    if not isinstance(motor_analysis, dict):
        motor_analysis = {}
    if not isinstance(motor_history, dict):
        motor_history = {}

    effective_quality = (
        motor_quality
        if isinstance(motor_quality, dict)
        else motor_analysis.get("data_quality")
    )

    motor_id = str(
        motor_analysis.get("motor_name")
        or motor_history.get("motor_id")
        or "Unknown Motor"
    )
    overall_status = str(motor_analysis.get("overall_status") or "Insufficient Data")

    sensor_results = motor_analysis.get("sensor_results")
    if not isinstance(sensor_results, dict):
        sensor_results = {}

    sensor_trends = motor_history.get("sensor_trends")
    if not isinstance(sensor_trends, dict):
        sensor_trends = {}

    anomaly_counts = motor_history.get("anomaly_counts_by_sensor")
    if not isinstance(anomaly_counts, dict):
        anomaly_counts = {}

    try:
        reading_count = int(motor_history.get("reading_count", 0) or 0)
    except (TypeError, ValueError):
        reading_count = 0

    try:
        historical_anomaly_count = int(motor_history.get("total_anomalies", 0) or 0)
    except (TypeError, ValueError):
        historical_anomaly_count = 0

    active_anomalous_sensors = [
        sensor for sensor, status in sensor_results.items() if status == "Anomaly Detected"
    ]
    active_anomaly_count = len(active_anomalous_sensors)

    worsening_sensors = [
        sensor
        for sensor, info in sensor_trends.items()
        if isinstance(info, dict) and info.get("direction") == "Worsening"
    ]
    improving_sensors = [
        sensor
        for sensor, info in sensor_trends.items()
        if isinstance(info, dict) and info.get("direction") == "Improving"
    ]
    incomplete_sensors = [
        sensor
        for sensor, status in sensor_results.items()
        if status not in {"Normal Behaviour", "Anomaly Detected"}
    ]
    historical_anomalous_sensors = [
        sensor
        for sensor, count in anomaly_counts.items()
        if isinstance(count, (int, float)) and count > 0
    ]

    contributing_sensors = _unique_ordered(
        active_anomalous_sensors
        + worsening_sensors
        + historical_anomalous_sensors
        + incomplete_sensors
    )

    # Ordered deterministic priority rules
    if (
        overall_status == "Insufficient Data"
        or not sensor_results
        or reading_count < 2
        or overall_status not in {"Normal", "Warning", "Critical"}
    ):
        priority_category = "Insufficient Data"
    elif overall_status == "Critical" or (
        overall_status == "Warning"
        and (len(worsening_sensors) >= 2 or historical_anomaly_count >= 5)
    ):
        priority_category = "High Priority"
    elif overall_status == "Warning" or (
        overall_status == "Normal"
        and (len(worsening_sensors) >= 1 or historical_anomaly_count >= 1)
    ):
        priority_category = "Medium Priority"
    else:
        priority_category = "Routine Monitoring"

    # Build transparent, conflict-preserving reasons
    priority_reasons = []
    if overall_status == "Critical":
        priority_reasons.append(
            f"Overall status is Critical ({active_anomaly_count} active anomalies: "
            f"{', '.join(active_anomalous_sensors)})."
        )
    elif overall_status == "Warning":
        priority_reasons.append(
            f"Overall status is Warning ({active_anomaly_count} active anomaly: "
            f"{', '.join(active_anomalous_sensors)})."
        )
    elif priority_category == "Insufficient Data":
        priority_reasons.append(
            "Telemetry is insufficient or incomplete to verify full motor health."
        )
        if active_anomalous_sensors or worsening_sensors:
            observed = _unique_ordered(active_anomalous_sensors + worsening_sensors)
            priority_reasons.append(
                "Conflicting evidence: abnormal/worsening behavior observed on "
                f"{', '.join(observed)} while overall status remains Insufficient Data."
            )
    elif overall_status == "Normal" and (worsening_sensors or historical_anomaly_count > 0):
        priority_reasons.append(
            "Conflicting evidence: latest status is Normal, but historical monitoring "
            f"recorded {historical_anomaly_count} anomaly event(s) and/or worsening trends."
        )

    if worsening_sensors:
        priority_reasons.append(
            f"Worsening sensor trend(s): {', '.join(worsening_sensors)}."
        )

    if improving_sensors:
        if overall_status in {"Critical", "Warning"}:
            priority_reasons.append(
                f"Conflicting evidence: improving trend on {', '.join(improving_sensors)}, "
                f"but active {overall_status} status remains and requires human review."
            )
        else:
            priority_reasons.append(
                f"Improving sensor trend(s): {', '.join(improving_sensors)}."
            )

    if historical_anomaly_count > 0:
        priority_reasons.append(
            f"Historical anomaly count: {historical_anomaly_count} recorded event(s)."
        )

    if not priority_reasons:
        priority_reasons.append(
            "All channels are normal with no worsening trends or historical anomalies."
        )

    is_trusted = True
    quality_score = None
    quality_category = None
    confidence_level = "High"
    trust_warning = None
    recommended_action = PRIORITY_ACTIONS[priority_category]

    if isinstance(effective_quality, dict):
        is_trusted = bool(effective_quality.get("is_analysis_trusted", True))
        quality_score = effective_quality.get("quality_score")
        quality_category = effective_quality.get("quality_category")
        confidence_level = effective_quality.get("confidence_level", "High")
        if not is_trusted:
            trust_warning = effective_quality.get("trust_summary") or (
                f"{quality_category} data quality: automated health analysis is untrusted."
            )
            priority_reasons.insert(
                0,
                f"UNTRUSTED TELEMETRY ({quality_category}, score {quality_score}/100): "
                f"{trust_warning} Raw deterministic status '{overall_status}' is preserved "
                "for traceability only.",
            )
            recommended_action = (
                f"UNTRUSTED TELEMETRY — Verify sensor integrity and raw readings before acting "
                f"on raw status '{overall_status}' ({trust_warning})."
            )
        elif quality_category == "Fair":
            trust_warning = effective_quality.get("trust_summary")
            priority_reasons.append(
                f"Data quality is Fair (score {quality_score}/100): review data-quality "
                "warnings alongside deterministic priority."
            )

    return {
        "motor_id": motor_id,
        "priority_rank": None,
        "priority_category": priority_category,
        "overall_status": overall_status,
        "active_anomaly_count": active_anomaly_count,
        "historical_anomaly_count": historical_anomaly_count,
        "worsening_sensors": worsening_sensors,
        "improving_sensors": improving_sensors,
        "contributing_sensors": contributing_sensors,
        "priority_reasons": priority_reasons,
        "recommended_action": recommended_action,
        "is_analysis_trusted": is_trusted,
        "data_quality_score": quality_score,
        "data_quality_category": quality_category,
        "data_confidence": confidence_level,
        "trust_warning": trust_warning,
        "disclaimer": PRIORITY_DISCLAIMER,
    }


def rank_fleet_priorities(df, fleet_quality=None, quality_config=None, reference_time=None):
    """Analyze and rank all motors in df from highest to lowest maintenance priority."""
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return []
    if "motor_id" not in df.columns:
        return []

    quality_report = (
        fleet_quality
        if isinstance(fleet_quality, dict)
        else assess_fleet_data_quality(df, config=quality_config, reference_time=reference_time)
    )
    motor_quality_map = quality_report.get("motor_quality", {})

    motor_ids = sorted(
        {
            str(mid).strip()
            for mid in df["motor_id"].dropna().tolist()
            if str(mid).strip() != ""
        }
    )
    ranked = []

    for motor_id in motor_ids:
        motor_slice = df[df["motor_id"].astype(str).str.strip() == motor_id]
        m_quality = motor_quality_map.get(motor_id)
        if m_quality is not None:
            motor_analysis = analyze_motor_with_quality(
                motor_slice,
                motor_id=motor_id,
                quality_config=quality_config,
                reference_time=reference_time,
                print_report=False,
            )
            # Reuse supplied fleet quality assessment to preserve custom reference_time/config
            motor_analysis["data_quality"] = m_quality
            motor_analysis["quality_score"] = m_quality.get("quality_score")
            motor_analysis["quality_category"] = m_quality.get("quality_category")
            motor_analysis["is_analysis_trusted"] = bool(
                m_quality.get("is_analysis_trusted", True)
            )
            motor_analysis["confidence_level"] = m_quality.get("confidence_level", "High")
            motor_analysis["trust_summary"] = m_quality.get("trust_summary", "")
        else:
            motor_rows = _prepare_motor_dataframe(motor_slice)
            payload = {
                "motor_name": motor_id,
                "temperature": (
                    motor_rows["temperature"].tolist()
                    if "temperature" in motor_rows.columns
                    else []
                ),
                "vibration": (
                    motor_rows["vibration"].tolist()
                    if "vibration" in motor_rows.columns
                    else []
                ),
                "rpm": (
                    motor_rows["rpm"].tolist() if "rpm" in motor_rows.columns else []
                ),
            }
            motor_analysis = analyze_motor(payload, print_report=False)

        motor_history = analyze_motor_history(motor_slice, motor_id)
        ranked.append(
            assess_motor_priority(motor_analysis, motor_history, motor_quality=m_quality)
        )

    # Sort by tier, active anomalies, worsening trends, historical anomalies, and motor_id
    ranked.sort(
        key=lambda item: (
            PRIORITY_TIER_ORDER.get(item["priority_category"], 99),
            -item["active_anomaly_count"],
            -len(item["worsening_sensors"]),
            -item["historical_anomaly_count"],
            item["motor_id"],
        )
    )

    for rank_idx, item in enumerate(ranked, start=1):
        item["priority_rank"] = rank_idx

    return ranked
