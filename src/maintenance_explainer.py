"""Evidence-based maintenance explanation engine for the Machine Health Intelligence Agent.

Translates structured motor anomaly outputs into clear, conservative findings,
possible causes to investigate, and recommended next actions without external AI APIs.
"""

# Human-readable labels for known sensor channels
SENSOR_LABELS = {
    "temperature": "Temperature",
    "vibration": "Vibration",
    "rpm": "RPM",
}

# Possible inspection areas when a sensor channel shows an anomaly
# (framed strictly as areas to investigate, never as confirmed component failures)
SENSOR_INSPECTION_SUGGESTIONS = {
    "temperature": (
        "Possible temperature factors to investigate (not a confirmed diagnosis): "
        "inspect cooling airflow, ventilation, and temperature measurement."
    ),
    "vibration": (
        "Possible vibration factors to investigate (not a confirmed diagnosis): "
        "inspect bearings, mounting, alignment, and possible mechanical looseness."
    ),
    "rpm": (
        "Possible speed factors to investigate (not a confirmed diagnosis): "
        "inspect speed control, load changes, and measurement consistency."
    ),
}

# Overall maintenance action guidance keyed by overall motor status
OVERALL_RECOMMENDATIONS = {
    "Critical": "Prompt human maintenance review before continued operation decisions.",
    "Warning": "Recommend a timely inspection and continued close monitoring.",
    "Normal": "Continue routine monitoring.",
    "Insufficient Data": "Collect valid readings before making a health assessment.",
}

EXPLANATION_DISCLAIMER = (
    "These suggestions identify possible causes to investigate based on simulated "
    "threshold checks, not confirmed component failures or validated industrial diagnoses."
)


def generate_maintenance_explanation(motor_analysis):
    """Build a structured, evidence-based maintenance explanation from motor analysis."""
    if not isinstance(motor_analysis, dict):
        motor_analysis = {}

    motor_name = motor_analysis.get("motor_name", "Unknown Motor")
    sensor_results = motor_analysis.get("sensor_results")
    if not isinstance(sensor_results, dict):
        sensor_results = {}

    overall_status = motor_analysis.get("overall_status", "Insufficient Data")

    findings = []
    possible_causes_to_investigate = []

    if not sensor_results:
        findings.append("No sensor results were provided.")
    else:
        for sensor_key, status in sensor_results.items():
            label = SENSOR_LABELS.get(sensor_key, str(sensor_key).capitalize())

            if status == "Anomaly Detected":
                findings.append(f"{label} anomaly detected.")
                suggestion = SENSOR_INSPECTION_SUGGESTIONS.get(
                    sensor_key,
                    (
                        f"Possible {label.lower()} factors to investigate (not a confirmed "
                        f"diagnosis): inspect {label.lower()} conditions and sensor reading."
                    ),
                )
                possible_causes_to_investigate.append(suggestion)
            elif status == "Normal Behaviour":
                findings.append(f"{label} behaving normally.")
            elif status in {"Insufficient Data", "Zero Baseline"}:
                findings.append(
                    f"{label} reported '{status}'; baseline comparison is unavailable."
                )
            else:
                # Handle unknown or unexpected sensor statuses safely
                findings.append(
                    f"{label} reported an unrecognized status ('{status}'); "
                    "verify sensor telemetry."
                )
                possible_causes_to_investigate.append(
                    f"Possible data issue to investigate (not a confirmed diagnosis): "
                    f"verify {label.lower()} sensor health and status reporting."
                )

    recommended_action = OVERALL_RECOMMENDATIONS.get(
        overall_status,
        "Unrecognized overall status; collect valid readings and request human review.",
    )

    return {
        "motor_name": motor_name,
        "overall_status": overall_status,
        "findings": findings,
        "possible_causes_to_investigate": possible_causes_to_investigate,
        "recommended_action": recommended_action,
        "disclaimer": EXPLANATION_DISCLAIMER,
    }


if __name__ == "__main__":
    # Inline assertion tests across Critical, Warning, Normal, Insufficient Data, and unknown status
    motor_02_input = {
        "motor_name": "Motor_02",
        "sensor_results": {
            "temperature": "Anomaly Detected",
            "vibration": "Anomaly Detected",
            "rpm": "Normal Behaviour",
        },
        "overall_status": "Critical",
    }
    critical_explanation = generate_maintenance_explanation(motor_02_input)
    assert critical_explanation["motor_name"] == "Motor_02"
    assert critical_explanation["overall_status"] == "Critical"
    assert len(critical_explanation["findings"]) == 3
    assert len(critical_explanation["possible_causes_to_investigate"]) == 2
    assert "Prompt human maintenance review" in critical_explanation["recommended_action"]

    warning_explanation = generate_maintenance_explanation(
        {
            "motor_name": "Motor_03",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Anomaly Detected",
                "rpm": "Normal Behaviour",
            },
            "overall_status": "Warning",
        }
    )
    assert warning_explanation["overall_status"] == "Warning"
    assert len(warning_explanation["possible_causes_to_investigate"]) == 1
    assert "timely inspection" in warning_explanation["recommended_action"].lower()

    normal_explanation = generate_maintenance_explanation(
        {
            "motor_name": "Motor_01",
            "sensor_results": {
                "temperature": "Normal Behaviour",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "overall_status": "Normal",
        }
    )
    assert normal_explanation["overall_status"] == "Normal"
    assert normal_explanation["possible_causes_to_investigate"] == []
    assert "routine monitoring" in normal_explanation["recommended_action"].lower()

    insufficient_explanation = generate_maintenance_explanation(
        {
            "motor_name": "Motor_04",
            "sensor_results": {
                "temperature": "Insufficient Data",
                "vibration": "Normal Behaviour",
                "rpm": "Normal Behaviour",
            },
            "overall_status": "Insufficient Data",
        }
    )
    assert insufficient_explanation["overall_status"] == "Insufficient Data"
    assert "Collect valid readings" in insufficient_explanation["recommended_action"]

    unknown_status_explanation = generate_maintenance_explanation(
        {
            "motor_name": "Motor_05",
            "sensor_results": {
                "temperature": "Signal Lost",
                "vibration": "Normal Behaviour",
                "rpm": "Anomaly Detected",
            },
            "overall_status": "Insufficient Data",
        }
    )
    assert any("unrecognized status" in f.lower() for f in unknown_status_explanation["findings"])
    assert len(unknown_status_explanation["possible_causes_to_investigate"]) == 2

    print("All inline explanation tests passed!")
    print()
    print("=== Maintenance Explanation Report (Motor_02) ===")
    print("Motor Name    :", critical_explanation["motor_name"])
    print("Overall Status:", critical_explanation["overall_status"])
    print("Findings:")
    for item in critical_explanation["findings"]:
        print(" -", item)
    print("Possible Causes to Investigate:")
    for item in critical_explanation["possible_causes_to_investigate"]:
        print(" -", item)
    print("Recommended Action:", critical_explanation["recommended_action"])
    print("Disclaimer:", critical_explanation["disclaimer"])
