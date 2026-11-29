"""Reusable sensor analysis helpers for the Machine Health Intelligence Agent.

All functions in this module work on plain Python lists of numeric readings
and return None when inputs are missing, too short, or have a zero baseline.
"""


def calculate_average(readings):
    """Return the arithmetic average of readings, or None if the list is empty."""
    # Guard against an empty list so we never divide by zero
    if not readings:
        return None
    return sum(readings) / len(readings)


def calculate_range(readings):
    """Return max(readings) - min(readings), or None if the list is empty."""
    # Guard against an empty list because max() and min() fail on empty inputs
    if not readings:
        return None
    return max(readings) - min(readings)


def calculate_deviation(readings):
    """Return latest reading minus historical average, or None if < 2 readings."""
    # Need at least 2 readings: one or more historical readings plus the latest one
    if len(readings) < 2:
        return None

    # Exclude the latest reading so a sudden spike does not distort the baseline
    historical_readings = readings[:-1]
    historical_average = calculate_average(historical_readings)
    latest_reading = readings[-1]
    return latest_reading - historical_average


def calculate_percentage_deviation(readings):
    """Return absolute percentage deviation from historical average, or None if invalid."""
    # Reuse calculate_deviation() so the baseline-exclusion logic is not duplicated
    deviation = calculate_deviation(readings)
    if deviation is None:
        return None

    historical_average = calculate_average(readings[:-1])
    # Guard against a zero historical average to avoid division by zero
    if historical_average is None or historical_average == 0:
        return None

    percentage_deviation = (abs(deviation) / abs(historical_average)) * 100
    return round(percentage_deviation, 2)
