# Machine Health Intelligence Agent - Day 1 Exercise 1
# Store basic electric motor sensor readings in variables and print them cleanly.

# String (text) variable for the motor's identifier
machine_name = "Motor_01"

# Integer (whole number) variable for motor temperature in degrees Celsius
temperature_c = 75

# Float (decimal number) variable for vibration level in mm/s
vibration_mm_s = 4.2

# Integer (whole number) variable for shaft speed in Revolutions Per Minute (RPM)
rpm = 1450

# Integer (whole number) variable for total running time in hours
operating_hours = 1850

# Print a clean, readable report to the terminal
print("=== Machine Health Snapshot ===")
print("Machine Name    :", machine_name)
print("Temperature     :", temperature_c, "C")
print("Vibration       :", vibration_mm_s, "mm/s")
print("Speed           :", rpm, "RPM")
print("Operating Hours :", operating_hours, "hrs")

# --- Day 1 Exercise 2: Checking Data Types with type() ---
# Python's built-in type() function tells us what kind of data a variable holds.

print()
print("=== Variable Data Types ===")

# Output: <class 'str'> -> String, because "Motor_01" is text inside quotes
print("machine_name type    :", type(machine_name))

# Output: <class 'int'> -> Integer, because 75 is a whole number with no decimal point
print("temperature_c type   :", type(temperature_c))

# Output: <class 'float'> -> Float, because 4.2 has a decimal point
print("vibration_mm_s type  :", type(vibration_mm_s))

# Output: <class 'int'> -> Integer, because 1450 is a whole number
print("rpm type             :", type(rpm))

# Output: <class 'int'> -> Integer, because 1850 is a whole number
print("operating_hours type :", type(operating_hours))

# --- Day 1 Exercise 3: Basic Temperature Arithmetic ---
# Compare the current motor temperature against a healthy reference baseline.

# Normal operating baseline temperature in degrees Celsius
reference_temperature_c = 65

# Copy the existing temperature_c reading (75) into current_temperature_c
current_temperature_c = temperature_c

# Subtraction (-): find how many degrees hotter the motor is than the baseline
temperature_difference_c = current_temperature_c - reference_temperature_c

# Division (/) and Multiplication (*): convert the temperature rise into a percentage
percentage_increase = (temperature_difference_c / reference_temperature_c) * 100

# round(value, 2) keeps 2 digits after the decimal point for a cleaner report
rounded_percentage_increase = round(percentage_increase, 2)

# Print a clearly formatted temperature comparison report
print()
print("=== Temperature Comparison Report ===")
print("Reference Temperature :", reference_temperature_c, "C")
print("Current Temperature   :", current_temperature_c, "C")
print("Temperature Difference:", temperature_difference_c, "C")
print("Percentage Increase   :", rounded_percentage_increase, "%")

# --- Day 1 Exercise 4: Classifying Motor Temperature with if / elif / else ---
# Check temperature_c against operating thresholds and store the result in motor_status.

# Condition 1: Below 65 C means the motor is within normal operating limits
if temperature_c < 65:
    motor_status = "Normal"
# Condition 2: If not below 65 C, up to and including 80 C is a warning range
elif temperature_c <= 80:
    motor_status = "Warning"
# Condition 3: Anything above 80 C (temperature_c > 80) is critical overheating
else:
    motor_status = "Critical"

# Print the classification heading, current temperature, and motor status
print()
print("=== Motor Temperature Classification ===")
print("Current Temperature :", temperature_c, "C")
print("Motor Status        :", motor_status)

# --- Day 1 Exercise 5: Logical Operators (or / and) ---
# Combine two sensor checks at once using 'or' and 'and'.

print()
print("=== Multi-Sensor Logical Checks ===")

# Part A: OR condition
# 'or' is True if AT LEAST ONE side is True.
# Here: temperature_c > 70 is True (75 > 70), vibration_mm_s > 7 is False (4.2 > 7).
# True or False -> True
if temperature_c > 70 or vibration_mm_s > 7:
    print("WARNING: At least one sensor reading is above its threshold.")
else:
    print("Sensor readings are within the example thresholds.")

# Part B: AND condition
# 'and' is True ONLY when BOTH sides are True at the same time.
# Here: temperature_c > 70 is True (75 > 70), vibration_mm_s > 7 is False (4.2 > 7).
# True and False -> False
if temperature_c > 70 and vibration_mm_s > 7:
    print("ALERT: Both temperature and vibration are above their thresholds.")
else:
    print("Both warning conditions are not present together.")

# --- Day 1 Exercise 6: Boolean Variables (True / False) ---
# A Boolean (bool) variable stores only one of two logical values: True or False.
# Comparison expressions like (temperature_c > 70) evaluate to True or False,
# and we can save that True/False answer inside a variable for reuse later.

# Evaluates 75 > 70 -> stores True (bool)
temperature_is_high = temperature_c > 70

# Evaluates 4.2 > 7 -> stores False (bool)
vibration_is_high = vibration_mm_s > 7

print()
print("=== Boolean Sensor Checks ===")
print("Temperature is high:", temperature_is_high)
print("Vibration is high  :", vibration_is_high)

# --- Day 1 Exercise 7: Python Lists & Indexing ---
# A list uses square brackets [] to store an ordered sequence of values in one variable.

# Five sequential motor temperature readings (in C)
temperature_readings = [72, 74, 75, 77, 79]

print()
print("=== Motor Temperature Readings ===")
# Prints the entire list in order
print("All readings:", temperature_readings)
# Index 0 is the first item (Python counts positions starting from 0)
print("First reading:", temperature_readings[0])
# Index -1 counts backwards from the end, returning the last item (79)
print("Last reading:", temperature_readings[-1])
# len() returns the total count of items inside the list (5)
print("Number of readings:", len(temperature_readings))

# --- Day 1 Exercise 8: Modifying Lists with append() ---
# Lists are mutable (changeable). append(value) adds one new item to the very end
# of the existing list in place, without creating a separate list variable.

# Add a new temperature reading (82 C) to the end of temperature_readings
temperature_readings.append(82)

print()
print("=== Updated Motor Temperature Readings ===")
print("Updated readings:", temperature_readings)
print("Latest temperature:", temperature_readings[-1])
print("Total readings:", len(temperature_readings))

# --- Day 1 Exercise 9: Iterating Through a List with a for Loop ---
# A for loop visits every item in temperature_readings one by one from start to finish.

print()
print("=== Reading All Motor Temperatures ===")

# On each pass, 'reading' takes the next value from temperature_readings
for reading in temperature_readings:
    print("Temperature:", reading, "C")

# --- Day 1 Exercise 10: Filtering Readings with a for Loop + if Condition ---
# Combine a for loop (to inspect every reading) with an if condition (to act only
# on readings that exceed a threshold).

print()
print("=== High Temperature Readings ===")

# Check every temperature in [72, 74, 75, 77, 79, 82] one by one
for reading in temperature_readings:
    # Filter: only run the print line when reading is strictly greater than 75
    if reading > 75:
        print("High temperature detected:", reading, "C")

# --- Day 1 Exercise 11: Calculating the Average Temperature ---
# Use built-in sum() and len() to compute the arithmetic mean of temperature_readings.

# sum() adds every number in [72, 74, 75, 77, 79, 82] -> 459
total_temperature = sum(temperature_readings)

# Divide the total by the number of readings (6) to get the average
average_temperature = total_temperature / len(temperature_readings)

print()
print("=== Motor Temperature Analysis ===")
print("Total temperature:", total_temperature)
print("Number of readings:", len(temperature_readings))
print("Average temperature:", round(average_temperature, 2), "C")

# --- Day 1 Exercise 12: Finding Maximum, Minimum, and Temperature Range ---
# Built-in max() and min() find the peak and lowest values across a list.

# max() returns the largest temperature in [72, 74, 75, 77, 79, 82] -> 82
highest_temperature = max(temperature_readings)

# min() returns the smallest temperature in [72, 74, 75, 77, 79, 82] -> 72
lowest_temperature = min(temperature_readings)

print()
print("=== Temperature Range Analysis ===")
print("Highest temperature:", highest_temperature, "C")
print("Lowest temperature:", lowest_temperature, "C")
# Subtracting lowest from highest gives the total temperature spread (82 - 72 = 10 C)
print("Temperature range:", highest_temperature - lowest_temperature, "C")

# --- Day 1 Exercise 13: Counting Readings Above a Threshold ---
# Initialize a counter at 0 before the loop, then add 1 each time a reading > 75.

# Counter variable starting at zero
high_reading_count = 0

for reading in temperature_readings:
    if reading > 75:
        # Increment the counter by 1 (same as: high_reading_count = high_reading_count + 1)
        high_reading_count += 1

# Convert the count into a percentage of all readings
high_reading_percentage = (high_reading_count / len(temperature_readings)) * 100

print()
print("=== Motor Temperature Frequency Analysis ===")
print("Total readings:", len(temperature_readings))
print("Readings above 75 C:", high_reading_count)
print("Percentage above threshold:", round(high_reading_percentage, 2), "%")

# --- Day 1 Exercise 14: Python Functions, Calls, and return ---
# def defines a reusable block of code (a function) that runs only when called.

def calculate_average():
    """Calculate and return the average of temperature_readings."""
    total = sum(temperature_readings)
    average = total / len(temperature_readings)
    # return sends the computed average back to whoever called this function
    return average

# Call calculate_average() and save its returned value in motor_average
motor_average = calculate_average()

print()
print("=== Function Practice ===")
print("Average temperature using function:", round(motor_average, 2), "C")

# --- Day 1 Exercise 15: Function Parameters & Arguments ---
# Adding a parameter (readings) lets one function work on any motor's list.

def calculate_motor_average(readings):
    """Calculate and return the average temperature for the given readings list."""
    total = sum(readings)
    average = total / len(readings)
    return average

# Separate temperature lists for two different electric motors
motor_01_readings = [72, 74, 75]
motor_02_readings = [80, 82, 85]

# Pass each list as an argument and store each returned average
motor_01_average = calculate_motor_average(motor_01_readings)
motor_02_average = calculate_motor_average(motor_02_readings)

print()
print("=== Multiple Motor Temperature Analysis ===")
print("Motor 01 average:", round(motor_01_average, 2), "C")
print("Motor 02 average:", round(motor_02_average, 2), "C")

# --- Day 1 Exercise 16: Functions with Multiple Parameters ---
# A function can accept two or more comma-separated parameters in order.

def analyze_motor(motor_name, readings):
    """Compute and print the average temperature for a named motor."""
    average = sum(readings) / len(readings)
    print(motor_name, "Average temperature:", round(average, 2), "C")

motor_01_readings = [72, 74, 75]
motor_02_readings = [80, 82, 85]

print()
print("=== Motor Identification and Analysis ===")

# Positional arguments match parameter order: 1st -> motor_name, 2nd -> readings
analyze_motor("Motor 01", motor_01_readings)
analyze_motor("Motor 02", motor_02_readings)

# --- Day 1 Exercise 17: Motor Health Classification Function ---
# Demonstration thresholds only (not validated safety limits for real motors).

def classify_motor(motor_name, average_temperature):
    """Classify a motor's average temperature and print its status."""
    if average_temperature < 65:
        status = "Normal"
    elif average_temperature <= 80:
        status = "Warning"
    else:
        status = "Critical"

    print(
        motor_name,
        "| Average temperature:",
        round(average_temperature, 2),
        "C | Status:",
        status,
    )

print()
print("=== Motor Health Classification Summary ===")

# Reuse motor_01_average and motor_02_average calculated in Exercise 15
classify_motor("Motor 01", motor_01_average)
classify_motor("Motor 02", motor_02_average)

# --- Day 1 Exercise 18: Dictionaries with Sensor History Lists ---
# A dictionary stores key-value pairs using curly braces {}.
# Here each key names a motor attribute or sensor channel, and its value holds the data.

motor_data = {
    "motor_name": "Motor_01",
    "temperature": [59, 60, 61, 60, 62, 68, 74],
    "vibration": [2.1, 2.2, 2.3, 2.2, 2.4, 3.1, 3.8],
    "rpm": [1450, 1452, 1448, 1451, 1449, 1450, 1447],
}

print()
print("=== Motor Data Dictionary Summary ===")
print("Motor name:", motor_data["motor_name"])
print("Temperature history:", motor_data["temperature"])
print("Vibration history:", motor_data["vibration"])
print("RPM history:", motor_data["rpm"])
# Access the list stored at "temperature", then index [0] (first) and [-1] (latest)
print("First temperature reading:", motor_data["temperature"][0], "C")
print("Latest temperature reading:", motor_data["temperature"][-1], "C")
print("Total temperature readings:", len(motor_data["temperature"]))

# --- Day 1 Exercise 19: Motor Sensor Statistics ---
# Simulated sensor readings (not real machine measurements).

def print_sensor_stats(sensor_label, readings, unit):
    """Calculate and print average, highest, and lowest values for a sensor list."""
    average_value = sum(readings) / len(readings)
    highest_value = max(readings)
    lowest_value = min(readings)
    print(
        sensor_label,
        "| Avg:", round(average_value, 2), unit,
        "| Highest:", highest_value, unit,
        "| Lowest:", lowest_value, unit,
    )

print()
print("=== Motor Sensor Statistics ===")
print_sensor_stats("Temperature", motor_data["temperature"], "C")
print_sensor_stats("Vibration  ", motor_data["vibration"], "mm/s")
print_sensor_stats("RPM        ", motor_data["rpm"], "RPM")

# --- Day 1 Exercise 20: Historical Average & Latest-Reading Deviation ---
# Simulated readings only; deviations alone do not establish a machine fault.

def print_sensor_deviation(sensor_label, readings, unit):
    """Calculate and print historical average, latest reading, and deviation."""
    average_reading = sum(readings) / len(readings)
    latest_reading = readings[-1]
    deviation = latest_reading - average_reading
    print(
        sensor_label,
        "| Avg:", round(average_reading, 2), unit,
        "| Latest:", round(latest_reading, 2), unit,
        "| Deviation:", round(deviation, 2), unit,
    )

print()
print("=== Latest-Reading Deviation Analysis ===")

sensor_channels = [
    ("Temperature", "temperature", "°C"),
    ("Vibration  ", "vibration", "mm/s"),
    ("RPM        ", "rpm", "RPM"),
]

for label, key, unit in sensor_channels:
    readings_list = motor_data[key]
    print_sensor_deviation(label, readings_list, unit)

# --- Day 1 Exercise 21: Baseline-Excluding Anomaly Detection ---
# Demonstration rule only, not a validated industrial fault-detection method.

def detect_temperature_anomaly(readings):
    """Compare the latest reading against the average of all prior readings."""
    # Slice [:-1] takes every reading except the last one
    historical_readings = readings[:-1]
    historical_average = sum(historical_readings) / len(historical_readings)
    latest_reading = readings[-1]
    deviation = latest_reading - historical_average

    if deviation > 10:
        return "Anomaly Detected"
    else:
        return "Normal Behaviour"

temp_history = motor_data["temperature"]
prior_readings = temp_history[:-1]
historical_avg = sum(prior_readings) / len(prior_readings)
latest_temp = temp_history[-1]
temp_deviation = latest_temp - historical_avg
detection_result = detect_temperature_anomaly(temp_history)

print()
print("=== Temperature Anomaly Detection ===")
print("Historical average (excluding latest):", round(historical_avg, 2), "°C")
print("Latest temperature                    :", latest_temp, "°C")
print("Deviation                             :", round(temp_deviation, 2), "°C")
print("Detection result                      :", detection_result)

# --- Day 1 Exercise 22: Generalized Sensor Anomaly Detection ---
# Demonstration thresholds only, not validated industrial limits.

def detect_sensor_anomaly(readings, threshold):
    """Return 'Anomaly Detected' if latest reading exceeds prior average by > threshold."""
    # Guard against empty or single-item lists so we never divide by zero
    historical_readings = readings[:-1]
    if not historical_readings:
        return "Insufficient Data"

    historical_average = sum(historical_readings) / len(historical_readings)
    latest_reading = readings[-1]
    deviation = latest_reading - historical_average

    if deviation > threshold:
        return "Anomaly Detected"
    return "Normal Behaviour"

print()
print("=== Generalized Sensor Anomaly Detection ===")

anomaly_checks = [
    ("Temperature", motor_data["temperature"], 10, "°C"),
    ("Vibration  ", motor_data["vibration"], 1.0, "mm/s"),
]

for sensor_name, readings, threshold, unit in anomaly_checks:
    prior = readings[:-1]
    if not prior:
        print(sensor_name, "| Insufficient historical readings")
        continue

    hist_avg = sum(prior) / len(prior)
    latest_val = readings[-1]
    dev = latest_val - hist_avg
    result = detect_sensor_anomaly(readings, threshold)

    print(
        sensor_name,
        "| Historical Avg:", round(hist_avg, 2), unit,
        "| Latest:", latest_val, unit,
        "| Deviation:", round(dev, 2), unit,
        "| Threshold:", threshold, unit,
        "| Result:", result,
    )

# --- Day 1 Exercise 23: Bidirectional Anomaly Detection with abs() ---
# Simulated demonstration values and thresholds, not validated industrial safety limits.

def detect_bidirectional_anomaly(readings, threshold):
    """Detect upward or downward deviations exceeding threshold using abs()."""
    historical_readings = readings[:-1]
    if not historical_readings:
        return "Insufficient Data"

    historical_average = sum(historical_readings) / len(historical_readings)
    latest_reading = readings[-1]
    deviation = latest_reading - historical_average

    # abs(deviation) treats drops (-15) and spikes (+15) equally by magnitude
    if abs(deviation) > threshold:
        return "Anomaly Detected"
    return "Normal Behaviour"

drop_test_readings = [60, 61, 59, 60, 45]
spike_test_readings = [60, 61, 59, 60, 75]

print()
print("=== Bidirectional Anomaly Detection ===")

bidirectional_tests = [
    ("Motor Temperature", motor_data["temperature"], 10, "°C"),
    ("Motor Vibration  ", motor_data["vibration"], 1.0, "mm/s"),
    ("Drop Test List   ", drop_test_readings, 10, "°C"),
    ("Spike Test List  ", spike_test_readings, 10, "°C"),
]

for label, readings, threshold, unit in bidirectional_tests:
    prior = readings[:-1]
    if not prior:
        print(label, "| Insufficient Data")
        continue

    hist_avg = sum(prior) / len(prior)
    latest_val = readings[-1]
    dev = latest_val - hist_avg
    result = detect_bidirectional_anomaly(readings, threshold)

    print(
        label,
        "| Hist Avg:", round(hist_avg, 2), unit,
        "| Latest:", latest_val, unit,
        "| Dev:", round(dev, 2), unit,
        "| |Dev|:", round(abs(dev), 2), unit,
        "| Result:", result,
    )

# --- Day 1 Exercise 24: Percentage Deviation from Historical Baseline ---
# Simulated readings only, not validated industrial measurements.

def calculate_percentage_deviation(readings):
    """Return percentage deviation of the latest reading from the prior average."""
    historical_readings = readings[:-1]
    if not historical_readings:
        return "Insufficient Data"

    historical_average = sum(historical_readings) / len(historical_readings)
    if historical_average == 0:
        return "Zero Baseline"

    latest_reading = readings[-1]
    absolute_deviation = abs(latest_reading - historical_average)
    percentage_deviation = (absolute_deviation / abs(historical_average)) * 100
    return round(percentage_deviation, 2)

motor_a_readings = [40, 40, 40, 50]
motor_b_readings = [100, 100, 100, 110]

print()
print("=== Percentage Deviation Analysis ===")

for name, readings in [("Motor A", motor_a_readings), ("Motor B", motor_b_readings)]:
    pct_dev = calculate_percentage_deviation(readings)
    print(name, "| Readings:", readings, "| Percentage Deviation:", pct_dev, "%")

# --- Day 1 Exercise 25: Percentage-Based Anomaly Detection ---
# Demonstration values and thresholds only, not validated industrial thresholds.

def detect_percentage_anomaly(readings, threshold):
    """Return 'Anomaly Detected' if absolute percentage deviation >= threshold."""
    historical_readings = readings[:-1]
    if not historical_readings:
        return "Insufficient Data"

    historical_average = sum(historical_readings) / len(historical_readings)
    if historical_average == 0:
        return "Zero Baseline"

    latest_reading = readings[-1]
    absolute_deviation = abs(latest_reading - historical_average)
    percentage_deviation = (absolute_deviation / abs(historical_average)) * 100

    if percentage_deviation >= threshold:
        return "Anomaly Detected"
    return "Normal Behaviour"

pct_threshold = 15
pct_anomaly_tests = [
    ("Motor A", [50, 50, 50, 60]),
    ("Motor B", [100, 100, 100, 115]),
]

print()
print("=== Percentage-Based Anomaly Detection ===")

for motor_label, readings in pct_anomaly_tests:
    prior = readings[:-1]
    hist_avg = sum(prior) / len(prior)
    latest_val = readings[-1]
    pct_dev = calculate_percentage_deviation(readings)
    result = detect_percentage_anomaly(readings, pct_threshold)

    print(
        motor_label,
        "| Hist Avg:", round(hist_avg, 2),
        "| Latest:", latest_val,
        "| Pct Deviation:", pct_dev, "%",
        "| Threshold:", pct_threshold, "%",
        "| Result:", result,
    )

# --- Day 1 Exercise 26: Multi-Sensor Combined Motor Health Classification ---
# Demonstration classification rules only, not validated industrial safety policies.

def analyze_motor_health(sensor_results):
    """Combine per-sensor detection statuses into an overall motor health label."""
    if not sensor_results:
        return "Insufficient Data"

    statuses = list(sensor_results.values())

    # Rule 1: Check for Insufficient Data first before judging severity
    if "Insufficient Data" in statuses:
        return "Insufficient Data"

    anomaly_count = statuses.count("Anomaly Detected")

    # Rule 2 & 3: Count how many sensors flagged an anomaly
    if anomaly_count >= 2:
        return "Critical"
    if anomaly_count == 1:
        return "Warning"

    # Rule 4: All sensors are normal
    if all(status == "Normal Behaviour" for status in statuses):
        return "Normal"
    return "Insufficient Data"

health_scenarios = [
    (
        "Scenario 1 (All Normal)",
        {
            "temperature": "Normal Behaviour",
            "vibration": "Normal Behaviour",
            "rpm": "Normal Behaviour",
        },
    ),
    (
        "Scenario 2 (One Anomaly)",
        {
            "temperature": "Anomaly Detected",
            "vibration": "Normal Behaviour",
            "rpm": "Normal Behaviour",
        },
    ),
    (
        "Scenario 3 (Two Anomalies)",
        {
            "temperature": "Anomaly Detected",
            "vibration": "Anomaly Detected",
            "rpm": "Normal Behaviour",
        },
    ),
    (
        "Scenario 4 (Insufficient Data + Anomaly)",
        {
            "temperature": "Insufficient Data",
            "vibration": "Anomaly Detected",
            "rpm": "Normal Behaviour",
        },
    ),
]

print()
print("=== Combined Motor Health Report ===")

for scenario_name, results in health_scenarios:
    overall_status = analyze_motor_health(results)
    print(scenario_name)
    print("  Temperature    :", results["temperature"])
    print("  Vibration      :", results["vibration"])
    print("  RPM            :", results["rpm"])
    print("  Overall Health :", overall_status)

# --- Day 1 Exercise 27: Integrated Motor Health Diagnostic Function ---
# Demonstration thresholds only, not validated industrial limits.

def analyze_motor(motor_data):
    """Analyze all sensor channels in motor_data and print a full diagnostic report."""
    motor_name = motor_data["motor_name"]

    # Channel config: (key in motor_data, display label, unit, demonstration % threshold)
    sensor_specs = [
        ("temperature", "Temperature", "°C", 15),
        ("vibration", "Vibration  ", "mm/s", 20),
        ("rpm", "RPM        ", "RPM", 5),
    ]

    sensor_results = {}

    print()
    print("=== Integrated Motor Diagnostic Report ===")
    print("Motor Name:", motor_name)

    for key, label, unit, threshold in sensor_specs:
        readings = motor_data.get(key, [])
        # Reuse Exercise 25's detector (handles Insufficient Data and Zero Baseline safely)
        status = detect_percentage_anomaly(readings, threshold)
        sensor_results[key] = status

        prior = readings[:-1]
        if not prior:
            print(label, "| Hist Avg: N/A | Latest: N/A | Pct Dev: N/A | Result:", status)
            continue

        hist_avg = sum(prior) / len(prior)
        latest_val = readings[-1]
        # Reuse Exercise 24's percentage deviation helper
        pct_dev = calculate_percentage_deviation(readings)
        if hist_avg == 0:
            pct_display = "Zero Baseline"
        else:
            pct_display = str(pct_dev) + " %"

        print(
            label,
            "| Hist Avg:", round(hist_avg, 2), unit,
            "| Latest:", latest_val, unit,
            "| Pct Dev:", pct_display,
            "| Threshold:", threshold, "%",
            "| Result:", status,
        )

    # Reuse Exercise 26's multi-sensor classifier
    overall_health = analyze_motor_health(sensor_results)
    print("Overall Motor Health:", overall_health)
    return overall_health

analyze_motor(motor_data)

# --- Exercise 30: Testing the Modular src.sensor_analysis Package ---
# Import reusable analysis functions from src/sensor_analysis.py.
from turtle import st

from src.sensor_analysis import (
    calculate_average,
    calculate_deviation,
    calculate_percentage_deviation,
    calculate_range,
)

test_readings = [40, 40, 40, 50]

print()
print("=== Exercise 30: Sensor Analysis Module Test ===")
print("Test readings       :", test_readings)
print("Average             :", calculate_average(test_readings))
print("Range               :", calculate_range(test_readings))
print("Deviation           :", calculate_deviation(test_readings))
print("Percentage deviation:", calculate_percentage_deviation(test_readings), "%")

# --- Exercise 32: Testing the Modular src.anomaly_detection Package ---
from src.anomaly_detection import detect_deviation_anomaly, detect_percentage_anomaly

print()
print("=== Exercise 32: Anomaly Detection Module Tests ===")

anomaly_module_tests = [
    ("1. Normal readings", detect_deviation_anomaly, [60, 61, 59, 60, 61], 10, "Normal Behaviour"),
    ("2. Upward spike", detect_deviation_anomaly, [60, 61, 59, 60, 75], 10, "Anomaly Detected"),
    ("3. Downward drop", detect_deviation_anomaly, [60, 61, 59, 60, 45], 10, "Anomaly Detected"),
    ("4. Insufficient data", detect_deviation_anomaly, [60], 10, "Insufficient Data"),
    ("5. Zero baseline (%)", detect_percentage_anomaly, [0, 0, 0, 10], 15, "Zero Baseline"),
    ("6. Exact % threshold", detect_percentage_anomaly, [100, 100, 100, 115], 15, "Anomaly Detected"),
]

for case_name, detector_fn, readings, threshold, expected in anomaly_module_tests:
    actual = detector_fn(readings, threshold)
    passed = actual == expected
    print(case_name, "| Result:", actual, "| Expected:", expected, "| Pass:", passed)

# --- Exercise 34 & 36: Integrated Modular Motor Health Pipeline ---
# Import analyze_motor() from src/motor_analysis.py (replaces local duplicate).
from src.motor_analysis import analyze_motor


sample_motor_data = {
    "motor_name": "Motor_01",
    "temperature": [59, 60, 61, 60, 62, 68, 74],
    "vibration": [2.1, 2.2, 2.3, 2.2, 2.4, 3.1, 3.8],
    "rpm": [1450, 1452, 1448, 1451, 1449, 1450, 1447],
}

pipeline_result = analyze_motor(sample_motor_data)
print("Returned summary:", pipeline_result)
#milestone 6 - day 1
motor_name = "Motor_02"
temperature = 82.5
vibration = 5.6
rpm= 1420
motor_running = True

print("motor:", motor_name)
print("temperature:", temperature)
print("vibration:", vibration)
print("rpm:", rpm)
print("motor_running:", motor_running)
temperature_f = (temperature * 9/5) + 32
sensor_total = temperature + vibration + rpm
print("temperature in Fahrenheit:", temperature_f)
print("total sensor reading:", sensor_total)

print("\n=== Day2 : operator practices ===")

motor_temperature = 85
motor_vibration = 4.8

print("Temperature above 80 C:", motor_temperature > 80)
print("Vibration above 4 mm/s:", motor_vibration >4)
if motor_temperature > 80 and motor_vibration > 4:
    print("ALERT: Motor is overheating and vibrating excessively!")
elif motor_temperature > 80 or motor_vibration > 4:
    print("WARNING: Motor has one critical condition.")
else:
    print("Motor is operating within normal parameters.")   
 
motor_temperature = 90
motor_vibration = 3.5

if motor_temperature > 80 or motor_vibration > 5:
    print("Maintenance Required")
else:
    print("Machine Normal")


print("\n=== Day 3: Motor Classification ===")

temperature = 72

if temperature < 65:
    print("NORMAL: Motor operating normally")

elif temperature <= 80:
    print("WARNING: Monitor motor condition")

else:
    print("CRITICAL: Inspection required")

temperature = 90
vibration = 5.5

if temperature > 80 and vibration > 5:
    print("CRITICAL: Immediate inspection")

elif temperature > 80 or vibration > 5:
    print("WARNING: Monitor motor")

else:
    print("NORMAL: Motor operating normally")
    
temperature = 90
vibration = 5.5

if temperature > 80 and vibration > 5:
    print("CRITICAL: Immediate inspection")

elif temperature > 80 or vibration > 5:
    print("WARNING: Monitor motor")

else:
    print("NORMAL: Motor operating normally")

motor_running = True
temperature = 85

if motor_running:
    print("Motor is running")

    if temperature > 80:
        print("CRITICAL: High temperature detected")
    else:
        print("Temperature is normal")

else:
    print("Motor is stopped")


    motor_running = False
temperature = 95
vibration = 6.5

if motor_running:
    print("Motor is running")

    if temperature > 80 and vibration > 5:
        print("CRITICAL: Immediate inspection")

    else:
        print("Motor condition: Normal")

else:
    print("Motor is stopped")


temperature =120
vibration = 6.5

if motor_running:
    print("Motor is running")

    if temperature > 80 and vibration > 5:
        print("CRITICAL: Immediate inspection")
    elif temperature > 80 or vibration > 5:
        print("WARNING: Monitor motor condition")
    else:
        print("Motor condition: Normal")

else:
    print("Motor is stopped") 

temperature = 90
vibration = 4.5


# === Mission 4: First Sensor Analysis ===

temperatures = [59.4, 60.1, 59.8, 60.5, 61.0, 60.2, 59.9]

total_temperature = sum(temperatures)
number_of_readings = len(temperatures)

average_temperature = total_temperature / number_of_readings

print("\n=== Motor Temperature Analysis ===")
print("Total temperature:", total_temperature)
print("Number of readings:", number_of_readings)
print("Average temperature:", round(average_temperature, 2), "°C")
