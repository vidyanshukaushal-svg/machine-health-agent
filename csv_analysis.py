
import csv
from src.trend_detection import analyze_trend

# STEP 1: Create empty lists
temperatures = []
vibrations = []
rpms = []

# STEP 2: Read all sensor data
with open("data/motor_sensor_data.csv", "r") as file:
    reader = csv.DictReader(file)

    for row in reader:
        temperatures.append(float(row["temperature"]))
        vibrations.append(float(row["vibration"]))
        rpms.append(float(row["rpm"]))
# STEP 3: Get the latest sensor reading
latest_temperature = temperatures[-1]
latest_vibration = vibrations[-1]
latest_rpm = rpms[-1]

print("\n=== LATEST MOTOR CONDITION ===")
print("Temperature:", latest_temperature, "°C")
print("Vibration:", latest_vibration, "mm/s")
print("RPM:", latest_rpm)

# STEP 4: Analyze all sensor data
print("\n=== MACHINE HEALTH: SENSOR ANALYSIS ===")
print("Total readings:", len(temperatures))

print("\nTEMPERATURE")
print("Average:", round(sum(temperatures) / len(temperatures), 2), "°C")
print("Maximum:", max(temperatures), "°C")
print("Minimum:", min(temperatures), "°C")
print("Range:", round(max(temperatures) - min(temperatures), 2), "°C")

print("\nVIBRATION")
print("Average:", round(sum(vibrations) / len(vibrations), 2), "mm/s")
print("Maximum:", max(vibrations), "mm/s")
print("Minimum:", min(vibrations), "mm/s")
print("Range:", round(max(vibrations) - min(vibrations), 2), "mm/s")

print("\nRPM")
print("Average:", round(sum(rpms) / len(rpms), 2))
print("Maximum:", max(rpms))
print("Minimum:", min(rpms))
print("Range:", round(max(rpms) - min(rpms), 2))

# Calculate historical averages
avg_vibration = sum(vibrations) / len(vibrations)
avg_temperature = sum(temperatures) / len(temperatures)
avg_rpm = sum(rpms) / len(rpms)

# Count readings above historical averages
high_vibration = len([v for v in vibrations if v > avg_vibration])
high_temperature = len([t for t in temperatures if t > avg_temperature])
high_rpm = len([r for r in rpms if r > avg_rpm])

print("\n=== HISTORICAL COMPARISON ===")
print("Vibration above average:", high_vibration)
print("Temperature above average:", high_temperature)
print("RPM above average:", high_rpm)


# === SENSOR COMPARISON ENGINE ===

print("\n=== SENSOR COMPARISON ENGINE ===")

# Vibration
print("\n=== VIBRATION COMPARISON ===")

print("Latest vibration:", latest_vibration, "mm/s")
print("Historical average:", round(avg_vibration, 2), "mm/s")
print("Historical maximum:", max(vibrations), "mm/s")

if latest_vibration > max(vibrations):
    print("ALERT: Vibration exceeds historical maximum")
elif latest_vibration > avg_vibration:
    print("WARNING: Vibration exceeds historical average")
else:
    print("Vibration is at or below historical average")

# Temperature
print("\n=== TEMPERATURE COMPARISON ===")

print("Latest temperature:", latest_temperature, "°C")
print("Historical average:", round(avg_temperature, 2), "°C")
print("Historical maximum:", max(temperatures), "°C")

if latest_temperature > max(temperatures):
    print("ALERT: Temperature exceeds historical maximum")
elif latest_temperature > avg_temperature:
    print("WARNING: Temperature exceeds historical average")
else:
    print("Temperature is at or below historical average")

# RPM
print("\n=== RPM COMPARISON ===")

print("Latest RPM:", latest_rpm)
print("Historical average:", round(avg_rpm, 2))
print("Historical maximum:", max(rpms))

if latest_rpm > max(rpms):
    print("ALERT: RPM exceeds historical maximum")
elif latest_rpm > avg_rpm:
    print("WARNING: RPM exceeds historical average")
else:
    print("RPM is at or below historical average")


# === OVERALL MACHINE CONDITION ===

print("\n=== OVERALL MACHINE CONDITION ===")

if latest_vibration > avg_vibration and latest_temperature > avg_temperature:
    print("WARNING: Multiple sensors show unusual readings")

elif latest_vibration > avg_vibration or latest_temperature > avg_temperature:
    print("WARNING: One sensor shows an unusual reading")

else:
    print("NORMAL: No readings exceed historical averages")

# === SENSOR TREND DETECTION ===

print("\n=== RECENT SENSOR READINGS ===")

recent_temperatures = temperatures[-5:]
recent_vibrations = vibrations[-5:]
recent_rpms = rpms[-5:]

print("Recent temperatures:", recent_temperatures)
print("Recent vibrations:", recent_vibrations)
print("Recent RPM:", recent_rpms)

# === BASIC TREND DIRECTION ===

print("\n=== SENSOR TREND DIRECTION ===")

if recent_temperatures[-1] > recent_temperatures[0]:
    print("Temperature trend: INCREASING")
elif recent_temperatures[-1] < recent_temperatures[0]:
    print("Temperature trend: DECREASING")
else:
    print("Temperature trend: STABLE")

if recent_vibrations[-1] > recent_vibrations[0]:
    print("Vibration trend: INCREASING")
elif recent_vibrations[-1] < recent_vibrations[0]:
    print("Vibration trend: DECREASING")
else:
    print("Vibration trend: STABLE")

if recent_rpms[-1] > recent_rpms[0]:
    print("RPM trend: INCREASING")
elif recent_rpms[-1] < recent_rpms[0]:
    print("RPM trend: DECREASING")
else:
    print("RPM trend: STABLE")


# === SENSOR RATE OF CHANGE ===

print("\n=== SENSOR RATE OF CHANGE ===")

temperature_rate = (recent_temperatures[-1] - recent_temperatures[0]) / 4

vibration_rate = (recent_vibrations[-1] - recent_vibrations[0]) / 4

rpm_rate = (recent_rpms[-1] - recent_rpms[0]) / 4

print("Temperature rate:", round(temperature_rate, 2), "°C per 10 minutes")
print("Vibration rate:", round(vibration_rate, 2), "mm/s per 10 minutes")
print("RPM rate:", round(rpm_rate, 2), "RPM per 10 minutes")


# === VIBRATION TREND ALERT ===

print("\n=== VIBRATION TREND ANALYSIS ===")

if vibration_rate > 0.5:
    print("TREND ALERT: Vibration is increasing rapidly")
else:
    print("Vibration trend: No rapid increase detected")


# === SUDDEN VIBRATION SPIKE DETECTION ===

print("\n=== SUDDEN SPIKE DETECTION ===")

vibration_jump = recent_vibrations[-1] - recent_vibrations[-2]

print("Latest vibration jump:", round(vibration_jump, 2), "mm/s")

if vibration_jump > 1.0:
    print("ALERT: Sudden vibration spike detected")
else:
    print("No sudden vibration spike detected")
# === MAXIMUM VIBRATION JUMP ===

print("\n=== MAXIMUM VIBRATION JUMP ===")

vibration_jumps = []

for i in range(1, len(recent_vibrations)):
    jump = recent_vibrations[i] - recent_vibrations[i - 1]
    vibration_jumps.append(round(jump, 2))

print("Vibration jumps:", vibration_jumps)
print("Largest positive jump:", max(vibration_jumps), "mm/s")
# === AUTOMATIC SPIKE ALERT ===

print("\n=== AUTOMATIC SPIKE ALERT ===")

largest_jump = max(vibration_jumps)

if largest_jump > 1.0:
    print("ALERT: Significant vibration spike detected")
    print("Largest jump:", largest_jump, "mm/s")
else:
    print("No significant vibration spike detected")

    # === INTEGRATED TREND ANALYSIS ===

print("\n=== INTEGRATED TREND ANALYSIS ===")

temperature_analysis = analyze_trend(recent_temperatures)
vibration_analysis = analyze_trend(recent_vibrations)
rpm_analysis = analyze_trend(recent_rpms)

print("\nTEMPERATURE:")
print(temperature_analysis)

print("\nVIBRATION:")
print(vibration_analysis)

print("\nRPM:")
print(rpm_analysis)
