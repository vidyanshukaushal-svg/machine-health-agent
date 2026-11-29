# Fictional Manufacturing Workshop Case Study *(Simulated PoC Scenario)*

> **Important Demonstration Notice:** The workshop, machines, telemetry readings, and outcomes described in this case study are **100% fictional and simulated** for an early proof-of-concept demonstration. **Machine Health Intelligence Agent** uses illustrative threshold rules for condition monitoring and triage—it is **not** a calibrated or validated predictive-maintenance product.

---

## 1. Fictional Workshop Profile & Maintenance Challenge

**Workshop Scenario:** *Horizon Precision Components* (a fictional small-to-medium CNC machining and metal fabrication shop operating single-shift production lines).

Like many SME machine shops, the workshop relies on three workhorse three-phase induction motors supporting compressed air, CNC coolant circulation, and shop ventilation. Historically, the maintenance supervisor faced two day-to-day problems:
1. **Manual Log Overload & Delayed Warnings:** Periodic spreadsheet exports of motor temperature, vibration, and speed are tedious to inspect row by row, making slow multi-hour temperature or vibration creep easy to overlook during busy shifts.
2. **Unreliable Exports & Black-Box Distrust:** Shop-floor spreadsheets sometimes arrive with blank cells, sensor error markers (`ERR`), or copied timestamps. Maintenance leads rightly distrust tools that either crash on messy files, silently guess missing measurements, or issue unexplained red alerts.

---

## 2. The Three Simulated Motors Under Observation

Using [Manufacturing_Demo_Dataset.csv](file:///d:/Industrial%20AI%20LabMachine%20Health%20Agent/machine-health-agent/portfolio/manufacturing_demo/Manufacturing_Demo_Dataset.csv) (`36` simulated readings recorded from `06:00` to `08:45` at `15`-minute intervals), the workshop demonstrates how the platform separates normal running variation, gradual multi-symptom stress, and sudden mechanical vibration changes:

| Motor ID | Fictional Workshop Role | Telemetry Summary (`06:00–08:45`) | Data Quality | Health & Priority Output |
| :--- | :--- | :--- | :--- | :--- |
| **`Motor_01`** | Main Air Compressor Drive | Steady (`58.2–59.3°C`, `1.8–2.1 mm/s`, `1453–1457 RPM`); latest reading `58.7°C` (`0.03%` vs. prior avg), `1.9 mm/s` (`2.34%`) | `100/100` (`Good`, Trusted) | **`Normal`** — Rank **#3 (`Routine Monitoring`)**, `0` anomaly events |
| **`Motor_02`** | CNC Coolant & Hydraulic Pump Motor | Gradual monotonic rise across shift (`55.0 -> 83.2°C`, `1.7 -> 4.9 mm/s`, `1455 -> 1434 RPM`); latest temp `+23.78%`, vibration `+57.6%` | `100/100` (`Good`, Trusted) | **`Critical`** — Rank **#1 (`High Priority`)**, `15` historical anomalies (`5` temp, `10` vib), `Worsening` trends |
| **`Motor_03`** | Exhaust & Dust Collector Fan Motor | Stable from `06:00–08:00` (~`61.5°C`, `2.1–2.2 mm/s`), then sudden late vibration jump (`4.1 -> 4.9 -> 5.6 mm/s`, latest `+116.9%`) while temp stays below `15%` (`+6.61%`) | `100/100` (`Good`, Trusted) | **`Warning`** — Rank **#2 (`Medium Priority`)**, `3` vibration anomalies, `Worsening` vibration trend |

---

## 3. Available Sensor Information & Reliability Verification

Each record follows the platform's canonical telemetry format (`timestamp`, `motor_id`, `temperature` in `°C`, `vibration` in `mm/s`, `rpm`). Before flagging machine condition, the application performs an automated **Pre-Analysis Data Quality Check**:
- Checks for missing fields, text errors, duplicate records, out-of-range readings, frozen flatlined sensors, and long recording gaps.
- Distinguishes true **gradual fault ramps** (such as `Motor_02`'s steady climb from `55.0°C` to `83.2°C`) from isolated one-sample sensor glitches—keeping `Motor_02`'s quality score at `100/100 (Trusted)` so real stress is never dismissed as noise.
- Conversely, if an uploaded workshop file fails reliability checks (`Poor` or `Insufficient Data`), every downstream chart, priority badge, optional summary, and PDF marks the motor **UNTRUSTED** so staff inspect raw records rather than acting blindly.

---

## 4. How the Workflow Assists Maintenance Supervisors

1. **Clear Morning Triage (`Overview` & `Priority Queue`):** Places `Motor_02` at Rank #1 (multiple active channels + worsening trends) and `Motor_03` at Rank #2 (single abrupt vibration surge), while keeping `Motor_01` in routine monitoring.
2. **Evidence-Backed Inspection Guidance:** Pairs alerts with practical physical checks to investigate—such as airflow/ventilation and temperature probe checks for `Motor_02`'s thermal climb, and bearing/alignment/mounting checks for both `Motor_02` and `Motor_03`'s rising vibration.
3. **Human-Controlled Data Cleanup (`Data Audit`):** When shop CSVs contain sensor errors, supervisors can upload the file into an isolated audit tab, preview the effect of any proposed edit against neighboring readings, approve or reject changes with full audit trails, and download [Sample_Maintenance_Report.pdf](file:///d:/Industrial%20AI%20LabMachine%20Health%20Agent/machine-health-agent/portfolio/manufacturing_demo/Sample_Maintenance_Report.pdf) for shift handover.

---

## 5. What This Application Cannot Currently Establish

To maintain honest operational boundaries with prospective manufacturing partners, this early proof-of-concept **cannot**:
- **Diagnose a Confirmed Mechanical Part Failure:** It highlights abnormal channels to inspect; only a qualified technician can verify whether high vibration stems from a bearing fault, coupling misalignment, or loose base bolts.
- **Predict Remaining Useful Life (RUL) or Failure Probability:** Threshold percentages (`15%` temperature, `20%` vibration, `5%` RPM) are illustrative defaults—not failure timelines calibrated to ISO vibration zones or motor nameplate ratings.
- **Guarantee Detection Across All Operating Modes:** Variable-speed VFD cycles or cold-start load changes require machine-specific baseline calibration before live floor use.
- **Control Machinery or Replace Lock-Out/Tag-Out:** It is strictly an advisory read-only reporting tool under continuous human supervision.
