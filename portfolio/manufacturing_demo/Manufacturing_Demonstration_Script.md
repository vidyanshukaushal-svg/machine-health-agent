# Manufacturing Supervisor Demonstration Guide (5–7 Minutes)

> **Demonstration Disclaimer:** This live walkthrough uses a **fictional small workshop scenario** and **simulated sensor data** ([Manufacturing_Demo_Dataset.csv](file:///d:/Industrial%20AI%20LabMachine%20Health%20Agent/machine-health-agent/portfolio/manufacturing_demo/Manufacturing_Demo_Dataset.csv)) with illustrative threshold settings. It demonstrates monitoring, data-quality checks, triage prioritization, and human-reviewed reporting—**not** validated predictive maintenance or automated machinery control.

---

## Quick Preparation Before Meeting the Client

1. Launch the dashboard locally from `machine-health-agent\`:
   ```powershell
   python -m streamlit run dashboard.py
   ```
2. Open the browser to `http://localhost:8501`.
3. **(Recommended)** Upload [Manufacturing_Demo_Dataset.csv](file:///d:/Industrial%20AI%20LabMachine%20Health%20Agent/machine-health-agent/portfolio/manufacturing_demo/Manufacturing_Demo_Dataset.csv) inside **Data Audit**, then switch the left sidebar **Active Analytics Dataset** selector to **`Uploaded Raw Dataset`** so the live screens reflect the `36`-row fictional workshop morning shift (`06:00–08:45`).  
   *(If preferred, the built-in `30`-row sample dataset shows the exact same three motor patterns out of the box—remember to point out which simulated dataset is active.)*
4. Keep [Sample_Maintenance_Report.pdf](file:///d:/Industrial%20AI%20LabMachine%20Health%20Agent/machine-health-agent/portfolio/manufacturing_demo/Sample_Maintenance_Report.pdf) handy as an example shift-handover report.

---

## 1. Opening Context & Fleet Overview (0:00 – 1:15)

- **Screen Action:** Start on **Overview**. Show the **Active Dataset Provenance Banner**, the 4 Fleet KPIs (`Total Motors: 3`, `Total Sensor Readings: 36`, `Critical Motors: 1`, `Warning Motors: 1`), and the 3 **Motor Health Cards**.
- **What to Say (Supervisor-Friendly):**
  > "Thank you for your time. Today we are looking at an early proof-of-concept tool designed to help plant supervisors turn raw motor temperature, vibration, and speed readings into clear morning inspection priorities—without guesswork or blind automation.
  >
  > For today's walkthrough, we loaded a **simulated morning shift** (`06:00` to `08:45`) for a fictional workshop running three motors: a main air compressor (`Motor_01`), a CNC coolant/hydraulic pump (`Motor_02`), and an exhaust fan (`Motor_03`).
  >
  > Right on the Fleet Overview, you get an immediate shift snapshot: out of three motors, **`Motor_01` is Normal**, **`Motor_02` is Critical**, and **`Motor_03` is in Warning**."

---

## 2. Data Quality Before Trusting Any Alert (1:15 – 2:00)

- **Screen Action:** Point to the **Data Quality & Sensor Reliability** table on **Overview** (`Fleet Avg Quality Score: 100.0/100`, `Trusted Motors: 3`, `Untrusted Motors: 0`).
- **What to Say:**
  > "Before a supervisor trusts any alert, our system asks: *Can we trust the sensor data itself?* Here all three motors pass with `100/100 (Good)` quality.
  >
  > In real plants, if a thermocouple drops out, repeats identical stuck numbers, or exports garbage text like `ERR`, this reliability gate drops that motor's trust rating and marks it **Untrusted**—warning your team to verify the wiring or raw file rather than treating a dead channel as 'Healthy'."

---

## 3. Maintenance Priority Queue & Inspection Actions (2:00 – 2:55)

- **Screen Action:** Scroll to **Maintenance Priority Queue** and **Fleet Maintenance Intelligence Report**.
- **What to Say:**
  > "Next, the **Maintenance Priority Queue** ranks which machine needs a technician first based on objective evidence rather than a black-box score:
  > - **Rank #1 — `Motor_02` (High Priority / Critical):** Both temperature and vibration are elevated (`15` historical anomaly triggers across the shift). Suggested first check: cooling airflow, ventilation, bearings, and alignment.
  > - **Rank #2 — `Motor_03` (Medium Priority / Warning):** Vibration jumped recently (`3` triggers), while temperature stayed within normal variation. Suggested timely inspection: fan balancing, mounting bolts, and bearing looseness.
  > - **Rank #3 — `Motor_01` (Routine Monitoring / Normal):** Steady across all readings—no unscheduled intervention needed.
  >
  > Note that these findings run completely deterministically offline. If an optional AI plain-language summary is desired, the supervisor chooses whether to generate one, and the underlying numbers never change."

---

## 4. Motor Health Drill-Down & Sensor Trends (2:55 – 4:10)

- **Screen Action:**
  1. Open **Motor Analytics** -> select **`Motor_02`**. Show **Telemetry Envelope Summary** (`Avg Temp 68.55°C`, `Max Temp 83.2°C`, `Avg Vib 3.26 mm/s`, `Max Vib 4.9 mm/s`) and **Sensor Condition Trends** (`Worsening` temperature and vibration).
  2. Open **Sensor Trends** -> view all three motors on the Temperature and Vibration curves, then toggle **Filter to One Motor -> `Motor_03`** to show how flat it ran until `08:15` before vibration spiked (`4.1 -> 4.9 -> 5.6 mm/s`).
- **What to Say:**
  > "Clicking into **`Motor_02`** shows how each motor is compared against its own earlier readings from the shift rather than an arbitrary factory-wide number. Its temperature climbed steadily (`+23.8%` over its prior average) alongside vibration (`+57.6%`), clearly flagging a gradual `Worsening` trend.
  >
  > Moving to **Sensor Trends**, we can compare the whole floor or isolate **`Motor_03`**. You can immediately see the contrast: `Motor_02` degraded slowly all morning, whereas `Motor_03` ran completely steady for two hours before vibration suddenly doubled after `08:15`."

---

## 5. Shift Handover PDF Report (4:10 – 4:40)

- **Screen Action:** Return to **Overview** (point to **Download Fleet PDF Report**) or display [Sample_Maintenance_Report.pdf](file:///d:/Industrial%20AI%20LabMachine%20Health%20Agent/machine-health-agent/portfolio/manufacturing_demo/Sample_Maintenance_Report.pdf).
- **What to Say:**
  > "For shift handover or maintenance logbooks, one click exports a clean PDF summary—complete with fleet KPIs, data-quality scores, priority rankings, per-motor metrics, and conservative inspection notes—built directly from the verified calculations without triggering extra cloud AI calls."

---

## 6. Human Review & Audit Governance (4:40 – 5:45)

- **Screen Action:** Click **Data Audit** in the sidebar and explain the two-step correction cards, **Applied Correction Audit Trail**, **Rejected / Deferred Decisions**, and the **Active Analytics Dataset** provenance selector (`Built-in` / `Uploaded Raw` / `User-Reviewed`).
- **What to Say:**
  > "Finally, what happens if a plant CSV actually has messy or corrupt entries? Inside **Data Audit**, the original uploaded spreadsheet is **never overwritten**.
  >
  > If a supervisor wants to fix a typo or sensor glitch, Step 1 lets them **preview** the impact against that motor's neighboring readings first—blocking physically impossible inputs and flagging suspicious ones. Step 2 requires explicit human confirmation, or lets them reject or defer the item in a separate log.
  >
  > Even after approving edits into a **User-Reviewed** copy, the system keeps raw data accessible and explicitly reminds staff: **cleaning a data table improves record quality—it never means the physical motor repaired itself.**"

---

## 7. Honest Closing & Supervised Pilot Next Step (5:45 – 6:15)

- **What to Say:**
  > "To be completely transparent: what you saw today is an early proof-of-concept using simulated readings and illustrative alert limits. It does not predict exact days to failure or automatically stop equipment. If this workflow looks helpful for your maintenance team, the practical next step would be a small, supervised pilot on 3 to 5 of your motors using your own historical CSVs and OEM-approved alert bands. I'd love to hear which motors give your team the most surprises today."
