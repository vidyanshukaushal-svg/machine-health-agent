# Structured Project Feedback Questionnaire

**Project:** Machine Health Intelligence Agent *(Proof-of-Concept)*  
**Evaluator / Reviewer Name *(Optional)*:** ___________________________  
**Role / Affiliation:** ☐ Mechanical Faculty ☐ Software/AI Mentor ☐ Incubator Reviewer ☐ Plant / Maintenance Lead  
**Date:** ___________________________

---

> **Purpose:** Collect candid engineering and operational critique on technical soundness, industrial realism, missing prerequisites, and whether a supervised pilot is warranted. Please rate each section (`1 = Needs Major Work` to `5 = Strong for PoC`) and note specific technical gaps.

---

### 1. Technical Correctness & Software Engineering
- **Rating (1–5):** `[   ]`
- Is the separation between deterministic rule calculations, quality scoring, and optional AI summaries architecturally sound?
- Did you notice any calculation assumptions, edge cases, or reporting behaviors that need refinement?
- **Comments:** ________________________________________________________________________

### 2. Mechanical Engineering Relevance
- **Rating (1–5):** `[   ]`
- Does the framing of electric motor thermal, vibration, and speed monitoring reflect real plant condition-monitoring concerns cleanly?
- Are the inspection pointers (cooling/airflow, bearings/alignment/mounting, speed/load consistency) framed appropriately without overclaiming root causes?
- **Comments:** ________________________________________________________________________

### 3. Sensor Selection (`Temperature`, `Vibration`, `RPM`)
- **Rating (1–5):** `[   ]`
- Are these three channels sufficient for an initial SME triage tool, or which additional channels (e.g., motor phase current, acoustic, ambient temperature, load state) are highest priority?
- **Suggested Additional / Adjusted Parameters:** __________________________________________

### 4. Baseline & Anomaly Methodology
- **Rating (1–5):** `[   ]`
- Does excluding the latest reading ($x_n$) from the prior running mean ($\mu_{\text{prior}}$) make sense for detecting sudden deviations cleanly?
- How should baselines transition from illustrative percentages (`15%`/`20%`/`5%`) toward asset-specific OEM limits or ISO 10816 / ISO 20816 vibration zones?
- **Comments:** ________________________________________________________________________

### 5. Pre-Analysis Data Quality & Human Audit Validation
- **Rating (1–5):** `[   ]`
- Does the `0–100` reliability score, untrusted gate, spike-vs-ramp check, and two-step human confirmation workflow provide real protection against dirty telemetry exports?
- Is raw vs. user-reviewed dataset separation clear to an engineer?
- **Comments:** ________________________________________________________________________

### 6. Dashboard Usability & Report Clarity
- **Rating (1–5):** `[   ]`
- Are the five views (**Overview**, **Motor Analytics**, **Sensor Trends**, **Dataset**, **Data Audit**) and exported **Fleet/Motor/Audit PDFs** easy for a supervisor or evaluator to interpret?
- **UI / Report Improvements Suggested:** __________________________________________________

### 7. Industrial Applicability & Missing Features
- **Rating (1–5):** `[   ]`
- Which **must-have capabilities** are currently missing before this could serve an actual plant floor (e.g., persistent database, user login, OPC-UA/MQTT ingestion, multi-regime load tagging, calibration UI)?
- **Top 3 Missing Features:**
  1. _________________________________________________________________________________
  2. _________________________________________________________________________________
  3. _________________________________________________________________________________

### 8. Supervised Pilot Appropriateness
- Assuming asset-specific calibration and strictly **read-only human-supervised** usage (no equipment control, no RUL claims), would a small **3–5 motor historical/batch pilot** be appropriate at this stage?
  - ☐ **Yes — ready for a supervised pilot with asset calibration**
  - ☐ **Conditional — address specific gaps noted above first**
  - ☐ **Not yet — keep in academic/lab testing for now**
- **Conditions / Next Milestone Recommended:** _____________________________________________
