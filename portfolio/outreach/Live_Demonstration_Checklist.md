# Live Demonstration Readiness Checklist

Complete every verification item before presenting to faculty, incubators, or manufacturing supervisors.

---

## 1. Hardware, Environment & Offline Backup
- [ ] **Laptop & Power Supply:** Fully charged laptop + AC charger packed + display adapter (`HDMI` / `USB-C`) tested for projector/TV resolution.
- [ ] **Local Python Environment Verified:** Confirm inside `machine-health-agent\` that the recommended Python `3.13.17` virtual environment (or project `.venv`) activates cleanly and passes `python -m pip check` without touching global packages.
- [ ] **Automated Test Sanity Check *(Run Before Leaving)*:** Confirm `python -m unittest discover -s tests -q` passes `98/98` tests offline (`0` live Gemini calls).
- [ ] **Backup USB / Offline Folder Ready:** Keep a clean local copy of:
  - `portfolio/Machine_Health_Intelligence_Presentation.pptx` *(plus exported PDF backup if projector machine lacks recent fonts)*
  - `portfolio/Machine_Health_Intelligence_Technical_Report.docx`
  - `portfolio/manufacturing_demo/Manufacturing_Demo_Dataset.csv`
  - `portfolio/manufacturing_demo/Sample_Maintenance_Report.pdf`
  - `portfolio/outreach/Project_Feedback_Questionnaire.md` *(printed or shareable copy)*

---

## 2. Dashboard Startup & Pre-Demo Screen Check
- [ ] **Start Local Server (`127.0.0.1:8501`):**
  ```powershell
  cd "D:\Industrial AI LabMachine Health Agent\machine-health-agent"
  .\.venv\Scripts\Activate.ps1
  python -m streamlit run dashboard.py
  ```
- [ ] **Check Browser Rendering:** Open `http://localhost:8501` and click briefly through all five tabs (**Overview**, **Motor Analytics**, **Sensor Trends**, **Dataset**, **Data Audit**) to verify dark theme contrast, Plotly hover tooltips, and sidebar dataset selector.
- [ ] **Verify Original Data Cleanliness:** Confirm **Built-in Sample Dataset** (`data/motor_sensor_data.csv`, `30` rows) loads immediately on Overview (`Motor_02` Critical, `Motor_03` Warning, `Motor_01` Normal, `100/100` Quality).
- [ ] **Demo CSV Ready (Optional Client Scenario):** Have `portfolio/manufacturing_demo/Manufacturing_Demo_Dataset.csv` (`36` rows, fictional morning shift) ready in File Explorer for clean drag-and-drop into **Data Audit** if demonstrating upload -> `Uploaded Raw Dataset`.

---

## 3. Internet-Independent Fallback Readiness
- [ ] **Confirm Offline Resilience:** Verify prior to the meeting that **Overview**, **Motor Analytics** (`Generate AI Explanation` fallback or baseline), **Sensor Trends**, **Dataset**, **Data Audit**, and **Download Fleet/Motor PDF Report** work with Wi-Fi turned off.
- [ ] **API Quota Awareness *(If Live Gemini Is Enabled Locally)*:** Remember session quota defaults (`GEMINI_MAX_CALLS_PER_SESSION=10`, `30s` success cooldown). Do not waste calls clicking repeatedly before the demo; let one clean click demonstrate `Gemini Usage & Token Telemetry` or demonstrate `Rule-Based Fallback` cleanly if offline.
- [ ] **Secret Hygiene:** Never open `.env` on projector screen and never paste API keys into slides, chat, or terminal output.

---

## 4. Presentation & Report Readiness
- [ ] **Personalize Slide 1 & Report Header:** Replace `[Insert Student Name, Roll Number, Department, Faculty Guide, Institution]` in `Machine_Health_Intelligence_Presentation.pptx` and `Machine_Health_Intelligence_Technical_Report.docx`.
- [ ] **PDF Handover Example Open:** Have `Sample_Maintenance_Report.pdf` ready in a PDF viewer in case live download UI questions arise.

---

## 5. Honest Scope & Limitations Talking Points *(Review Before Q&A)*
- [ ] Explicitly state at the start: telemetry is **synthetic**, thresholds (`15%` / `20%` / `5%` and plausibility limits) are **illustrative PoC defaults**, and the app does **not** predict RUL/failure probability or control equipment.
- [ ] Clarify that CSV cleanup in **Data Audit** improves dataset governance only—never proves physical sensor or machine repair.
- [ ] Emphasize that session data lives in browser `st.session_state` RAM (persistent DB + RBAC + OEM/ISO calibration belong to future supervised-pilot phases).

---

## 6. High-Value Questions to Ask Reviewers After the Demo
1. *"Which motor fault mode or operating variable in your lab/plant causes the most false alarms under simple percentage thresholds?"*
2. *"What minimum telemetry export format and sampling rate are realistic from your existing equipment logs?"*
3. *"If we calibrated limits to your motor nameplate/ISO zone specifications, what acceptance metric would tell your team a pilot is genuinely useful?"*
4. *"What is the single missing guardrail or workflow step that would block technician adoption on the shop floor?"*
