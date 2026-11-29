# Live Demonstration Script — Machine Health Intelligence Agent

**Recommended Duration:** 5 to 7 minutes  
**Target Audience:** Mechanical Engineering Faculty, Project Evaluators, Engineering Mentors, Incubator Reviewers  
**Pre-Demo Setup Checklist (Complete Before Presenting):**
1. Open PowerShell inside `machine-health-agent\` with `.venv` active.
2. Start the dashboard locally:
   ```powershell
   python -m streamlit run dashboard.py
   ```
3. Verify the browser opens cleanly at `http://localhost:8501`.
4. Have a small sample dirty CSV ready on hand (optional, if demonstrating upload — never upload files containing secrets) and verify **Built-in Sample Dataset** is active on the **Overview** page before starting.
5. *(Backup Note)* Works 100% offline or without `GEMINI_API_KEY` thanks to deterministic rule-based explanations (`Rule-Based Fallback`).

---

## Segment 1 — Problem Introduction & Project Scope (0:00 – 1:00)

- **On Screen:** Keep the **Overview** page open on `http://localhost:8501`. Point briefly to the sidebar and top header provenance badge (`Simulated Sample Data`).
- **Speaking Notes:**
  > "Good morning/afternoon Professors and evaluators. My project is the **Machine Health Intelligence Agent**, an engineering-focused motor telemetry monitoring and data-governance demonstration built in Python.
  >
  > When plants collect electric motor sensor logs—winding temperature, vibration, and shaft speed—two things often go wrong with generic dashboards or AI chatbots. First, raw CSV files frequently arrive with missing entries, sensor error text like `ERR`, duplicate timestamps, or flatlined channels. Running health checks blindly on corrupted data creates false alarms or dangerously classifies a dead sensor as normal. Second, feeding raw telemetry straight into an LLM can produce hallucinated numbers and uncontrolled API costs.
  >
  > To solve this, our system enforces a strict engineering rule: **check data quality first, run reproducible deterministic math second, keep human engineers in control of any data changes, and treat optional AI strictly as an explainer—never as a calculator.** Everything we see today uses synthetic built-in sample telemetry and illustrative thresholds as an early proof-of-concept."

---

## Segment 2 — Fleet Overview & Deterministic Priority Queue (1:00 – 2:15)

- **On Screen:** Scroll through **Overview**:
  1. Point out the **Active Dataset Provenance Banner** (`motor_sensor_data.csv`, `30` records, `3` motors, `Avg Quality: 100.0/100`).
  2. Point out the 4 Fleet KPIs (`Total Motors: 3`, `Total Sensor Readings: 30`, `Critical Motors: 1`, `Warning Motors: 1`) and the 3 **Motor Health Cards**.
  3. Scroll to **Data Quality & Sensor Reliability** (`Fleet Avg Quality Score: 100.0/100`).
  4. Scroll to **Maintenance Priority Queue** and **Fleet Maintenance Intelligence Report**.
- **Speaking Notes:**
  > "On the Overview page, the system evaluates our simulated three-motor fleet across 30 chronological readings. Right at the top, the **Data Quality & Sensor Reliability** check confirms all 3 motors score `100/100 (Good)` and pass the reliability gate before any status is trusted.
  >
  > Looking at the Motor Health Cards and Priority Queue:
  > - **`Motor_02`** is classified **Critical (Rank #1, High Priority)** because both temperature (`84.6°C`, up `24.27%`) and vibration (`5.3 mm/s`, up `63.92%`) breach our illustrative deviation rules simultaneously across `13` historical anomaly events.
  > - **`Motor_03`** is **Warning (Rank #2, Medium Priority)** due to a sharp vibration jump to `5.5 mm/s` (`125%` above prior baseline).
  > - **`Motor_01`** stays **Normal (Rank #3, Routine Monitoring)** with `0` anomalies.
  >
  > Notice at the bottom, the deterministic fleet summary is already generated offline with zero AI calls. Gemini only runs if an engineer clicks **Generate Fleet AI Summary**, and PDF reports are generated lazily in memory only when Download is clicked."

---

## Segment 3 — Motor Analytics & Historical Baseline Math (2:15 – 3:30)

- **On Screen:** Click **Motor Analytics** in the sidebar. Select **`Motor_02`** in `Select Motor`. Point to:
  1. **Data Quality & Sensor Reliability Check** (`100/100`, `Trusted`).
  2. **Telemetry Envelope Summary** (`Avg Temp 69.73°C`, `Max Temp 84.6°C`, `Avg Vib 3.44 mm/s`, `Max Vib 5.3 mm/s`, `Avg RPM 1443.8`).
  3. **Historical Monitoring & Anomaly Timeline** (`Total Anomalies: 13`, `Worsening` temperature and vibration trends).
- **Speaking Notes:**
  > "Drilling down into `Motor_02` on Motor Analytics, let's see how the baseline calculation works. Whenever we test the latest reading against prior readings, **we exclude the latest reading itself from the historical average**. If we included a high spike inside its own baseline, it would pull the average up and hide the fault.
  >
  > Here, the historical monitoring engine scans the time series in linear **$O(N)$ time** using running sums. It surfaces `5` temperature anomalies and `8` vibration anomalies, and its half-split trend analyzer detects `Worsening` upward drift in temperature (`earlier avg 61.44°C -> recent avg 78.02°C`) and vibration (`2.46 -> 4.42 mm/s`). Even before touching AI, we get concrete physical inspection hints—such as checking ventilation/cooling airflow for temperature and bearings, alignment, or looseness for vibration."

---

## Segment 4 — Sensor Trends & Dataset Provenance (3:30 – 4:15)

- **On Screen:**
  1. Click **Sensor Trends**; toggle between **Compare All Motors** and **Filter to One Motor** (`Motor_03`) to highlight its late `09:20–09:30` vibration jump (`4.6` -> `5.5 mm/s`).
  2. Click **Dataset**; show the 5 metadata metrics, quality summary matrix, and read-only raw telemetry table.
- **Speaking Notes:**
  > "In **Sensor Trends**, interactive Plotly charts compare all motors side-by-side or isolate a single unit. Switching to `Motor_03` makes its sudden late vibration spike immediately clear compared to `Motor_01`'s steady operation.
  >
  > In **Dataset**, engineers can inspect the exact raw records feeding analytics. And notice the sidebar selector **Active Analytics Dataset**—this guarantees strict dataset provenance so engineers always know whether they are inspecting the built-in sample data, an unmodified raw upload, or a human-reviewed working dataset."

---

## Segment 5 — Non-Destructive Data Audit & Two-Step Human Approval (4:15 – 5:35)

- **On Screen:** Click **Data Audit** in the sidebar. *(If you have a small dirty CSV sample prepared, upload it; otherwise walk clearly through the Getting Started / Upload workflow UI on screen.)* Point out:
  - Encoding/delimiter tolerance (`UTF-8 BOM`, `CP1252`, `,` / `;` / `\t`, header aliases, `5 MB` / `50,000`-row caps).
  - Step 1 (**Validate & Preview Impact**) -> neighbor context & `Valid`/`Warning`/`Invalid` classification before any change.
  - Step 2 (**Confirm & Apply** vs. **Reject / Defer**) -> separate **Applied Audit Trail** and **Rejected / Deferred Decisions** + Before/After quality comparison + Formula-Safe CSV & Audit PDF downloads.
- **Speaking Notes:**
  > "**Data Audit** is intentionally isolated from the main analytics views. When an engineer uploads a messy CSV—even with Windows `CP1252` encoding or semicolon delimiters—the backend flags invalid strings, duplicates, implausible values, flatlines, or stale gaps without altering a single original cell.
  >
  > Unlocking a **`User-Reviewed Dataset`** requires a strict **two-step human gate**:
  > 1. **Step 1 (`Validate & Preview Impact`)** tests a proposed replacement against physical plausibility bounds and that motor's chronological neighbors—labeling it `Valid`, `Warning` (suspicious), or blocking `Invalid` entries—without modifying the data yet.
  > 2. **Step 2** requires explicit confirmation—plus an extra confirmation checkbox for suspicious `Warning` edits—or lets the reviewer `Reject` or `Defer` cleanly into a separate `decision_log`.
  >
  > Even then, the dashboard never auto-switches away from raw telemetry, and every report explicitly reminds the user: **cleaning data improves traceability, not the physical health of the motor.**"

---

## Segment 6 — Optional Gemini Explanation, Safeguards & Honest Conclusion (5:35 – 6:30)

- **On Screen:** Return to **Motor Analytics** (`Motor_02`). Click **Generate AI Explanation** *(or point to the deterministic Rule-Based Baseline / Quota & Token Telemetry expander if demonstrating without an API key)*. Expand **Gemini Usage & Token Telemetry**.
- **Speaking Notes:**
  > "Finally, if an engineer wants a concise maintenance brief, clicking **Generate AI Explanation** invokes Google Gemini (`gemini-3.5-flash-lite`) using **only** pre-computed deterministic summaries—never raw CSV tables or unsanitized uploaded strings.
  >
  > To make LLM usage safe and cost-controlled, we built prompt sanitization (`64`-char ID caps, control-character stripping), `400`-token output bounds, a **10-call session quota**, **30-second success and 60-second rate-limit cooldowns**, automatic **429 and 401/403 circuit breakers**, **LRU caching**, and real **`usage_metadata` token telemetry**—without guessing dollar prices. And if Gemini is unconfigured, throttled, or offline, it falls back seamlessly to deterministic rule-based explanations.
  >
  > To wrap up honestly: this is a proof-of-concept validated by **98 automated unit and Streamlit AppTest checks** across Python 3.13.17 and 3.15.2. It uses synthetic baselines and illustrative thresholds—it does not yet compute failure probabilities, Remaining Useful Life, or use live PLC hardware. Future deployment would calibrate against asset OEM limits and ISO 20816 vibration zones backed by persistent database storage. Thank you—I welcome your questions."
