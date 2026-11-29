# Viva Preparation Guide — 20 Expected Professor & Evaluator Questions

*(Tailored for Mechanical Engineering Faculty, Software/AI Mentors, and Project Examiners — strictly grounded in the verified codebase and honest proof-of-concept scope.)*

---

### Q1. Why did you choose this project, and what practical engineering gap does it solve?
**Answer:**  
Industrial maintenance teams increasingly pair simple motor telemetry logs with interactive dashboards and LLMs, yet two real-world risks make naive tools unsafe: (1) dirty sensor exports (`"ERR"`, missing values, flatlines, duplicate timestamps) corrupt fault rules or produce false `"Normal"` statuses, and (2) unconstrained LLMs hallucinate readings, spike API costs, or obscure why an asset was prioritized. This project bridges Mechanical Condition Monitoring and disciplined Python engineering by placing a deterministic `0–100` data-quality gate and reproducible rule engine ahead of optional, guarded AI interpretation—all under human-in-the-loop governance.

---

### Q2. Why did you monitor specifically Temperature, Vibration, and RPM?
**Answer:**  
Those three channels capture complementary physical failure modes in rotating induction motors without requiring invasive disassembly:
- **Temperature (°C)** reflects thermal stress from winding overload, clogged cooling airflow, lubrication breakdown, or ambient cooling loss.
- **Vibration (mm/s RMS)** captures mechanical excitation from bearing wear, shaft misalignment, rotor unbalance, or structural looseness.
- **Rotational Speed (RPM)** reflects kinematic load changes, drive/VFD slip, mechanical drag, or tachometer inconsistencies.  
Watching all three together distinguishes single-channel noise (`Warning`) from correlated multi-channel deterioration (`Critical`, e.g., `Motor_02` rising in both temperature and vibration).

---

### Q3. How does the historical baseline work in your statistical analysis?
**Answer:**  
In `src/sensor_analysis.py` (`calculate_deviation` and `calculate_percentage_deviation`), each motor's readings are cleaned for finite numeric values and sorted chronologically. Given $n \ge 2$ valid readings $[x_1, x_2, \dots, x_n]$, the prior historical baseline is computed solely from the preceding readings $[x_1, \dots, x_{n-1}]$:
$$\mu_{\text{prior}} = \frac{1}{n-1}\sum_{i=1}^{n-1} x_i$$
The latest reading $x_n$ is then compared against $\mu_{\text{prior}}$ rather than a hard-coded global average across different motors.

---

### Q4. Why must the latest reading be excluded when computing the historical baseline?
**Answer:**  
If $x_n$ is included inside the mean calculation, a sudden high spike pulls the mean upward toward itself (self-masking), reducing the measured deviation and potentially letting a real anomaly slip below the percentage threshold—especially in short windows like our 10-reading motor logs. Excluding `readings[:-1]` preserves a clean reference against prior behavior.

---

### Q5. How are absolute deviation and percentage deviation calculated, and what edge cases exist?
**Answer:**  
`calculate_deviation()` computes $x_n - \mu_{\text{prior}}$, preserving direction. `calculate_percentage_deviation()` computes $\text{round}\!\left(\frac{|x_n - \mu_{\text{prior}}|}{|\mu_{\text{prior}}|} \times 100,\; 2\right)$ so upward spikes and downward drops are both evaluated symmetrically. Three edge cases are guarded explicitly:
1. Empty lists or fewer than 2 valid readings return `None` $\rightarrow$ `"Insufficient Data"`.
2. $\mu_{\text{prior}} = 0$ returns `None` $\rightarrow$ `"Zero Baseline"`, preventing division by zero.
3. `NaN`, `Inf`, `bool`, and fault strings are filtered out cleanly before math runs.

---

### Q6. How is an individual sensor anomaly classified, and what thresholds are used?
**Answer:**  
`detect_percentage_anomaly()` flags `"Anomaly Detected"` whenever `pct_dev >= threshold`, and `"Normal Behaviour"` otherwise (after handling `< 2` readings and `Zero Baseline`). In `src/motor_analysis.py`, the illustrative demonstration thresholds are **15%** for Temperature, **20%** for Vibration, and **5%** for RPM. On the built-in synthetic CSV (`data/motor_sensor_data.csv`), `Motor_02`'s latest temperature (`84.6°C` vs `68.08°C` prior average = `24.27%`) and vibration (`5.3` vs `3.23 mm/s` = `63.92%`) exceed these bounds, while `Motor_03`'s latest vibration (`5.5` vs `2.44 mm/s` = `125.0%`) exceeds its `20%` bound.

---

### Q7. How are overall motor health and fleet maintenance priority determined?
**Answer:**  
- **Motor Health (`src/motor_health.py`):** If *any* channel reports `"Insufficient Data"`, `"Zero Baseline"`, or an unknown state, overall health stays `"Insufficient Data"` so missing data never looks healthy. Otherwise, $\ge 2$ anomalies $\rightarrow$ **`Critical`** (`Motor_02`), $1$ anomaly $\rightarrow$ **`Warning`** (`Motor_03`), and $0$ anomalies $\rightarrow$ **`Normal`** (`Motor_01`).
- **Fleet Priority (`src/maintenance_priority.py`):** Ranks assets into **High Priority**, **Medium Priority**, **Insufficient Data**, and **Routine Monitoring** by combining overall health, historical anomaly counts, half-split channel trends, conflicting evidence notices, and telemetry trust flags.

---

### Q8. How did you optimize historical anomaly scanning without breaking calculation accuracy?
**Answer:**  
Naive expanding-prefix evaluation scans `readings[:k]` at each index $k$, taking $O(N^2)$ time—which slows down large CSVs (up to `50,000` rows). In `src/historical_monitoring.py`, `_scan_incremental_history()` maintains left-to-right running sums and valid counts seeded identically to Python's `sum()`, reducing complexity to **$O(N)$ linear time** while reproducing expanding-prefix baselines, rounding, and triggers bit-for-bit (verified by automated tests).

---

### Q9. How do you classify sensor trends, and why is RPM treated differently from Temperature and Vibration?
**Answer:**  
`assess_sensor_trend()` requires at least `4` valid readings (`TREND_MIN_READINGS`) and splits the chronological sequence in half (`earlier` vs. `recent`, `5%` tolerance). For temperature and vibration, higher recent averages indicate increasing thermal or mechanical stress (`Worsening`). For **RPM**, however, motor distress can appear as *either* excessive drop under heavy drag *or* overspeed instability, so the algorithm compares **mean relative deviation magnitude** around `earlier_avg`: both sustained surges and drops flag `Worsening` drift.

---

### Q10. Why combine deterministic Python calculations with Gemini instead of sending raw CSV data directly to Gemini?
**Answer:**  
Sending raw telemetry to an LLM risks arithmetic errors, hallucinated numbers, inconsistent classifications across reruns, and raw data/token bloat. By computing all deviations, anomaly counts, quality scores, and priority tiers deterministically first, Gemini receives only a bounded, sanitized summary of *verified facts* to translate into plain-language engineering notes. Every metric stays 100% reproducible even with the AI turned off.

---

### Q11. What happens when `GEMINI_API_KEY` is missing, rate-limited (`429`), unauthorized (`401`/`403`), or offline?
**Answer:**  
The application never crashes or blocks the dashboard:
- If the key is absent, the API returns `401`/`403` (opens auth circuit breaker), hits `429` twice (opens rate-limit breaker after a `60s` cooldown), times out (`15,000 ms`, max `2` attempts), or exceeds the `10`-call session quota, `src/gemini_explainer.py` automatically falls back (`source = "fallback"`) to `src/maintenance_explainer.py` (`generate_maintenance_explanation()`) and `build_deterministic_fleet_summary()`.
- Charts, KPIs, priority queues, Data Audit, and lazy PDF/CSV exports remain 100% operational offline.

---

### Q12. How do you control Gemini API costs, prompt injection, and rerun abuse in Streamlit?
**Answer:**  
Streamlit reruns scripts on every widget interaction, which would rapidly burn quota if calls weren't guarded. Implemented protections in `src/gemini_explainer.py` and `dashboard.py` include:
1. **Explicit Button Dispatch Only:** Zero Gemini calls on page load, CSV upload, or PDF download.
2. **Prompt Sanitization & Bounding:** Strips C0/C1 control characters and backticks (`sanitize_prompt_text`, `sanitize_motor_id`), caps `motor_id` at `64` chars, caps detailed fleet context at `25` motors, enforces `4,000`/`12,000`-char prompt limits, and caps outputs at `400` tokens.
3. **Session Quotas & Cooldowns:** `10` dispatched calls per session (cache hits consume `0`), `30s` success cooldown, `60s` rate-limit cooldown, and `429`/`401/403` circuit breakers.
4. **Telemetry & LRU Caches:** Captures real `usage_metadata` token counts without inventing dollar costs, caches responses in bounded LRU dicts (`48` motor / `12` fleet), and reuses `genai.Client` per session via double-SHA256 config fingerprinting.

---

### Q13. How does the system handle messy or dirty real-world CSV uploads?
**Answer:**  
`validate_and_load_uploaded_csv()` in `src/data_audit.py` enforces `.csv` extensions, rejects NUL bytes, caps size at `5 MB` and `50,000` rows, decodes safely across `utf-8-sig -> utf-8 -> cp1252 -> latin-1`, detects delimiters across comma, semicolon, and tab (rejecting ambiguous/unsupported delimiters), and maps common header aliases (e.g., `temp_c`, `Equipment_ID`) while keeping the original `raw_df` unmodified.

---

### Q14. How does the Data Quality engine distinguish an isolated sensor spike from a real gradual fault ramp?
**Answer:**  
In `src/data_quality.py`, `Motor_02` climbs monotonically from `56.0°C` to `84.6°C` (`1.8` to `5.3 mm/s`)—that sustained progression must be flagged as a real fault trend, **not** dismissed as a sensor glitch! Therefore, spike detection checks whether a single point jumps sharply relative to **both** its immediate left and right chronological neighbors *and* reverses back toward the neighbor average (`>= 30%` temp + `>= 10°C` delta, `>= 50%` vib + `>= 2 mm/s` delta). As verified on `Motor_02`, steady upward degradation scores `100/100 (Good)` with `0` spike penalties.

---

### Q15. Why is human approval mandatory in Data Audit instead of auto-cleaning bad readings?
**Answer:**  
In industrial engineering, an automated script guessing or overwriting a corrupted sensor cell can destroy legal/forensic failure evidence or mask a broken sensor wire. Our **Two-Step Audit** separates **Step 1 (`Validate & Preview Impact`)**—which tests edits against plausibility bounds and motor neighbors (`Valid`, `Warning`, `Invalid`) without mutating anything—from **Step 2**, where a human must explicitly **Confirm & Apply** (checking an extra acknowledgment box on `Warning` edits) or **Reject / Defer** into a separate `decision_log`. Even after approval, banners state explicitly that cleaning a CSV does *not* verify physical equipment repair.

---

### Q16. How do you prevent a cleaned CSV from accidentally overwriting or hiding raw telemetry?
**Answer:**  
We enforce three strictly separated dataset views via the sidebar `Active Analytics Dataset` selector (`dashboard.py`):
1. **`Built-in Sample Dataset`** (`data/motor_sensor_data.csv` — never altered).
2. **`Uploaded Raw Dataset`** (immutable copy `raw_df`, immediately active after valid upload).
3. **`User-Reviewed Dataset`** (unlocked only after at least one human-approved edit in `audit_trail`, and **never** auto-selected over Raw).
Each view carries explicit provenance badges, content-hash cache signatures, and PDF disclaimers.

---

### Q17. What security safeguards exist for uploaded CSVs, logs, and spreadsheet exports?
**Answer:**  
1. **Formula Injection Defense:** `escape_csv_formula_cell()` in `src/data_audit.py` neutralizes dangerous leading characters (`=`, `+`, `-`, `@`, `\t`, `\r`) before CSV export while preserving valid negative floats like `-12.5`.
2. **Secret & Payload Log Scrubbing:** `_SensitiveDataFilter` in `src/logging_config.py` redacts `GEMINI_API_KEY`, Google key patterns, and Bearer tokens from stderr logs and never logs raw CSV rows or prompts.
3. **Localhost Server Hardening:** `.streamlit/config.toml` binds strictly to `127.0.0.1`, enables XSRF/CORS protections, disables telemetry, and enforces a `6 MB` upload cap.

---

### Q18. What are the main limitations of your current proof-of-concept?
**Answer:**  
1. **Synthetic Data & Illustrative Limits:** The `30`-row CSV, `[−20..200°C, 0..50 mm/s, 0..10k RPM]` bounds, and `15%/20%/5%` deviation percentages are demonstration defaults—not validated against OEM specs or ISO standards.
2. **No Failure Prediction / RUL / Machine Control:** The app performs statistical monitoring and triage support only; it does not predict time-to-failure or issue control signals.
3. **Session-Only Memory:** Uploads, audit logs, LRU caches, and session Gemini quotas live in `st.session_state` RAM (no persistent database, login/RBAC, or cross-user global spend cap).
4. **No Monetary Cost Estimation:** Reports raw token counts rather than dollar prices because no fixed API pricing table is assumed.

---

### Q19. How would you adapt this system to real industrial motors and hardware sensors?
**Answer:**  
1. **Hardware Acquisition:** Replace batch CSV ingestion with an edge DAQ / PLC pipeline (PT100/thermocouples for winding/bearing temperature, MEMS/piezoelectric triaxial accelerometers for RMS velocity vibration, and optical/Hall-effect encoders for RPM) streaming via MQTT or OPC-UA into a time-series store (e.g., TimescaleDB / PostgreSQL).
2. **Domain Calibration:** Replace illustrative global percentages with machine-class baselines parameterized by rated power (kW), mounting stiffness, shaft speed, and **ISO 10816 / ISO 20816** vibration severity zones, plus operating-state filtering (e.g., idle vs. full load).
3. **Persistence & Auth:** Move `audit_trail`, `decision_log`, and API quotas into a durable database behind HTTPS and role-based access control.

---

### Q20. If someone claimed this tool does "predictive maintenance," how would you technically validate such a claim?
**Answer:**  
Right now, I explicitly **do not** claim predictive maintenance—our system performs **reactive/early condition monitoring and triage** based on threshold deviations. To validate an actual predictive claim (failure probability or Remaining Useful Life), an engineering team would need:
1. **Labeled Run-to-Failure / Maintenance History:** Multi-month sensor telemetry linked to verified work orders, teardown reports, and operating regimes (load, ambient temperature).
2. **Chronological Train/Test Splitting:** Strictly time-ordered (not random!) cross-validation across unseen machines/fault cycles to prevent data leakage.
3. **Quantified Engineering Metrics:** Evaluating lead time before failure, false-alarm rate per operating week, precision/recall, and RUL error (RMSE / asymmetric scoring), followed by a supervised shadow-mode plant pilot where technician feedback confirms alerts before any operational reliance.
