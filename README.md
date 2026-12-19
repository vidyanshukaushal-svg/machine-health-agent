# Machine Health Intelligence Agent

[![Automated Tests](https://github.com/vidyanshukaushal-svg/machine-health-agent/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/vidyanshukaushal-svg/machine-health-agent/actions/workflows/tests.yml)

An engineering-focused **industrial motor telemetry monitoring, data-quality auditing, and maintenance-support demonstration platform** built with Python, Streamlit, Plotly, ReportLab, and optional Google Gemini synthesis.

It analyzes **simulated** electric motor telemetry (`timestamp`, `motor_id`, `temperature`, `vibration`, `rpm`), evaluates sensor reliability (`0–100` quality score and trust gating) before automated classifications are trusted, ranks maintenance triage priorities deterministically, provides a non-destructive two-step CSV review workflow, and generates on-demand PDF and CSV reports under strict human-in-the-loop oversight.

> **Important Scope & Safety Notice:** This project is a **portfolio and early proof-of-concept (PoC) demonstration application**, not a production-certified industrial diagnostic or predictive-maintenance system. All built-in readings (`data/motor_sensor_data.csv`), statistical anomaly thresholds, plausibility bounds, and quality deductions are **illustrative examples**—never calibrated to any specific motor, OEM specification, or ISO standard. The application performs monitoring, statistical deviation analysis, anomaly flagging, and maintenance-support explanations only: it does **not** predict real failure probabilities or remaining useful life (RUL), guarantee fault detection, or control physical machinery.

---

## 1. Project Overview

**Machine Health Intelligence Agent** separates **deterministic engineering analytics** and **pre-analysis telemetry auditing** from **optional AI narrative interpretation**:

- **Deterministic Calculations First:** Sensor deviations, anomaly flags, motor health states (`Normal`, `Warning`, `Critical`, `Insufficient Data`), historical trend indicators, and fleet triage queues are computed purely via reproducible Python and Pandas rules (`src/sensor_analysis.py`, `src/anomaly_detection.py`, `src/motor_health.py`, `src/historical_monitoring.py`, `src/maintenance_priority.py`).
- **Gemini Interprets, Never Replaces:** Google Gemini (`src/gemini_explainer.py`) is strictly optional and runs **only** when the user clicks an explicit Generate/Regenerate button. It translates already-computed deterministic findings into plain-language summaries and falls back cleanly to rule-based explanations (`src/maintenance_explainer.py`) whenever unavailable, throttled, or unconfigured.
- **Unified Active Dataset Architecture:** Engineers can explore the **Built-in Sample Dataset**, an **Uploaded Raw Dataset**, or a **User-Reviewed Dataset** (unlocked only after explicit correction approval) across **Overview**, **Motor Analytics**, **Sensor Trends**, and **Dataset**, while **Data Audit** stays isolated for safe inspection and human-approved corrections.

---

## 2. Industrial Problem Statement

Industrial maintenance teams adopting telemetry dashboards and LLM assistants commonly encounter three practical reliability risks:

1. **Dirty or Unreliable Telemetry:** SCADA/historian exports and manual spreadsheets frequently contain missing values, sensor fault strings (`"ERR"`, `"BAD"`), mixed encodings or delimiters, duplicate timestamps, frozen/flatlined channels, sampling gaps, or physically implausible spikes. Running health rules directly on bad telemetry generates false alarms or dangerously overconfident `"Normal"` verdicts.
2. **Black-Box AI Distrust:** Purely generative AI outputs can invent measurements, imply confirmed mechanical failures from noisy readings, or obscure why one motor was prioritized over another.
3. **Silent Data Alteration:** Automated scripts that overwrite raw files, delete bad rows silently, or auto-impute sensor values destroy audit traceability and can hide real sensor failures or equipment faults.

---

## 3. Project Objectives

1. **Separate Telemetry Quality from Machine Health:** Score dataset reliability (`0–100`) and gate downstream health classifications, priority rankings, AI prompts, and PDF reports with explicit **Untrusted Telemetry** warnings when quality is `Poor` or `Insufficient Data`.
2. **Keep Core Analytics Transparent & Deterministic:** Ensure every KPI, anomaly flag, trend, priority rank, and fallback narrative is reproducible without external AI APIs.
3. **Preserve Raw Evidence Under Human Control:** Keep uploaded CSV data (`raw_df`) and the built-in dataset unmodified, requiring two-step impact preview and explicit human confirmation before creating a `User-Reviewed Dataset`.
4. **Harden Optional Gemini Usage:** Protect optional LLM synthesis with prompt sanitization, top-25 fleet bounding, output token caps, session quotas, cooldowns, circuit breakers, token telemetry, and bounded caches.
5. **Maintain Honest Engineering Scope:** Provide audit-ready PDF/CSV artifacts and clear safeguards while documenting current boundaries for supervised pilot vs. production scaling.

---

## 4. Key Features

- **Per-Motor Monitoring & Statistics (`src/data_loader.py`, `src/motor_statistics.py`):** Loads CSVs or in-memory DataFrames with safe numeric/timestamp coercion, ignoring blank motor IDs and reporting `N/A` cleanly when channels have no valid readings.
- **Deviation & Anomaly Detection (`src/sensor_analysis.py`, `src/anomaly_detection.py`, `src/motor_analysis.py`, `src/motor_health.py`):** Excludes the latest reading when computing prior baselines and flags illustrative channel deviations (`temperature` `15%`, `vibration` `20%`, `rpm` `5%`).
- **$O(N)$ Historical Monitoring & Event Timeline (`src/historical_monitoring.py`):** Reconstructs chronological anomaly events using incremental running sums (`_scan_incremental_history`) and classifies channel trends (`Worsening`, `Improving`, `Stable`, `Insufficient Data`).
- **Deterministic Fleet Priority Queue (`src/maintenance_priority.py`):** Ranks assets into `High Priority`, `Medium Priority`, `Routine Monitoring`, and `Insufficient Data` with conflict-preserving evidence and trust flags.
- **Pre-Analysis Data Quality Engine (`src/data_quality.py`):** Detects missing/invalid cells, exact duplicates, conflicting duplicate timestamps, plausibility violations, isolated transient spikes vs. sustained ramps, suspected flatlines, and timestamp gaps/reference-time staleness.
- **Resilient CSV Ingestion & Two-Step Data Audit (`src/data_audit.py`):** Supports `UTF-8` with BOM, `UTF-8`, `CP1252`, and `Latin-1` fallback decoding; `,`, `;`, and `\t` delimiters; header alias normalization preserving `original_raw_df`; step-1 impact validation (`Valid`, `Warning`, `Invalid`); warning confirmation gates; separate `audit_trail` and `decision_log`; and formula-safe CSV downloads.
- **Unified Active Dataset Selector (`dashboard.py`):** Shared sidebar `Active Analytics Dataset` selector with content-/provenance-keyed caching (`resolve_active_dataset_bundle`), stale motor reset on switch, and explicit provenance banners.
- **Guarded On-Demand Gemini Synthesis (`src/gemini_explainer.py`):** Prompt sanitization/bounding, session quotas (`10`), success/429 cooldowns (`30s`/`60s`), `429` & `401/403` circuit breakers, `usage_metadata` token accounting, bounded LRU caches, and session-scoped `GeminiClientManager` reuse.
- **Lazy In-Memory PDF Reports (`src/report_generator.py`):** Generates single-motor, fleet, and data-audit PDFs via ReportLab strictly when Download is clicked (`st.download_button(data=callable)`).
- **Rerun-Safe Logging & Section Error Boundaries (`src/logging_config.py`, `dashboard.py`):** Redacts API secrets/tokens/raw CSV strings from stderr logs and isolates UI/analytics errors without emitting misleading `"Normal"`/`"Healthy"` claims.

---

## 5. Five Dashboard Pages (`dashboard.py`)

A shared sidebar selector (**`Active Analytics Dataset`**) feeds **Overview**, **Motor Analytics**, **Sensor Trends**, and **Dataset** (`Built-in Sample Dataset` by default; `Uploaded Raw Dataset` after valid upload; `User-Reviewed Dataset` only after explicit approval—never auto-selected):

| Page | Purpose & Capabilities |
| :--- | :--- |
| **Overview** | Displays provenance banner, fleet KPIs (`Total Motors`, `Total Sensor Readings`, `Critical Motors`, `Warning Motors`), per-motor Health & Data Quality cards, **Data Quality & Sensor Reliability** summary table, deterministic **Maintenance Priority Queue**, and **Fleet Maintenance Intelligence Report** (deterministic baseline, optional on-demand Gemini fleet summary, quota/cooldown/telemetry panel, and lazy Fleet PDF download). |
| **Motor Analytics** | Single-motor drill-down (`analytics_motor` selector): **Data Quality & Sensor Reliability Check** (0–100 score, trust badge, expandable deductions), deterministic Health Card & min/avg/max KPIs, **AI Maintenance Insights** (rule-based baseline, optional dataset-scoped cached Gemini explanation, quota/cooldown/telemetry display), lazy Motor PDF export, **Historical Monitoring & Anomaly Timeline**, and filtered reading history. |
| **Sensor Trends** | DataFrame-native Plotly time-series charts (`create_motor_charts_from_df`) for Temperature (°C), Vibration (mm/s), and RPM across `"Compare All Motors"` or `"Filter to One Motor"` (`trend_motor`), handling all-NaN channels and empty states cleanly. |
| **Dataset** | Shows active dataset provenance badge, source name, record count, unique motor count, latest valid timestamp (`N/A` when invalid), pre-analysis fleet quality table, and unmodified `source_df` record table. |
| **Data Audit** | Isolated CSV upload & governance workspace (up to `5 MB` / `50,000` rows): upload decoding/delimiter/header diagnostics, validation-failure PDF export on rejected uploads, Fleet Quality Overview, Raw Data Inspection (1-based CSV row numbers), **Two-Step Correction Validation** (`Validate & Preview Impact` → `Valid`/`Warning`/`Invalid` + contextual neighbors & score delta → `Confirm & Apply` / `Reject` / `Defer` / `Cancel / Revise`), separate **Applied Audit Trail** and **Rejected / Deferred Decisions**, Before/After quality comparison, and lazy Audit PDF / formula-safe CSV exports. |

---

## 6. System Architecture & Data Flow

```mermaid
flowchart TD
    BuiltInCSV["data/motor_sensor_data.csv (Built-in Simulated Telemetry)"] --> Loader["src/data_loader.py & src/data_quality.py"]
    UploadedCSV["User-Uploaded CSV (In-Memory Session Only)"] --> Audit["src/data_audit.py (Encoding/Delimiter/Header Check, 2-Step Preview & Audit Trail)"]
    Audit --> Quality["src/data_quality.py (0-100 Quality Score & Trust Gating)"]
    Audit --> CSVOut["Formula-Safe CSV Exports (Findings & User-Reviewed Copy)"]

    Loader --> Bundle["dashboard.py :: resolve_active_dataset_bundle()"]
    Audit --> Bundle
    Quality --> Bundle

    Bundle --> StatsViz["src/motor_statistics.py & src/motor_visualization.py"]
    Bundle --> Analysis["src/motor_analysis.py (sensor_analysis, anomaly_detection, motor_health)"]
    Analysis --> History["src/historical_monitoring.py (O(N) Incremental Scan)"]
    Analysis --> Priority["src/maintenance_priority.py"]
    History --> Priority

    Analysis --> Baseline["src/maintenance_explainer.py (Deterministic Baseline)"]
    Priority --> Gemini["src/gemini_explainer.py (Prompt Bounds, Quotas, Breakers, Telemetry, Client Reuse)"]
    Baseline --> Gemini

    Priority --> Reports["src/report_generator.py (Lazy ReportLab PDFs)"]
    Gemini --> Reports
    Audit --> Reports

    StatsViz --> UI["dashboard.py (5-Page UI + Error Boundaries + LRU Caches)"]
    Priority --> UI
    Gemini --> UI
    Reports --> UI
    LogCfg["src/logging_config.py (Secret-Scrubbed Stderr Logs)"] --> UI
    LogCfg --> Gemini
```

---

## 7. Technology Stack

Directly matching `requirements.txt` and Python standard library modules:

- **Language:** Python (verified cleanly on `Python 3.13.17` and `Python 3.15.2`)
- **Dashboard Framework:** `streamlit>=1.67.0,<2.0` (configured via `.streamlit/config.toml`)
- **Data Processing:** `pandas>=3.1.0,<4.0` *(installs `numpy` transitively; `numpy` is not directly imported by application code)*
- **Visualization:** `plotly>=7.2.0,<8.0` (`plotly.express`, `plotly.graph_objects`)
- **PDF Generation:** `reportlab>=5.1.0,<6.0` (in-memory `io.BytesIO` documents)
- **Optional LLM SDK:** `google-genai>=3.6.0,<4.0` (`google.genai.Client`)
- **Environment Loader:** `python-dotenv>=1.2.0,<2.0`
- **Logging & Testing:** Python stdlib `logging`, `unittest`, and `streamlit.testing.v1.AppTest`

---

## 8. Project Directory Structure

```text
machine-health-agent/
├── .streamlit/
│   └── config.toml                  # Local server safety cap (maxUploadSize = 6), 127.0.0.1 bind & dark theme
├── dashboard.py                     # Main 5-page Streamlit dashboard, dataset resolver, LRU caches & error boundaries
├── app.py                           # Earlier standalone CLI/learning exercises (preserved intact)
├── gemini_connection_test.py        # Standalone manual CLI check for GEMINI_API_KEY & GEMINI_MODEL connectivity
├── requirements.txt                 # Direct Python package constraints (no direct numpy pin)
├── .env.example                     # Non-sensitive template for optional Gemini & session-guard variables
├── .gitignore                       # Ignores .venv/, venv/, .env, .env.*, and .streamlit/secrets.toml
├── README.md                        # Project documentation
├── data/
│   └── motor_sensor_data.csv        # Simulated 3-motor baseline telemetry (30 readings: Motor_01, Motor_02, Motor_03)
├── src/
│   ├── __init__.py
│   ├── sensor_analysis.py           # Average, range, deviation, and percentage deviation calculations
│   ├── anomaly_detection.py         # Deterministic deviation and percentage anomaly rules
│   ├── motor_health.py              # Overall status classification (Normal/Warning/Critical/Insufficient Data)
│   ├── motor_analysis.py            # analyze_motor() and trust-gated analyze_motor_with_quality()
│   ├── motor_statistics.py          # CSV and DataFrame-native per-motor statistics (calculate_motor_statistics_from_df)
│   ├── motor_visualization.py       # Dynamic multi-motor Plotly chart builders (create_motor_charts_from_df)
│   ├── maintenance_explainer.py     # Deterministic rule-based engineering findings & actions
│   ├── historical_monitoring.py     # O(N) incremental chronological anomaly scanner & trend evaluation
│   ├── maintenance_priority.py      # Deterministic 4-tier priority assessment & fleet ranking (rank_fleet_priorities)
│   ├── data_loader.py               # Strict built-in CSV validation loader (load_sensor_data)
│   ├── data_quality.py              # Plausibility, spike vs. ramp, flatline, gap & 0-100 reliability scoring
│   ├── data_audit.py                # Resilient CSV ingestion, two-step correction validation, trails & CSV exports
│   ├── gemini_explainer.py          # Guarded Gemini prompts, quotas/breakers, telemetry, fallback & GeminiClientManager
│   ├── logging_config.py            # Rerun-safe stderr logging & secret/CSV scrubbing (_SensitiveDataFilter)
│   └── report_generator.py          # Lazy in-memory ReportLab PDF builders (motor, fleet, data audit)
└── tests/
    └── test_motor_health.py         # 98 automated unit, quality, CSV resilience, security, Gemini & AppTest tests
```

---

## 9. Installation & Setup on Windows

From PowerShell on Windows 10/11:

1. **Open the project folder:**
   ```powershell
   cd machine-health-agent
   ```
2. **Create and activate a virtual environment with Python 3.13:**
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If PowerShell blocks local activation scripts, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once.)*
3. **Upgrade `pip` and install dependencies:**
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```
4. *(Optional)* Verify package integrity:
   ```powershell
   python -m pip check
   ```

*(macOS/Linux equivalent: `cd machine-health-agent && python3 -m venv .venv && source .venv/bin/activate && python -m pip install --upgrade pip && python -m pip install -r requirements.txt`.)*

---

## 10. Python Version Guidance

- **Recommended & Verified Environment:** **Python 3.13 (`3.13.17`, 64-bit)**. Clean `.venv` installation, `pip check`, all **98/98** unit + `AppTest` checks, and a headless localhost dashboard smoke test passed on `Python 3.13.17`.
- **Supported Compatibility Range:** **Python 3.12–3.14** per package metadata compatibility audit (`pandas>=3.1.0`, `streamlit>=1.67.0`, `google-genai>=3.6.0`, `reportlab>=5.1.0` / `pillow`). *(Fresh clean-machine installs on `3.12` and `3.14` align with published metadata/classifiers, though only `3.13.17` and `3.15.2` were executed directly here.)*
- **Development Environment:** Application development and full regression testing also ran cleanly on **`Python 3.15.2`**.

---

## 11. Optional Gemini API Configuration (`.env.example`)

Gemini integration is **completely optional**. Without `.env` or `GEMINI_API_KEY`, all dashboard pages, deterministic health rules, priority ranking, Data Audit workflows, and PDF/CSV exports work via deterministic fallbacks (`source = "fallback"`).

1. **Copy `.env.example` to `.env` inside `machine-health-agent/`:**
   ```powershell
   Copy-Item .env.example .env
   ```
2. **Configure `.env` locally (never commit `.env`):**
   ```env
   GEMINI_API_KEY=your_api_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   GEMINI_MAX_CALLS_PER_SESSION=10
   GEMINI_SUCCESS_COOLDOWN_SECONDS=30
   GEMINI_RATE_LIMIT_COOLDOWN_SECONDS=60
   GEMINI_RATE_LIMIT_BREAKER_THRESHOLD=2
   ```
   - `resolve_gemini_model()` resolves explicit override → `GEMINI_MODEL` → `DEFAULT_MODEL` (`"gemini-3.5-flash-lite"`).
   - `get_gemini_guard_config()` validates integer bounds safely (`1–100` max calls, `0–3600` cooldown seconds, `1–10` breaker threshold); malformed or out-of-range values fall back automatically to the defaults shown above.
3. **Optional manual CLI connectivity check (sends 1 short live test prompt):**
   ```powershell
   python gemini_connection_test.py
   ```

---

## 12. Running the Streamlit Dashboard

From inside `machine-health-agent/` with `.venv` active:

```powershell
python -m streamlit run dashboard.py
```

By default, `.streamlit/config.toml` binds strictly to `127.0.0.1` (`http://localhost:8501`), disables usage stats telemetry, applies dark theme colors matching `dashboard.py`, keeps CORS and XSRF protections enabled, and sets `maxUploadSize = 6` MB.

---

## 13. Running the Automated Tests

From inside `machine-health-agent/` with `.venv` active:

```powershell
python -m unittest discover -s tests -v
```

- **Latest Verified Result (`Python 3.13.17`):** **`Ran 98 tests in 32.074s` — `OK`** (`98` passed, `0` failed, `0` errors, `0` skipped, clean `pip check`, 5-page `AppTest` render check, and `127.0.0.1` localhost smoke test).
- All Gemini tests mock `google.genai.Client`; running the automated test suite makes **zero** live Gemini API calls.

---

## 14. CSV Data Format & Upload Limits

Uploaded external telemetry in **Data Audit** (`validate_and_load_uploaded_csv()` in `src/data_audit.py`) supports real-world historian/Excel CSV variations while rejecting malformed inputs cleanly:

- **Required Canonical Columns:** `timestamp`, `motor_id`, `temperature`, `vibration`, `rpm`
- **File & Size Ceilings:** `.csv` extension only, NUL-byte rejection, max **`5 MB`** (`MAX_UPLOAD_BYTES = 5 * 1024 * 1024`), max **`50,000`** rows (`MAX_AUDIT_ROWS`), backed by `server.maxUploadSize = 6` MB in `.streamlit/config.toml`.
- **Safe Encoding Fallback Order:** `utf-8-sig` (UTF-8 with BOM) → `utf-8` → `cp1252` → `latin-1` (explicitly reports warnings when fallback encodings are used; never silently corrupts bytes).
- **Delimiter Auto-Detection:** Bounded inspection across comma (`,`), semicolon (`;`), and tab (`\t`); rejects ambiguous or unsupported delimiters (`|`, `^`, `~`).
- **Header Normalization & Raw Preservation:** Trims whitespace, normalizes casing, and maps common aliases (e.g., `TimeStamp`, `temp`, `Equipment_ID`), rejecting colliding aliases (`"Ambiguous CSV headers"`), while keeping unmodified headers and raw cell strings intact in `original_raw_df` / `raw_df`.

---

## 15. Data Quality, Audit & Human Approval Workflow

1. **Quality Scoring & Trust Gate (`assess_fleet_data_quality()`):** Evaluates completeness, numeric/timestamp validity, exact and conflicting duplicates, plausibility ranges (`[-20, 200] °C`, `[0, 50] mm/s`, `[0, 10000] RPM` demonstration defaults), isolated transient spikes vs. sustained ramps, suspected flatlines, and timestamp gaps/staleness. `Poor` and `Insufficient Data` motors are marked **Untrusted** (`is_analysis_trusted = False`).
2. **Two-Step Correction Validation (`src/data_audit.py`):**
   - **Step 1 (`Validate & Preview Impact`):** Evaluates candidate edits (`validate_correction_candidate()`, `preview_correction_impact()`) against syntax, plausibility bounds, and that motor's chronological neighbors, returning **`Valid`**, **`Warning`**, or **`Invalid`** with score delta preview without mutating data.
   - **Step 2 (Explicit Human Decision):** Blocks `Invalid` candidates, requires an explicit confirmation checkbox for `Warning` candidates, separates `audit_trail` (applied edits) from `decision_log` (`Rejected`/`Deferred`), and keeps `raw_df` immutable.
3. **Strict Provenance & No Auto-Switch:** `User-Reviewed Dataset` unlocks only after at least one explicit approval and is **never** automatically selected; UI banners and PDF reports explicitly state that data cleaning reflects data governance only and does not prove improved physical machine condition.

---

## 16. Gemini Safeguards (`src/gemini_explainer.py`, `dashboard.py`)

| Safeguard | Implemented Behavior & Constants |
| :--- | :--- |
| **Prompt Sanitization & Input Limits** | `sanitize_prompt_text()` and `sanitize_motor_id()` strip C0/C1 control characters (`\r`, `\n`, `\t`), neutralize backticks, collapse whitespace, truncate `motor_id` (`MAX_MOTOR_ID_CHARS = 64`) and text (`MAX_PROMPT_TEXT_CHARS = 240`), and treat uploaded text strictly as untrusted data. Raw CSV reading tables are never appended into prompts. |
| **Top-25 Fleet Prompt & Char/Token Caps** | `build_fleet_summary_prompt()` limits detailed context to top **`25`** ranked motors (`MAX_FLEET_DETAILED_MOTORS = 25`) with explicit total and omitted counts; enforces `MAX_MOTOR_PROMPT_CHARS = 4000`, `MAX_FLEET_PROMPT_CHARS = 12000`, pre-dispatch length rejection, and `GEMINI_MAX_OUTPUT_TOKENS = 400` via `types.GenerateContentConfig`. |
| **Session Request Quotas** | Per-session `gemini_guard_state` enforces `GEMINI_MAX_CALLS_PER_SESSION = 10` on actual dispatched API calls (`requests_used`), consuming **zero** quota on cache hits, navigation, reruns, PDF builds, missing keys, or guard-blocked clicks. |
| **Success & Quota Cooldowns** | Every successful call starts a `30s` session cooldown (`GEMINI_SUCCESS_COOLDOWN_SECONDS = 30`); HTTP `429` / `RESOURCE_EXHAUSTED` starts a `60s` cooldown (`GEMINI_RATE_LIMIT_COOLDOWN_SECONDS = 60`), disabling Generate/Regenerate buttons and blocking dispatch with live remaining-seconds banners. |
| **Circuit Breakers** | Repeated HTTP `429` failures (`GEMINI_RATE_LIMIT_BREAKER_THRESHOLD = 2`) open a session rate-limit circuit breaker; any HTTP `401`/`403` error immediately opens a session authentication circuit breaker without exposing API keys or raw exception strings. |
| **Token Usage Telemetry** | `extract_gemini_usage_metadata()` captures real non-negative `prompt_token_count`, `candidates_token_count`, `total_token_count`, `thoughts_token_count`, and `cached_content_token_count` (never fabricating missing/mock fields), records dispatch latency and `http_status_category`, logs sanitized `gemini_request_telemetry` events, and displays session totals inside **Overview** and **Motor Analytics** (explicitly noting monetary cost is not calculated). |
| **Bounded LRU AI Caches** | `lru_cache_get()` / `lru_cache_set()` bound `ai_explanations` (`MAX_AI_MOTOR_CACHE_ENTRIES = 48`) and `fleet_ai_summaries` (`MAX_AI_FLEET_CACHE_ENTRIES = 12`), protecting `builtin::` entries, pruning non-builtin entries in `_clear_audit_and_analytics_caches()`, pruning obsolete `user_reviewed::audit{k}` keys in `_prune_superseded_reviewed_caches()`, and capping stored `recommended_priorities` at 25 entries (`build_deterministic_fleet_summary`) without truncating the full UI/PDF `priority_queue`. |
| **Gemini Client Reuse & Cleanup** | `GeminiClientManager` (isolated per Streamlit session in `st.session_state["_gemini_client_manager"]` with `threading.Lock`) reuses `genai.Client` across unchanged configs using a double SHA-256 `build_client_config_fingerprint()` (no raw API keys stored), rotates & closes old clients via `_close_client_safely()` on key/config changes, and closes ephemeral one-off clients in `finally:`. |
| **Deterministic Fallback** | Bounded HTTP options (`GEMINI_TIMEOUT_MS = 15000`, `attempts = 2` retries on `[429, 500, 502, 503, 504]`) fall back cleanly to `generate_maintenance_explanation()` and `build_deterministic_fleet_summary()` whenever Gemini fails, times out, or is blocked. |

---

## 17. Performance & Reliability Features

- **$O(N)$ Historical Monitoring:** `_scan_incremental_history()` uses running sums and valid-reading counts to compute per-reading historical baselines in linear time (`O(N)`).
- **Session Analytics & Report Caching:** `resolve_active_dataset_bundle()`, `_motor_detail_cache` (max `32`), `_fleet_report_cache` (max `8`), and `_audit_export_cache` avoid recomputing quality, KPIs, history, priority rankings, and Plotly charts on Streamlit reruns.
- **Lazy PDF Generation:** `build_motor_pdf_download_fn()`, `build_fleet_pdf_download_fn()`, `build_audit_pdf_download_fn()`, and `build_invalid_audit_pdf_download_fn()` defer ReportLab PDF rendering until Download is clicked, caching bytes with `@st.cache_data` (`max_entries = 24` / `12`).
- **Rerun-Safe Logging & Error Boundaries:** `src/logging_config.py` attaches a single `_machine_health_stream_handler` stderr handler across reruns, while `try/except` boundaries across `dashboard.py` isolate section/chart/PDF failures without misreporting errors as `"Normal"` or blocking **Data Audit**.

---

## 18. Security & Privacy Considerations

- **Secret Protection:** `.gitignore` ignores `.env`, `.env.*` (except `.env.example`), `.venv/`, and `.streamlit/secrets.toml`. `_SensitiveDataFilter` redacts configured API keys (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, `OPENAI_API_KEY`), Google-style keys, Bearer tokens, and secret assignments before stderr emission.
- **Zero Raw Telemetry / Prompt Leakage:** Logs record structured operation metadata only—never raw CSV rows, prompts, or API keys. Uploaded strings are scrubbed before prompt interpolation.
- **Formula-Safe Exports:** `escape_csv_formula_cell()` neutralizes leading `=`, `+`, `-`, `@`, `\t`, and `\r` characters (while preserving plain negative floats like `-12.5`) in exported CSVs.
- **Safe Local Defaults:** `.streamlit/config.toml` binds only to `127.0.0.1`, enables CORS and XSRF protection, disables Streamlit usage telemetry, and caps uploads at `6` MB.

---

## 19. Current Limitations

- **Simulated Telemetry & Illustrative Thresholds Only:** Built-in CSV data (`30` rows), percentage deviation rules (`15%`/`20%`/`5%`), plausibility bounds, and quality deductions are demonstration defaults—not validated OEM limits or ISO 10816 / ISO 20816 standards.
- **Not a Predictive Diagnostic or Control System:** Does **not** compute failure probabilities or remaining useful life (RUL), guarantee fault detection, or send commands to industrial machinery. Real industrial use requires asset-specific calibration, labeled failure/operating data, domain validation, and continuous human supervision.
- **Session-Only Memory & Single-User Architecture:** Uploaded CSVs, approved edits, audit logs, AI caches, and Gemini quotas live solely in browser `st.session_state` RAM (no persistent database, no authentication/RBAC, no cross-session global spend limits, and not hardened for multi-tenant SaaS hosting).
- **Monetary Cost Not Calculated:** Displays reported session token counts only; dollar cost estimation is intentionally omitted without verified pricing configuration.
- **UI & PDF Display Capping:** Interactive correction cards display up to the first `40` pending items and inline audit PDFs display up to `120` findings / `100` trail rows for browser/PDF responsiveness (full records remain downloadable in CSV exports).

---

## 20. Future Scope

1. **Asset-Specific Calibration & Standards:** Configurable per-asset/class baselines, OEM alarm bands, and ISO 10816 / ISO 20816 vibration zones validated against labeled plant datasets.
2. **Durable Storage & Multi-User Controls:** Persistent database storage (SQLite/Postgres) for audit trails, asset configs, and cross-session global API quotas/telemetry, plus authentication/RBAC behind a TLS reverse proxy.
3. **Optional Pricing & Telemetry Dashboards:** Config-driven cost estimation using verified Gemini pricing tables alongside historical token usage trends.
4. **Codebase Modularization & CI:** Split `dashboard.py`, `src/data_audit.py`, `src/report_generator.py`, and `tests/test_motor_health.py` into smaller submodules, add CI checks across `Python 3.12–3.14`, and add optional bundled dirty-CSV demo presets in **Data Audit**.

---

## Disclaimer & Human Supervision Requirements

1. **Portfolio / Proof-of-Concept Only:** Provided strictly for educational, demonstration, and early-evaluation review—never as certified industrial diagnostics or safety protection.
2. **Mandatory Human Verification:** Qualified maintenance engineers and technicians must verify physical equipment status, raw measurements, and lock-out/tag-out procedures before acting on any alert, priority tier, PDF export, or Gemini summary.
3. **Data Cleaning ≠ Equipment Repair:** Approving data corrections in **Data Audit** improves dataset cleanliness and traceability only; it never verifies physical sensor repair or healthier machinery.
4. **Untrusted Data Gate:** Motors labeled **Untrusted** (`Poor` or `Insufficient Data` quality) must not be used for operational decisions without inspecting raw telemetry.
