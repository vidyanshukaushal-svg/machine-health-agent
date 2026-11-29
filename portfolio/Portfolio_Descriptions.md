# Portfolio Descriptions — Machine Health Intelligence Agent

---

## 1. Resume Project Entry (Concise Bullet Format)

**Machine Health Intelligence Agent** | *Python, Streamlit, Pandas, Plotly, ReportLab, Google GenAI SDK*
- Engineered a **quality-gated electric motor condition-monitoring proof-of-concept** analyzing temperature (°C), vibration (mm/s), and rotational speed (RPM) across 5 interactive Streamlit pages (`15,608` Python LOC, `16` modular backend packages).
- Designed a **0–100 pre-analysis telemetry reliability engine** and **non-destructive two-step CSV audit workflow** supporting resilient decoding (`UTF-8 BOM`/`CP1252`/`Latin-1`, `,`/`;`/`\t`), neighbor-context edit validation, immutable raw provenance separation, and formula-safe CSV exports.
- Implemented **$O(N)$ incremental historical anomaly scanning**, deterministic 4-tier maintenance triage, lazy in-memory ReportLab PDF exports, and **guarded on-demand Google Gemini synthesis** featuring prompt sanitization, session quotas (`10`), cooldowns (`30s`/`60s`), `429`/`401` circuit breakers, token telemetry, and bounded LRU caching.
- Verified reliability and zero-regression behavior with **`98/98` automated `unittest` and Streamlit `AppTest` checks** on Python `3.13.17` (clean install + localhost smoke test) and `3.15.2` with secret-scrubbed stderr logging.

---

## 2. LinkedIn Project Description

**Machine Health Intelligence Agent — Quality-Gated Motor Monitoring & Guarded AI Decision Support (Proof-of-Concept)**

Industrial telemetry dashboards and AI maintenance copilots often fail in practice for two simple reasons: dirty historian exports corrupt threshold rules silently, and unconstrained LLM prompts hallucinate diagnostics or drive unpredictable API usage.

Built as an interdisciplinary **Mechanical Engineering + Python + Applied AI** proof-of-concept, **Machine Health Intelligence Agent** strictly separates **deterministic engineering signal math** and **data quality governance** from **optional generative AI interpretation**:

- **Telemetry Quality Gate First:** Evaluates completeness, numeric/timestamp validity, duplicate/conflicting records, physical plausibility bounds, isolated spikes vs. sustained trends, flatlines, and stale gaps into a `0–100` quality score—flagging untrusted motors explicitly instead of presenting faulty sensors as healthy.
- **Deterministic Signal & Fleet Triage Engine:** Computes prior-baseline deviations (excluding the latest reading to avoid self-masking spikes), $O(N)$ incremental historical anomaly timelines, half-split trend directions (`Worsening`/`Improving`/`Stable`), and a 4-tier fleet priority queue (`High Priority` -> `Routine Monitoring`) with zero cloud dependency.
- **Non-Destructive Two-Step Data Audit:** Supports messy real-world CSV uploads (up to `5 MB` / `50,000` rows) while preserving original raw data (`raw_df`). Requires **Step 1 validation preview** (`Valid`/`Warning`/`Invalid` + motor neighbor context) and **Step 2 human confirmation** before unlocking a separate `User-Reviewed Dataset`, logged across independent `audit_trail` and `decision_log` histories.
- **Production-Hardened Optional Gemini Layer:** Translates already-computed deterministic summaries on explicit button click using `google-genai` under prompt sanitization, top-25 fleet bounding, output token caps (`400`), session quotas (`10`), cooldowns (`30s`/`60s`), HTTP `429`/`401/403` circuit breakers, `usage_metadata` token tracking, session `GeminiClientManager` reuse, bounded LRU caches, and automatic rule-based fallbacks.
- **Verified Engineering Discipline:** Covered by **98 automated unit & Streamlit `AppTest` tests** across Python `3.13.17` and `3.15.2`, lazy in-memory ReportLab PDF generation, formula-injection-safe CSV downloads, and secret-scrubbing stderr logs.

*(Scope Note: Uses synthetic motor telemetry and illustrative demonstration thresholds; not calibrated to OEM specs or ISO vibration standards and does not compute RUL/failure probability.)*

---

## 3. 60-Second Project Pitch

> "Hi, I built the **Machine Health Intelligence Agent**—a Python proof-of-concept showing how mechanical condition monitoring and generative AI can work together without sacrificing engineering trust.
>
> In real plants, sensor CSVs are messy—fault codes, missing values, frozen channels—and chatbots shouldn't guess motor health from dirty numbers. My system puts a **0-to-100 Data Quality Gate** in front of monitoring so bad telemetry is flagged **Untrusted** immediately. Then, reproducible Python and Pandas rules compute prior-baseline deviations across temperature, vibration, and RPM, trace anomalies in linear $O(N)$ time, and rank maintenance priorities offline.
>
> For dirty uploads, an isolated **Data Audit** workspace enforces a two-step preview and human confirmation before creating a reviewed dataset, keeping raw evidence untouched. Optional Google Gemini summaries run only on explicit click, protected by prompt sanitization, session quotas, cooldowns, circuit breakers, token telemetry, and rule-based fallback—verified end-to-end by **98 automated tests** on Python 3.13."

---

## 4. Three Quantified Engineering Achievements

1. **Eliminated Quadratic History Re-Scanning via $O(N)$ Incremental Baseline Architecture (`src/historical_monitoring.py`):**
   Replaced repeated expanding-prefix slice averaging with a single-pass incremental running-sum and valid-count scanner (`_scan_incremental_history`), keeping chronological anomaly timeline generation linear (`O(N)`) for datasets up to `50,000` CSV rows while matching Python `sum()` prefix baselines bit-for-bit across `98` verified test cases.
2. **Engineered Non-Destructive Two-Step CSV Audit & Provenance Isolation (`src/data_audit.py`, `dashboard.py`):**
   Built multi-encoding (`UTF-8 BOM`/`UTF-8`/`CP1252`/`Latin-1`) and multi-delimiter (`,` / `;` / `\t`) ingestion with neighbor-context edit validation (`Valid`/`Warning`/`Invalid`), strict dataset provenance separation (`Built-in` vs. `Uploaded Raw` vs. `User-Reviewed`), lazy ReportLab PDF downloads, and formula-injection-safe CSV exports without mutating source telemetry.
3. **Hardened Optional Gemini AI Integration with Multi-Layer Cost, Safety & Reliability Controls (`src/gemini_explainer.py`, `src/logging_config.py`):**
   Implemented control-character/backtick prompt sanitization, top-25 fleet context bounding, `400`-token output caps, bounded session quotas (`10`), `30s`/`60s` cooldowns, HTTP `429` & `401/403` circuit breakers, real `usage_metadata` token accounting, `48`/`12`-entry LRU caches preserving `builtin::` entries, `GeminiClientManager` lifecycle reuse, and secret-scrubbing stderr log filters—verified by mocked AppTest suites with **0** unintended API dispatches.

---

## 5. Technical Skills Genuinely Demonstrated

- **Mechanical & Condition-Monitoring Engineering:** Rotating machinery fault indicators (winding/bearing thermal rise, RMS vibration severity trends, speed drift), statistical baseline isolation, data-quality trust gating (`Good`/`Fair`/`Poor`/`Insufficient Data`), conservative human-in-the-loop maintenance triage.
- **Python Software Architecture:** Modular package design (`16` source modules, `15,608` LOC), algorithmic optimization ($O(N)$ streaming accumulation), defensive input coercion (`NaN`/`Inf`/`bool`/fault strings), rerun-safe singleton logging (`_SensitiveDataFilter`), lazy resource generation.
- **Data Engineering & Interactive Visualization:** Pandas DataFrames, multi-encoding/delimiter CSV parsing, Plotly multi-trace interactive time-series charts, ReportLab in-memory PDF document engineering (`io.BytesIO`).
- **Applied AI Safety & Production Hardening:** Google GenAI SDK (`google.genai.Client`), prompt injection bounding, session rate/quota state machines, circuit breakers, real SDK token telemetry, bounded LRU cache eviction, graceful deterministic fallback design.
- **Automated Quality Assurance:** `unittest`, `unittest.mock`, Streamlit `AppTest` 5-page end-to-end UI testing (`98/98` tests passing cleanly on Python `3.13.17` and `3.15.2`).
