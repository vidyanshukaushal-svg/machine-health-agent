# Student Developer & Project Introduction

*(Editable template — replace bracketed `[placeholders]` with your personal academic details before sharing.)*

---

## 1. About the Developer

I am **`[Your Name]`**, a **`[3rd / Final]`**-year **B.Tech Mechanical Engineering** student at **`[Your College / University Name]`** (`[City, State]`), with academic interests at the intersection of **rotating machinery condition monitoring, thermal-mechanical diagnostics, Python data analysis, and reliable applied AI software**.

---

## 2. Why I Developed This Project

During my mechanical engineering studies, I noticed a disconnect between how condition monitoring is discussed conceptually and how many quick software demos handle real industrial sensor spreadsheets:
- Electric motor health relies on physical signals such as **temperature**, **vibration**, and **rotational speed (RPM)**—yet raw plant CSV exports often arrive with missing entries, text error codes, duplicate rows, or frozen channels that can distort threshold checks or mislead naive AI tools.
- Conversely, pure AI chatbots fed raw numbers can produce plausible-sounding explanations without mathematical reproducibility or audit traceability.

I built **Machine Health Intelligence Agent** to explore how **mechanical engineering fundamentals**, **structured Python/Pandas analysis**, and **strictly bounded AI explanation** can work together transparently without sacrificing engineering accountability.

---

## 3. Interdisciplinary Engineering & Software Approach

| Layer | Engineering / Software Discipline Applied |
| :--- | :--- |
| **Mechanical Context** | Tracks motor temperature (`°C`), RMS vibration (`mm/s`), and speed (`RPM`) using prior-baseline exclusion, trend evaluation, and conservative physical inspection hints (airflow/cooling, bearings/alignment/mounting, speed/load). |
| **Data Reliability & Governance** | Scores telemetry quality (`0–100`), flags **Untrusted Telemetry** before conclusions are relied upon, parses messy CSV encodings/delimiters, and enforces a non-destructive **two-step human approval audit** before modifying working data. |
| **Deterministic Software Core** | Computes $O(N)$ historical anomaly timelines, 4-tier fleet priority rankings, Plotly trend charts, and lazy ReportLab PDF handover reports reproducibly offline in Python. |
| **Bounded Optional AI Layer** | Integrates Google Gemini (`gemini-3.5-flash-lite`) strictly on user click to summarize already-computed deterministic findings—protected by prompt sanitization, length/token bounds, session quotas (`10`), cooldowns (`30s`/`60s`), circuit breakers, token telemetry, and rule-based fallback. |

---

## 4. Current Scope *(Early Proof-of-Concept)*

- **Stage:** Early-stage academic portfolio and proof-of-concept demonstration (`98/98` automated tests verified on Python `3.13.17` and `3.15.2`).
- **Scope Boundaries:** Currently demonstrated using **synthetic built-in and simulated workshop telemetry** with **illustrative percentage thresholds**. It does **not** claim industrial validation, failure probability, Remaining Useful Life (RUL) prediction, or autonomous equipment control.
- **Goal of Outreach:** Seeking technical critique from mechanical engineering faculty, startup mentors, and manufacturing practitioners on sensor calibration, industrial workflow fit, and potential design for a supervised, read-only evaluation.

---

**Contact Information *(Fill Before Sending)*:**
- **Name:** `[Your Full Name]`
- **Program / Year:** B.Tech Mechanical Engineering, `[Year / Semester]`
- **Institution:** `[College / University Name]`
- **Email:** `[your.email@institution.edu]`
- **Phone / LinkedIn / GitHub *(Optional)*:** `[Optional Links]`
