# Supervised Pilot Proposal — Workshop Motor Telemetry Evaluation *(Draft Outline)*

> **Safety & Governance Boundary:** This proposed pilot is a **read-only, human-supervised monitoring evaluation** built on an early proof-of-concept platform. It includes **no automated machinery control, no PLC/VFD command outputs, no autonomous maintenance dispatch, and no claim of Remaining Useful Life (RUL) or failure probability prediction**. All maintenance and lock-out/tag-out actions remain strictly under qualified plant personnel.

---

## 1. Pilot Scope & Target Environment

- **Site Scope:** **One manufacturing workshop** (single production line or utility bay) selected by the host plant.
- **Asset Selection:** **3 to 5 non-safety-critical electric induction motors** (e.g., coolant pumps, exhaust blowers, air compressors, or conveyor drives) already fitted with—or periodically logged for—temperature, vibration, and RPM sensors.
- **Data Scope:** Customer-approved **historical CSV exports** first (offline validation), followed optionally by periodic daily/shift batch exports approved by plant IT/OT leads. No direct live network bridge to control PLCs is required.

---

## 2. Phased Pilot Execution Plan *(Timeline Agreed With Customer)*

### Phase A — Readiness, Data Audit & Asset Calibration (Weeks 1–2)
- Collect sample CSV exports from the selected 3–5 motors and verify encoding, delimiters, timestamp interval, and measurement units.
- Configure **asset-specific plausibility bounds, sampling-interval expectations, and channel alert thresholds** aligned with OEM nameplate ratings and plant maintenance bands (replacing the PoC's illustrative `15%`/`20%`/`5%` defaults).
- Confirm telemetry quality baseline (`0–100` score) and resolve sensor naming/export formatting issues cleanly in **Data Audit** without altering original archives.

### Phase B — Supervised Shadow Monitoring & Human Feedback (Weeks 3–6)
- Run periodic telemetry batches through the dashboard during normal shift handovers.
- Supervisors review **Priority Queue tiers**, **Sensor Trends**, **Historical Anomaly Events**, and **Sample PDF Reports** alongside normal scheduled technician rounds.
- Every anomaly flag and priority recommendation is **human-reviewed** and logged by the maintenance team as one of: *Confirmed Issue to Monitor / Mechanical Condition Verified / Operational Load Change / False Alarm / Sensor Fault*.
- Any CSV data correction requires Two-Step Human Confirmation (`Validate & Preview Impact` -> explicit approval) with raw files preserved separately.

### Phase C — Pilot Review & Go/No-Go Assessment (End of Validation Period)
- Compile technician feedback logs, data-quality findings, and exported Audit/Fleet PDFs into a joint review with workshop management.

---

## 3. Customer Responsibilities vs. Engineering Team Responsibilities

| Area | Customer Workshop Provides | Engineering Team Provides |
| :--- | :--- | :--- |
| **Data & Equipment** | Selected motor list, OEM limits/alarm bands, anonymized or approved telemetry CSVs | Setup of calibrated threshold config, local PoC deployment guidance |
| **Operations & Safety** | Technician physical checks, lock-out/tag-out compliance, ground-truth inspection notes | Support reviewing false alarms, data-quality deductions, and CSV export templates |
| **Governance** | Final review of every alert and acceptance criteria sign-off | Non-destructive audit trail workflow, offline-safe reporting, honest capability limits |

---

## 4. Measurable Acceptance Criteria *(To Be Agreed Before Pilot Start)*

Because real-world savings and predictive accuracy cannot be assumed in advance, pilot success is judged strictly on agreed, measurable operational criteria set at kickoff:
1. **Ingestion & Provenance Integrity:** `100%` of valid customer CSV exports load cleanly while keeping original raw files immutable, and `100%` of audit edits record traceable before/after history.
2. **Telemetry Fault Visibility:** System successfully surfaces intentionally broken, missing, or flatlined test channels as **Untrusted** rather than reporting `Normal`.
3. **Inspection Relevance & False-Alarm Threshold:** Agreed ratio of flagged events matching technician-verified operating changes or faults (and tolerable nuisance-alert rate per motor-week agreed beforehand with the supervisor).
4. **Reporting Turnaround & Usability:** Supervisors can load telemetry, inspect motor trends, and generate shift-ready PDF maintenance summaries cleanly within the agreed shift handover window without specialist software support.
5. **Security & Offline Resilience:** Local dashboard runs reliably without mandatory cloud AI connectivity; zero raw plant CSV data is leaked in system logs or forced to external APIs.

---

## 5. Clear Out-of-Scope Boundaries for This Pilot

- **No Machinery Control:** Cannot start, stop, throttle, or interlock motors/VFDs.
- **No Unattended Maintenance Decisions:** Cannot replace scheduled preventive checks, statutory safety inspections, or technician diagnosis.
- **No Uncalibrated Predictive Claims:** Does not provide failure-date forecasts or RUL guarantees without multi-cycle labeled failure data collected later.
