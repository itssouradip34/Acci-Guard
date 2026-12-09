# Legal, Privacy, and Governance (India DPDP Act 2023 & Motor Vehicles Act)

> **Status: PENDING LEGAL REVIEW** — This document has **not** received formal legal sign-off from Kolkata Police or West Bengal Transport Department legal counsel. Do not treat this draft as authorisation for live production deployment or personal data processing.

## 1. Purpose Limitation & Human Review
* KRSIP operates strictly as a **pre-screening decision-support system** (`flags and refers`).
* Automated challans, automated e-enforcement, or automated physical immobilization are explicitly prohibited.
* Every alert enforces `requires_human_review = true`.

## 2. Synthetic Data Policy in Development
* **Zero real personal data** (real number plates, driver faces, real registration owner names) may be committed to this repository.
* Synthetic demo plates use fictional formats such as `WB-XX-1234` or clearly marked synthetic sequences (`WB-99-ZZ-...`).

## 3. Data Minimization & Retention
* Media retention is configurable via `KRSIP_MEDIA_RETENTION_DAYS` (default `14` days for unflagged/dismissed passes) and `config/pilot_site.yaml`.
* Only cropped evidence frames relevant to a flagged anomaly are retained for officer review.
* Confirmed enforcement referrals are subject to statutory retention periods configured by the operating authority.

## 4. Authorised Registry Access & Role Masking
* Registry lookups run behind `VehicleRecordsProvider` (`MockVehicleRecordsProvider` in Phase 0/1).
* Production VAHAN / Sarathi integration requires written authorization, mTLS/API credentials, and legal approval (`TODO: confirm with West Bengal Transport Dept / Kolkata Police`).
* Read-only / auditor roles receive masked plates (`WB-XX-****`) and SHA-256 plate hashes.

### 4.1 Plate-Masking Format Decision (ADR-001)
* **Decision:** Standardize masked registration output in `mask_plate()` (`services/common/security.py`) on `<STATE_2>-<SERIES_2>-****` (e.g., `WB-XX-2401` -> `WB-XX-****`, `WB-02-AB-1234` -> `WB-02-****`; shorter malformed inputs -> `<PREFIX_2>-**-****`; unrecognized -> `UNREADABLE`).
* **Rejected Alternative:** Retaining 4 normalized prefix characters before a literal `-XX-` (`f"{norm[:4]}-XX-****"`), which produced duplicated `WBXX-XX-****` on synthetic demo plates and injected spurious `-XX-` segments into standard Indian RTO codes.
* **Rationale:** Keeping only the 2-character state code and 2-character district/series prefix allows regional/corridor audit filtering while redacting unique numeric vehicle identifiers (`****`), matching Section 4 above.

## 5. Audit Logging
* Every `POST /alerts/{event_id}/action`, login attempt, and vehicle record lookup writes a tamper-evident entry (`HMAC-SHA256` signed) to the audit log table.

## 6. Phase 3 Gate (Cabin Monitoring)
* Driver drowsiness, cabin occupancy, and licence verification **must not be built or deployed** until legal counsel documents lawful basis under the **Digital Personal Data Protection Act, 2023** and applicable **Motor Vehicles Act** rules.
