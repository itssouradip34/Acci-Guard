# Kolkata Road Safety Intelligence Platform (KRSIP)

Multimodal heavy-vehicle screening platform designed to detect mechanical, load, and compliance risks **upstream** of high-risk corridors (such as the Vidyasagar Setu / Second Hooghly Bridge approaches) and route explainable referrals to human traffic/RTO officers.

> **Core Principle:** KRSIP *flags and refers*. It never issues automatic fines or performs automated interception. Every alert requires human officer review (`requires_human_review = true`).

## Current Scope: Phase 0 & Phase 1

* **Phase 0 (Foundation):** Typed Pydantic data contracts, synthetic data generator (`WB-XX-1234` format), weighted explainable risk engine, FastAPI backend (`POST /signals`, `GET /alerts`, officer actions, audit logs), evaluation harness, and government-styled React/TypeScript officer dashboard.
* **Phase 1 (Pilot Screening):**
  1. **ANPR + Records Lookup (`services/anpr`):** Uses YOLOv8 (`models/license_plate_yolov8.pt` and `models/best.pt` sourced from [`itssouradip34/ResQ-Guard`](https://github.com/itssouradip34/ResQ-Guard)) + Indian plate regex validation and a mock `VehicleRecordsProvider`. Never fabricates unreadable plates.
  2. **Load Verification (`services/vehicle_health/load`):** Compares measured GVW/axle load against permitted GVW with speed-aware WIM confidence.
  3. **Thermal Brake Screening (`services/vehicle_health/thermal`):** Computes ambient-adjusted brake/hub thermal anomaly scores and left-right axle temperature asymmetry.

> Phase 2 (wheel/tyre vision, body condition, smoke visual flag, acoustic anomaly) and Phase 4 (infrastructure audit) are stubbed cleanly behind module contracts. **Phase 3 (cabin/driver monitoring) is gated and intentionally not built** pending DPDP Act 2023 & Motor Vehicles Act legal sign-off.

## Quickstart (Local Windows / Linux, No Docker Required)

### 1. Backend API & Risk Engine (Python 3.11+)
```powershell
python -m pip install -r requirements.txt
copy .env.example .env
python -m uvicorn services.api.main:app --reload --port 8000
```
API docs: `http://127.0.0.1:8000/docs`

### 2. Officer Dashboard (Node.js 20+)
```powershell
cd dashboard
npm install
npm run dev
```
Dashboard: `http://127.0.0.1:5173`

Default pilot demo logins (local `development` mode only; see `docs/cloud-and-security.md`):
* Traffic Officer: `officer_kol_01` / `KrsipOfficer@2026`
* RTO Inspector: `rto_wb_01` / `KrsipRto@2026`
* Supervisor: `supervisor_hq` / `KrsipSuper@2026`
* Auditor (masked plates): `auditor_01` / `KrsipAudit@2026`

### 3. Run Evaluation Harness & Tests
```powershell
python -m pytest tests/
python -m eval.harness.run_eval
```

## Documentation
* [Technical Spec](PROJECT_SPEC.md) & [PRD](PRD.md)
* [Architecture](docs/architecture.md)
* [Data Contracts](docs/data-contracts.md)
* [Legal & Privacy (DPDP Act 2023)](docs/legal-and-privacy.md)
* [Evaluation Plan](docs/evaluation-plan.md)
* [Cloud Deployment & Security Checklist](docs/cloud-and-security.md)
