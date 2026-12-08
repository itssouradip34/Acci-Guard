# Kolkata Road Safety Intelligence Platform (KRSIP)

> Working spec for development in Antigravity. Read this file fully before generating or changing any code. Treat it as the source of truth. If something here conflicts with a request, ask before proceeding.

---

## 1. Project Summary

KRSIP is a multimodal AI platform that reduces heavy-vehicle road accidents by screening vehicles and drivers **before** they reach high-risk locations (bridges, flyovers, highways) and routing alerts to human officers for verification.

**Motivating incident:** On 5 Dec 2026, a trailer on the Second Hooghly Bridge (Vidyasagar Setu) lost control (brake failure suspected), crossed the central divider, hit multiple motorcycles and an oil tanker. Three people died. A container truck had overturned on the same bridge hours earlier. The platform targets this class of failure: heavy vehicles with defective brakes, overload, or an impaired driver, plus weak median protection.

**Core principle:** The system *flags and refers*. It never automatically penalises or stops a vehicle. Every alert is reviewed by a human officer.

---

## 2. Goals and Non-Goals

### Goals
- Detect risky heavy vehicles at screening points upstream of high-risk road segments.
- Combine independent signals into an explainable risk score per vehicle.
- Give officers a dashboard to review, confirm or dismiss alerts.
- Produce measurable accuracy figures (precision/recall) per module against ground-truth inspections.

### Non-Goals (for now)
- Automatic fines or automatic vehicle interception.
- A general-purpose facial recognition database.
- Emergency dispatch / crash response (separate concept called **ResQRoute**; this project only exposes an event interface to it).
- Claiming emission-standard violations from smoke colour alone.

---

## 3. Phased Roadmap

| Phase | Scope | Exit criteria |
|---|---|---|
| **0. Foundation** | Repo, data schemas, mock data, dashboard skeleton, evaluation harness | Pipeline runs end-to-end on synthetic data |
| **1. Pilot screening** | ANPR + records lookup, overload check, thermal brake screening at one heavy-vehicle approach | Alerts reach dashboard; officer feedback loop works; baseline precision/recall measured |
| **2. Expanded vision/audio** | Wheel and body condition, smoke visual flag, acoustic anomaly, traffic analytics | Each module has a documented accuracy target and eval report |
| **3. Cabin monitoring** | Driver drowsiness, crew presence, licence verification | Legal basis confirmed; in-vehicle deployment path defined |
| **4. Infrastructure** | Median/divider audit data, risk-zone mapping | Joint review with road safety experts (e.g. IIT Kharagpur) |

**Build Phase 0 and Phase 1 first. Do not start Phase 3 work without explicit instruction.**

---

## 4. System Architecture

```
DATA ACQUISITION
  CCTV | ANPR | Thermal cameras | Acoustic sensors | Weigh-in-motion | Cabin cameras | Vehicle records
        |
        v
MODULE LAYER (independent services)
  Vehicle Health AI    Cabin Intelligence AI    Traffic Intelligence AI    Infrastructure AI
        |
        v
RISK ASSESSMENT ENGINE
  Fuses signals + confidence + vehicle baselines + history -> explainable risk profile
        |
        v
ACTION LAYER
  Inspection referrals | Warnings | Officer dashboard | Event hook to ResQRoute
```

### Design rules
1. Each module is an independent service with a typed input/output contract and its own confidence score.
2. Modules never call each other directly. They publish events; the risk engine consumes them.
3. Every risk score must be explainable: list contributing signals, their confidence, and their weights.
4. Missing signals reduce confidence; they must not silently count as "normal".

---

## 5. Modules

### 5.1 Vehicle Health AI (Phase 1 and 2)

| Sub-module | Method | Output | Known limits |
|---|---|---|---|
| **Plate / records (ANPR)** | OCR on plates; query registration data | Vehicle profile: category, age, fitness, PUC, insurance, inspection history | Depends on data access (VAHAN or equivalent); handle damaged/dirty plates |
| **Load verification** | Weigh-in-motion or weighbridge; compare measured vs permitted GVW | Overload flag + margin | WIM accuracy drops at speed; needs calibration |
| **Thermal screening** | IR camera; per-wheel/brake temperature, left-right differences | Thermal anomaly score per wheel | Cannot assess overall health; must account for ambient temp, recent braking, vehicle type |
| **Wheel/tyre vision** | High-res camera; tread, cracks, bulges, missing nuts | Defect list + confidence | Cannot judge internal damage or pressure |
| **Body condition** | Vision model | Damage type: cosmetic vs safety-critical | Needs labelled data |
| **Smoke visual flag** | Vision + optional opacity sensor | "Check required" flag only | Colour alone does not prove emission violation |
| **Acoustic anomaly** | MFCC/spectrogram features; CNN/CRNN/AST | Anomaly score vs vehicle-specific baseline | No universal "normal"; noisy roadside conditions |

### 5.2 Cabin Intelligence AI (Phase 3, do not build yet)

- **Crew presence:** static + video analysis; conditional on vehicle category and applicable rules. Two people in a cabin does not prove one is an authorised helper.
- **Drowsiness:** facial landmarks, Eye Aspect Ratio, head pose, temporal classification. Calibrate per driver; never declare someone asleep from a single frame.
- **Identity/licence:** verify against authorised records only. Face detection is not identity verification. No unrestricted face database.
- **Deployment note:** roadside cameras cannot reliably see driver eyes at speed. This module likely needs in-vehicle devices, which means fleet or regulatory buy-in.

### 5.3 Traffic Intelligence AI (Phase 2)
Speed estimation, wrong-way detection, lane/median conflict detection, risk-zone heat maps.

### 5.4 Infrastructure AI (Phase 4)
Median/barrier condition, road damage, dangerous geometry. Output feeds audits, not real-time alerts.

---

## 6. Risk Assessment Engine

**Inputs:** module events with confidence, vehicle profile, historical records.

**Output (per vehicle pass):**
```json
{
  "event_id": "uuid",
  "timestamp": "ISO-8601",
  "site_id": "string",
  "vehicle": { "plate": "string", "plate_confidence": 0.0, "category": "string" },
  "signals": [
    { "module": "thermal", "finding": "string", "score": 0.0, "confidence": 0.0 }
  ],
  "risk_level": "low | medium | high",
  "risk_score": 0.0,
  "explanation": ["string"],
  "recommended_action": "string",
  "requires_human_review": true,
  "status": "pending | confirmed | dismissed"
}
```

**Phase 1 approach:** transparent weighted rules, not a black-box model. Move to learned fusion only after enough officer-labelled outcomes exist.

---

## 7. Officer Dashboard

- Live alert queue sorted by risk level.
- Alert detail: evidence images/clips, per-signal scores, explanation, vehicle record.
- Actions: **Confirm**, **Dismiss**, **Add note**. Every action is logged with the officer ID.
- Dismissals and confirmations feed back into evaluation data.
- Map view of screening sites and alert density.

---

## 8. Suggested Tech Stack

- **Language:** Python 3.11+ for services and ML; TypeScript for dashboard.
- **API:** FastAPI, Pydantic models for all contracts.
- **Messaging:** In-process typed event bus locally; Redis Streams / GCP Pub/Sub adapters for server deployment.
- **Storage:** SQLite locally (PostgreSQL-compatible via SQLAlchemy); object storage for media.
- **ML:** PyTorch; OpenCV; Ultralytics YOLOv8 (`license_plate_yolov8.pt`, `best.pt` sourced from `ResQ-Guard`); EasyOCR with Indian plate regex validator.
- **Dashboard:** React + TypeScript + Vite + Leaflet map.
- **Infra:** Docker Compose + GCP (`asia-south1`) Cloud Run / Cloud SQL templates; config via environment variables.
- **Testing:** pytest; fixture-based synthetic data.

---

## 9. Repository Layout

```
ACCI-GUARD/
  README.md
  PROJECT_SPEC.md
  PRD.md
  config/
  docs/
  models/
  services/
    common/
    anpr/
    vehicle_health/
      load/
      thermal/
      wheel_vision/
      acoustic/
    risk_engine/
    api/
  dashboard/
  data/
    synthetic/
  eval/
    harness/
    reports/
  infra/
  tests/
```

---

## 10. Data, Privacy and Legal Requirements

- **No real personal data in the repo.** Use synthetic plates and images only. Fictional plate format for demos: `WB-XX-1234`.
- Define retention limits for images, video and audio; make them configurable.
- Cabin/identity features need a documented legal basis (India's DPDP Act 2023, Motor Vehicles Act provisions) before any build.
- Access to vehicle/licence records goes through authorised APIs only. Build against an interface with a mock implementation; real integration is a separate task.
- Log all officer actions and all access to personal data.
- Never auto-enforce. `requires_human_review` must default to `true` and cannot be disabled in Phase 1.

---

## 11. Evaluation Plan

For every module, before it is considered done:
1. Define the target metric (precision, recall, false-alarm rate) and test conditions (day/night, rain, speed range).
2. Build a labelled evaluation set from synthetic data first, then real inspection outcomes when available.
3. Write an eval report in `eval/reports/` with the numbers and known failure cases.
4. Track officer confirm/dismiss rates as a live precision proxy.

A module without an eval report is **not** shippable.

---

## 12. Phase 0 Task List

- [x] Initialise repo with the layout in section 9.
- [x] Define Pydantic schemas for: `VehicleProfile`, `ModuleSignal`, `RiskEvent`, `OfficerAction`.
- [x] Write a synthetic data generator (plates, vehicle profiles, random signals).
- [x] Build the risk engine with weighted rules and explanation output.
- [x] Build a FastAPI service exposing `POST /signals` and `GET /alerts`.
- [x] Build a minimal dashboard: alert list, detail view, confirm/dismiss.
- [x] Build an eval harness that replays synthetic events and reports metrics.
- [x] Add a mock records provider behind an interface (`VehicleRecordsProvider`).
- [x] Write `docs/data-contracts.md` and `docs/legal-and-privacy.md` stubs.

## 13. Phase 1 Task List

- [x] ANPR service wrapper with plate confidence output.
- [x] Overload check: input measured GVW, compare against permitted GVW from records.
- [x] Thermal screening: per-wheel anomaly using left-right difference and ambient-adjusted baseline.
- [x] Wire all three into the risk engine and dashboard.
- [x] Pilot site config file (camera IDs, sensor IDs, thresholds).
- [x] Officer feedback loop stored and included in eval reports.

---

## 14. Coding Conventions

- Type hints everywhere; validate all external input with Pydantic.
- Small, single-purpose functions; each module exposes one clear interface.
- Every module ships with unit tests and at least one synthetic-data integration test.
- No hardcoded thresholds; load from config with documented defaults.
- Make uncertainty explicit: every model output includes a confidence value.
- Do not invent real data sources, API endpoints, or regulations. If something is unknown, mark it `TODO` and list it under Open Questions.
- Prefer simple, transparent solutions first; justify any added complexity.

---

## 15. Open Questions (resolve with the team, do not guess)

1. Which pilot site, and what is the real camera/sensor inventory?
2. Is API access to vehicle and licence registries realistic, and through whom?
3. Who owns the Kolkata Police / transport authority relationship for a pilot?
4. Is weigh-in-motion hardware already installed at any candidate site?
5. What are the legal requirements for helper presence by vehicle category?
6. Which road-safety experts (for example from IIT Kharagpur) will review the infrastructure side?
7. What accuracy targets are acceptable to the operating authority?
8. Who labels ground truth, and how are inspection outcomes shared back?

---

## 16. Source Note

The incident facts in section 1 come from news coverage of 5 Dec 2026 (trailer crash on the Second Hooghly Bridge; three killed). A claim about a 24-hour statewide crash toll and a formal IIT Kharagpur audit team was reported in one Bengali outlet and requires confirmation against primary official sources before formal citation.
