# Product Requirements Document (PRD)

## Kolkata Road Safety Intelligence Platform (KRSIP)

| Field | Value |
|---|---|
| **Version** | 0.1 (Draft) |
| **Date** | 8 December 2026 |
| **Status** | Pilot Phase 0/1 Implementation |
| **Related doc** | `PROJECT_SPEC.md` (technical spec for development) |

---

## 1. Overview

### 1.1 Product Summary
KRSIP is a decision-support platform that screens heavy vehicles at checkpoints upstream of high-risk road segments (bridges, flyovers, highways in the Kolkata region). It combines vehicle records, load, thermal and visual signals into an explainable risk profile, and sends alerts to human officers who decide on inspection or action.

### 1.2 Problem Statement
Heavy-vehicle crashes in the Kolkata/West Bengal region cause multiple fatalities, often involving mechanical failure, overloading or driver impairment. Current checks are largely manual and happen after the fact or by chance.

**Triggering event:** On 5 Dec 2026 on the Second Hooghly Bridge (Vidyasagar Setu), a trailer reportedly lost control (brake failure suspected), crossed the central divider and struck motorcycles and an oil tanker, killing three people. Hours earlier, a container truck had overturned on the same bridge.

### 1.3 Vision
Move from reacting to crashes to preventing them: identify the riskiest vehicles *before* they enter dangerous road segments, with every decision kept in human hands.

---

## 2. Goals and Non-Goals

### 2.1 Goals
1. Detect high-risk heavy vehicles before they reach a protected road segment.
2. Give officers clear, explainable alerts they can act on quickly.
3. Build a measured evidence base (precision, recall, officer feedback) to justify scaling.

### 2.2 Non-Goals
- Automatic fines, automatic vehicle stops or any enforcement without human review.
- General-purpose facial recognition or a standing face database.
- Emergency dispatch and crash response (handled by **ResQRoute**; KRSIP only exposes an outbound event interface).
- Declaring emission-standard violations from smoke colour alone.
- In-cabin monitoring in the pilot (deferred pending legal and deployment clarity).

---

## 3. Users and Stakeholders

| User / Stakeholder | Needs |
|---|---|
| **Traffic police officer (primary)** | Prioritised alert queue, evidence, quick confirm/dismiss, clear reasons for each alert |
| **Transport/RTO inspector** | Referral details, vehicle record, what to check (brakes, tyres, load) |
| **Command-centre supervisor** | Map view, alert volume, site status |
| **Road safety experts / researchers** | Exportable evaluation data, audit trail |
| **Fleet operators / drivers (affected)** | Fair process, accurate records, ability to contest wrong flags |
| **Data/privacy authority and legal counsel** | Lawful basis, retention limits, audit logs |

---

## 4. Functional & Non-Functional Summary

* **Phase 0 & Phase 1 (P0):** ANPR + records lookup (`VehicleRecordsProvider` mock), load verification against permitted GVW, thermal brake anomaly detection (ambient + left/right axle delta), weighted explainable risk engine, FastAPI service, government-styled officer dashboard, evaluation harness.
* **NFR-1 (Human oversight):** `requires_human_review` is always `true` in Phase 1; no automated enforcement.
* **NFR-3 & NFR-4 (Privacy & Security):** No real PII in repo, configurable retention TTL, RBAC + JWT auth, tamper-evident audit logging, encrypted transport/storage in production.
* **NFR-10 (Evaluation):** Every module has an evaluation report in `eval/reports/`.
