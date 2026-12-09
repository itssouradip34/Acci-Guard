# KRSIP Milestone 4 — Professor Walkthrough & Demo Script

> **Notice:** All data in this walkthrough uses **synthetic plates (`WB-XX-1234`, `WB-XX-2401`, etc.), stub analyzers (`model_version="stub"`), synthetic imagery, and uncalibrated draft rules (`calibrated: false`)**. Legal compliance documentation remains **PENDING LEGAL REVIEW**.

## 1. Pre-Demo Startup (Local Terminal)

1. Start the FastAPI backend (Terminal 1):
   ```powershell
   $env:KRSIP_PLATE_ENCRYPTION_KEY="MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
   $env:KRSIP_PLATE_ENCRYPTION_KEY_ID="krsip-plate-enc-test-v1"
   $env:KRSIP_PLATE_HMAC_KEY="ZmVkY2JhOTg3NjU0MzIxMGZlZGNiYTk4NzY1NDMyMTA="
   $env:KRSIP_PLATE_HMAC_KEY_ID="krsip-plate-hmac-test-v1"
   python -m uvicorn services.api.main:app --host 127.0.0.1 --port 8000
   ```
2. Start the Officer Dashboard (Terminal 2):
   ```powershell
   cd dashboard
   npm run dev -- --host 127.0.0.1 --port 5173
   ```
3. (Optional CLI Simulation) Inject scripted synthetic 4-site traffic via CLI:
   ```powershell
   python -m tools.simulate_traffic --in-process
   ```
   *(Or click **Run 4-Site Simulator** directly inside the dashboard header.)*

---

## 2. Five-Minute Walkthrough Steps

### Step A — Sign In as Enforcement Officer (`officer_kol_01` / `KrsipOfficer@2026`)
- Show that the login screen and header clearly enforce **human-in-the-loop review** (`requires_human_review = true`) and non-production local pilot mode.
- Point out the top-level transparency badges in the alert detail header:
  - `STUB OUTPUT` (placeholder analyzer output, no real ML models loaded)
  - `SYNTHETIC DATA` (non-real vehicle pass)
  - `UNCALIBRATED RULES (calibrated: false)` (cutoffs not yet fitted to inspected ground truth)

### Step B — Multi-Site Road Context Screening & Explainability (2 min)
- Click **Run 4-Site Simulator** in the navigation bar to populate live synthetic passes across:
  1. `site-nh16-straight` (`straight`: medium ≥ 0.48, high ≥ 0.78)
  2. `site-durgapur-bend` (`normal_bend`: medium ≥ 0.40, high ≥ 0.70)
  3. `site-flyover-sharp` (`sharp_bend`: medium ≥ 0.33, high ≥ 0.62)
  4. `site-vidyasagar-bridge` (`bridge`: medium ≥ 0.30, high ≥ 0.58)
- Select a flagged bridge pass (`UNREADABLE` plate or `WB-XX-2401`):
  - Show **Reason Codes** (`CONTEXT_BRIDGE_RULESET`, `SEVERE_SINGLE_MODULE_ESCALATION`, `MISSING_MODULES_PENALTY`), **Ruleset Version (`krsip-rules-v3.0`)**, and **Applied Thresholds**.
  - Show the explicit **Missing Modules** alert when a sensor is absent (confidence is penalized rather than silently treating missing sensors as `0.0` normal).

### Step C — Evidence Viewer & Retention Expiry (1 min)
- Scroll to **Stored Evidence & Retention Expiry** in the alert detail pane.
- Show the retrieved synthetic ANPR/thermal image streamed from `/api/v1/evidence/{evidence_id}/content`, its `SHA-256` integrity digest, and explicit retention expiration timestamp (`expires_at` + countdown).

### Step D — Review Workflow State Transitions (`flagged → pending_review → confirmed / dismissed`) (1 min)
- Click **Move to Pending Review** on a `flagged` pass.
- Enter an inspection note (e.g., *"Rear axle drum temperature verified with handheld pyrometer"*) and select **Inspection Outcome** (`brake_defect_confirmed`), then click **Confirm Referral** (or **Dismiss Alert**).
- Note that every action updates the **Action History** and **Officer Precision Proxy** KPI.

### Step E — Privacy-Preserving Aggregate Analytics & RBAC Plate Masking (1 min)
- Open the **Aggregate Analytics & Map** tab to inspect:
  - **Passes per Site & Hour** bar chart (built strictly from `site_hourly_counters`, zero plates stored)
  - **Risk Score Distribution** histogram (`0.0–0.2` through `0.8–1.0`)
- Sign out and sign back in as **Auditor (Masked)** (`auditor_01` / `KrsipAudit@2026`):
  - Plates are masked (`WB-XX-****`), review action buttons are disabled, and viewing the queue, details, analytics, and evidence writes HMAC-signed entries visible under **Evaluation & Audit Trail**.
