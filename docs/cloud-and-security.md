# Cloud Deployment & Security Architecture

## 1. Recommended Cloud Target (India Data Residency)
For a Kolkata Police / West Bengal Government pilot, **Google Cloud Platform (`asia-south1` Mumbai or `asia-south2` Delhi)** is recommended (MeitY-empanelled regions; AWS `ap-south-1` Mumbai is an equivalent alternative):

| Layer | Local / Dev (Current) | GCP Production (`asia-south1`) |
|---|---|---|
| API & Risk Engine | FastAPI (`uvicorn`) | **Cloud Run** (private VPC, behind **Cloud Armor WAF** + **IAP**) |
| Edge CV / ANPR / Thermal | Local `models/` (`license_plate_yolov8.pt`) | On-site **Edge IPC / Jetson** publishing signed JSON signals |
| Database | SQLite (`krsip_local.db`) | **Cloud SQL (PostgreSQL 16)**, Private IP, CMEK encrypted |
| Event Bus | In-process `MemoryEventBus` | **Cloud Pub/Sub** or **Memorystore (Redis Streams)** |
| Media Evidence | Local `./data/evidence/` | **Cloud Storage (`asia-south1`)** with 14-day Lifecycle TTL |
| Secrets & Keys | `.env` (gitignored) | **Google Cloud Secret Manager** + IAM Workload Identity |

## 2. Security Controls Implemented in Code
1. **JWT + RBAC Enforcement:** Every dashboard and alert endpoint requires a signed Bearer JWT (`PyJWT`) with strict role checks (`traffic_officer`, `rto_inspector`, `supervisor`, `auditor`). No unverified `X-User-Role` headers are trusted.
2. **Edge Sensor Ingestion Auth:** `POST /signals` requires `X-Sensor-Key` (and mTLS at ingress in production).
3. **Strict CORS & Security Headers:** No wildcard `*` origins; explicit allowlist via `KRSIP_CORS_ORIGINS`, plus `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Cache-Control: no-store` on sensitive endpoints.
4. **Tamper-Evident Audit Logging:** All officer actions and vehicle-record lookups are recorded with HMAC-SHA256 signatures.
5. **Plate Masking for Auditors:** `auditor` role automatically receives masked plates (`WB-XX-****`).
6. **Human Review Lock:** Risk engine enforces `requires_human_review = True`.

## 3. API Keys & Secrets Checklist
| Variable | Required Now (Local)? | Purpose |
|---|---|---|
| `KRSIP_JWT_SECRET` | Yes (auto-dev default) | Signs officer session JWTs |
| `KRSIP_AUDIT_SIGNING_KEY` | Yes (auto-dev default) | HMAC signs audit log records |
| `KRSIP_SENSOR_INGEST_KEY` | Yes (auto-dev default) | Authenticates edge sensor `/signals` posts |
| `VAHAN_API_KEY` / `VAHAN_CLIENT_CERT_PATH` | No (mocked) | Authorized VAHAN/Sarathi lookup in live pilot |
| `RESQROUTE_WEBHOOK_SECRET` | No (optional) | Signs outbound ResQRoute event notifications |
| `GCP_PROJECT_ID` / ADC | No (cloud deploy only) | GCP Cloud Run / Cloud SQL / GCS deployment |
