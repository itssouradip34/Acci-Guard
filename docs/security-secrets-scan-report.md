# KRSIP Git History Secrets Scan Report

- **Scan Date:** 2026-12-09
- **Repository:** `Acci-Guard` (`main`, HEAD `2710e5e366` + all reachable history)
- **Commits Scanned:** 11 (`git rev-list --all`, `git log --all -p --no-color`)

## 1. Automated Signature Scan Results

| Pattern / Secret Class | Matches Across Full History | Status |
|---|---|---|
| PEM Private Keys (`-----BEGIN ... PRIVATE KEY-----`) | 0 | Clean |
| AWS Access Key ID (`AKIA...`) | 0 | Clean |
| GitHub Personal / OAuth Tokens (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`) | 0 | Clean |
| Google / Gemini API Keys (`AIza...`) | 0 | Clean |
| Slack Tokens (`xox...`) | 0 | Clean |
| Hugging Face Tokens (`hf_...`) | 0 | Clean |
| Stripe Live Keys (`sk_live_...`) | 0 | Clean |
| Hardcoded JWT Literals (`eyJ...`) | 0 | Clean |

## 2. Inventory of Intentional Non-Production Fixtures & Guards

1. **`.env.example` / `.github/workflows/ci.yml` / `tests/conftest.py`:**
   - Contains deterministic ASCII hex/base64 test keys (e.g., `0123456789abcdef0123456789abcdef`, `fedcba9876543210fedcba9876543210`, `abcdef0123456789abcdef0123456789`) used exclusively for ephemeral test encryption/HMAC checks in CI and pytest.
   - Real `.env` is excluded from Git via `.gitignore` and has never been committed.
2. **Pilot Demo Accounts (`services/common/security.py` `_PILOT_USERS`):**
   - Local development pilot accounts (`officer_kol_01`, `rto_wb_01`, `supervisor_hq`, `auditor_01`, `admin_01`) exist solely for local/dev evaluation.
   - Protected by **fail-closed production startup guards** in `AppSettings.validate_startup_security()` and runtime blocks in `authenticate_pilot_user()` (`KRSIP_ENV=production` refuses startup unless `KRSIP_AUTH_MODE=oidc_external` and `KRSIP_ALLOW_DEMO_USERS` is not true, and refuses demo logins even if called directly).
3. **Database & Object Storage Hygiene:**
   - All VAHAN / vehicle registry lookups use `MockVehicleRecordsProvider` (`is_synthetic=True`).
   - All plates persisted at rest in Postgres, Redis staging/queue, and SQLite device spool are encrypted (`AES-256-GCM`) and indexed via keyed `HMAC-SHA256`.

## 3. Conclusion
No real secrets, private keys, cloud credentials, or API tokens were detected in any commit of the repository history.
