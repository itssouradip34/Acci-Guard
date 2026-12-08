# GCP Deployment Notes (asia-south1 / Mumbai)

1. Enable APIs: `run.googleapis.com`, `sqladmin.googleapis.com`, `secretmanager.googleapis.com`, `storage.googleapis.com`, `pubsub.googleapis.com`, `compute.googleapis.com` (Cloud Armor).
2. Store all secrets (`krsip-jwt-secret`, `krsip-audit-key`, `krsip-sensor-key`, `krsip-database-url`) in **Cloud Secret Manager**; never pass plaintext secrets in CI/CD or Git.
3. Configure **Cloud Storage** lifecycle rule to auto-delete unflagged evidence media after `14` days (`KRSIP_MEDIA_RETENTION_DAYS`).
4. Place Cloud Run behind an External Application Load Balancer with **Cloud Armor WAF** and **Identity-Aware Proxy (IAP)** for officer access.
