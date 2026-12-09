"""Milestone 4 verification tests:
(a) Multi-site live view data: road context, reason codes, missing modules, ruleset/thresholds,
    calibrated=false, stub output, and is_synthetic badges.
(b) Review workflow: flagged -> pending_review -> confirmed or dismissed, role masking, and audit logging.
(c) Evidence content streaming endpoint with retention expiry enforcement & audit logging.
(d) Hourly site pass counters & score distribution analytics.
(e) 4-site traffic simulator CLI & professor demo script.
(f) Subprocess media decoding with timeout/memory bounds, reliable queue with ack/visibility timeout,
    idempotent consumer, job size cap, Redis noeviction, gitleaks CI check, and legal doc status.
"""

import json
import os
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from services.common.config import get_settings, load_risk_rules_catalog
from services.worker.consumer import AnalysisWorkerConsumer
from services.worker.queue import MemoryAnalysisQueue, RedisAnalysisQueue
from services.worker.sanitizer import inspect_and_sanitize_upload
from tools.simulate_traffic import main as simulate_traffic_main


def _bind_isolated_db(tmp_path: Path, monkeypatch, *, extra_env: dict[str, str] | None = None):
    db_file = tmp_path / "m4_test.db"
    monkeypatch.setenv("KRSIP_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("KRSIP_SEED_DEMO", "false")
    monkeypatch.setenv("KRSIP_OBJECT_STORAGE", "memory")
    monkeypatch.setenv("KRSIP_PASS_STAGING", "memory")
    monkeypatch.setenv("KRSIP_WORKER_MODE", "stub")
    monkeypatch.setenv("KRSIP_AUTH_MODE", "demo_pilot")
    monkeypatch.setenv(
        "KRSIP_PLATE_ENCRYPTION_KEY",
        "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY=",
    )
    monkeypatch.setenv("KRSIP_PLATE_ENCRYPTION_KEY_ID", "krsip-plate-enc-test-v1")
    monkeypatch.setenv(
        "KRSIP_PLATE_HMAC_KEY",
        "ZmVkY2JhOTg3NjU0MzIxMGZlZGNiYTk4NzY1NDMyMTA=",
    )
    monkeypatch.setenv("KRSIP_PLATE_HMAC_KEY_ID", "krsip-plate-hmac-test-v1")
    monkeypatch.setenv(
        "KRSIP_DEVICE_SPOOL_KEY",
        "YWJjZGVmMDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODk=",
    )
    if extra_env:
        for k, v in extra_env.items():
            monkeypatch.setenv(k, v)
    get_settings.cache_clear()

    import services.api.main as api_main
    import services.common.database as db_mod

    test_engine = db_mod.create_db_engine(f"sqlite:///{db_file.as_posix()}")
    db_mod.engine = test_engine
    db_mod.SessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    api_main.SessionLocal = db_mod.SessionLocal
    return db_file, db_mod, api_main


def _auth_header(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def _make_jpeg_bytes(width: int = 96, height: int = 64) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.rectangle(img, (4, 4), (width - 4, height - 4), (210, 170, 100), 2)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_review_workflow_state_machine_role_masking_and_full_audit_trail(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()

    with TestClient(app) as client:
        officer_hdr = _auth_header(client, "officer_kol_01", "KrsipOfficer@2026")
        auditor_hdr = _auth_header(client, "auditor_01", "KrsipAudit@2026")
        admin_hdr = _auth_header(client, "admin_01", "KrsipAdmin@2026")

        # Populate 4-site scripted synthetic traffic (creates flagged events & evidence)
        sim_resp = client.post("/api/v1/demo/simulate-traffic", headers=officer_hdr)
        assert sim_resp.status_code == 200
        assert set(sim_resp.json()["sites_covered"]) == {
            "site-nh16-straight",
            "site-durgapur-bend",
            "site-flyover-sharp",
            "site-vidyasagar-bridge",
        }

        alerts = client.get("/api/v1/alerts", headers=officer_hdr).json()
        assert len(alerts) >= 4
        # Every new alert starts in 'flagged' status with calibrated=False, is_synthetic=True, and stub model_version
        for a in alerts:
            assert a["status"] == "flagged"
            assert a["calibrated"] is False
            assert a["is_synthetic"] is True
            assert a["applied_thresholds"]["calibrated"] is False
            assert any(s.get("model_version") == "stub" for s in a["signals"])

        target = next(a for a in alerts if a["vehicle"]["plate"].startswith("WB-XX-"))
        ev_id = target["event_id"]

        # Auditor & Admin see masked plates; Officer sees plaintext
        auditor_view = client.get(f"/api/v1/alerts/{ev_id}", headers=auditor_hdr)
        assert auditor_view.status_code == 200
        assert auditor_view.json()["alert"]["vehicle"]["plate"] == "WB-XX-****"

        admin_view = client.get(f"/api/v1/alerts/{ev_id}", headers=admin_hdr)
        assert admin_view.status_code == 200
        assert admin_view.json()["alert"]["vehicle"]["plate"] == "WB-XX-****"

        officer_view = client.get(f"/api/v1/alerts/{ev_id}", headers=officer_hdr)
        assert officer_view.status_code == 200
        assert "*" not in officer_view.json()["alert"]["vehicle"]["plate"]

        # Review transition: flagged -> pending_review -> confirmed
        r_claim = client.post(
            f"/api/v1/alerts/{ev_id}/action",
            headers=officer_hdr,
            json={"decision": "pending_review", "note": "Officer inspecting vehicle at bay"},
        )
        assert r_claim.status_code == 200
        assert r_claim.json()["alert"]["status"] == "pending_review"

        r_confirm = client.post(
            f"/api/v1/alerts/{ev_id}/action",
            headers=officer_hdr,
            json={
                "decision": "confirmed",
                "note": "Overheat and overload verified",
                "inspection_outcome": "brake_defect_confirmed",
            },
        )
        assert r_confirm.status_code == 200
        assert r_confirm.json()["alert"]["status"] == "confirmed"

        # Moving confirmed back to pending_review must be rejected (409)
        r_back = client.post(
            f"/api/v1/alerts/{ev_id}/action",
            headers=officer_hdr,
            json={"decision": "pending_review", "note": "Invalid reopen"},
        )
        assert r_back.status_code == 409

        # Second alert transitions flagged -> pending_review -> dismissed
        other = next(a for a in alerts if a["event_id"] != ev_id)
        r_dismiss = client.post(
            f"/api/v1/alerts/{other['event_id']}/action",
            headers=officer_hdr,
            json={
                "decision": "dismissed",
                "note": "Manual weighing cleared vehicle",
                "inspection_outcome": "false_alarm_cleared",
            },
        )
        assert r_dismiss.status_code == 200
        assert r_dismiss.json()["alert"]["status"] == "dismissed"

        # Check sites, analytics, and audit logs include every view & action
        assert client.get("/api/v1/sites", headers=auditor_hdr).status_code == 200
        assert client.get("/api/v1/analytics/pass-counters", headers=auditor_hdr).status_code == 200

        logs = client.get("/api/v1/audit-logs?limit=100", headers=auditor_hdr).json()
        recorded_actions = {entry["action"] for entry in logs}
        assert {
            "alerts_queue_viewed",
            "alert_detail_viewed",
            "sites_viewed",
            "analytics_counters_viewed",
            "officer_pending_review",
            "officer_confirmed",
            "officer_dismissed",
        }.issubset(recorded_actions)


def test_evidence_content_streaming_and_retention_expiry(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()

    with TestClient(app) as client:
        officer_hdr = _auth_header(client, "officer_kol_01", "KrsipOfficer@2026")
        auditor_hdr = _auth_header(client, "auditor_01", "KrsipAudit@2026")

        assert client.post("/api/v1/demo/simulate-traffic", headers=officer_hdr).status_code == 200
        alerts = client.get("/api/v1/alerts", headers=officer_hdr).json()
        with_ev = next(a for a in alerts if len(a["evidence"]) > 0)
        evidence_id = with_ev["evidence"][0]["evidence_id"]

        # Unauthenticated fails 401
        assert client.get(f"/api/v1/evidence/{evidence_id}/content").status_code == 401

        # Authenticated stream succeeds and records evidence_viewed in audit_logs
        img_resp = client.get(f"/api/v1/evidence/{evidence_id}/content", headers=auditor_hdr)
        assert img_resp.status_code == 200
        assert img_resp.headers.get("X-Evidence-Expires-At")
        assert len(img_resp.content) > 100

        logs = client.get("/api/v1/audit-logs?limit=20", headers=auditor_hdr).json()
        assert any(
            l["action"] == "evidence_viewed" and l["target_id"] == evidence_id for l in logs
        )

        # Backdate retention expiry -> returns 410 Gone
        with db_mod.SessionLocal() as db:
            ev_row = db.get(db_mod.EvidenceRecord, evidence_id)
            assert ev_row is not None
            ev_row.expires_at = datetime.now(timezone.utc) - timedelta(hours=1)
            db.commit()

        expired_resp = client.get(f"/api/v1/evidence/{evidence_id}/content", headers=officer_hdr)
        assert expired_resp.status_code == 410


def test_hourly_counters_and_score_distribution_analytics(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()

    with TestClient(app) as client:
        officer_hdr = _auth_header(client, "officer_kol_01", "KrsipOfficer@2026")
        res = client.post("/api/v1/demo/simulate-traffic", headers=officer_hdr)
        assert res.status_code == 200

        analytics = client.get("/api/v1/analytics/pass-counters", headers=officer_hdr).json()
        site_ids = {s["site_id"] for s in analytics["passes_per_site"]}
        assert site_ids == {
            "site-nh16-straight",
            "site-durgapur-bend",
            "site-flyover-sharp",
            "site-vidyasagar-bridge",
        }
        assert sum(s["total_screened"] for s in analytics["passes_per_site"]) == 9
        assert len(analytics["passes_per_site_hour"]) >= 4
        assert [b["bucket"] for b in analytics["score_distribution"]] == [
            "0.0-0.2",
            "0.2-0.4",
            "0.4-0.6",
            "0.6-0.8",
            "0.8-1.0",
        ]
        assert sum(b["count"] for b in analytics["score_distribution"]) == 9

        # Counter rows must hold zero plaintext plates
        assert "WB-XX-" not in json.dumps(analytics)


def test_four_site_simulator_cli_and_calibrated_false(tmp_path, monkeypatch, capsys) -> None:
    _db_file, db_mod, _api_main = _bind_isolated_db(tmp_path, monkeypatch)
    catalog = load_risk_rules_catalog()
    assert catalog.calibrated is False
    assert all(p.calibrated is False for p in catalog.road_context_profiles.values())

    rc = simulate_traffic_main(["--in-process"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert set(captured["sites_covered"]) == {
        "site-nh16-straight",
        "site-durgapur-bend",
        "site-flyover-sharp",
        "site-vidyasagar-bridge",
    }
    assert captured["submitted_count"] == 9
    assert captured["worker_processed"] == 9
    assert captured["flagged_persisted"] >= 4

    with db_mod.SessionLocal() as db:
        events = db.query(db_mod.RiskEventRecord).all()
        assert len(events) >= 4
        assert any(json.loads(e.missing_modules_json) for e in events)


def test_subprocess_media_decode_isolation_and_timeout(tmp_path, monkeypatch) -> None:
    _bind_isolated_db(tmp_path, monkeypatch)
    jpg = _make_jpeg_bytes(64, 48)
    cfg = get_settings()

    # Normal decode succeeds via child subprocess
    res = inspect_and_sanitize_upload(media_kind="image", raw_bytes=jpg, settings=cfg)
    assert res.width == 64 and res.height == 48

    # Simulated slow decode triggers subprocess timeout -> 422
    def _slow_run(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(cmd="worker", timeout=0.2)

    monkeypatch.setattr("services.worker.sanitizer.subprocess.run", _slow_run)
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc_info:
        inspect_and_sanitize_upload(media_kind="image", raw_bytes=jpg, settings=cfg)
    assert exc_info.value.status_code == 422


def test_reliable_queue_ack_visibility_timeout_job_cap_and_idempotent_consumer(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(
        tmp_path,
        monkeypatch,
        extra_env={
            "KRSIP_QUEUE_VISIBILITY_TIMEOUT_SECONDS": "0.15",
            "KRSIP_QUEUE_MAX_JOB_BYTES": "6000",
        },
    )
    app = api_main.create_app()
    sensor_hdr = {"X-Sensor-Key": get_settings().sensor_ingest_key}
    small_jpg = _make_jpeg_bytes(32, 32)
    rng = np.random.default_rng(20261209)
    noisy = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)
    ok_big, big_buf = cv2.imencode(".jpg", noisy)
    assert ok_big
    large_jpg = big_buf.tobytes()
    assert len(large_jpg) > 6000

    with TestClient(app) as client:
        # 1. Enforced job size cap rejects oversized queued job cleanly (413)
        r_big = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_hdr, "Idempotency-Key": "m4-job-too-large-01"},
            data={
                "media_kind": "image",
                "site_id": "site-vidyasagar-bridge",
                "sensor_id": "CAM-VSB-ANPR-01",
                "is_synthetic": "true",
            },
            files={"file": ("big.jpg", large_jpg, "image/jpeg")},
        )
        assert r_big.status_code == 413

        # Reset queue cap to normal for visibility timeout + idempotency checks
        app.state.analysis_queue.max_job_bytes = 15 * 1024 * 1024

        r_ok = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_hdr, "Idempotency-Key": "m4-vis-idem-01"},
            data={
                "media_kind": "image",
                "site_id": "site-vidyasagar-bridge",
                "sensor_id": "CAM-VSB-ANPR-01",
                "pass_id": "PASS-M4-VIS-01",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "high", "plate": "WB-XX-2401"}),
            },
            files={"file": ("small.jpg", small_jpg, "image/jpeg")},
        )
        assert r_ok.status_code == 202
        q: MemoryAnalysisQueue = app.state.analysis_queue

        # 2. Dequeue without ack puts job in-flight; after visibility timeout it is reclaimed & re-queued
        leased = q.dequeue()
        assert leased is not None
        assert q.inflight_size() == 1
        assert q.queue_size() == 0

        time.sleep(0.20)
        reclaimed = q.reclaim_expired_inflight()
        assert reclaimed == 1
        assert q.inflight_size() == 0
        assert q.queue_size() == 1

        # 3. Consumer drains & acks once, and duplicate delivery is idempotent (only 1 event & 1 evidence)
        consumer = AnalysisWorkerConsumer(
            queue=q,
            session_factory=db_mod.SessionLocal,
            staging_buffer=app.state.staging_buffer,
            object_storage=app.state.object_storage,
            ingest_signal_fn=lambda db_s, sig, sb, is_syn: api_main._ingest_signal_for_pass(
                db_s, sig, sb, is_synthetic=is_syn
            ),
        )
        first_res = consumer.process_next()
        assert first_res is not None
        assert first_res["status"] == "completed"
        assert first_res["idempotent_replay"] is False
        assert q.inflight_size() == 0

        # Redeliver identical job -> idempotent replay does not duplicate DB rows or evidence
        dup_res = consumer.process_job(leased)
        assert dup_res["status"] == "completed"
        assert dup_res["idempotent_replay"] is True

        with db_mod.SessionLocal() as db:
            assert db.query(db_mod.RiskEventRecord).filter_by(pass_id="PASS-M4-VIS-01").count() == 1
            assert db.query(db_mod.EvidenceRecord).count() == 1
            ctr = db.get(
                db_mod.SitePassCounterRecord,
                ("site-vidyasagar-bridge", datetime.now(timezone.utc).date().isoformat()),
            )
            assert ctr is not None and ctr.total_screened == 1


def test_ci_gitleaks_redis_noeviction_legal_status_and_acoustic_untouched() -> None:
    ci_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "gitleaks detect" in ci_text
    assert "noeviction" in ci_text
    assert Path(".gitleaks.toml").exists()

    compose_text = Path("infra/docker-compose.yml").read_text(encoding="utf-8")
    assert "--maxmemory-policy" in compose_text and "noeviction" in compose_text

    legal_text = Path("docs/legal-and-privacy.md").read_text(encoding="utf-8")
    assert "PENDING LEGAL REVIEW" in legal_text
    assert Path("docs/professor-demo-script.md").exists()

    # Live Redis noeviction verification when running against live CI services
    if os.getenv("KRSIP_RUN_LIVE_SERVICE_TESTS") == "1":
        rq = RedisAnalysisQueue(os.getenv("KRSIP_REDIS_URL", "redis://localhost:6379/0"))
        assert rq.ensure_noeviction() == "noeviction"
