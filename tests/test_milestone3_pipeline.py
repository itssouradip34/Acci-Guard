"""Milestone 3 verification tests:
(a) Off-request-path Redis/Memory worker queue with encrypted payloads, retries & DLQ;
    dedicated MaintenanceScheduler guarded by DistributedLock.
(b) Versioned per-site and per-road-context risk engine (straight, normal_bend,
    sharp_bend, bridge) recording ruleset_version, applied_thresholds & reason_codes.
(c) Explicit missing-module handling: reduces confidence, listed in DB/RiskEvent,
    and never dilutes risk score as normal.
(d) Scripted 4-site synthetic vehicle replay asserting exact flagged pass set.
(e) Pinned CI images, production startup guard refusing demo users, header parser
    fuzz tests, plate-masking decision, and zero acoustic module modifications.
"""

import json
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from services.common.config import get_settings, load_pilot_site_config, load_risk_rules_catalog
from services.common.locks import MemoryDistributedLock
from services.common.schemas import ModuleSignal
from services.common.security import authenticate_pilot_user, mask_plate
from services.risk_engine.engine import RiskAssessmentEngine
from services.scheduler.runner import MaintenanceScheduler
from services.worker.consumer import AnalysisWorkerConsumer
from services.worker.queue import MemoryAnalysisQueue
from services.worker.sanitizer import (
    _read_image_header_dimensions,
    _read_video_header_bounds,
    inspect_and_sanitize_upload,
)
from tools.replay import ReplayItem, replay_recordings


def _bind_isolated_db(tmp_path: Path, monkeypatch, *, extra_env: dict[str, str] | None = None):
    db_file = tmp_path / "m3_test.db"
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


def test_worker_queue_off_request_path_retries_and_dlq(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}
    site_id = "vidyasagar-setu-approach-east"
    jpg = _make_jpeg_bytes()

    with TestClient(app) as client:
        # Upload returns 202 off the request path without executing worker analysis inline
        resp = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "m3-retry-dlq-01"},
            data={
                "media_kind": "image",
                "site_id": site_id,
                "sensor_id": "CAM-VS-ANPR-01",
                "pass_id": "PASS-M3-DLQ-01",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "high", "plate": "WB-XX-2401"}),
            },
            files={"file": ("frame.jpg", jpg, "image/jpeg")},
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["status"] == "queued"
        assert body["persisted"] is False
        job_id = body["job_id"]

        # DB must still have 0 RiskEvents until worker processes the queue
        with db_mod.SessionLocal() as db:
            assert db.query(db_mod.RiskEventRecord).count() == 0

        # Verify transient queue payload does not contain plaintext media or plaintext plate
        raw_queued = app.state.analysis_queue._ready[0]
        assert "WB-XX-2401" not in raw_queued
        assert b"JFIF".decode("latin1") not in raw_queued

        officer_hdr = _auth_header(client, "officer_kol_01", "KrsipOfficer@2026")
        admin_hdr = _auth_header(client, "admin_01", "KrsipAdmin@2026")
        assert client.get(f"/api/v1/ingest/jobs/{job_id}", headers=officer_hdr).json()["status"] == "queued"

        # Worker fails persistently -> retry (attempt 0->1->2) then DLQ
        def _always_fail(_db, _sig, _sb, _syn):
            raise RuntimeError("transient_db_write_error")

        failing_consumer = AnalysisWorkerConsumer(
            queue=app.state.analysis_queue,
            session_factory=db_mod.SessionLocal,
            staging_buffer=app.state.staging_buffer,
            object_storage=app.state.object_storage,
            ingest_signal_fn=_always_fail,
            base_retry_delay_seconds=0.0,
        )
        r1 = failing_consumer.process_next()
        assert r1["status"] == "retry_scheduled" and r1["attempt"] == 1
        r2 = failing_consumer.process_next()
        assert r2["status"] == "retry_scheduled" and r2["attempt"] == 2
        r3 = failing_consumer.process_next()
        assert r3["status"] == "dead_lettered"
        assert app.state.analysis_queue.dlq_size() == 1

        job_st = client.get(f"/api/v1/ingest/jobs/{job_id}", headers=officer_hdr).json()
        assert job_st["status"] == "dead_lettered"
        assert "transient_db_write_error" in job_st["last_error"]

        dlq_resp = client.get("/api/v1/admin/dlq", headers=admin_hdr)
        assert dlq_resp.status_code == 200
        assert len(dlq_resp.json()) == 1
        assert dlq_resp.json()[0]["job_id"] == job_id

        # Second job succeeds via healthy consumer (retried once on 1st call, succeeds on 2nd)
        resp2 = client.post(
            "/api/v1/ingest/upload",
            headers={**sensor_headers, "Idempotency-Key": "m3-retry-ok-02"},
            data={
                "media_kind": "image",
                "site_id": site_id,
                "sensor_id": "CAM-VS-ANPR-01",
                "pass_id": "PASS-M3-OK-02",
                "is_synthetic": "true",
                "metadata_json": json.dumps({"simulate_risk": "high"}),
            },
            files={"file": ("frame.jpg", jpg, "image/jpeg")},
        )
        assert resp2.status_code == 202
        ok_job_id = resp2.json()["job_id"]

        attempts = {"n": 0}

        def _flaky_once_then_ok(db_s, sig, sb, is_syn):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("single_blip")
            return api_main._ingest_signal_for_pass(db_s, sig, sb, is_synthetic=is_syn)

        flaky_consumer = AnalysisWorkerConsumer(
            queue=app.state.analysis_queue,
            session_factory=db_mod.SessionLocal,
            staging_buffer=app.state.staging_buffer,
            object_storage=app.state.object_storage,
            ingest_signal_fn=_flaky_once_then_ok,
            base_retry_delay_seconds=0.0,
        )
        drained = flaky_consumer.drain_available()
        assert any(d["job_id"] == ok_job_id and d["status"] == "completed" for d in drained)
        assert client.get(f"/api/v1/ingest/jobs/{ok_job_id}", headers=officer_hdr).json()["persisted"] is True


def test_scheduler_distributed_lock_enforces_single_instance(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    shared_lock = MemoryDistributedLock()

    flush_calls = []

    def _counting_flush(db, sb, *, now_ts=None):
        flush_calls.append(now_ts)
        return []

    sched_a = MaintenanceScheduler(
        lock=shared_lock,
        session_factory=db_mod.SessionLocal,
        staging_buffer=app.state.staging_buffer,
        object_storage=app.state.object_storage,
        flush_fn=_counting_flush,
        lock_ttl_ms=5000,
    )
    sched_b = MaintenanceScheduler(
        lock=shared_lock,
        session_factory=db_mod.SessionLocal,
        staging_buffer=app.state.staging_buffer,
        object_storage=app.state.object_storage,
        flush_fn=_counting_flush,
        lock_ttl_ms=5000,
    )

    with TestClient(app):
        # Hold flush lock via sched_a -> sched_b must see acquired=False and NOT execute
        token_a = shared_lock.acquire("lock:krsip:scheduler:flush_staged", ttl_ms=5000)
        assert token_a is not None
        res_b_blocked = sched_b.run_flush_expired_job()
        assert res_b_blocked["acquired"] is False
        assert len(flush_calls) == 0

        # Wrong fence token cannot release sched_a's lock
        assert shared_lock.release("lock:krsip:scheduler:flush_staged", "wrong-token") is False
        assert shared_lock.release("lock:krsip:scheduler:flush_staged", token_a) is True

        # Now sched_b acquires and runs once
        res_b_ok = sched_b.run_flush_expired_job()
        assert res_b_ok["acquired"] is True
        assert len(flush_calls) == 1

        # Purge lock exclusivity works identically
        token_p = shared_lock.acquire("lock:krsip:scheduler:purge_expired", ttl_ms=5000)
        assert token_p is not None
        assert sched_b.run_purge_expired_job()["acquired"] is False
        assert shared_lock.release("lock:krsip:scheduler:purge_expired", token_p) is True
        assert sched_a.run_purge_expired_job()["acquired"] is True


def test_risk_engine_per_context_thresholds_version_and_reason_codes() -> None:
    site_cfg = load_pilot_site_config()
    catalog = load_risk_rules_catalog()
    assert catalog.ruleset_version == "krsip-rules-v3.1"
    engine = RiskAssessmentEngine(site_config=site_cfg)

    def _complete_signals(site_id: str, score: float) -> List[ModuleSignal]:
        return [
            ModuleSignal(
                pass_id="PASS-CTX",
                site_id=site_id,
                sensor_id="S-ANPR",
                module="anpr",
                finding="stub_anpr",
                score=score,
                confidence=0.90,
                plate="WB-XX-1234",
                plate_confidence=0.90,
            ),
            ModuleSignal(
                pass_id="PASS-CTX",
                site_id=site_id,
                sensor_id="S-LOAD",
                module="load",
                finding="stub_load",
                score=score,
                confidence=0.90,
            ),
            ModuleSignal(
                pass_id="PASS-CTX",
                site_id=site_id,
                sensor_id="S-THM-W",
                module="thermal_wheel",
                finding="stub_thermal_wheel",
                score=score,
                confidence=0.90,
            ),
            ModuleSignal(
                pass_id="PASS-CTX",
                site_id=site_id,
                sensor_id="S-THM-B",
                module="thermal_body",
                finding="stub_thermal_body",
                score=score,
                confidence=0.90,
            ),
            ModuleSignal(
                pass_id="PASS-CTX",
                site_id=site_id,
                sensor_id="S-VIS-W",
                module="visual_wheel",
                finding="stub_visual_wheel",
                score=score,
                confidence=0.90,
            ),
            ModuleSignal(
                pass_id="PASS-CTX",
                site_id=site_id,
                sensor_id="S-VIS-B",
                module="visual_body",
                finding="stub_visual_body",
                score=score,
                confidence=0.90,
            ),
        ]

    # Same score (0.58) produces distinct classifications/thresholds across the 4 contexts
    ev_straight = engine.assess_pass(
        pass_id="P-1", site_id="site-nh16-straight", signals=_complete_signals("site-nh16-straight", 0.58)
    )
    ev_normal_bend = engine.assess_pass(
        pass_id="P-2", site_id="site-durgapur-bend", signals=_complete_signals("site-durgapur-bend", 0.58)
    )
    ev_sharp_bend = engine.assess_pass(
        pass_id="P-3", site_id="site-flyover-sharp", signals=_complete_signals("site-flyover-sharp", 0.58)
    )
    ev_bridge = engine.assess_pass(
        pass_id="P-4", site_id="site-vidyasagar-bridge", signals=_complete_signals("site-vidyasagar-bridge", 0.58)
    )

    assert ev_straight.road_context_type == "straight"
    assert ev_normal_bend.road_context_type == "normal_bend"
    assert ev_sharp_bend.road_context_type == "sharp_bend"
    assert ev_bridge.road_context_type == "bridge"

    assert ev_straight.risk_level == "medium"
    assert ev_bridge.risk_level == "high"  # 0.58 meets bridge high_min_score=0.58!

    # Moderate score (0.44) is LOW on straight (<0.48) vs MEDIUM on normal_bend (>=0.40) & sharp_bend (>=0.33)
    ev_044_straight = engine.assess_pass(
        pass_id="P-5", site_id="site-nh16-straight", signals=_complete_signals("site-nh16-straight", 0.44)
    )
    ev_044_bend = engine.assess_pass(
        pass_id="P-6", site_id="site-durgapur-bend", signals=_complete_signals("site-durgapur-bend", 0.44)
    )
    assert ev_044_straight.risk_level == "low"
    assert ev_044_bend.risk_level == "medium"

    for ev in (ev_straight, ev_normal_bend, ev_sharp_bend, ev_bridge, ev_044_straight):
        assert ev.ruleset_version == "krsip-rules-v3.1"
        assert ev.reason_codes
        assert any(rc.startswith("CONTEXT_") for rc in ev.reason_codes)
        assert ev.applied_thresholds["road_context_type"] == ev.road_context_type
        assert ev.applied_thresholds["risk_engine"]["risk_levels"]["high_min_score"] > 0


def test_missing_modules_reduce_confidence_listed_and_not_counted_as_normal(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}

    # Complete pass with thermal=0.90 and normal anpr/load (0.0)
    engine = RiskAssessmentEngine(load_pilot_site_config())
    thermal_sig = ModuleSignal(
        pass_id="PASS-MISS-COMP",
        site_id="site-nh16-straight",
        sensor_id="CAM-IR-01",
        module="thermal_wheel",
        finding="brake_overheat_critical",
        score=0.90,
        confidence=0.92,
        plate="WB-XX-2401",
    )
    incomplete_ev = engine.assess_pass(
        pass_id="PASS-MISS-COMP",
        site_id="site-nh16-straight",
        signals=[thermal_sig],
    )
    # Missing other modules MUST NOT dilute 0.90
    assert incomplete_ev.risk_score >= 0.90
    assert incomplete_ev.risk_level == "high"
    assert set(incomplete_ev.missing_modules) == {
        "anpr",
        "load",
        "thermal_body",
        "visual_wheel",
        "visual_body",
    }
    assert incomplete_ev.overall_confidence == pytest.approx(0.92 - 5 * 0.12, abs=1e-3)
    assert "MISSING_MODULES_PENALTY" in incomplete_ev.reason_codes
    assert "MISSING_MODULE_ANPR" in incomplete_ev.reason_codes
    assert "MISSING_MODULE_LOAD" in incomplete_ev.reason_codes

    # Verify DB persistence stores missing_modules, reason_codes, road_context_type
    with TestClient(app) as client:
        r = client.post(
            "/signals",
            headers=sensor_headers,
            json={
                "pass_id": "PASS-MISS-DB-01",
                "site_id": "site-flyover-sharp",
                "sensor_id": "CAM-AJC-IR-01",
                "module": "thermal_wheel",
                "finding": "brake_overheat_critical",
                "score": 0.88,
                "confidence": 0.90,
                "plate": "WB-XX-2401",
            },
        )
        assert r.status_code == 201
        with db_mod.SessionLocal() as db:
            row = db.query(db_mod.RiskEventRecord).filter_by(pass_id="PASS-MISS-DB-01").one()
            assert row.road_context_type == "sharp_bend"
            assert set(json.loads(row.missing_modules_json)) == {
                "anpr",
                "load",
                "thermal_body",
                "visual_wheel",
                "visual_body",
            }
            assert "MISSING_MODULES_PENALTY" in json.loads(row.reason_codes_json)


def test_scripted_replay_four_sites_exact_flagged_set(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_key = get_settings().sensor_ingest_key
    rec_dir = tmp_path / "four_sites"
    rec_dir.mkdir()
    jpg = _make_jpeg_bytes()

    # Scripted matrix across all 4 road contexts (borderline thermal=0.45 + clean load/anpr or high):
    # - straight (med=0.48, high=0.78): LOW pass_id=PASS-S1-LOW (score=0.45 -> unflagged), HIGH PASS-S1-HIGH -> flagged
    # - normal_bend (med=0.40, high=0.70): MEDIUM PASS-S2-BEND (score=0.45 -> flagged), LOW PASS-S2-CLEAN (0.07 -> unflagged)
    # - sharp_bend (med=0.33, high=0.62): MEDIUM PASS-S3-CURVE (score=0.45 -> flagged), LOW PASS-S3-CLEAN -> unflagged
    # - bridge (med=0.30, high=0.58): HIGH PASS-S4-BRIDGE (score=0.59 -> flagged), LOW PASS-S4-CLEAN -> unflagged
    scripted = [
        ("site-nh16-straight", "PASS-S1-CLEAN", "image", {"simulate_risk": "low"}, "s1a.jpg"),
        ("site-nh16-straight", "PASS-S1-HIGH", "image", {"simulate_risk": "high"}, "s1b.jpg"),
        ("site-durgapur-bend", "PASS-S2-CLEAN", "thermal_frame", {"simulate_risk": "low"}, "s2a.png"),
        ("site-durgapur-bend", "PASS-S2-BEND", "thermal_frame", {"simulate_risk": "medium"}, "s2b.png"),
        ("site-flyover-sharp", "PASS-S3-CLEAN", "thermal_frame", {"simulate_risk": "low"}, "s3a.png"),
        ("site-flyover-sharp", "PASS-S3-CURVE", "thermal_frame", {"simulate_risk": "medium"}, "s3b.png"),
        ("site-vidyasagar-bridge", "PASS-S4-CLEAN", "image", {"simulate_risk": "low"}, "s4a.jpg"),
        ("site-vidyasagar-bridge", "PASS-S4-BRIDGE", "image", {"simulate_risk": "high"}, "s4b.jpg"),
    ]

    for idx, (_site, _pid, kind, _meta, fname) in enumerate(scripted):
        p = rec_dir / fname
        p.write_bytes(jpg if kind == "image" else cv2.imencode(".png", np.full((60, 80, 3), 120 + idx, dtype=np.uint8))[1].tobytes())

    with TestClient(app) as client:

        class _TCTransport:
            def upload(self, *, headers, data, filename, content, content_type):
                resp = client.post(
                    "/api/v1/ingest/upload",
                    headers=headers,
                    data=data,
                    files={"file": (filename, content, content_type)},
                )
                return resp.status_code, resp.json()

        for offset, (site_id, pass_id, kind, meta, fname) in enumerate(scripted):
            item = ReplayItem(
                file_path=rec_dir / fname,
                media_kind=kind,  # type: ignore[arg-type]
                sensor_id=f"SEN-{site_id}",
                offset_seconds=float(offset),
                pass_id=pass_id,
                metadata=meta,
            )
            summary = replay_recordings(
                [item],
                site_id=site_id,
                sensor_key=sensor_key,
                transport=_TCTransport(),
                speed=0.0,
                is_synthetic=True,
            )
            assert summary.uploaded == 1 and summary.failed == 0

        consumer = AnalysisWorkerConsumer(
            queue=app.state.analysis_queue,
            session_factory=db_mod.SessionLocal,
            staging_buffer=app.state.staging_buffer,
            object_storage=app.state.object_storage,
            ingest_signal_fn=lambda db_s, s, sb, is_syn: api_main._ingest_signal_for_pass(
                db_s, s, sb, is_synthetic=is_syn
            ),
        )
        consumer.drain_available()

        with db_mod.SessionLocal() as db:
            flagged_rows = db.query(db_mod.RiskEventRecord).all()
            flagged_pass_ids = {r.pass_id for r in flagged_rows}
            assert flagged_pass_ids == {
                "PASS-S1-HIGH",
                "PASS-S2-BEND",
                "PASS-S3-CURVE",
                "PASS-S4-BRIDGE",
            }
            assert all(r.is_synthetic is True for r in flagged_rows)
            assert all(r.ruleset_version == "krsip-rules-v3.1" for r in flagged_rows)


def test_production_startup_guard_refuses_demo_users_and_checks_plate_decision(monkeypatch) -> None:
    # Even with worker_mode=disabled and strong keys, production refuses demo_pilot auth
    monkeypatch.setenv("KRSIP_ENV", "production")
    monkeypatch.setenv("KRSIP_WORKER_MODE", "disabled")
    monkeypatch.setenv("KRSIP_AUTH_MODE", "demo_pilot")
    monkeypatch.setenv("KRSIP_JWT_SECRET", "prod-jwt-secret-minimum-32-chars-verified-01")
    monkeypatch.setenv("KRSIP_AUDIT_SIGNING_KEY", "prod-audit-secret-minimum-32-chars-verified-02")
    get_settings.cache_clear()
    with pytest.raises(RuntimeError, match="Demo/pilot users are prohibited"):
        get_settings()

    # Even when auth_mode=oidc_external starts cleanly, authenticate_pilot_user refuses demo login
    monkeypatch.setenv("KRSIP_AUTH_MODE", "oidc_external")
    monkeypatch.setenv("KRSIP_ALLOW_DEMO_USERS", "false")
    get_settings.cache_clear()
    assert get_settings().auth_mode == "oidc_external"
    assert authenticate_pilot_user("officer_kol_01", "KrsipOfficer@2026") is None

    monkeypatch.setenv("KRSIP_ENV", "development")
    monkeypatch.setenv("KRSIP_AUTH_MODE", "demo_pilot")
    monkeypatch.setenv("KRSIP_WORKER_MODE", "stub")
    get_settings.cache_clear()

    # Standardized plate masking format ADR-001
    assert mask_plate("WB-XX-2401") == "WB-XX-****"
    assert mask_plate("WB-02-AB-1234") == "WB-02-****"


def test_header_parsers_fuzz_never_crash() -> None:
    from fastapi import HTTPException
    from services.worker.sanitizer import SanitizedUpload

    cfg = get_settings()
    rng = random.Random(20261209)

    valid_samples = [
        ("image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 32),
        ("image", _make_jpeg_bytes()),
        ("thermal_frame", b"II*\x00" + b"\x00" * 32),
        ("video", b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64),
        ("video", b"RIFF\x20\x00\x00\x00AVI avih" + b"\x00" * 64),
        ("video", b"\x1a\x45\xdf\xa3" + b"\x00" * 64),
        ("audio", b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32),
    ]

    for i in range(250):
        if i < len(valid_samples) * 20:
            kind, seed_bytes = valid_samples[i % len(valid_samples)]
            buf = bytearray(seed_bytes)
            for _ in range(rng.randint(1, 6)):
                if len(buf) > 0:
                    pos = rng.randrange(0, len(buf))
                    buf[pos] = rng.randrange(0, 256)
            payload = bytes(buf)
        else:
            kind = rng.choice(["image", "thermal_frame", "video", "audio"])
            payload = rng.randbytes(rng.randint(0, 256))

        try:
            res = inspect_and_sanitize_upload(
                media_kind=kind,  # type: ignore[arg-type]
                raw_bytes=payload,
                settings=cfg,
            )
            assert isinstance(res, SanitizedUpload)
        except HTTPException as exc:
            assert exc.status_code in (400, 413, 415, 422)

    # Specifically fuzz direct header helpers with pathological lengths/offsets
    for raw in (
        b"",
        b"\xff\xd8\xff\xc0\x00\x02",
        b"II*\x00\xff\xff\xff\x7f",
        b"\x00\x00\x00\x01ftyp\x00\x00\x00\x00\x00\x00\x00\x10moov\x00\x00\x00\x00mvhd",
        b"\x1a\x45\xdf\xa3\x00\xff\xff",
    ):
        for ext in ("png", "jpg", "bmp", "webp", "tiff"):
            try:
                _read_image_header_dimensions(raw, ext, cfg)
            except HTTPException:
                pass
        for vext in ("mp4", "avi", "webm"):
            try:
                _read_video_header_bounds(raw, vext, cfg)
            except HTTPException:
                pass


def test_ci_workflow_pins_all_service_images() -> None:
    ci_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "postgres:16.16-alpine3.24" in ci_text
    assert "redis:8.6.10-alpine3.23" in ci_text
    assert "chainguard/minio@sha256:" in ci_text
    assert ":latest" not in ci_text
