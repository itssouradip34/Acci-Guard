"""Milestone 1 verification tests: migrations, encryption, flagged-only persistence,
Redis/memory encrypted TTL staging, MinIO/memory evidence purge, admin role guard,
per-site sensor keys, /health, no-plaintext-across-all-stores, NMS fallback warning,
and live Postgres/Redis/MinIO CI integration.
"""

import base64
import json
import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from services.common.config import AppSettings, get_settings
from services.common.crypto import decrypt_plate, encrypt_plate
from services.common.model_registry import ModelRegistry
from services.common.schemas import ModuleSignal
from services.common.security import mask_plate
from services.common.staging import (
    RedisPassStagingBuffer,
    create_staging_buffer,
    deserialize_staged_signal,
    serialize_staged_signal,
)
from services.common.storage import MinIOObjectStorage, create_object_storage


def _bind_isolated_db(tmp_path: Path, monkeypatch, *, extra_env: dict[str, str] | None = None):
    db_file = tmp_path / "m1_test.db"
    monkeypatch.setenv("KRSIP_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("KRSIP_SEED_DEMO", "false")
    monkeypatch.setenv("KRSIP_OBJECT_STORAGE", "memory")
    monkeypatch.setenv("KRSIP_PASS_STAGING", "memory")
    monkeypatch.setenv("KRSIP_MAINTENANCE_INTERVAL_SECONDS", "0")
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


def _assert_no_plate_anywhere_in_db(db, forbidden_tokens: tuple[str, ...]) -> None:
    tables = [
        "sites",
        "risk_events",
        "module_signals",
        "evidence",
        "officer_actions",
        "audit_logs",
        "site_pass_counters",
    ]
    for tbl in tables:
        rows = db.execute(text(f"SELECT * FROM {tbl}")).fetchall()
        for row in rows:
            for col in row:
                val = str(col or "")
                for tok in forbidden_tokens:
                    assert tok not in val, f"Plaintext token {tok!r} leaked in table {tbl}: {val}"


def test_startup_fails_if_crypto_keys_missing_or_identical(monkeypatch) -> None:
    monkeypatch.setenv("KRSIP_PLATE_ENCRYPTION_KEY", "")
    get_settings.cache_clear()
    with pytest.raises(RuntimeError, match="KRSIP_PLATE_ENCRYPTION_KEY"):
        get_settings()

    same_key = "MDEyMzQ1Njc4OWFiY2RlZjAxMjM0NTY3ODlhYmNkZWY="
    monkeypatch.setenv("KRSIP_PLATE_ENCRYPTION_KEY", same_key)
    monkeypatch.setenv("KRSIP_PLATE_HMAC_KEY", same_key)
    get_settings.cache_clear()
    with pytest.raises(RuntimeError, match="distinct keys"):
        get_settings()

    monkeypatch.setenv("KRSIP_PLATE_HMAC_KEY", "ZmVkY2JhOTg3NjU0MzIxMGZlZGNiYTk4NzY1NDMyMTA=")
    get_settings.cache_clear()


def test_mask_plate_preserves_clean_prefix_and_plate_encryption_roundtrip() -> None:
    assert mask_plate("WB-XX-2401") == "WB-XX-****"
    assert mask_plate("WB-02-AB-1234") == "WB-02-****"
    assert mask_plate("UNREADABLE") == "UNREADABLE"

    enc = encrypt_plate("WB-XX-2401")
    assert enc.ciphertext_b64 != "WB-XX-2401"
    assert enc.key_id == get_settings().plate_encryption_key_id
    assert enc.hmac_key_id == get_settings().plate_hmac_key_id
    assert len(enc.hmac_hex) == 64

    recovered = decrypt_plate(enc.ciphertext_b64, enc.nonce_b64, enc.key_id)
    assert recovered == "WB-XX-2401"

    with pytest.raises(ValueError, match="Unknown plate encryption key_id"):
        decrypt_plate(enc.ciphertext_b64, enc.nonce_b64, "wrong-key-id")


def test_staged_payload_encrypts_plates_before_redis() -> None:
    sig = ModuleSignal(
        pass_id="PASS-STAGE-ENC-01",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-ANPR-01",
        module="anpr",
        finding="records_clear",
        score=0.05,
        confidence=0.93,
        plate="WB-XX-9101",
        plate_confidence=0.94,
        metadata={"plate": "WB-XX-9101", "ocr_engine": "fast_plate_ocr"},
    )
    raw_serialized = serialize_staged_signal(sig)
    assert "WB-XX-9101" not in raw_serialized
    assert "WBXX9101" not in raw_serialized
    envelope = json.loads(raw_serialized)
    assert "plate_enc" in envelope
    assert envelope["plate_enc"]["hmac_hex"]
    assert envelope["signal"]["plate"] is None
    assert "plate" not in envelope["signal"]["metadata"]

    restored = deserialize_staged_signal(raw_serialized)
    assert restored.plate == "WB-XX-9101"


def test_flagged_only_persistence_no_plaintext_plates_and_counters(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}

    with TestClient(app) as client:
        unflagged_signals = [
            {
                "pass_id": "PASS-LOW-001",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-ANPR-01",
                "module": "anpr",
                "finding": "records_clear",
                "score": 0.05,
                "confidence": 0.94,
                "plate": "WB-XX-9101",
                "plate_confidence": 0.95,
                "vehicle_category": "heavy_trailer",
            },
            {
                "pass_id": "PASS-LOW-001",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "WIM-VS-LANE1-01",
                "module": "load",
                "finding": "within_permitted_gvw",
                "score": 0.04,
                "confidence": 0.91,
            },
            {
                "pass_id": "PASS-LOW-001",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-IR-01",
                "module": "thermal_wheel",
                "finding": "thermal_wheel_normal",
                "score": 0.06,
                "confidence": 0.90,
            },
            {
                "pass_id": "PASS-LOW-001",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-IR-01",
                "module": "thermal_body",
                "finding": "thermal_body_normal",
                "score": 0.05,
                "confidence": 0.90,
            },
            {
                "pass_id": "PASS-LOW-001",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-VIS-01",
                "module": "visual_wheel",
                "finding": "stub_visual_wheel_clear",
                "score": 0.04,
                "confidence": 0.90,
            },
            {
                "pass_id": "PASS-LOW-001",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-VIS-01",
                "module": "visual_body",
                "finding": "stub_visual_body_clear",
                "score": 0.04,
                "confidence": 0.90,
            },
        ]
        statuses = []
        for payload in unflagged_signals:
            resp = client.post("/signals", headers=sensor_headers, json=payload)
            assert resp.status_code == 201
            data = resp.json()
            assert data["persisted"] is False
            statuses.append(data["pass_status"])

        assert statuses == ["staged", "staged", "staged", "staged", "staged", "completed_unflagged"]

        with db_mod.SessionLocal() as db:
            assert db.query(db_mod.RiskEventRecord).count() == 0
            assert db.query(db_mod.SignalRecord).count() == 0
            assert db.query(db_mod.EvidenceRecord).count() == 0
            counters = db.query(db_mod.SitePassCounterRecord).all()
            assert len(counters) == 1
            assert counters[0].total_screened == 1
            assert counters[0].unflagged_count == 1
            assert counters[0].flagged_count == 0
            assert counters[0].low_count == 1

            site = db.get(db_mod.SiteRecord, "vidyasagar-setu-approach-east")
            assert site is not None
            road_ctx = json.loads(site.road_context_json)
            assert road_ctx["speed_limit_kmh"] == 40

        flagged_resp = client.post(
            "/signals",
            headers=sensor_headers,
            json={
                "pass_id": "PASS-HIGH-002",
                "captured_at": "2026-12-09T06:00:00Z",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-IR-01",
                "module": "thermal_wheel",
                "finding": "brake_overheat_critical",
                "score": 0.92,
                "confidence": 0.89,
                "plate": "WB-XX-2401",
                "plate_confidence": 0.93,
                "vehicle_category": "container_truck",
            },
        )
        assert flagged_resp.status_code == 201
        flagged_data = flagged_resp.json()
        assert flagged_data["persisted"] is True
        assert flagged_data["risk_event"]["ruleset_version"] == "krsip-rules-v3.1"
        assert "risk_engine" in flagged_data["risk_event"]["applied_thresholds"]

        with db_mod.SessionLocal() as db:
            ev = db.query(db_mod.RiskEventRecord).one()
            assert ev.ruleset_version == "krsip-rules-v3.1"
            sig_row = db.query(db_mod.SignalRecord).one()
            assert sig_row.captured_at is not None
            assert sig_row.received_at is not None
            _assert_no_plate_anywhere_in_db(db, ("WB-XX-2401", "WBXX2401", "WB-XX-9101", "WBXX9101"))

        officer_hdr = _auth_header(client, "officer_kol_01", "KrsipOfficer@2026")
        alerts_resp = client.get("/api/v1/alerts", headers=officer_hdr)
        assert alerts_resp.status_code == 200
        assert alerts_resp.json()[0]["vehicle"]["plate"] == "WB-XX-2401"

        auditor_hdr = _auth_header(client, "auditor_01", "KrsipAudit@2026")
        auditor_alerts = client.get("/api/v1/alerts", headers=auditor_hdr)
        assert auditor_alerts.status_code == 200
        assert auditor_alerts.json()[0]["vehicle"]["plate"] == "WB-XX-****"


def test_no_plaintext_plate_in_postgres_redis_minio_or_logs_after_flagged_event(
    tmp_path, monkeypatch, caplog
) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}
    target_plate = "WB-XX-4512"
    target_norm = "WBXX4512"

    with caplog.at_level(logging.DEBUG):
        with TestClient(app) as client:
            # 1) Stage partial low signal containing plate -> inspect staging raw serialized entries
            stage_resp = client.post(
                "/signals",
                headers=sensor_headers,
                json={
                    "pass_id": "PASS-LEAK-01",
                    "site_id": "vidyasagar-setu-approach-east",
                    "sensor_id": "CAM-VS-ANPR-01",
                    "module": "anpr",
                    "finding": "records_clear",
                    "score": 0.05,
                    "confidence": 0.91,
                    "plate": target_plate,
                    "plate_confidence": 0.94,
                    "metadata": {"plate": target_plate},
                },
            )
            assert stage_resp.status_code == 201
            assert stage_resp.json()["pass_status"] == "staged"

            # Verify staged buffer entry holds encrypted plate ONLY (no plaintext in Redis/memory store)
            staged_entries = app.state.staging_buffer._entries[
                ("vidyasagar-setu-approach-east", "PASS-LEAK-01")
            ][1]
            for raw_item in staged_entries:
                assert target_plate not in raw_item
                assert target_norm not in raw_item

            # 2) Trigger flagged event on the same pass -> pops staging, persists encrypted event
            flag_resp = client.post(
                "/signals",
                headers=sensor_headers,
                json={
                    "pass_id": "PASS-LEAK-01",
                    "site_id": "vidyasagar-setu-approach-east",
                    "sensor_id": "CAM-VS-IR-01",
                    "module": "thermal_wheel",
                    "finding": "brake_overheat_critical",
                    "score": 0.93,
                    "confidence": 0.91,
                    "plate": target_plate,
                },
            )
            assert flag_resp.status_code == 201
            assert flag_resp.json()["persisted"] is True
            event_id = flag_resp.json()["risk_event"]["event_id"]

            # Staging entry must be popped after flagging
            assert ("vidyasagar-setu-approach-east", "PASS-LEAK-01") not in app.state.staging_buffer._entries

            # 3) Store flagged evidence crop via webcam screen endpoint & review/action by officer
            officer_hdr = _auth_header(client, "officer_kol_01", "KrsipOfficer@2026")
            blank = np.zeros((120, 200, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", blank)
            assert ok
            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            cam_resp = client.post(
                "/api/v1/anpr/screen-image",
                headers=officer_hdr,
                json={
                    "image_base64": b64,
                    "ocr_full_frame_fallback": False,
                    "submit_pass": True,
                    "measured_gvw_kg": 42000,
                    "left_wheel_temp_c": 125.0,
                    "right_wheel_temp_c": 65.0,
                },
            )
            assert cam_resp.status_code == 200
            assert cam_resp.json()["persisted"] is True

            assert client.get("/api/v1/alerts", headers=officer_hdr).status_code == 200
            assert (
                client.post(
                    f"/api/v1/alerts/{event_id}/action",
                    headers=officer_hdr,
                    json={"decision": "confirmed", "note": "Verified overheat at toll plaza."},
                ).status_code
                == 200
            )

    # Assert ZERO plaintext plate anywhere in DB tables (including audit_logs)
    with db_mod.SessionLocal() as db:
        _assert_no_plate_anywhere_in_db(db, (target_plate, target_norm))

        # Assert ZERO plaintext plate in ObjectStorage / MinIO keys & EvidenceRecord metadata
        for obj_key in app.state.object_storage._objects:
            assert target_plate not in obj_key
            assert target_norm not in obj_key

    # Assert ZERO plaintext plate in Python application logs
    assert target_plate not in caplog.text
    assert target_norm not in caplog.text


def test_unique_site_pass_id_timeout_flush_and_scheduled_maintenance(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(
        tmp_path, monkeypatch, extra_env={"KRSIP_STAGING_TTL_SECONDS": "1"}
    )
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}

    with TestClient(app) as client:
        resp = client.post(
            "/signals",
            headers=sensor_headers,
            json={
                "pass_id": "PASS-TIMEOUT-01",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-ANPR-01",
                "module": "anpr",
                "finding": "records_clear",
                "score": 0.05,
                "confidence": 0.90,
                "plate": "WB-XX-5511",
                "plate_confidence": 0.92,
                "vehicle_category": "heavy_trailer",
            },
        )
        assert resp.status_code == 201
        assert resp.json()["pass_status"] == "staged"

        # Scheduled maintenance moved to dedicated MaintenanceScheduler guarded by DistributedLock
        from services.common.locks import MemoryDistributedLock
        from services.scheduler.runner import MaintenanceScheduler

        sched = MaintenanceScheduler(
            lock=MemoryDistributedLock(),
            session_factory=db_mod.SessionLocal,
            staging_buffer=app.state.staging_buffer,
            object_storage=app.state.object_storage,
            flush_fn=api_main.flush_expired_passes,
        )
        run_res = sched.run_once(now=datetime.now(timezone.utc) + timedelta(seconds=10))
        assert run_res["flush"]["acquired"] is True
        assert run_res["flush"]["flushed_count"] == 1
        assert run_res["purge"]["acquired"] is True
        assert run_res["purge"]["purged_count"] == 0

        admin_hdr = _auth_header(client, "admin_01", "KrsipAdmin@2026")
        admin_flush = client.post("/api/v1/admin/flush-staged", headers=admin_hdr)
        assert admin_flush.status_code == 200
        assert admin_flush.json()["flushed_count"] == 0

        # Unique (site_id, pass_id) constraint on risk_events
        with db_mod.SessionLocal() as db:
            enc = encrypt_plate("WB-XX-2401")
            ev1 = db_mod.RiskEventRecord(
                event_id=str(uuid.uuid4()),
                pass_id="PASS-UNIQ-01",
                timestamp=datetime.now(timezone.utc),
                site_id="vidyasagar-setu-approach-east",
                plate_ciphertext=enc.ciphertext_b64,
                plate_nonce=enc.nonce_b64,
                encryption_key_id=enc.key_id,
                plate_hmac=enc.hmac_hex,
                hmac_key_id=enc.hmac_key_id,
                plate_confidence=0.9,
                vehicle_category="heavy_trailer",
                risk_level="high",
                risk_score=0.85,
                overall_confidence=0.88,
                requires_human_review=True,
                status="pending",
                recommended_action="Inspect",
                payload_json="{}",
            )
            ev2 = db_mod.RiskEventRecord(
                event_id=str(uuid.uuid4()),
                pass_id="PASS-UNIQ-01",
                timestamp=datetime.now(timezone.utc),
                site_id="vidyasagar-setu-approach-east",
                plate_ciphertext=enc.ciphertext_b64,
                plate_nonce=enc.nonce_b64,
                encryption_key_id=enc.key_id,
                plate_hmac=enc.hmac_hex,
                hmac_key_id=enc.hmac_key_id,
                plate_confidence=0.9,
                vehicle_category="heavy_trailer",
                risk_level="high",
                risk_score=0.85,
                overall_confidence=0.88,
                requires_human_review=True,
                status="pending",
                recommended_action="Inspect",
                payload_json="{}",
            )
            db.add(ev1)
            db.commit()
            db.add(ev2)
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()


def test_per_site_hashed_sensor_keys(tmp_path, monkeypatch) -> None:
    site_key = "site-east-secret-key-99"
    _db_file, db_mod, api_main = _bind_isolated_db(
        tmp_path,
        monkeypatch,
        extra_env={
            "KRSIP_SITE_SENSOR_KEYS": json.dumps(
                {"vidyasagar-setu-approach-east": site_key}
            )
        },
    )
    app = api_main.create_app()

    with TestClient(app) as client:
        with db_mod.SessionLocal() as db:
            site = db.get(db_mod.SiteRecord, "vidyasagar-setu-approach-east")
            assert site is not None
            assert site_key not in site.sensor_key_hashes_json

        bad = client.post(
            "/signals",
            headers={"X-Sensor-Key": get_settings().sensor_ingest_key},
            json={
                "pass_id": "PASS-KEY-01",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-IR-01",
                "module": "thermal_wheel",
                "finding": "brake_overheat_critical",
                "score": 0.90,
                "confidence": 0.90,
            },
        )
        assert bad.status_code == 401

        good = client.post(
            "/signals",
            headers={"X-Sensor-Key": site_key},
            json={
                "pass_id": "PASS-KEY-01",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-IR-01",
                "module": "thermal_wheel",
                "finding": "brake_overheat_critical",
                "score": 0.90,
                "confidence": 0.90,
            },
        )
        assert good.status_code == 201


def test_seed_demo_default_false_and_seeds_flagged_synthetic_only(tmp_path, monkeypatch) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    assert get_settings().seed_demo is False
    app1 = api_main.create_app()
    with TestClient(app1):
        with db_mod.SessionLocal() as db:
            assert db.query(db_mod.RiskEventRecord).count() == 0

    db2_dir = tmp_path / "seeded"
    db2_dir.mkdir()
    _db2, db_mod2, api_main2 = _bind_isolated_db(
        db2_dir, monkeypatch, extra_env={"KRSIP_SEED_DEMO": "true"}
    )
    app2 = api_main2.create_app()
    with TestClient(app2):
        with db_mod2.SessionLocal() as db:
            events = db.query(db_mod2.RiskEventRecord).all()
            assert len(events) > 0
            assert all(e.is_synthetic is True for e in events)
            assert all(e.risk_level in ("medium", "high") for e in events)


def test_health_endpoint_ok_and_degraded_503(tmp_path, monkeypatch) -> None:
    _db_file, _db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()

    with TestClient(app) as client:
        ok_resp = client.get("/health")
        assert ok_resp.status_code == 200
        assert ok_resp.json()["status"] == "ok"
        assert ok_resp.json()["checks"] == {
            "database": "ok",
            "object_storage": "ok",
            "staging_buffer": "ok",
            "analysis_queue": "ok",
        }

        monkeypatch.setattr(app.state.object_storage, "health_check", lambda: False)
        bad_resp = client.get("/health")
        assert bad_resp.status_code == 503
        assert bad_resp.json()["status"] == "degraded"
        assert bad_resp.json()["checks"]["object_storage"] == "error"


def test_purge_requires_admin_and_removes_expired_evidence_preserving_audit_logs(
    tmp_path, monkeypatch
) -> None:
    _db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}

    with TestClient(app) as client:
        ingest_resp = client.post(
            "/signals",
            headers=sensor_headers,
            json={
                "pass_id": "PASS-PURGE-01",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-IR-01",
                "module": "thermal_wheel",
                "finding": "brake_overheat_critical",
                "score": 0.91,
                "confidence": 0.90,
                "plate": "WB-XX-3100",
                "plate_confidence": 0.95,
            },
        )
        assert ingest_resp.status_code == 201
        event_id = ingest_resp.json()["risk_event"]["event_id"]

        storage = app.state.object_storage
        expired_obj = storage.put_bytes("site/expired.jpg", b"expired-jpeg-bytes", "image/jpeg")
        active_obj = storage.put_bytes("site/active.jpg", b"active-jpeg-bytes", "image/jpeg")

        now = datetime.now(timezone.utc)
        with db_mod.SessionLocal() as db:
            db.add(
                db_mod.EvidenceRecord(
                    evidence_id=str(uuid.uuid4()),
                    event_id=event_id,
                    signal_id=None,
                    site_id="vidyasagar-setu-approach-east",
                    module="thermal_wheel",
                    media_type="thermal_frame",
                    bucket=expired_obj.bucket,
                    object_key=expired_obj.object_key,
                    content_type=expired_obj.content_type,
                    size_bytes=expired_obj.size_bytes,
                    sha256=expired_obj.sha256,
                    expires_at=now - timedelta(hours=1),
                )
            )
            db.add(
                db_mod.EvidenceRecord(
                    evidence_id=str(uuid.uuid4()),
                    event_id=event_id,
                    signal_id=None,
                    site_id="vidyasagar-setu-approach-east",
                    module="thermal_wheel",
                    media_type="thermal_frame",
                    bucket=active_obj.bucket,
                    object_key=active_obj.object_key,
                    content_type=active_obj.content_type,
                    size_bytes=active_obj.size_bytes,
                    sha256=active_obj.sha256,
                    expires_at=now + timedelta(days=7),
                )
            )
            db.commit()

        # Non-admin roles (including supervisor, officer, rto, auditor) MUST receive 403
        for uname, pwd in [
            ("auditor_01", "KrsipAudit@2026"),
            ("officer_kol_01", "KrsipOfficer@2026"),
            ("rto_wb_01", "KrsipRto@2026"),
            ("supervisor_hq", "KrsipSuper@2026"),
        ]:
            non_admin_hdr = _auth_header(client, uname, pwd)
            assert client.post("/api/v1/admin/purge-expired", headers=non_admin_hdr).status_code == 403

        admin_hdr = _auth_header(client, "admin_01", "KrsipAdmin@2026")
        purge_resp = client.post("/api/v1/admin/purge-expired", headers=admin_hdr)
        assert purge_resp.status_code == 200
        assert purge_resp.json()["purged_count"] == 1
        assert storage.exists(expired_obj.object_key) is False
        assert storage.exists(active_obj.object_key) is True

        with db_mod.SessionLocal() as db:
            assert db.query(db_mod.EvidenceRecord).count() == 1
            remaining = db.query(db_mod.EvidenceRecord).one()
            assert remaining.object_key == active_obj.object_key

            audit_before = db.query(db_mod.AuditLogRecord).count()
            assert audit_before >= 1
            ev_row = db.get(db_mod.RiskEventRecord, event_id)
            db.delete(ev_row)
            db.commit()
            assert db.query(db_mod.AuditLogRecord).count() == audit_before


def test_model_registry_logs_warning_on_torchvision_nms_cuda_fallback(tmp_path, caplog) -> None:
    plate_weights = tmp_path / "plate_yolo12s.pt"
    plate_weights.write_bytes(b"weights")

    class _FakeScalar:
        def __init__(self, val: float) -> None:
            self._v = val

        def item(self) -> float:
            return self._v

    class _FakeVec:
        def __init__(self, vals: list[float]) -> None:
            self._vals = vals

        def tolist(self) -> list[float]:
            return self._vals

    class _FakeBoxes:
        def __init__(self) -> None:
            self.xyxy = [_FakeVec([10.0, 20.0, 90.0, 45.0])]
            self.conf = [_FakeScalar(0.91)]
            self.cls = [_FakeScalar(0.0)]

        def __len__(self) -> int:
            return 1

    class _FakeResult:
        boxes = _FakeBoxes()

    class _FakeCUDAFailingModel:
        def __init__(self) -> None:
            self.devices_seen: list[str] = []

        def predict(self, _frame, *, conf: float, imgsz: int, device: str, verbose: bool):
            self.devices_seen.append(device)
            if device != "cpu":
                raise NotImplementedError(
                    "Could not run 'torchvision::nms' with arguments from the 'CUDA' backend."
                )
            return [_FakeResult()]

    fake_model = _FakeCUDAFailingModel()
    reg = ModelRegistry(
        settings=AppSettings(
            device="cuda:0",
            plate_model_path=str(plate_weights),
            anpr_use_yolo=True,
        ),
        yolo_loader=lambda _p: fake_model,
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    with caplog.at_level(logging.WARNING, logger="krsip.model_registry"):
        boxes = reg.predict_boxes("plate", frame)

    assert len(boxes) == 1
    assert fake_model.devices_seen == ["cuda:0", "cpu"]
    assert reg.device == "cpu"
    assert "torchvision::nms" in caplog.text
    assert "falling back to cpu" in caplog.text


def test_alembic_upgrade_head_creates_all_tables(tmp_path, monkeypatch) -> None:
    db_file = tmp_path / "alembic_m1.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setenv("KRSIP_DATABASE_URL", db_url)
    get_settings.cache_clear()

    alembic_cfg = Config("alembic.ini")
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    import services.common.database as db_mod

    mig_engine = db_mod.create_db_engine(db_url)
    insp = inspect(mig_engine)
    tables = set(insp.get_table_names())
    assert {
        "sites",
        "risk_events",
        "module_signals",
        "evidence",
        "officer_actions",
        "audit_logs",
        "site_pass_counters",
        "alembic_version",
    }.issubset(tables)

    uniques = {u["name"] for u in insp.get_unique_constraints("risk_events")}
    assert "uq_risk_events_site_pass" in uniques


@pytest.mark.skipif(
    os.getenv("KRSIP_RUN_LIVE_SERVICE_TESTS", "0") != "1",
    reason="Set KRSIP_RUN_LIVE_SERVICE_TESTS=1 with live Postgres, Redis & MinIO (runs in CI).",
)
def test_live_postgres_redis_minio_integration(caplog) -> None:
    get_settings.cache_clear()
    settings = get_settings()

    import services.api.main as api_main
    import services.common.database as db_mod

    live_engine = db_mod.create_db_engine(settings.database_url)
    db_mod.engine = live_engine
    db_mod.SessionLocal = sessionmaker(
        bind=live_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    api_main.SessionLocal = db_mod.SessionLocal

    storage = create_object_storage(settings)
    staging = create_staging_buffer(settings)
    assert isinstance(storage, MinIOObjectStorage)
    assert isinstance(staging, RedisPassStagingBuffer)
    assert storage.health_check() is True
    assert staging.health_check() is True

    app = api_main.create_app()
    sensor_headers = {"X-Sensor-Key": settings.sensor_ingest_key}
    live_plate = "WB-XX-2401"
    live_norm = "WBXX2401"

    with caplog.at_level(logging.INFO):
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["checks"] == {
                "database": "ok",
                "object_storage": "ok",
                "staging_buffer": "ok",
                "analysis_queue": "ok",
            }

            # 1) Live Redis staging with encrypted plate & zero plaintext
            s1 = client.post(
                "/signals",
                headers=sensor_headers,
                json={
                    "pass_id": "PASS-CI-LIVE-01",
                    "site_id": "vidyasagar-setu-approach-east",
                    "sensor_id": "CAM-VS-ANPR-01",
                    "module": "anpr",
                    "finding": "records_clear",
                    "score": 0.05,
                    "confidence": 0.94,
                    "plate": live_plate,
                    "plate_confidence": 0.95,
                },
            )
            assert s1.status_code == 201
            assert s1.json()["pass_status"] == "staged"

            raw_redis_items = staging.client.lrange(
                staging._pass_key("vidyasagar-setu-approach-east", "PASS-CI-LIVE-01"), 0, -1
            )
            assert len(raw_redis_items) == 1
            assert live_plate not in raw_redis_items[0]
            assert live_norm not in raw_redis_items[0]

            # Complete as unflagged -> removed from Redis, 0 DB risk_events
            for mod, sensor, finding in [
                ("load", "WIM-VS-LANE1-01", "within_permitted_gvw"),
                ("thermal_wheel", "CAM-VS-IR-01", "thermal_wheel_normal"),
                ("thermal_body", "CAM-VS-IR-01", "thermal_body_normal"),
                ("visual_wheel", "CAM-VS-VIS-01", "stub_visual_wheel_clear"),
                ("visual_body", "CAM-VS-VIS-01", "stub_visual_body_clear"),
            ]:
                r = client.post(
                    "/signals",
                    headers=sensor_headers,
                    json={
                        "pass_id": "PASS-CI-LIVE-01",
                        "site_id": "vidyasagar-setu-approach-east",
                        "sensor_id": sensor,
                        "module": mod,
                        "finding": finding,
                        "score": 0.04,
                        "confidence": 0.92,
                    },
                )
                assert r.status_code == 201
            assert (
                staging.client.lrange(
                    staging._pass_key("vidyasagar-setu-approach-east", "PASS-CI-LIVE-01"), 0, -1
                )
                == []
            )

            # 2) Flagged pass + image -> stored encrypted in Postgres & crop stored in live MinIO
            officer_hdr = _auth_header(client, "officer_kol_01", "KrsipOfficer@2026")
            blank = np.zeros((100, 180, 3), dtype=np.uint8)
            ok, buf = cv2.imencode(".jpg", blank)
            assert ok
            cam_resp = client.post(
                "/api/v1/anpr/screen-image",
                headers=officer_hdr,
                json={
                    "image_base64": base64.b64encode(buf.tobytes()).decode("ascii"),
                    "ocr_full_frame_fallback": False,
                    "submit_pass": True,
                    "measured_gvw_kg": 41000,
                    "left_wheel_temp_c": 124.0,
                    "right_wheel_temp_c": 65.0,
                },
            )
            assert cam_resp.status_code == 200
            cam_data = cam_resp.json()
            assert cam_data["persisted"] is True
            ev_list = cam_data["risk_event"]["evidence"]
            assert len(ev_list) == 1
            ev_key = ev_list[0]["object_key"]
            stat = storage.client.stat_object(storage.bucket, ev_key)
            assert live_plate not in str(stat.metadata)
            assert live_norm not in str(stat.metadata)
            assert storage.exists(ev_key) is True

            # Force expiry and run admin purge against live Postgres + MinIO
            with db_mod.SessionLocal() as db:
                row = db.query(db_mod.EvidenceRecord).filter_by(object_key=ev_key).one()
                row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
                db.commit()

            admin_hdr = _auth_header(client, "admin_01", "KrsipAdmin@2026")
            purge = client.post("/api/v1/admin/purge-expired", headers=admin_hdr)
            assert purge.status_code == 200
            assert purge.json()["purged_count"] >= 1
            assert storage.exists(ev_key) is False

            with db_mod.SessionLocal() as db:
                _assert_no_plate_anywhere_in_db(db, (live_plate, live_norm))

            # 3) Live RedisAnalysisQueue + AnalysisWorkerConsumer + RedisDistributedLock
            from services.common.locks import RedisDistributedLock
            from services.scheduler.runner import MaintenanceScheduler
            from services.worker.consumer import AnalysisWorkerConsumer
            from services.worker.queue import RedisAnalysisQueue

            assert isinstance(app.state.analysis_queue, RedisAnalysisQueue)
            live_lock = RedisDistributedLock(settings.redis_url)
            tok = live_lock.acquire("lock:ci-live-probe", ttl_ms=5000)
            assert tok is not None
            assert live_lock.acquire("lock:ci-live-probe", ttl_ms=5000) is None
            assert live_lock.release("lock:ci-live-probe", "wrong-token") is False
            assert live_lock.release("lock:ci-live-probe", tok) is True

            live_sched = MaintenanceScheduler(
                lock=live_lock,
                session_factory=db_mod.SessionLocal,
                staging_buffer=app.state.staging_buffer,
                object_storage=app.state.object_storage,
                flush_fn=api_main.flush_expired_passes,
            )
            sched_out = live_sched.run_once()
            assert sched_out["flush"]["acquired"] is True
            assert sched_out["purge"]["acquired"] is True

            # Queue off-request-path image -> drain via worker -> stored in live MinIO & purged
            up_resp = client.post(
                "/api/v1/ingest/upload",
                headers={**sensor_headers, "Idempotency-Key": "ci-live-async-01"},
                data={
                    "media_kind": "image",
                    "site_id": "vidyasagar-setu-approach-east",
                    "sensor_id": "CAM-VS-ANPR-01",
                    "is_synthetic": "true",
                    "metadata_json": json.dumps({"simulate_risk": "high"}),
                },
                files={"file": ("live.jpg", buf.tobytes(), "image/jpeg")},
            )
            assert up_resp.status_code == 202
            job_id = up_resp.json()["job_id"]
            consumer = AnalysisWorkerConsumer(
                queue=app.state.analysis_queue,
                session_factory=db_mod.SessionLocal,
                staging_buffer=app.state.staging_buffer,
                object_storage=app.state.object_storage,
                ingest_signal_fn=lambda db_s, s, sb, is_syn: api_main._ingest_signal_for_pass(
                    db_s, s, sb, is_synthetic=is_syn
                ),
            )
            drained = consumer.drain_available()
            assert len(drained) >= 1
            assert app.state.analysis_queue.get_job_status(job_id)["status"] == "completed"

    assert live_plate not in caplog.text
    assert live_norm not in caplog.text
