"""End-to-end FastAPI integration tests for KRSIP Phase 0 & Phase 1."""

from fastapi.testclient import TestClient

from services.api.main import create_app
from services.common.config import get_settings


def _auth_header(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_api_security_and_end_to_end_screening_flow(tmp_path, monkeypatch) -> None:
    db_file = tmp_path / "test_krsip.db"
    monkeypatch.setenv("KRSIP_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    get_settings.cache_clear()

    # Rebind database module engine to temp sqlite for isolated test run
    import services.api.main as api_main
    import services.common.database as db_mod
    from sqlalchemy.orm import sessionmaker

    test_engine = db_mod.create_db_engine(f"sqlite:///{db_file.as_posix()}")
    db_mod.engine = test_engine
    db_mod.SessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    api_main.SessionLocal = db_mod.SessionLocal

    app = create_app()
    with TestClient(app) as client:
        # 1. Unauthenticated access to alerts is blocked
        assert client.get("/api/v1/alerts").status_code == 401

        # 2. Sensor ingestion without valid X-Sensor-Key is blocked
        bad_ingest = client.post(
            "/signals",
            json={
                "pass_id": "PASS-INT-01",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-IR-01",
                "module": "thermal_wheel",
                "finding": "brake_overheat_critical",
                "score": 0.90,
                "confidence": 0.88,
            },
        )
        assert bad_ingest.status_code == 401

        # 2b. Unsupported module (wheel_vision / body_condition) returns 422 and persists nothing
        sensor_headers = {"X-Sensor-Key": get_settings().sensor_ingest_key}
        for unsupported_mod in ("wheel_vision", "body_condition"):
            bad_mod_resp = client.post(
                "/signals",
                headers=sensor_headers,
                json={
                    "pass_id": f"PASS-UNSUP-{unsupported_mod}",
                    "site_id": "vidyasagar-setu-approach-east",
                    "sensor_id": "CAM-VS-EXT-01",
                    "module": unsupported_mod,
                    "finding": "defect_detected",
                    "score": 0.65,
                    "confidence": 0.80,
                },
            )
            assert bad_mod_resp.status_code == 422

        with db_mod.SessionLocal() as verify_db:
            assert (
                verify_db.query(db_mod.SignalRecord)
                .filter(db_mod.SignalRecord.pass_id.like("PASS-UNSUP-%"))
                .count()
                == 0
            )
            assert (
                verify_db.query(db_mod.RiskEventRecord)
                .filter(db_mod.RiskEventRecord.pass_id.like("PASS-UNSUP-%"))
                .count()
                == 0
            )

        # 3. Valid sensor ingestion creates a RiskEvent with requires_human_review=True
        good_ingest = client.post(
            "/signals",
            headers=sensor_headers,
            json={
                "pass_id": "PASS-INT-01",
                "site_id": "vidyasagar-setu-approach-east",
                "sensor_id": "CAM-VS-IR-01",
                "module": "thermal_wheel",
                "finding": "brake_overheat_critical",
                "score": 0.91,
                "confidence": 0.89,
                "plate": "WB-XX-2401",
                "plate_confidence": 0.93,
                "vehicle_category": "container_truck",
            },
        )
        assert good_ingest.status_code == 201
        created_event = good_ingest.json()["risk_event"]
        assert created_event["risk_level"] == "high"
        assert created_event["requires_human_review"] is True
        event_id = created_event["event_id"]

        # 4. Auditor sees masked plates and cannot confirm/dismiss alerts
        auditor_hdr = _auth_header(client, "auditor_01", "KrsipAudit@2026")
        auditor_alerts = client.get("/api/v1/alerts", headers=auditor_hdr)
        assert auditor_alerts.status_code == 200
        assert all("-XX-****" in a["vehicle"]["plate"] or a["vehicle"]["plate"] == "UNREADABLE" for a in auditor_alerts.json())

        forbidden_action = client.post(
            f"/api/v1/alerts/{event_id}/action",
            headers=auditor_hdr,
            json={"decision": "confirmed", "note": "Auditor attempt"},
        )
        assert forbidden_action.status_code == 403

        # 5. Traffic officer confirms alert and receives ResQRoute hook payload
        officer_hdr = _auth_header(client, "officer_kol_01", "KrsipOfficer@2026")
        confirm_resp = client.post(
            f"/api/v1/alerts/{event_id}/action",
            headers=officer_hdr,
            json={
                "decision": "confirmed",
                "note": "Pulled over at Vidyasagar Setu toll approach; rear left drum overheated.",
                "inspection_outcome": "brake_defect_confirmed",
            },
        )
        assert confirm_resp.status_code == 200
        payload = confirm_resp.json()
        assert payload["alert"]["status"] == "confirmed"
        assert payload["resqroute_hook"] is not None

        # 6. Eval summary reflects confirmed feedback
        eval_summary = client.get("/api/v1/eval/summary", headers=officer_hdr)
        assert eval_summary.status_code == 200
        assert eval_summary.json()["confirmed"] >= 1

        # 7. Webcam/image screening endpoint runs YOLOv8 + simulated WIM/Thermal cleanly
        import base64
        import cv2
        import numpy as np

        blank = np.zeros((240, 320, 3), dtype=np.uint8)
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
                "measured_gvw_kg": 39000,
                "speed_kmh": 34.0,
                "left_wheel_temp_c": 122.0,
                "right_wheel_temp_c": 68.0,
                "ambient_temp_c": 31.0,
                "recent_braking": False,
            },
        )
        assert cam_resp.status_code == 200
        cam_data = cam_resp.json()
        assert cam_data["anpr_signal"]["plate"] == "UNREADABLE"
        assert cam_data["risk_event"]["risk_level"] == "high"
        assert cam_data["risk_event"]["requires_human_review"] is True
