"""Tests for split thermal_wheel / thermal_body / visual_wheel / visual_body modules,
visible-to-thermal homography registration, baseline features, and dynamic configurable body zones.
"""

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import sessionmaker

from services.common.config import (
    BodyZoneThreshold,
    DEFAULT_BODY_ZONES,
    HomographyCalibration,
    PilotSiteConfig,
    get_settings,
    load_pilot_site_config,
    load_risk_rules_catalog,
)
from services.common.database import create_db_engine
from services.risk_engine.engine import RiskAssessmentEngine
from services.vehicle_health.thermal.registration import (
    estimate_homography_from_correspondences,
    map_visible_box_to_thermal,
    resolve_site_homography,
)
from services.vehicle_health.thermal.screener import ThermalScreeningService
from services.worker.pipeline import IngestionWorker
from services.worker.stubs import WorkerAnalysisJob


def _bind_isolated_db(tmp_path: Path, monkeypatch):
    db_file = tmp_path / "split_test.db"
    monkeypatch.setenv("KRSIP_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("KRSIP_SEED_DEMO", "false")
    monkeypatch.setenv("KRSIP_OBJECT_STORAGE", "memory")
    monkeypatch.setenv("KRSIP_PASS_STAGING", "memory")
    monkeypatch.setenv("KRSIP_WORKER_MODE", "stub")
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
    get_settings.cache_clear()

    import services.api.main as api_main
    import services.common.database as db_mod

    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    db_mod.engine = test_engine
    db_mod.SessionLocal = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    api_main.SessionLocal = db_mod.SessionLocal
    return db_file, db_mod, api_main


def test_split_four_stubs_emit_distinct_modules_tagged_stub_and_uncalibrated() -> None:
    worker = IngestionWorker()
    now = datetime.now(timezone.utc)

    img_job = WorkerAnalysisJob(
        pass_id="PASS-SPLIT-VIS",
        site_id="site-vidyasagar-bridge",
        sensor_id="CAM-VSB-VIS-01",
        media_kind="image",
        sha256="a" * 64,
        size_bytes=512,
        captured_at=now,
        is_synthetic=True,
        metadata={"simulate_risk": "high", "plate": "WB-XX-2401", "measured_gvw_kg": 44000.0},
    )
    vis_sigs = worker.analyze(img_job)
    assert {s.module for s in vis_sigs} == {"anpr", "visual_wheel", "visual_body", "smoke_flag", "load"}
    assert all(s.model_version == "stub" for s in vis_sigs)

    thm_job = WorkerAnalysisJob(
        pass_id="PASS-SPLIT-THM",
        site_id="site-vidyasagar-bridge",
        sensor_id="CAM-VSB-IR-01",
        media_kind="thermal_frame",
        sha256="b" * 64,
        size_bytes=512,
        captured_at=now,
        is_synthetic=True,
        metadata={"simulate_risk": "high", "plate": "WB-XX-2401"},
    )
    thm_sigs = worker.analyze(thm_job)
    assert {s.module for s in thm_sigs} == {"thermal_wheel", "thermal_body"}
    assert all(s.model_version == "stub" for s in thm_sigs)

    engine = RiskAssessmentEngine(load_pilot_site_config())
    event = engine.assess_pass(
        pass_id="PASS-SPLIT-COMBINED",
        site_id="site-vidyasagar-bridge",
        signals=vis_sigs + thm_sigs,
        is_synthetic=True,
    )
    assert event.calibrated is False
    assert event.applied_thresholds["calibrated"] is False
    assert event.risk_level == "high"


def test_baseline_features_lr_asymmetry_wheel_vs_avg_and_zone_vs_ambient() -> None:
    svc = ThermalScreeningService(site_config=load_pilot_site_config())

    # 1. thermal_wheel baseline features: left-right asymmetry & wheel vs vehicle average
    tw_sig = svc.evaluate_thermal_wheel(
        pass_id="PASS-BASE-W",
        site_id="site-vidyasagar-bridge",
        sensor_id="CAM-VSB-IR-01",
        left_wheel_temps_c=[124.0, 62.0],
        right_wheel_temps_c=[64.0, 60.0],
        ambient_temp_c=30.0,
        vehicle_avg_temp_c=52.0,
        recent_braking=False,
    )
    assert tw_sig.module == "thermal_wheel"
    assert tw_sig.metadata["left_right_asymmetry_c"] == 60.0
    assert tw_sig.metadata["wheel_vs_vehicle_avg_c"] == 72.0  # 124.0 - 52.0
    assert tw_sig.metadata["excess_above_ambient_c"] == 94.0  # 124.0 - 30.0
    assert tw_sig.score >= 0.70

    # 2. thermal_body baseline feature: zone_vs_ambient_c + context-dependent thresholds
    # cargo_area at 82 C (ambient=30 -> +52 C) is moderate warning on straight (<60 crit) vs higher on bridge (>44 crit)
    zones_reading = {
        "engine_area": 72.0,
        "cargo_area": 82.0,
        "tyres": 60.0,
        "brake_hub": 64.0,
        "exhaust": 96.0,
    }
    tb_straight = svc.evaluate_thermal_body(
        pass_id="PASS-BASE-B1",
        site_id="site-nh16-straight",
        sensor_id="CAM-NH16-IR-01",
        zone_temps_c=zones_reading,
        ambient_temp_c=30.0,
        road_context_type="straight",
    )
    tb_bridge = svc.evaluate_thermal_body(
        pass_id="PASS-BASE-B2",
        site_id="site-vidyasagar-bridge",
        sensor_id="CAM-VSB-IR-01",
        zone_temps_c=zones_reading,
        ambient_temp_c=30.0,
        road_context_type="bridge",
    )
    assert tb_bridge.metadata["zone_vs_ambient_c"]["cargo_area"] == 52.0
    assert tb_bridge.metadata["configured_zones"] == DEFAULT_BODY_ZONES
    assert tb_bridge.score > tb_straight.score
    assert tb_bridge.metadata["hotspot_zone"] == "cargo_area"


def test_configurable_body_zones_add_remove_without_schema_change() -> None:
    cfg: PilotSiteConfig = load_pilot_site_config().model_copy(deep=True)
    # Remove "exhaust" and add custom "battery_pack" without modifying ORM or Pydantic classes
    custom_zones = ["engine_area", "cargo_area", "tyres", "brake_hub", "battery_pack"]
    cfg.site.body_zones = custom_zones
    cfg.thresholds.risk_engine.road_context_profiles["bridge"].body_zone_thresholds["battery_pack"] = (
        BodyZoneThreshold(
            warning_above_ambient_c=20.0,
            critical_above_ambient_c=38.0,
            visual_defect_warning_score=0.40,
            visual_defect_critical_score=0.70,
        )
    )
    svc = ThermalScreeningService(site_config=cfg)
    sig = svc.evaluate_thermal_body(
        pass_id="PASS-Z-CUSTOM",
        site_id="site-custom",
        sensor_id="CAM-IR-CUSTOM",
        zone_temps_c={
            "engine_area": 55.0,
            "cargo_area": 42.0,
            "tyres": 48.0,
            "brake_hub": 52.0,
            "battery_pack": 74.0,  # +44 C over ambient=30 -> >38 C critical!
        },
        ambient_temp_c=30.0,
        road_context_type="bridge",
        body_zones=custom_zones,
    )
    assert sig.metadata["configured_zones"] == custom_zones
    assert sig.metadata["hotspot_zone"] == "battery_pack"
    assert sig.metadata["zone_vs_ambient_c"]["battery_pack"] == 44.0
    assert "exhaust" not in sig.metadata["zone_vs_ambient_c"]
    assert sig.score >= 0.75


def test_visible_to_thermal_homography_registration_synthetic_data() -> None:
    # Synthetic projective calibration from 640x480 visible camera to 384x288 thermal camera
    visible_pts = [
        [80.0, 60.0],
        [560.0, 70.0],
        [540.0, 420.0],
        [100.0, 410.0],
    ]
    thermal_pts = [
        [52.0, 40.0],
        [340.0, 46.0],
        [328.0, 256.0],
        [64.0, 250.0],
    ]
    h_mat = estimate_homography_from_correspondences(visible_pts, thermal_pts)
    cal = HomographyCalibration(
        calibration_id="synth-perspective-h",
        calibrated=False,
        visible_resolution=(640, 480),
        thermal_resolution=(384, 288),
        matrix_3x3=h_mat,
    )

    # Box spanned between points 0 and 2 should project cleanly to ~[52, 40, 340, 256]
    mapped = map_visible_box_to_thermal([80.0, 60.0, 560.0, 420.0], cal)
    assert mapped["valid"] is True
    assert mapped["clipped"] is False
    tx1, ty1, tx2, ty2 = mapped["thermal_box"]
    assert tx1 == pytest.approx(52.0, abs=2.5)
    assert ty1 == pytest.approx(40.0, abs=2.5)
    assert tx2 > 320.0 and ty2 > 245.0

    # Verify stored per-site calibration from risk_rules_v3.yaml resolves cleanly
    catalog = load_risk_rules_catalog()
    for s in catalog.sites:
        resolved_cal = resolve_site_homography(s.site_id)
        site_box = map_visible_box_to_thermal([100.0, 120.0, 300.0, 280.0], resolved_cal)
        assert site_box["valid"] is True
        assert site_box["calibration_id"] == s.homography_calibration.calibration_id


def test_alembic_0005_adds_site_body_zones_and_homography_columns(tmp_path, monkeypatch) -> None:
    db_file, db_mod, api_main = _bind_isolated_db(tmp_path, monkeypatch)
    res = subprocess.run(
        ["alembic", "upgrade", "head"],
        capture_output=True,
        text=True,
        env={**dict(__import__("os").environ)},
        check=False,
    )
    assert res.returncode == 0, res.stderr

    insp = inspect(db_mod.engine)
    cols = {c["name"] for c in insp.get_columns("sites")}
    assert "body_zones_json" in cols
    assert "homography_matrix_json" in cols

    app = api_main.create_app()
    with TestClient(app) as client:
        tok = client.post(
            "/api/v1/auth/login",
            json={"username": "officer_kol_01", "password": "KrsipOfficer@2026"},
        ).json()["access_token"]
        sites = client.get("/api/v1/sites", headers={"Authorization": f"Bearer {tok}"}).json()
        bridge = next(s for s in sites if s["site_id"] == "site-vidyasagar-bridge")
        assert bridge["body_zones"] == DEFAULT_BODY_ZONES
        assert bridge["homography_calibration"]["calibration_id"] == "vidyasagar-bridge-synthetic-h1"
        assert bridge["homography_calibration"]["calibrated"] is False
