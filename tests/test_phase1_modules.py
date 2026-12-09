"""Unit tests for Phase 1 screening modules and Risk Assessment Engine."""

from pathlib import Path

from services.anpr.detector import ANPRService, YOLODetectorWrapper
from services.anpr.plate_validator import normalize_plate_text, validate_indian_plate
from services.common.records_provider import MockVehicleRecordsProvider
from services.common.schemas import RiskEvent
from services.risk_engine.engine import RiskAssessmentEngine
from services.vehicle_health.load.checker import LoadVerificationService
from services.vehicle_health.thermal.screener import ThermalScreeningService


def test_yolo_weights_present_from_resqguard() -> None:
    wrapper = YOLODetectorWrapper(
        plate_model_path="./models/license_plate_yolov8.pt",
        vehicle_model_path="./models/best.pt",
    )
    avail = wrapper.weights_available()
    assert avail["plate_model"] is True
    assert avail["vehicle_model"] is True
    assert Path("./models/license_plate_yolov8.pt").stat().st_size > 1_000_000


def test_anpr_never_guesses_unreadable_plate() -> None:
    anpr = ANPRService(records_provider=MockVehicleRecordsProvider())
    sig, profile = anpr.evaluate_plate_observation(
        pass_id="PASS-TEST-001",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-ANPR-01",
        plate_text="WB01",
        plate_confidence=0.35,
    )
    assert profile is None
    assert sig.plate == "UNREADABLE"
    assert sig.finding == "manual_plate_check"
    assert sig.metadata["manual_check_required"] is True


def test_plate_validator_accepts_wb_and_synthetic_formats() -> None:
    assert validate_indian_plate("WB-XX-1234")[0] is True
    assert validate_indian_plate("WB01AB1234")[0] is True
    assert normalize_plate_text("wb 02 cd 9012") == "WB02CD9012"
    assert validate_indian_plate("INVALID")[0] is False


def test_load_verification_overload_and_speed_confidence() -> None:
    svc = LoadVerificationService()
    normal_sig = svc.evaluate_load(
        pass_id="PASS-L1",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="WIM-VS-LANE1-01",
        measured_gvw_kg=33000,
        permitted_gvw_kg=35000,
        speed_kmh=35.0,
    )
    assert normal_sig.finding == "load_normal"
    assert normal_sig.score == 0.0

    crit_fast = svc.evaluate_load(
        pass_id="PASS-L2",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="WIM-VS-LANE1-01",
        measured_gvw_kg=43000,
        permitted_gvw_kg=35000,
        speed_kmh=65.0,
    )
    assert crit_fast.finding == "overload_critical"
    assert crit_fast.score >= 0.75
    assert crit_fast.confidence < normal_sig.confidence


def test_thermal_screening_asymmetry_and_recent_braking() -> None:
    svc = ThermalScreeningService()
    hot_sig = svc.evaluate_thermal_wheel(
        pass_id="PASS-T1",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-IR-01",
        left_wheel_temps_c=[125.0, 72.0],
        right_wheel_temps_c=[68.0, 70.0],
        ambient_temp_c=32.0,
        recent_braking=False,
    )
    assert hot_sig.module == "thermal_wheel"
    assert hot_sig.finding in ("brake_overheat_critical", "brake_thermal_critical_asymmetry")
    assert hot_sig.score >= 0.70

    dampened_sig = svc.evaluate_thermal_wheel(
        pass_id="PASS-T2",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-IR-01",
        left_wheel_temps_c=[125.0, 72.0],
        right_wheel_temps_c=[68.0, 70.0],
        ambient_temp_c=32.0,
        recent_braking=True,
    )
    assert dampened_sig.score < hot_sig.score


def test_risk_engine_penalizes_missing_signals_and_locks_human_review() -> None:
    anpr = ANPRService(records_provider=MockVehicleRecordsProvider())
    load_svc = LoadVerificationService()
    engine = RiskAssessmentEngine()

    anpr_sig, profile = anpr.evaluate_plate_observation(
        pass_id="PASS-R1",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-ANPR-01",
        plate_text="WB-XX-1234",
        plate_confidence=0.92,
    )
    load_sig = load_svc.evaluate_load(
        pass_id="PASS-R1",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="WIM-VS-LANE1-01",
        measured_gvw_kg=34000,
        permitted_gvw_kg=35000,
    )

    event: RiskEvent = engine.assess_pass(
        pass_id="PASS-R1",
        site_id="vidyasagar-setu-approach-east",
        signals=[anpr_sig, load_sig],
        vehicle_profile=profile,
    )
    assert event.requires_human_review is True
    assert "thermal_wheel" in event.missing_modules
    assert event.overall_confidence < 0.75
    assert any("missing signal" in line.lower() for line in event.explanation)


def test_unreadable_plate_routes_to_at_least_medium_review() -> None:
    anpr = ANPRService(records_provider=MockVehicleRecordsProvider())
    load_svc = LoadVerificationService()
    thermal_svc = ThermalScreeningService()
    engine = RiskAssessmentEngine()

    anpr_sig, profile = anpr.evaluate_plate_observation(
        pass_id="PASS-UNREAD-01",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-ANPR-01",
        plate_text=None,
        plate_confidence=0.20,
    )
    load_sig = load_svc.evaluate_load(
        pass_id="PASS-UNREAD-01",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="WIM-VS-LANE1-01",
        measured_gvw_kg=31000,
        permitted_gvw_kg=None,
    )
    therm_sig = thermal_svc.evaluate_thermal_wheel(
        pass_id="PASS-UNREAD-01",
        site_id="vidyasagar-setu-approach-east",
        sensor_id="CAM-VS-IR-01",
        left_wheel_temps_c=[58.0, 56.0],
        right_wheel_temps_c=[57.0, 55.0],
        ambient_temp_c=30.0,
    )
    event = engine.assess_pass(
        pass_id="PASS-UNREAD-01",
        site_id="vidyasagar-setu-approach-east",
        signals=[anpr_sig, load_sig, therm_sig],
        vehicle_profile=profile,
    )
    assert event.vehicle.plate == "UNREADABLE"
    assert event.risk_level in ("medium", "high")
