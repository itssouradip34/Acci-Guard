"""Synthetic Phase 0 & Phase 1 dataset generator for KRSIP.

Generates strictly fictional registration plates (WB-XX-####) and realistic
corridor scenarios (normal, overload, brake overheat/asymmetry, expired fitness,
unreadable ANPR, high-speed WIM, and missing-sensor passes).
"""

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

from services.anpr.detector import ANPRService
from services.common.config import load_pilot_site_config
from services.common.records_provider import MockVehicleRecordsProvider
from services.common.schemas import ModuleSignal, VehicleProfile
from services.vehicle_health.load.checker import LoadVerificationService
from services.vehicle_health.thermal.screener import ThermalScreeningService


@dataclass
class SyntheticPassSample:
    pass_id: str
    scenario: str
    condition: str
    expected_high_or_medium_risk: bool
    expected_overload: bool
    expected_thermal_anomaly: bool
    signals: List[ModuleSignal]
    profile: Optional[VehicleProfile]


def generate_synthetic_passes(count: int = 60, seed: int = 20261205) -> List[SyntheticPassSample]:
    rng = random.Random(seed)
    site_cfg = load_pilot_site_config()
    site_id = site_cfg.site.site_id
    records = MockVehicleRecordsProvider()
    anpr = ANPRService(records_provider=records)
    load_svc = LoadVerificationService()
    thermal_svc = ThermalScreeningService()

    plates = ["WB-XX-1234", "WB-XX-2401", "WB-XX-3890", "WB-XX-4512", "WB-XX-7710"]
    conditions = ["clear_day", "night_low_light", "monsoon_rain", "high_speed"]
    base_time = datetime(2026, 12, 8, 6, 0, 0, tzinfo=timezone.utc)
    samples: List[SyntheticPassSample] = []

    for idx in range(count):
        pass_id = f"PASS-VS-{idx + 1:04d}"
        plate = plates[idx % len(plates)]
        profile = records.lookup_by_plate(plate)
        assert profile is not None
        condition = conditions[idx % len(conditions)]
        ts = base_time + timedelta(minutes=idx * 4)

        # Pick scenario deterministically across distribution
        bucket = idx % 6
        speed_kmh = rng.uniform(48.0, 62.0) if condition == "high_speed" else rng.uniform(24.0, 42.0)
        ambient = rng.uniform(26.0, 36.0)

        plate_conf = 0.91 if condition != "monsoon_rain" else 0.80
        plate_input: Optional[str] = plate
        measured_gvw = profile.permitted_gvw_kg * rng.uniform(0.75, 0.96)
        left_temps = [ambient + rng.uniform(18.0, 32.0) for _ in range(3)]
        right_temps = [t + rng.uniform(-4.0, 4.0) for t in left_temps]
        recent_braking = False
        include_thermal = True
        include_load = True

        expected_overload = False
        expected_thermal = False

        if bucket == 0:
            scenario = "normal_transit"
        elif bucket == 1:
            scenario = "critical_overload"
            measured_gvw = profile.permitted_gvw_kg * rng.uniform(1.18, 1.35)
            expected_overload = True
        elif bucket == 2:
            scenario = "brake_overheat_asymmetry"
            left_temps = [ambient + 96.0, ambient + 40.0, ambient + 35.0]
            right_temps = [ambient + 38.0, ambient + 39.0, ambient + 34.0]
            expected_thermal = True
        elif bucket == 3:
            scenario = "combined_overload_and_brake_risk"
            measured_gvw = profile.permitted_gvw_kg * 1.22
            left_temps = [ambient + 92.0, ambient + 88.0, ambient + 45.0]
            right_temps = [ambient + 42.0, ambient + 41.0, ambient + 44.0]
            expected_overload = True
            expected_thermal = True
        elif bucket == 4:
            scenario = "unreadable_plate_manual_check"
            plate_input = None
            plate_conf = 0.34
            measured_gvw = profile.permitted_gvw_kg * 1.09
            expected_overload = True
        else:
            scenario = "missing_thermal_sensor"
            include_thermal = False
            recent_braking = True

        signals: List[ModuleSignal] = []

        anpr_sig, resolved_profile = anpr.evaluate_plate_observation(
            pass_id=pass_id,
            site_id=site_id,
            sensor_id=site_cfg.sensors.anpr_camera_id,
            plate_text=plate_input,
            plate_confidence=plate_conf,
            observed_category=profile.category,
        )
        anpr_sig.timestamp = ts
        signals.append(anpr_sig)

        if include_load:
            load_sig = load_svc.evaluate_load(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=site_cfg.sensors.wim_sensor_id,
                measured_gvw_kg=measured_gvw,
                permitted_gvw_kg=resolved_profile.permitted_gvw_kg if resolved_profile else None,
                speed_kmh=speed_kmh,
                plate=anpr_sig.plate,
            )
            load_sig.timestamp = ts + timedelta(seconds=1)
            signals.append(load_sig)

        if include_thermal:
            wheel_avg = (sum(left_temps) + sum(right_temps)) / max(1, len(left_temps) + len(right_temps))
            thermal_sig = thermal_svc.evaluate_thermal_wheel(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=site_cfg.sensors.thermal_camera_id,
                left_wheel_temps_c=left_temps,
                right_wheel_temps_c=right_temps,
                ambient_temp_c=ambient,
                vehicle_avg_temp_c=ambient + 18.0 if not expected_thermal else wheel_avg - 25.0,
                recent_braking=recent_braking,
                plate=anpr_sig.plate,
            )
            thermal_sig.timestamp = ts + timedelta(seconds=2)
            signals.append(thermal_sig)

            zone_temps = {
                "engine_area": ambient + rng.uniform(22.0, 35.0),
                "cargo_area": ambient + rng.uniform(5.0, 15.0),
                "tyres": max(left_temps) if expected_thermal else ambient + rng.uniform(16.0, 28.0),
                "brake_hub": max(left_temps) if expected_thermal else ambient + rng.uniform(20.0, 34.0),
                "exhaust": ambient + rng.uniform(40.0, 58.0),
            }
            tbody_sig = thermal_svc.evaluate_thermal_body(
                pass_id=pass_id,
                site_id=site_id,
                sensor_id=site_cfg.sensors.thermal_camera_id,
                zone_temps_c=zone_temps,
                ambient_temp_c=ambient,
                plate=anpr_sig.plate,
            )
            tbody_sig.timestamp = ts + timedelta(seconds=2)
            signals.append(tbody_sig)

        signals.append(
            ModuleSignal(
                pass_id=pass_id,
                timestamp=ts + timedelta(seconds=2),
                site_id=site_id,
                sensor_id=site_cfg.sensors.visible_camera_id,
                module="visual_wheel",
                finding="stub_visual_wheel_tread_wear_warning" if expected_thermal else "stub_visual_wheel_clear",
                score=0.45 if expected_thermal else 0.05,
                confidence=0.84,
                plate=anpr_sig.plate,
                model_version="stub",
                metadata={"stub": True, "model_version": "stub", "is_synthetic": True},
            )
        )
        signals.append(
            ModuleSignal(
                pass_id=pass_id,
                timestamp=ts + timedelta(seconds=2),
                site_id=site_id,
                sensor_id=site_cfg.sensors.visible_camera_id,
                module="visual_body",
                finding="stub_visual_body_clear",
                score=0.05,
                confidence=0.82,
                plate=anpr_sig.plate,
                model_version="stub",
                metadata={"stub": True, "model_version": "stub", "is_synthetic": True},
            )
        )

        has_compliance_issue = (
            resolved_profile is not None
            and (not resolved_profile.fitness_valid or not resolved_profile.insurance_valid)
        )
        expected_risk = expected_overload or expected_thermal or has_compliance_issue or (plate_input is None)

        samples.append(
            SyntheticPassSample(
                pass_id=pass_id,
                scenario=scenario,
                condition=condition,
                expected_high_or_medium_risk=expected_risk,
                expected_overload=expected_overload,
                expected_thermal_anomaly=expected_thermal,
                signals=signals,
                profile=resolved_profile,
            )
        )

    return samples
