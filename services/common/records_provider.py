"""Authorised vehicle records provider interface and synthetic mock implementation.

All real registry integrations (e.g. VAHAN / Parivahan) must implement
VehicleRecordsProvider behind formal API authorization.
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional

from .schemas import VehicleProfile
from .security import normalize_plate


class VehicleRecordsProvider(ABC):
    """Abstract interface for retrieving authorised vehicle registration data."""

    @abstractmethod
    def lookup_by_plate(self, plate: str) -> Optional[VehicleProfile]:
        """Return VehicleProfile for a plate, or None if not found."""


class MockVehicleRecordsProvider(VehicleRecordsProvider):
    """Deterministic synthetic vehicle registry for Phase 0 & Phase 1."""

    def __init__(self, extra_profiles: Optional[Dict[str, VehicleProfile]] = None) -> None:
        self._records: Dict[str, VehicleProfile] = {}
        for profile in _DEFAULT_SYNTHETIC_PROFILES:
            self._records[normalize_plate(profile.plate)] = profile
        if extra_profiles:
            for plate, profile in extra_profiles.items():
                self._records[normalize_plate(plate)] = profile

    def lookup_by_plate(self, plate: str) -> Optional[VehicleProfile]:
        norm = normalize_plate(plate)
        if not norm or norm == "UNREADABLE":
            return None
        return self._records.get(norm)

    def register_synthetic_profile(self, profile: VehicleProfile) -> None:
        self._records[normalize_plate(profile.plate)] = profile


_DEFAULT_SYNTHETIC_PROFILES = [
    VehicleProfile(
        plate="WB-XX-1234",
        category="heavy_trailer",
        permitted_gvw_kg=35000,
        registration_year=2017,
        fitness_valid=True,
        puc_valid=True,
        insurance_valid=True,
        prior_verified_violations=1,
        last_inspection_date="2026-08-14",
        axle_count=5,
        is_synthetic=True,
    ),
    VehicleProfile(
        plate="WB-XX-2401",
        category="container_truck",
        permitted_gvw_kg=28000,
        registration_year=2014,
        fitness_valid=False,
        puc_valid=False,
        insurance_valid=True,
        prior_verified_violations=3,
        last_inspection_date="2025-11-02",
        axle_count=4,
        is_synthetic=True,
    ),
    VehicleProfile(
        plate="WB-XX-3890",
        category="oil_tanker",
        permitted_gvw_kg=25000,
        registration_year=2019,
        fitness_valid=True,
        puc_valid=True,
        insurance_valid=True,
        prior_verified_violations=0,
        last_inspection_date="2026-10-20",
        axle_count=4,
        is_synthetic=True,
    ),
    VehicleProfile(
        plate="WB-XX-4512",
        category="multi_axle_trailer",
        permitted_gvw_kg=40000,
        registration_year=2012,
        fitness_valid=False,
        puc_valid=True,
        insurance_valid=False,
        prior_verified_violations=4,
        last_inspection_date="2025-05-19",
        axle_count=6,
        is_synthetic=True,
    ),
    VehicleProfile(
        plate="WB-XX-7710",
        category="bus",
        permitted_gvw_kg=16200,
        registration_year=2021,
        fitness_valid=True,
        puc_valid=True,
        insurance_valid=True,
        prior_verified_violations=0,
        last_inspection_date="2026-09-30",
        axle_count=2,
        is_synthetic=True,
    ),
]
