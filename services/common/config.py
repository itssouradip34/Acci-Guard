"""Configuration management for KRSIP.

Loads runtime environment settings and pilot-site YAML thresholds.
No screening thresholds are hardcoded in service logic.
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ANPRThresholds(BaseModel):
    min_plate_confidence: float = 0.75
    yolo_plate_conf: float = 0.25
    yolo_vehicle_conf: float = 0.25
    flag_low_confidence_for_manual_check: bool = True


class LoadThresholds(BaseModel):
    warning_overload_pct: float = 5.0
    critical_overload_pct: float = 15.0
    wim_speed_penalty_start_kmh: float = 45.0
    wim_base_confidence: float = 0.92


class ThermalThresholds(BaseModel):
    default_ambient_temp_c: float = 30.0
    warning_above_ambient_c: float = 55.0
    critical_above_ambient_c: float = 85.0
    warning_lr_delta_c: float = 20.0
    critical_lr_delta_c: float = 35.0
    recent_braking_dampening_factor: float = 0.80


class RiskLevelCutoffs(BaseModel):
    medium_min_score: float = 0.35
    high_min_score: float = 0.65


class RiskEngineThresholds(BaseModel):
    weights: Dict[str, float] = Field(
        default_factory=lambda: {"thermal": 0.40, "load": 0.35, "anpr_records": 0.25}
    )
    expected_pilot_modules: List[str] = Field(
        default_factory=lambda: ["anpr", "load", "thermal"]
    )
    missing_signal_confidence_penalty: float = 0.22
    risk_levels: RiskLevelCutoffs = Field(default_factory=RiskLevelCutoffs)
    requires_human_review_locked: bool = True


class SiteMetadata(BaseModel):
    site_id: str = "vidyasagar-setu-approach-east"
    name: str = "Vidyasagar Setu (Second Hooghly Bridge) - Kolkata Approach"
    corridor: str = "AJC Bose Road -> Vidyasagar Setu Toll Plaza Approach"
    latitude: float = 22.5562
    longitude: float = 88.3292
    protected_segment: str = "Vidyasagar Setu Main Span"
    active_phase: int = 1


class SensorInventory(BaseModel):
    anpr_camera_id: str = "CAM-VS-ANPR-01"
    thermal_camera_id: str = "CAM-VS-IR-01"
    wim_sensor_id: str = "WIM-VS-LANE1-01"


class ThresholdsConfig(BaseModel):
    anpr: ANPRThresholds = Field(default_factory=ANPRThresholds)
    load: LoadThresholds = Field(default_factory=LoadThresholds)
    thermal: ThermalThresholds = Field(default_factory=ThermalThresholds)
    risk_engine: RiskEngineThresholds = Field(default_factory=RiskEngineThresholds)


class RetentionConfig(BaseModel):
    media_ttl_days: int = 14
    confirmed_incident_ttl_days: int = 365


class PilotSiteConfig(BaseModel):
    site: SiteMetadata = Field(default_factory=SiteMetadata)
    sensors: SensorInventory = Field(default_factory=SensorInventory)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)


class AppSettings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_prefix="KRSIP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    site_config: str = "config/pilot_site.yaml"
    database_url: str = "sqlite:///./krsip_local.db"
    event_bus: str = "memory"
    redis_url: str = "redis://localhost:6379/0"

    # Security settings
    jwt_secret: str = "dev-only-change-before-deployment-krsip-2026"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    audit_signing_key: str = "dev-only-audit-hmac-key-change-in-prod"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    sensor_ingest_key: str = "dev-sensor-ingest-key-pilot-01"

    # Privacy & retention
    media_retention_days: int = 14
    mask_plates_for_readonly: bool = True

    # Model paths (uses ResQ-Guard YOLO weights copied into ./models or D:\ResQGuard 2.0)
    model_dir: str = "./models"
    plate_model_path: str = "./models/license_plate_yolov8.pt"
    vehicle_model_path: str = "./models/best.pt"
    anpr_use_yolo: bool = True
    anpr_use_ocr: bool = False

    # Authorised records provider
    records_provider: str = "mock"

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        if "*" in origins and self.env.lower() == "production":
            raise ValueError("Wildcard CORS origins are prohibited in production.")
        return origins

    def validate_production_security(self) -> None:
        if self.env.lower() == "production":
            if "dev-only" in self.jwt_secret or len(self.jwt_secret) < 32:
                raise RuntimeError("Insecure KRSIP_JWT_SECRET in production environment.")
            if "dev-only" in self.audit_signing_key or len(self.audit_signing_key) < 32:
                raise RuntimeError("Insecure KRSIP_AUDIT_SIGNING_KEY in production environment.")


def load_pilot_site_config(path: str | Path | None = None) -> PilotSiteConfig:
    """Loads pilot site thresholds from YAML, falling back to documented defaults."""
    target = Path(path or get_settings().site_config)
    if not target.exists():
        return PilotSiteConfig()
    with target.open("r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh) or {}
    return PilotSiteConfig.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    settings = AppSettings()
    settings.validate_production_security()
    return settings
