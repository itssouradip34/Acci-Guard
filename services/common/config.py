"""Configuration management for KRSIP.

Loads runtime environment settings and pilot-site YAML thresholds.
Validates separate plate encryption and HMAC keys at startup.
"""

import base64
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger("krsip.config")

DEFAULT_BODY_ZONES: List[str] = [
    "engine_area",
    "cargo_area",
    "tyres",
    "brake_hub",
    "exhaust",
]


class BodyZoneThreshold(BaseModel):
    warning_above_ambient_c: float = 40.0
    critical_above_ambient_c: float = 70.0
    visual_defect_warning_score: float = 0.45
    visual_defect_critical_score: float = 0.75


class HomographyCalibration(BaseModel):
    calibration_id: str = "synthetic-homography-v1"
    calibrated: bool = False
    visible_resolution: Tuple[int, int] = (640, 480)
    thermal_resolution: Tuple[int, int] = (384, 288)
    matrix_3x3: List[List[float]] = Field(
        default_factory=lambda: [
            [0.6, 0.0, 0.0],
            [0.0, 0.6, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    notes: Optional[str] = None

    @field_validator("matrix_3x3")
    @classmethod
    def validate_matrix_shape(cls, value: List[List[float]]) -> List[List[float]]:
        if len(value) != 3 or any(len(row) != 3 for row in value):
            raise ValueError("homography matrix_3x3 must have shape 3x3.")
        return [[float(cell) for cell in row] for row in value]


class ANPRThresholds(BaseModel):
    min_plate_confidence: float = 0.75
    yolo_plate_conf: float = 0.25
    yolo_vehicle_conf: float = 0.25
    imgsz: int = 640
    flag_low_confidence_for_manual_check: bool = True
    ocr_agreement_confidence_bonus: float = 0.0
    ocr_disagreement_confidence_multiplier: float = 0.60
    ocr_disagreement_score: float = 0.55
    ocr_single_engine_confidence_multiplier: float = 0.70
    ocr_single_read_confidence_multiplier: float = 0.85
    ocr_unverified_confidence_fallback: float = 0.25
    fast_plate_ocr_model: str = "cct-s-v2-global-model"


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
    warning_vs_vehicle_avg_c: float = 28.0
    critical_vs_vehicle_avg_c: float = 55.0
    recent_braking_dampening_factor: float = 0.80


class SmokeThresholds(BaseModel):
    yolo_smoke_conf: float = 0.30
    imgsz: int = 640
    vehicle_smoke_iou_min: float = 0.05
    temporal_window_frames: int = 5
    min_confirm_frames: int = 3


class AcousticThresholds(BaseModel):
    sample_rate_hz: int = 16000
    n_mels: int = 64
    anomaly_warning_score: float = 0.45
    anomaly_critical_score: float = 0.75


class ThermalVisionThresholds(BaseModel):
    wheel_conf_threshold: float = 0.30
    imgsz: int = 640
    temp_percentile: float = 95.0
    patchcore_anomaly_threshold: float = 0.55


RoadContextType = Literal["straight", "normal_bend", "sharp_bend", "bridge"]


def _default_body_zone_thresholds(
    *, scale: float = 1.0
) -> Dict[str, BodyZoneThreshold]:
    """Build configurable per-zone thresholds scaled by road-context strictness."""
    base = {
        "engine_area": (45.0, 75.0, 0.50, 0.78),
        "cargo_area": (30.0, 55.0, 0.45, 0.74),
        "tyres": (40.0, 68.0, 0.40, 0.72),
        "brake_hub": (55.0, 85.0, 0.40, 0.70),
        "exhaust": (75.0, 115.0, 0.50, 0.80),
    }
    return {
        zone: BodyZoneThreshold(
            warning_above_ambient_c=round(warn_c * scale, 1),
            critical_above_ambient_c=round(crit_c * scale, 1),
            visual_defect_warning_score=round(max(0.25, min(0.85, v_warn * scale)), 2),
            visual_defect_critical_score=round(max(0.45, min(0.95, v_crit * scale)), 2),
        )
        for zone, (warn_c, crit_c, v_warn, v_crit) in base.items()
    }


class RoadContextThresholdProfile(BaseModel):
    calibrated: bool = False
    medium_min_score: float = 0.35
    high_min_score: float = 0.65
    severe_single_module_score: float = 0.80
    weights: Optional[Dict[str, float]] = None
    body_zone_thresholds: Dict[str, BodyZoneThreshold] = Field(
        default_factory=_default_body_zone_thresholds
    )


class SiteRuleOverride(BaseModel):
    ruleset_version: Optional[str] = None
    calibrated: Optional[bool] = None
    road_context: Optional[RoadContextType] = None
    expected_modules: Optional[List[str]] = None
    weights: Optional[Dict[str, float]] = None
    risk_levels: Optional["RiskLevelCutoffs"] = None
    severe_single_module_score: Optional[float] = None


class RiskLevelCutoffs(BaseModel):
    medium_min_score: float = 0.35
    high_min_score: float = 0.65


def _default_road_context_profiles() -> Dict[RoadContextType, RoadContextThresholdProfile]:
    return {
        "straight": RoadContextThresholdProfile(
            calibrated=False,
            medium_min_score=0.48,
            high_min_score=0.78,
            severe_single_module_score=0.85,
            body_zone_thresholds=_default_body_zone_thresholds(scale=1.08),
        ),
        "normal_bend": RoadContextThresholdProfile(
            calibrated=False,
            medium_min_score=0.40,
            high_min_score=0.70,
            severe_single_module_score=0.82,
            body_zone_thresholds=_default_body_zone_thresholds(scale=1.0),
        ),
        "sharp_bend": RoadContextThresholdProfile(
            calibrated=False,
            medium_min_score=0.33,
            high_min_score=0.62,
            severe_single_module_score=0.78,
            body_zone_thresholds=_default_body_zone_thresholds(scale=0.90),
        ),
        "bridge": RoadContextThresholdProfile(
            calibrated=False,
            medium_min_score=0.30,
            high_min_score=0.58,
            severe_single_module_score=0.75,
            body_zone_thresholds=_default_body_zone_thresholds(scale=0.85),
        ),
    }


class RiskEngineThresholds(BaseModel):
    ruleset_version: str = "phase1-rules-v1.1"
    calibrated: bool = False
    weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "thermal_wheel": 0.20,
            "thermal_body": 0.15,
            "visual_wheel": 0.10,
            "visual_body": 0.10,
            "load": 0.25,
            "anpr_records": 0.20,
            "smoke_flag": 0.10,
            "acoustic": 0.10,
        }
    )
    expected_pilot_modules: List[str] = Field(
        default_factory=lambda: [
            "anpr",
            "load",
            "thermal_wheel",
            "thermal_body",
            "visual_wheel",
            "visual_body",
        ]
    )
    optional_modules: List[str] = Field(
        default_factory=lambda: ["smoke_flag", "acoustic"]
    )
    missing_signal_confidence_penalty: float = 0.12
    risk_levels: RiskLevelCutoffs = Field(default_factory=RiskLevelCutoffs)
    road_context_profiles: Dict[RoadContextType, RoadContextThresholdProfile] = Field(
        default_factory=_default_road_context_profiles
    )
    site_overrides: Dict[str, SiteRuleOverride] = Field(default_factory=dict)
    requires_human_review_locked: bool = True

    @model_validator(mode="after")
    def validate_weights_with_defaults(self) -> "RiskEngineThresholds":
        defaults = {
            "thermal_wheel": 0.20,
            "thermal_body": 0.15,
            "visual_wheel": 0.10,
            "visual_body": 0.10,
            "load": 0.25,
            "anpr_records": 0.20,
            "smoke_flag": 0.10,
            "acoustic": 0.10,
        }
        missing_keys = [k for k in defaults if k not in self.weights]
        if missing_keys:
            logger.warning(
                "RiskEngineThresholds.weights missing keys %s; applying documented defaults.",
                missing_keys,
            )
            for k in missing_keys:
                self.weights[k] = defaults[k]
        return self


class RoadContext(BaseModel):
    context_type: RoadContextType = "bridge"
    bridge_or_flyover_type: str = "cable_stayed_bridge_approach"
    speed_limit_kmh: int = 40
    lane_count: int = 3
    approach_gradient_pct: float = 3.5
    heavy_vehicle_restriction_hours: str = "06:00-22:00 restricted"
    notes: Optional[str] = None


class SiteMetadata(BaseModel):
    site_id: str = "vidyasagar-setu-approach-east"
    name: str = "Vidyasagar Setu (Second Hooghly Bridge) - Kolkata Approach"
    corridor: str = "AJC Bose Road -> Vidyasagar Setu Toll Plaza Approach"
    latitude: float = 22.5562
    longitude: float = 88.3292
    protected_segment: str = "Vidyasagar Setu Main Span"
    active_phase: int = 1
    road_context: RoadContext = Field(default_factory=RoadContext)
    body_zones: List[str] = Field(default_factory=lambda: list(DEFAULT_BODY_ZONES))
    homography_calibration: HomographyCalibration = Field(
        default_factory=HomographyCalibration
    )


class SensorInventory(BaseModel):
    anpr_camera_id: str = "CAM-VS-ANPR-01"
    thermal_camera_id: str = "CAM-VS-IR-01"
    wim_sensor_id: str = "WIM-VS-LANE1-01"
    visible_camera_id: str = "CAM-VS-VIS-01"

    def expected_modules(self) -> List[str]:
        modules: List[str] = []
        if self.anpr_camera_id:
            modules.append("anpr")
        if self.wim_sensor_id:
            modules.append("load")
        if self.thermal_camera_id:
            modules.extend(["thermal_wheel", "thermal_body"])
        if self.visible_camera_id or self.anpr_camera_id:
            modules.extend(["visual_wheel", "visual_body"])
        return modules


class ThresholdsConfig(BaseModel):
    anpr: ANPRThresholds = Field(default_factory=ANPRThresholds)
    load: LoadThresholds = Field(default_factory=LoadThresholds)
    thermal: ThermalThresholds = Field(default_factory=ThermalThresholds)
    smoke: SmokeThresholds = Field(default_factory=SmokeThresholds)
    acoustic: AcousticThresholds = Field(default_factory=AcousticThresholds)
    thermal_vision: ThermalVisionThresholds = Field(default_factory=ThermalVisionThresholds)
    risk_engine: RiskEngineThresholds = Field(default_factory=RiskEngineThresholds)


class RetentionConfig(BaseModel):
    media_ttl_days: int = 14
    confirmed_incident_ttl_days: int = 365


class SiteDefinition(BaseModel):
    site_id: str
    name: str
    corridor: str
    protected_segment: str
    latitude: float
    longitude: float
    active_phase: int = 2
    road_context: RoadContext = Field(default_factory=RoadContext)
    sensors: SensorInventory = Field(default_factory=SensorInventory)
    body_zones: List[str] = Field(default_factory=lambda: list(DEFAULT_BODY_ZONES))
    homography_calibration: HomographyCalibration = Field(
        default_factory=HomographyCalibration
    )


class RiskRulesCatalog(BaseModel):
    config_version: str = "3.0.0"
    ruleset_version: str = "krsip-rules-v3.0"
    calibrated: bool = False
    road_context_profiles: Dict[RoadContextType, RoadContextThresholdProfile] = Field(
        default_factory=_default_road_context_profiles
    )
    sites: List[SiteDefinition] = Field(default_factory=list)
    site_overrides: Dict[str, SiteRuleOverride] = Field(default_factory=dict)


class PilotSiteConfig(BaseModel):
    site: SiteMetadata = Field(default_factory=SiteMetadata)
    sensors: SensorInventory = Field(default_factory=SensorInventory)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    retention: RetentionConfig = Field(default_factory=RetentionConfig)


def decode_key_bytes(raw_key: str, *, min_bytes: int = 32) -> bytes:
    """Decode base64/urlsafe or hex key material and enforce minimum byte length."""
    cleaned = raw_key.strip()
    if not cleaned:
        raise RuntimeError("Missing cryptographic key material.")
    # Try hex first if exact hex length
    if len(cleaned) >= min_bytes * 2 and all(c in "0123456789abcdefABCDEF" for c in cleaned):
        raw_bytes = bytes.fromhex(cleaned)
    else:
        padded = cleaned + "=" * (-len(cleaned) % 4)
        try:
            raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        except Exception:
            raw_bytes = cleaned.encode("utf-8")
    if len(raw_bytes) < min_bytes:
        raise RuntimeError(f"Cryptographic key must decode to at least {min_bytes} bytes.")
    return raw_bytes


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
    risk_rules_config: str = "config/risk_rules_v3.yaml"
    database_url: str = "sqlite:///./krsip_local.db"
    event_bus: str = "memory"
    pass_staging: str = "memory"  # memory | redis
    staging_ttl_seconds: int = 15
    maintenance_interval_seconds: int = 30
    redis_url: str = "redis://localhost:6379/0"
    seed_demo: bool = False

    # Object Storage (MinIO S3-compatible)
    object_storage: str = "memory"  # memory | minio
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin_change_me"
    minio_bucket: str = "krsip-evidence"
    minio_secure: bool = False

    # Security & Separate Cryptographic Keys (MUST be provided and distinct)
    jwt_secret: str = "dev-only-change-before-deployment-krsip-2026"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    audit_signing_key: str = "dev-only-audit-hmac-key-change-in-prod"
    plate_encryption_key: str = ""
    plate_encryption_key_id: str = ""
    plate_hmac_key: str = ""
    plate_hmac_key_id: str = ""
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    sensor_ingest_key: str = "dev-sensor-ingest-key-pilot-01"
    site_sensor_keys: str = ""

    # Privacy & retention
    media_retention_days: int = 14
    mask_plates_for_readonly: bool = True

    # Model registry & detector settings
    detector_family: Literal["yolo12", "yolo11", "yolov8"] = "yolo12"
    device: str = "cpu"
    model_dir: str = "./models"
    plate_model_path: str = "./models/plate_yolo12s.pt"
    vehicle_model_path: str = "./models/best.pt"
    smoke_model_path: str = "./models/smoke_yolo12s.pt"
    wheel_thermal_model_path: str = "./models/wheel_thermal_yolo12s.pt"
    plate_ocr_primary: str = "fast_plate_ocr"
    plate_ocr_secondary: str = "easyocr"
    anpr_use_yolo: bool = True
    anpr_use_ocr: bool = False
    enable_smoke: bool = False
    enable_acoustic: bool = False
    enable_thermal_vision: bool = False

    # Authorised records provider
    records_provider: str = "mock"

    # Milestone 2 ingestion size, dimension, duration, rate-limit & worker settings
    ingest_max_image_bytes: int = 10 * 1024 * 1024
    ingest_max_thermal_bytes: int = 10 * 1024 * 1024
    ingest_max_audio_bytes: int = 20 * 1024 * 1024
    ingest_max_video_bytes: int = 50 * 1024 * 1024

    ingest_min_image_width: int = 16
    ingest_min_image_height: int = 16
    ingest_max_image_width: int = 8192
    ingest_max_image_height: int = 8192
    ingest_max_image_pixels: int = 24_000_000

    ingest_min_video_width: int = 16
    ingest_min_video_height: int = 16
    ingest_max_video_width: int = 3840
    ingest_max_video_height: int = 2160
    ingest_min_video_duration_seconds: float = 0.05
    ingest_max_video_duration_seconds: float = 120.0

    ingest_rate_limit_per_site: int = 60
    ingest_rate_limit_window_seconds: int = 60

    # Milestone 4 subprocess decode bounds & reliable queue limits
    ingest_decode_timeout_seconds: float = 5.0
    ingest_decode_memory_mb: int = 512
    queue_visibility_timeout_seconds: float = 30.0
    queue_max_job_bytes: int = 15 * 1024 * 1024
    queue_enforce_redis_noeviction: bool = True

    worker_mode: Literal["stub", "disabled"] = "stub"
    auth_mode: Literal["demo_pilot", "oidc_external"] = "demo_pilot"
    allow_demo_users: Optional[bool] = None
    device_spool_key: str = ""

    @property
    def cors_origin_list(self) -> List[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        if "*" in origins and self.env.lower() == "production":
            raise ValueError("Wildcard CORS origins are prohibited in production.")
        return origins

    def validate_startup_security(self) -> None:
        if not self.plate_encryption_key.strip() or not self.plate_encryption_key_id.strip():
            raise RuntimeError(
                "Missing KRSIP_PLATE_ENCRYPTION_KEY or KRSIP_PLATE_ENCRYPTION_KEY_ID at startup."
            )
        if not self.plate_hmac_key.strip() or not self.plate_hmac_key_id.strip():
            raise RuntimeError(
                "Missing KRSIP_PLATE_HMAC_KEY or KRSIP_PLATE_HMAC_KEY_ID at startup."
            )
        enc_bytes = decode_key_bytes(self.plate_encryption_key, min_bytes=32)
        hmac_bytes = decode_key_bytes(self.plate_hmac_key, min_bytes=32)
        if enc_bytes == hmac_bytes:
            raise RuntimeError(
                "KRSIP_PLATE_ENCRYPTION_KEY and KRSIP_PLATE_HMAC_KEY must be distinct keys."
            )
        if not self.jwt_secret.strip() or not self.audit_signing_key.strip():
            raise RuntimeError("Missing KRSIP_JWT_SECRET or KRSIP_AUDIT_SIGNING_KEY at startup.")

        if self.env.lower() == "production":
            if self.worker_mode == "stub":
                raise RuntimeError(
                    "Stub worker analyzers are prohibited when KRSIP_ENV=production. "
                    "Configure production models or set KRSIP_WORKER_MODE=disabled."
                )
            if self.auth_mode == "demo_pilot" or self.allow_demo_users is True:
                raise RuntimeError(
                    "Demo/pilot users are prohibited when KRSIP_ENV=production. "
                    "Set KRSIP_AUTH_MODE=oidc_external and ensure KRSIP_ALLOW_DEMO_USERS is false."
                )
            if "dev-only" in self.jwt_secret or len(self.jwt_secret) < 32:
                raise RuntimeError("Insecure KRSIP_JWT_SECRET in production environment.")
            if "dev-only" in self.audit_signing_key or len(self.audit_signing_key) < 32:
                raise RuntimeError("Insecure KRSIP_AUDIT_SIGNING_KEY in production environment.")


def load_risk_rules_catalog(path: str | Path | None = None) -> RiskRulesCatalog:
    """Load versioned per-site and per-road-context risk engine rules YAML."""
    target = Path(path or get_settings().risk_rules_config)
    if not target.exists():
        return RiskRulesCatalog()
    with target.open("r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh) or {}
    return RiskRulesCatalog.model_validate(raw)


def load_pilot_site_config(path: str | Path | None = None) -> PilotSiteConfig:
    """Loads pilot site thresholds from YAML and merges versioned context rules."""
    target = Path(path or get_settings().site_config)
    if target.exists():
        with target.open("r", encoding="utf-8") as fh:
            raw: Dict[str, Any] = yaml.safe_load(fh) or {}
        cfg = PilotSiteConfig.model_validate(raw)
    else:
        cfg = PilotSiteConfig()

    catalog = load_risk_rules_catalog()
    cfg.thresholds.risk_engine.calibrated = catalog.calibrated
    if catalog.road_context_profiles:
        merged_profiles = dict(cfg.thresholds.risk_engine.road_context_profiles)
        merged_profiles.update(catalog.road_context_profiles)
        cfg.thresholds.risk_engine.road_context_profiles = merged_profiles
    if catalog.site_overrides:
        merged_overrides = dict(catalog.site_overrides)
        merged_overrides.update(cfg.thresholds.risk_engine.site_overrides)
        cfg.thresholds.risk_engine.site_overrides = merged_overrides
    for s_def in catalog.sites:
        if s_def.site_id == cfg.site.site_id:
            cfg.site.body_zones = list(s_def.body_zones)
            cfg.site.homography_calibration = s_def.homography_calibration
    return cfg


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    settings = AppSettings()
    settings.validate_startup_security()
    return settings
