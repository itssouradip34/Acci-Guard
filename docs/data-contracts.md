# KRSIP Data Contracts

All external and inter-service payloads are validated with **Pydantic v2** models defined in `services/common/schemas.py`.

## Core Contracts

### 1. `VehicleProfile`
Retrieved via `VehicleRecordsProvider` (`services/common/records_provider.py`).
* `plate: str` — Normalized registration (synthetic demo format `WB-XX-1234` or `WB01AB1234`)
* `category: str` — e.g. `heavy_trailer`, `container_truck`, `oil_tanker`, `bus`, `lcv`
* `permitted_gvw_kg: int` — Legal gross vehicle weight
* `registration_year: int`
* `fitness_valid: bool`
* `puc_valid: bool`
* `insurance_valid: bool`
* `prior_verified_violations: int`
* `last_inspection_date: Optional[str]`

### 2. `ModuleSignal`
Published by independent screening modules (`anpr`, `load`, `thermal`, and future Phase 2 modules).
* `signal_id: UUID`
* `pass_id: str` — Correlates signals from the same vehicle crossing a checkpoint
* `timestamp: datetime` (UTC ISO-8601)
* `site_id: str`
* `sensor_id: str`
* `module: Literal["anpr", "load", "thermal", "wheel_vision", "body_condition", "smoke_flag", "acoustic"]`
* `finding: str` — Machine-readable summary (e.g. `overload_critical`, `brake_thermal_asymmetry`)
* `score: float` (`0.0` to `1.0`)
* `confidence: float` (`0.0` to `1.0`)
* `evidence_uri: Optional[str]`
* `metadata: dict[str, Any]` — Module-specific measurements (e.g. `measured_gvw_kg`, `left_temp_c`, `right_temp_c`)

### 3. `RiskEvent`
Emitted by `services/risk_engine/engine.py` per vehicle pass.
* `event_id: UUID`
* `pass_id: str`
* `timestamp: datetime`
* `site_id: str`
* `vehicle: VehicleSummary` (`plate`, `plate_confidence`, `category`)
* `signals: list[SignalSummary]`
* `missing_modules: list[str]`
* `risk_level: Literal["low", "medium", "high"]`
* `risk_score: float` (`0.0` to `1.0`)
* `overall_confidence: float` (`0.0` to `1.0`)
* `explanation: list[str]`
* `recommended_action: str`
* `requires_human_review: Literal[True]` (locked in Phase 1)
* `status: Literal["pending", "confirmed", "dismissed"]`

### 4. `OfficerAction`
Logged when an authenticated officer reviews an alert.
* `action_id: UUID`
* `event_id: UUID`
* `officer_id: str`
* `officer_role: str`
* `decision: Literal["confirmed", "dismissed", "note_only"]`
* `note: str`
* `inspection_outcome: Optional[str]`
* `created_at: datetime`
