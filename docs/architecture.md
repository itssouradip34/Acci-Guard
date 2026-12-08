# KRSIP System Architecture

```
DATA ACQUISITION (Pilot Site: Vidyasagar Setu Approach)
  ANPR Camera | Thermal IR Camera | Weigh-in-Motion (WIM) | Authorised Records API (Mock)
        |
        v
MODULE LAYER (Independent Services, Typed Contracts)
  [services/anpr]               -> ModuleSignal (plate, confidence, record flags)
  [services/vehicle_health/load]-> ModuleSignal (GVW overload margin, confidence)
  [services/vehicle_health/thermal] -> ModuleSignal (ambient-adjusted temp + L/R delta)
        | (Typed events via EventBus; modules never call each other directly)
        v
RISK ASSESSMENT ENGINE (services/risk_engine)
  Weighted Rule Fusion + Missing-Signal Confidence Penalty + Plain-Language Explanation
        |
        v
ACTION & OVERSIGHT LAYER (services/api + dashboard)
  JWT/RBAC Auth -> Alert Queue -> Human Officer Confirm / Dismiss / Note -> Immutable Audit Log
                                -> Optional Outbound Event Hook to ResQRoute
```

## Key Architectural Invariants
1. **Service Isolation:** Screening modules emit `ModuleSignal` payloads and never invoke sibling modules directly.
2. **Missing Signals Reduce Confidence:** If `thermal` or `load` is absent from a vehicle pass, the risk engine applies `missing_signal_confidence_penalty` and explicitly notes the missing modality instead of assuming "normal".
3. **Human-in-the-Loop Lock:** `requires_human_review` defaults to `True` and cannot be disabled in Phase 1.
4. **No Plate Fabrication:** Low-confidence or unreadable ANPR reads emit a `manual_plate_check` signal instead of guessing a registration string.
