# KRSIP Phase 1 Baseline Evaluation Report

- **Generated:** `2026-12-08T07:46:02.588945+00:00`
- **Dataset:** `synthetic_vidyasagar_setu_phase1` (`N = 120` synthetic passes)

## Summary Metrics

| Component | Precision | Recall | F1 | False Alarm Rate |
|---|---|---|---|---|
| **Risk Engine (Overall)** | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| **Load Verification** | 1.0000 | 0.6667 | 0.8000 | 0.0000 |
| **Thermal Screening** | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

## Condition Breakdown

| Condition | Precision | Recall | F1 | False Alarm Rate |
|---|---|---|---|---|
| `clear_day` | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| `high_speed` | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| `monsoon_rain` | 1.0000 | 1.0000 | 1.0000 | 0.0000 |
| `night_low_light` | 1.0000 | 1.0000 | 1.0000 | 0.0000 |

## Graceful Degradation Check (Missing Sensors)
- Mean confidence with all 3 pilot sensors: **0.8239**
- Mean confidence with missing sensor(s): **0.6696**

## Known Limitations & Failure Cases
- Total misclassified passes in synthetic run: **0** (sampled up to 10).
- Synthetic evaluation measures rule calibration and missing-signal behavior; real field precision/recall must be measured once Vidyasagar Setu pilot hardware and inspector outcomes are available.
