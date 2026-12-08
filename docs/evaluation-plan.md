# KRSIP Evaluation Plan

No module is considered shippable without an evaluation report saved under `eval/reports/`.

## 1. Metrics Tracked
* **Precision**, **Recall**, **F1 Score**, and **False Alarm Rate (FAR)** against ground-truth risk labels.
* **Module-level metrics:**
  * ANPR plate recognition / flag accuracy (and abstention rate on unreadable plates).
  * Load verification overload precision & recall across speed bands (`<= 45 km/h` vs `> 45 km/h`).
  * Thermal brake screening precision & recall under varying ambient temperatures (`22°C`–`42°C`) and recent braking conditions.
* **Live Operational Proxy:** Officer confirmation vs. dismissal ratio per module and per site.

## 2. Test Conditions Matrix
Every module evaluation must report behavior across:
1. Clear daytime, normal speed (`25–45 km/h`)
2. Night / low visibility
3. Heavy monsoon rain / degraded sensor confidence
4. High-speed pass (`> 45 km/h`, WIM confidence degradation)
5. Missing sensor modality (graceful confidence reduction check)

## 3. Running the Baseline Evaluation
```powershell
python -m eval.harness.run_eval
```
Outputs markdown and JSON evaluation reports in `eval/reports/`.
