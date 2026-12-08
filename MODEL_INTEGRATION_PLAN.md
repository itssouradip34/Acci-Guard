# KRSIP Model Selection and Integration Plan

Target repo: `itssouradip34/Acci-Guard` (KRSIP Phase 0/1). Read together with `PROJECT_SPEC.md` and `PRD.md`.

Goal: for each problem (ANPR, smoke, sound, thermal) integrate **two independent models**, move all YOLO use to **YOLOv12**, and keep the existing contracts (`ModuleSignal`, `RiskEvent`, human review always on).

---

## 1. What the repo does today (verified from the code)

| Area | Current state |
|---|---|
| Detector | `services/anpr/detector.py` loads `models/license_plate_yolov8.pt` and `models/best.pt` (YOLOv8, from ResQ-Guard) via Ultralytics. `device="cpu"` is hardcoded in `detect_plate_regions`. |
| OCR | EasyOCR, lazy-loaded; `KRSIP_ANPR_USE_OCR=false` by default. `plate_validator.py` checks Indian plate format. |
| Vehicle model | `vehicle_model_path` is loaded but never used in inference (only the plate model is called in `screen_frame`). Confirm what `best.pt` actually detects before relying on it. |
| Thermal | `ThermalScreeningService.evaluate_thermal` takes **lists of left/right wheel temperatures** as numbers. Nothing yet turns a thermal *image* into those numbers. |
| Load | `services/vehicle_health/load/checker.py` (WIM). |
| Smoke / acoustic / wheel_vision | `ModuleName` in `schemas.py` already allows `smoke_flag`, `acoustic`, `wheel_vision`. `acoustic/` and `wheel_vision/` are empty stubs. There is no `smoke/` folder. |
| Risk engine | `engine.py` weights: thermal 0.40, load 0.35, anpr 0.25. **Any other module falls back to weight 0.20** (`weight_map.get(mod_name, 0.20)`), so new modules would silently get an unreviewed weight. `expected_pilot_modules` is `[anpr, load, thermal]`; each missing one costs 0.22 confidence. |
| API | `POST /api/v1/signals` (sensor key), `POST /api/v1/anpr/screen-image`, `POST /api/v1/demo/simulate-pass`. Persistence and risk assessment go through `_persist_and_assess_signal`. |
| Config | Thresholds live in `config/pilot_site.yaml`, parsed by Pydantic models in `services/common/config.py`. Keep this pattern. |

---

## 2. YOLOv12: what to know before switching

You asked for YOLOv12 everywhere. It is supported in Ultralytics, with these facts and trade-offs:

- Ultralytics publishes **detection-only** pretrained weights (`yolo12n/s/m/l/x.pt`). Segmentation, pose, classification and OBB variants have configs but no pretrained weights.
- Ultralytics describes YOLO12 as a community-driven release that may show training instability, higher memory use and slower CPU throughput, and recommends YOLO11 or YOLO26 for most production workloads. An Ultralytics team reply on their forum puts CPU speed at roughly 2-3x slower than other models.
- Your code runs on **CPU** (`device="cpu"`). That is exactly where YOLO12 is weakest. Benchmark on your target hardware before committing. A GPU or an edge accelerator at the pilot site changes this.
- **You cannot convert** `license_plate_yolov8.pt` or `best.pt` to YOLOv12. You must retrain (fine-tune from `yolo12n.pt` / `yolo12s.pt`) on your plate and vehicle data.
- Licence: YOLO12 is AGPL-3.0. Check what that means for a government deployment, or get an enterprise licence from Ultralytics.

**Recommendation:** implement the detector behind a config switch (`KRSIP_DETECTOR_FAMILY=yolo12`) so you can fall back to `yolo11` with one line if latency or training stability is a problem. YOLO12 is the default as you requested.

Upgrade Ultralytics (the repo pins `>=8.3.0`; YOLO12 needs a newer 8.3.x release, so set `ultralytics>=8.3.78` and verify with `YOLO("yolo12n.pt")`).

---

## 3. Two models per problem

### 3.1 ANPR (plate detection + OCR)

| Role | Model | Why |
|---|---|---|
| **A (primary)** | YOLO12s plate detector (fine-tuned on Indian plates) + `fast-plate-ocr` (`cct-s-v2-global-model`, ONNX) | `fast-plate-ocr` is a plate-specialised OCR that expects cropped plates and has per-character confidences. Its global model was trained on plates from 65+ countries and reports about 93% plate accuracy on its own benchmark (not Indian-specific). |
| **B (cross-check)** | YOLO12 plate detector + EasyOCR (already in repo) | Independent OCR engine. Disagreement between A and B lowers confidence and routes to manual check. |

Alternative detector for B if you want diversity: `fast-alpr`'s bundled YOLOv9-t plate model (MIT, 65+ countries). Not YOLO12, so only use it if you relax the "YOLO12 only" rule for this one cross-check.

**Combination rule:** run both OCRs on the same crop. If normalised text matches and passes `validate_indian_plate`, confidence = min of the two. If they differ, take the one that passes the validator; if neither or both pass with different text, output `manual_plate_check` (already FR-3 behaviour). Never guess.

**Needed data:** Indian plates (HSRP and older formats, dirty, angled, night). Fine-tune the OCR on Indian plates before trusting the global model.

### 3.2 Smoke (visible exhaust flag)

| Role | Model | Why |
|---|---|---|
| **A (frame detector)** | YOLO12 fine-tuned for smoke + vehicle classes | Fast per-frame detection. Public data to start: the LaSSoV / CoDeS smoky-vehicle dataset (75,000 annotated images, 163 videos; check that the code/data are actually released and the licence, repo `pengxj/smokyvehicle`) and the Roboflow "smoke vehicles" dataset. |
| **B (temporal verifier)** | CoDeS-style second stage: smoke-to-vehicle matching (IoU) + small 3D CNN over a short clip | Cuts false positives. The literature notes vehicle motion shadows look like black smoke, and that detectors miss small smoke or fail to link smoke to the right vehicle in dense traffic. The temporal and matching stages address this. |

Alternative B: MGSNet (YOLOv5s-based, lightweight) if CoDeS code is not available. Treat its published accuracy as self-collected-data results, not a guarantee for your cameras.

**Output rule:** the module emits `finding="visible_smoke_check_required"` at most. It must never claim an emission violation. PUC and real opacity measurement stay the authoritative route.

### 3.3 Sound (acoustic anomaly)

| Role | Model | Why |
|---|---|---|
| **A** | Audio Spectrogram Transformer (e.g. HF `MIT/ast-finetuned-audioset-10-10-0.4593`) fine-tuned on engine-fault audio | Strong pretrained audio features; transfer learning helps with small fault datasets. |
| **B** | Compact CNN/CRNN on log-mel spectrograms trained from scratch (or a BiGRU-Transformer hybrid) | A Chalmers thesis on truck steering faults found a compact CNN from scratch matched the best pretrained PANN variant, with a much smaller footprint. Good for edge, and a useful independent second opinion. |

Datasets to evaluate (check availability and licences): the engine-fault sound event dataset from the ACV Auctions paper (10 fault types, 2,643 samples, 232 vehicle models), the public internal-combustion-engine sound dataset (12 fault subclasses), and the CarFaultNet study. These were recorded in controlled conditions (parked, idling), **not** from passing trucks at speed.

**Honest status:** roadside acoustics at speed in traffic is unproven. Treat sound as a Phase 2 experiment and gate it behind a feature flag. Compare against **vehicle-class baselines**, never one global "normal".

### 3.4 Thermal (brakes and wheel hubs)

| Role | Model | Why |
|---|---|---|
| **A (supervised)** | YOLO12 wheel/hub detector on thermal frames, followed by temperature extraction at each box, feeding the existing `ThermalScreeningService` | Turns an image into the left/right wheel temperature lists the service already expects. Start from public thermal datasets (e.g. FLIR ADAS) for vehicle detection, then label wheels and hubs yourself. |
| **B (unsupervised)** | `anomalib` PatchCore trained on **normal** wheel/brake crops | Faulty brakes are rare, so you can train on normal examples only and score anomalies. Gives an independent "this looks unlike normal" score with a heat map. |

**Hardware requirement:** to get real temperatures you need a **radiometric** thermal camera. A non-radiometric camera only gives relative brightness, so the absolute thresholds in `pilot_site.yaml` (55 C and 85 C above ambient) would not be valid.

**Key limit (already in the spec):** thermal alone cannot judge brake health. Account for ambient temperature and recent braking (the screener already dampens by 0.80 when `recent_braking` is true).

---

## 4. Ensemble policy (applies to every problem)

Each problem has models A and B. Each emits its own score and confidence; a small combiner builds one `ModuleSignal`.

```
agree  (both flag, or both clear)  -> score = mean(sA, sB); confidence = min(cA, cB) + 0.05 (cap 1.0)
disagree                           -> score = max(sA, sB) * 0.7; confidence = min(cA, cB) * 0.6; finding gets ":models_disagree"
one model unavailable              -> use the other; confidence * 0.7; metadata.degraded = true
```

Rules:
- Missing or failed models **reduce confidence**; they are never treated as "normal" (matches the risk engine rule).
- Disagreement is routed to officer review with both outputs in `metadata`. It is never auto-cleared.
- Store each model's raw output under `metadata["model_a"]` and `metadata["model_b"]` for evaluation.

---

## 5. Integration pathway (step by step, mapped to the repo)

### Step 0: Model registry and config
- Add `services/common/model_registry.py` that loads models lazily, caches them, and reports availability. Replace the two path fields in `AppSettings` with a registry config.
- Add to `.env.example`:
  ```
  KRSIP_DETECTOR_FAMILY=yolo12        # yolo12 | yolo11 | yolov8 (fallback)
  KRSIP_DEVICE=cpu                    # cpu | cuda:0 | mps
  KRSIP_PLATE_MODEL_PATH=./models/plate_yolo12s.pt
  KRSIP_SMOKE_MODEL_PATH=./models/smoke_yolo12s.pt
  KRSIP_WHEEL_THERMAL_MODEL_PATH=./models/wheel_thermal_yolo12s.pt
  KRSIP_PLATE_OCR_PRIMARY=fast_plate_ocr
  KRSIP_PLATE_OCR_SECONDARY=easyocr
  KRSIP_ENABLE_SMOKE=false
  KRSIP_ENABLE_ACOUSTIC=false
  KRSIP_ENABLE_THERMAL_VISION=false
  ```
- Add thresholds for smoke, acoustic and thermal-vision to `config.py` (Pydantic classes) and `pilot_site.yaml`. No hardcoded thresholds.

### Step 1: Move the detector to YOLOv12
1. Update `requirements.txt`: `ultralytics>=8.3.78`, `onnxruntime`, `fast-plate-ocr[onnx]`.
2. In `detector.py`, replace `device="cpu"` with `get_settings().device`, and add `imgsz` from config.
3. Train plate and vehicle models (outside the API, in a `training/` folder):
   ```python
   from ultralytics import YOLO
   model = YOLO("yolo12s.pt")                      # detection weights are published
   model.train(data="training/plates.yaml", epochs=100, imgsz=640, batch=16)
   model.export(format="onnx")                     # optional: faster CPU inference
   ```
4. Benchmark YOLO12 vs YOLO11 on your hardware (latency and mAP) and record it in `eval/reports/`. Keep the `yolo11` fallback switch.
5. Retrain; do **not** reuse the old `.pt` files with the new family.

### Step 2: ANPR with two OCR engines
- Define a `PlateOCR` protocol in `services/anpr/ocr.py` with `read(crop) -> (text, confidence)`.
- Implement `FastPlateOCR` (wraps `LicensePlateRecognizer`) and `EasyOCRReader` (move existing code). Check the current `fast-plate-ocr` docs for the exact confidence-return option.
- In `ANPRService.screen_frame`, run both, apply the combination rule from section 4, then call the existing `evaluate_plate_observation`.

### Step 3: Smoke service (new)
- Create `services/vehicle_health/smoke/{detector.py,verifier.py,service.py}`.
- `detector.py`: YOLO12 smoke + vehicle boxes. `verifier.py`: IoU matching, then a temporal check over a short buffer of frames (start with simple temporal voting across N frames; add the 3D CNN later).
- `service.py` returns `ModuleSignal(module="smoke_flag", finding="visible_smoke_check_required" | "no_visible_smoke", ...)`.
- Hard rule in code and tests: never output wording that asserts an emission-standard violation.

### Step 4: Thermal vision upstream of the existing screener
- Create `services/vehicle_health/thermal/vision.py`:
  1. Detect wheels/hubs with YOLO12 on the thermal frame.
  2. For each box, read the radiometric temperature (max or 95th percentile) and assign to left/right and axle index.
  3. Pass the lists to `ThermalScreeningService.evaluate_thermal` (unchanged).
- Create `thermal/anomaly.py`: PatchCore (anomalib) trained on normal wheel crops; return an anomaly score per wheel.
- Combine per section 4: the rule-based score (A) and PatchCore (B). Keep both in `metadata`.

### Step 5: Acoustic service (new, behind a flag)
- Create `services/vehicle_health/acoustic/{features.py,model_ast.py,model_cnn.py,service.py}`.
- `features.py`: resample, trim, log-mel extraction. `service.py`: run both models, compare against a per-vehicle-category baseline, emit `ModuleSignal(module="acoustic", ...)`.
- Off by default (`KRSIP_ENABLE_ACOUSTIC=false`).

### Step 6: Risk engine changes
- In `engine.py`, set **explicit weights** for the new modules instead of the 0.20 fallback. Suggested starting point (tune later from officer feedback):
  ```yaml
  weights: { thermal: 0.30, load: 0.30, anpr_records: 0.20, smoke_flag: 0.10, acoustic: 0.10 }
  ```
- Split modules into `expected_pilot_modules` (still `[anpr, load, thermal]`) and a new `optional_modules` list. Optional modules, when enabled, add weight; when absent they do **not** add the 0.22 missing-signal penalty.
- Keep the "single module >= 0.80 with confidence >= 0.70 escalates" rule.
- Extend `_build_recommendation` with text for smoke ("emission check") and acoustic ("mechanical inspection").

### Step 7: API endpoints
Mirror `POST /api/v1/anpr/screen-image`:
- `POST /api/v1/screen/smoke` (image or short clip)
- `POST /api/v1/screen/thermal-image` (radiometric frame or array)
- `POST /api/v1/screen/audio` (audio clip)

Each builds a `ModuleSignal` and calls `_persist_and_assess_signal`, so audit logging and role-based masking continue to work.

### Step 8: Dashboard
- `dashboard/src/types.ts`: add the new module names and metadata shapes.
- Show per-model outputs (A and B) and an "models disagree" badge in the alert detail view.
- Show evidence frames, thermal heat map, and a spectrogram thumbnail where available.

### Step 9: Evaluation (required before any module counts as done)
- Extend `eval/harness/run_eval.py` with per-module metrics: precision, recall, false-alarm rate, plus A-vs-B agreement rate.
- Record latency per model on the target hardware.
- Write one report per module in `eval/reports/`. No report, no ship.

---

## 6. Data and training checklist

| Problem | Starter data | You must collect |
|---|---|---|
| ANPR | Public plate datasets for detector warm-up | Indian plates: HSRP and older, dirt, angle, night, rain |
| Smoke | LaSSoV/CoDeS, Roboflow smoke-vehicles | Indian heavy-vehicle smoke clips, shadows, dust, fog |
| Thermal | FLIR ADAS and similar for vehicle detection | Wheel/hub labels from your own radiometric camera; normal-brake crops for PatchCore; inspector-confirmed faulty-brake cases |
| Sound | ACV engine-fault dataset, public ICE-fault dataset (verify access) | Roadside recordings of passing trucks with inspector labels |

Always: synthetic or consented data only in the repo; no real plates or faces committed.

---

## 7. Risks and open items

- **YOLO12 on CPU** may miss your latency budget. Mitigate with ONNX export, GPU at the site, or the YOLO11 fallback switch.
- **AGPL-3.0** implications for deployment. Get legal advice.
- **Dataset licences and availability** (CoDeS, engine-fault sets) are unverified; check before building on them.
- **No Indian benchmarks exist** for these models. Published accuracy numbers are from other countries and controlled conditions.
- **Thermal needs a radiometric camera.** Without one, absolute thresholds are invalid.
- **Acoustics** is unproven at roadside speeds. Keep it experimental.
- **Human review stays mandatory.** Nothing here changes `requires_human_review = True`.
- Confirm what `models/best.pt` detects; it is loaded but not used by `screen_frame`.

---

## 8. Suggested task order for Antigravity

1. Model registry, config changes, `.env.example` updates, YOLO family switch (Steps 0-1, with tests using a mocked model).
2. Two-engine ANPR with combination rule and unit tests (Step 2).
3. Risk-engine changes: explicit weights, `optional_modules`, recommendation text (Step 6) with tests proving optional modules do not add the missing-signal penalty.
4. Thermal vision + PatchCore second opinion (Step 4), tested on synthetic thermal arrays.
5. Smoke service with the "never assert violation" tests (Step 3).
6. New API endpoints and dashboard updates (Steps 7-8).
7. Acoustic service behind its flag (Step 5).
8. Evaluation harness extensions and reports (Step 9).

Do not start step 7 before steps 1-6 pass their tests and each has an eval report.

> **Experiment Note (Acoustic Datasets):** Any dataset inspection, slicing, or exploratory audio scripts placed under `ml/experiments/sound/` are standalone experiments outside the roadmap. They do **not** touch `services/vehicle_health/acoustic/`, do **not** start Step 7, and do **not** satisfy the Step 7 evaluation report gate.
