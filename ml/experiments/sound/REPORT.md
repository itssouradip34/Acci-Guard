# Acoustic Engine-Fault Feasibility Experiment Report (`ml/experiments/sound/`)

> **Status & Scope Notice:** Standalone feasibility experiment outside the KRSIP roadmap. Does **not** touch `services/vehicle_health/acoustic/`, does **not** start Step 7, and does **not** satisfy the Step 7 evaluation gate in [`MODEL_INTEGRATION_PLAN.md`](../../../MODEL_INTEGRATION_PLAN.md). **Sound work is paused until self-collected roadside/heavy-vehicle recordings are available.**

---

## Key Limitations (Read First)

1. **No vehicle IDs:** Filenames in `RashmiKarunarathne/MyDataSet` encode only `<fault_label>_<sequence_number>.wav` (`0` vehicle or car-model tokens across all 321 files). Grouping by `recording_id` or 5-file consecutive blocks cannot prevent multiple recordings from the same vehicle/session from appearing in both train and test.
2. **Metadata leakage of `0.38` (and `0.51–0.55` raw):** A trivial metadata-only `LogisticRegression` (`orig_sr`, `orig_channels`, `duration_s`, `mean_rms`) achieves **Macro-F1 = `0.5519`** on the `recording_id` split and **`0.5068`** on the block-of-5 stress split (`0.25` = 4-class random baseline). Even after per-window RMS loudness normalization (`target_rms = 0.1`), residual metadata leakage remains **`0.3822`** Macro-F1 (and lowest-20%-energy background-only frames achieve **`0.7696 ± 0.0319`** recording Macro-F1 with the CNN).
3. **No transfer to external audio:** Evaluated with **no training on KweriMoto** against `269` cleaned `healthy` Revix clips (≥ 1s; `2,272` 1s windows), the Rashmi `seed = 42` CNN predicts `healthy` on only **`50.93%`** of clips unnormalized and **`30.86%`** after per-window RMS normalization (`69.14%` false fault rate).
4. **Not field accuracy:** Recordings are small-scale mobile car clips (idling/acceleration), not passing commercial trucks at roadside speeds in Kolkata traffic.

---

## 1. Datasets Audited

### A. `RashmiKarunarathne/MyDataSet`
* **Raw files:** `321` WAV files (`44.1 kHz` / `48 kHz`, mono & stereo, `1.22s–28.67s`, mean `6.77s`), no licence stated.
* **Classes:** `misfire` (`111`, numbered `001..112` with `066` missing), `healthy` (`83`), `tappet_issue` (`68`, numbered `001..069` with `022` missing), `belt_issue` (`59`).
* **Internal SHA-256 duplicates found:** `8` exact duplicate pairs (`313` unique hashes out of `321` files):
  * `7` within-class duplicate pairs (`belt_issue_053/054`, `healthy_002/009`, `healthy_063/064`, `misfire_008/009`, `misfire_054/055`, `tappet_issue_059/061`, `tappet_issue_060/062`).
  * `1` cross-class contradiction: **`healthy_062.wav == misfire_001.wav`**.
* **Cleaned dataset (`data/rashmi_1s_manifest.csv` + cleanup rules):** Dropped both files of `healthy_062` / `misfire_001` → **`319` recordings**, **`1,993` 1s windows** (16 kHz mono), **`312` `dedup_groups`**, and **`64` `stress_groups`** (blocks of 5 consecutive sequence numbers union-merged with duplicate SHA-256 pairs).

### B. `rayyyyy007/kwerimoto-engine-sounds`
* **Original manifest:** `1,067` clips (`721` unique groups, `0` groups spanning >1 split, licence: `other` — research & education only).
* **Overlap with Rashmi:** Exact **`188`** rows matched Rashmi by SHA-256 (`80` `healthy` + `108` `misfire`, tagged `source_dataset = huggingface`).
* **Cleaned manifest (`kwerimoto_cleaned_manifest.csv`):** **`879` rows** remaining (`322` AudioSet real `engine_knock`, `286` Revix synthetic `engine_knock`, `271` Revix `healthy`).
* **Cleaned `healthy` Revix subset (`N = 271`):** `source_dataset = revix` (`271`), `vehicle_tag = ""` (`271`, all untagged), `synthetic = False` (`271`), `train/validation/test = 190/40/41` (`263` unique groups). Datasets were **never merged**.

---

## 2. Final Experimental Numbers

| Experiment | Split / Setup | Recording Macro-F1 | Window Macro-F1 | Notes |
|---|---|---:|---:|---|
| **Metadata-only `LogisticRegression`** | `recording_id` (`seed=42`, raw meta) | `0.5519` | — | `belt_issue` recall `1.00` |
| **Metadata-only `LogisticRegression`** | Stress split (`seed=42`, raw meta) | `0.5068` | — | Acc `0.5091` (`N=55`) |
| **Metadata-only `LogisticRegression`** | Stress split (`seed=42`, post-RMS norm) | **`0.3822`** | — | Acc `0.4364` (`N=55`) |
| **Baseline `SoundCNN`** (`seed=42`) | `recording_id` split (`N=321`) | `0.9134` | `0.9103` | Per-rec Acc `0.9057` (`53` recs) |
| **5-Seed `SoundCNN`** (`[42,101,202,303,404]`) | `recording_id` split (`N=321`) | `0.9251 ± 0.0167` | `0.9229 ± 0.0128` | Pre-dedup baseline |
| **5-Seed `SoundCNN` (Plain)** | Stress split (blocks of 5, deduped, `N=319`) | **`0.9301 ± 0.0234`** | `0.9212 ± 0.0198` | `55` test recs / seed |
| **5-Seed `SoundCNN` (RMS Norm + ±6 dB Gain)** | Stress split (blocks of 5, deduped, `N=319`) | **`0.9362 ± 0.0236`** | `0.9223 ± 0.0260` | `seed=42`: `0.9501` rec / `0.9305` win |
| **Background-only CNN (Lowest 20% 20 ms frames)** | Stress split, raw energy (`337` windows) | `0.6972 ± 0.0960` | `0.6806 ± 0.0913` | Shortcut check |
| **Background-only CNN (Lowest 20% 20 ms frames)** | Stress split, RMS normalized (`337` windows) | **`0.7696 ± 0.0319`** | `0.7574 ± 0.0313` | High score from quiet frames alone |

### Out-of-Domain Transfer on KweriMoto Cleaned `healthy` Revix Clips (`269` clips ≥ 1s, `2,272` windows)

| Rashmi `seed=42` Model Variant | `healthy` | `misfire` | `belt_issue` | `tappet_issue` |
|---|---:|---:|---:|---:|
| **Unnormalized (`recording_id` split)** | **50.93%** (`137`) | 29.37% (`79`) | 14.87% (`40`) | 4.83% (`13`) |
| **RMS Normalized + ±6 dB Gain (Stress split)** | **30.86%** (`83`) | 30.86% (`83`) | 37.55% (`101`) | 0.74% (`2`) |

---

## 3. Conclusion & Next Trigger

Public car-audio benchmarks here are unsuitable for validating roadside heavy-vehicle acoustic screening due to missing vehicle IDs, duplicate/contradictory labels, `0.3822` residual metadata leakage, `0.7696` background-only separability, and `30.86%–50.93%` healthy accuracy on external clips. **Do not resume acoustic modeling until self-collected, vehicle-ID-tagged roadside recordings of heavy vehicles with inspector-verified ground truth are collected.**
