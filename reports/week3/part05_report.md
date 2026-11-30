# Week 3 Part 5 Report — Valorant YOLOv8 Detector Training (`960` vs. `1280` Experiment)

**Date:** 2026-11-11  
**Part:** Week 3 Part 5 (Train the Valorant YOLOv8 Detector — `960` vs. `1280` Comparison & Selection)  
**Status:** Completed — Ready for Review  

---

## 1. Executive Summary

Week 3 Part 5 trained game-specific **YOLOv8 nano detectors** on the Kaggle Valorant dataset (`configs/datasets/valorant.yaml`) at **`imgsz=960, batch=4`** and **`imgsz=1280, batch=4`**, keeping the 960 run (`valorant/`) completely untouched while saving the 1280 experiment to `valorant_1280/`.

> [!IMPORTANT]
> **Single-Recording Smoke-Test Disclaimer:** All Valorant validation (`52` images) and test (`56` images) metrics in this report are **single-recording smoke-test results, not generalisation accuracy**, because all 620 frames in the Kaggle Valorant dataset come from 125 unique scenes within one recording session.
>
> **Reliability Finding:** Because `enemyhead` recall remains under `0.40` even at `imgsz=1280` (`0.344` val, `0.378` test), **Valorant head detection is not reliable at this data size**. No further detector tuning will be performed; Week 4 will use an `enemy`-box fallback with a `head_source` (`detected` vs `estimated`) flag and treat Valorant head-based features as low-confidence.

---

## 2. Training Configurations & Hardware Telemetry

| Run | Resolution (`imgsz`) | Batch | Epochs Run (Early Stop) | Best Epoch | Duration | Peak VRAM (RTX 3050 6GB) | Output Dir |
|---|---|---|---|---|---|---|---|
| **960 Smoke Test** | 960 | 4 | 1 / 1 | — | 0m 41s | **1108.89 MB** | `valorant_smoke/` |
| **960 Full Run** | 960 | 4 | **29 / 50** (Yes) | **19** | 8m 2s | **1108.96 MB** | `valorant/` |
| **1280 Smoke Test** | 1280 | 4 | 1 / 1 | — | 1m 16s | **1880.56 MB** | `valorant_1280_smoke/` |
| **1280 Full Run** | 1280 | 4 | **42 / 50** (Yes) | **32** | 21m 3s | **1880.74 MB** | `valorant_1280/` |

Both runs used identical hyperparameters: `model=yolov8n.pt`, `epochs=50`, `patience=10`, `seed=42`, `workers=2`, `amp=True`, `device=0`. Zero OOM errors and zero silent downloads occurred.

---

## 3. Model Selection on Val Split Only (`960` vs. `1280`, Single-Recording Smoke-Test Results)

Evaluation on `valorant_val.txt` (`52` images, `131` instances — single-recording smoke-test results, not generalisation accuracy):

| Class (Val Instances) | Run | Precision (P) | Recall (R) | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| **All Classes (131)** | `960` | **0.632** | 0.501 | 0.555 | 0.288 |
| **All Classes (131)** | `1280` | 0.608 | **0.659** (+0.158) | **0.643** (+0.088) | **0.357** (+0.069) |
| **`enemyhead` (32)** *(highlighted)* | `960` | 0.487 | 0.188 (~6/32) | 0.282 | 0.100 |
| **`enemyhead` (32)** *(highlighted)* | `1280` | **0.592** (+0.105) | **0.344** (~11/32, +0.156) | **0.358** (+0.076) | **0.122** (+0.022) |
| **`enemy` (39)** *(highlighted)* | `960` | 0.694 | 0.718 (~28/39) | 0.744 | 0.352 |
| **`enemy` (39)** *(highlighted)* | `1280` | **0.757** (+0.063) | **0.846** (~33/39, +0.128) | **0.847** (+0.103) | **0.490** (+0.138) |
| **`crosshair` (46)** | `960` | **0.644** | 0.314 | 0.395 | 0.152 |
| **`crosshair` (46)** | `1280` | 0.483 | **0.587** | **0.521** | **0.236** |
| **`teammate` (14)** | `960` | **0.701** | 0.786 | 0.797 | 0.547 |
| **`teammate` (14)** | `1280` | 0.598 | **0.857** | **0.845** | **0.579** |

### Selection Decision (`1280` Chosen Over `960`)
- **Sample-Size Caution on `enemyhead`:** `enemyhead` has only **32 val instances** (~6 recalled at `0.188` for `960` vs ~11 recalled at `0.344` for `1280`, a gain of ~5 heads). On 32 instances alone, a difference of a few heads can reflect validation noise.
- **Why `1280` is Still Preferred:** Moving from `960` to `1280` produced consistent, substantial gains across **both** target classes and overall localization:
  - `enemy` improved by **+0.103 mAP@0.5** (`0.744` -> `0.847`), **+0.138 mAP@0.5:0.95** (`0.352` -> `0.490`), and **+0.128 recall** (`0.718` -> `0.846`).
  - `enemyhead` improved on all four metrics (`P`: `0.487` -> `0.592`, `R`: `0.188` -> `0.344`, `mAP50`: `0.282` -> `0.358`).
  - Confusion matrix inspection ([`valorant_1280_confusion_matrix_normalized.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/valorant_1280_confusion_matrix_normalized.png) vs `valorant_confusion_matrix_normalized.png`) shows `1280` **eliminated `enemy`-to-`teammate` confusion** (13% -> 0%) and removed the left-hand ability-glove false positive (`frame_03001-6`).
  - Peak VRAM at `1280, batch=4` was **1880.74 MB**, well within the 6 GB GPU budget.
- Accordingly, **`valorant_1280/weights/best.pt`** was selected as the final Valorant detector, and **only** `valorant_1280` was evaluated on the held-out test split.

---

## 4. Single Held-Out Test Split Evaluation (`valorant_1280/weights/best.pt` Only)

Evaluated **once** on `valorant_test.txt` (`56` images, `145` instances) after selecting `1280` (the `960` model was never run on the test split). **All numbers below are single-recording smoke-test results, not generalisation accuracy:**

| Class | Images | Instances | Precision (P) | Recall (R) | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| **All Classes** | 56 | 145 | **0.695** | **0.545** | **0.601** | **0.321** |
| **`enemyhead` (Class 2)** *(highlighted)* | 35 | 37 | **0.780** | **0.378** | **0.500** | **0.225** |
| **`enemy` (Class 1)** *(highlighted)* | 40 | 43 | **0.760** | **0.791** | **0.774** | **0.406** |
| **`crosshair` (Class 0)** | 48 | 48 | **0.742** | **0.539** | **0.633** | **0.313** |
| **`teammate` (Class 3)** | 13 | 17 | **0.497** | **0.471** | **0.496** | **0.339** |

*Test inference speed (`imgsz=1280`): 2.9 ms preprocess, 12.4 ms inference, 3.2 ms postprocess (~54 FPS raw inference). Summary JSON saved at [`data/derived/models/week3/valorant_1280/test_eval_summary.json`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/valorant_1280/test_eval_summary.json).*

---

## 5. Failure Analysis, Week 4 Plan & Follow-Up Recommendation

1. **Head Detection Reliability:** Because `enemyhead` recall remains **under 0.40** (`0.344` on val, `0.378` on test), **Valorant head detection is not reliable at this data size**.
2. **Week 4 Feature Strategy (No Further Tuning):**
   - Rely primarily on **`enemy`** body detections (`0.847` mAP@0.5 val / `0.774` mAP@0.5 test).
   - When `enemyhead` is not detected, use an **`enemy`-box fallback** and record a **`head_source` flag (`detected` vs `estimated`)** on every row.
   - Treat Valorant head-based features as **low-confidence** and report `detected` vs `estimated` slices separately.
3. **Plateau & Data Bottleneck Diagnosis:**
   - The `960` run plateaued early at **epoch 19** (`patience=10`, stopping at epoch 29), and even `1280` plateaued at **epoch 32** (stopping at epoch 42).
   - Because the Kaggle dataset contains only **125 unique scenes** from a single recording (expanded via offline augmentations), training accuracy is fundamentally bottlenecked by scene diversity rather than input resolution or epoch count.
4. **Recommended Follow-Up:** Label **40–60 extra frames from different Sunain Gameplay clips** (diverse maps, agents, and lighting conditions) and reserve them as an **independent held-out test set** to obtain a true generalisation estimate.

---

## 6. Files Created or Updated

| File | Status | Description |
|---|---|---|
| `scripts/train_valorant_detector.py` | Updated | Added `--imgsz` and `--name` overrides |
| `data/derived/models/week3/valorant_1280_smoke/` | Generated | 1-epoch 1280 smoke test (`1880.56 MB` VRAM) |
| `data/derived/models/week3/valorant_1280/` | Generated | Chosen 1280 training artifacts (`best.pt` at Epoch 32) |
| `data/derived/models/week3/valorant_1280/test_eval_summary.json` | Generated | Single-run test evaluation metrics on `valorant_1280` |
| `reports/figs/week3/valorant_1280_*.png/.jpg` | Copied | Training curves, confusion matrix, and val overlays for 1280 |
| `tests/test_week3_part05.py` | Updated | Verifies both 960 and 1280 artifacts and test eval summary |
| `reports/week3/part04_report.md` | Updated | Added Rules 6 & 7 (CS:GO deathmatch limitation & 1.62 px / recall pairing) |
| `reports/week3/part05_report.md` | Updated | This complete comparison & selection report |
| `reports/week3/part05_checklist.md` | Updated | Verification checklist for 960 + 1280 + test eval |
