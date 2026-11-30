# Week 3 Part 5 Checklist — Valorant YOLOv8 Detector (`960` vs. `1280` Experiment)

**Date:** 2026-11-11  
**Status:** Complete — Ready for User Review

---

### Deliverables & Rule Verification

- [x] **1. `1280` 1-Epoch Smoke Test (`imgsz=1280, batch=4`)**
  - Saved to `data/derived/models/week3/valorant_1280_smoke/`.
  - Elapsed: **1m 16s**, Peak VRAM: **1880.56 MB** (safe headroom on RTX 3050 6GB GPU). Zero silent downloads.

- [x] **2. Full `1280` Training (`valorant_1280/`, 960 Run Untouched)**
  - Same settings (`epochs=50, patience=10, seed=42, workers=2, amp=True, batch=4`).
  - Early stopped at **Epoch 42** (best checkpoint at **Epoch 32**), elapsed **21m 3s**, Peak VRAM **1880.74 MB**.
  - `data/derived/models/week3/valorant/` (the 960 run) remained untouched.

- [x] **3. Val-Only Comparison & Selection (`960` vs `1280`)**
  - Highlighted `enemyhead` (32 inst.): `960` (P=0.487, R=0.188, mAP50=0.282, mAP50-95=0.100) vs `1280` (P=0.592, R=0.344, mAP50=0.358, mAP50-95=0.122).
  - Highlighted `enemy` (39 inst.): `960` (P=0.694, R=0.718, mAP50=0.744, mAP50-95=0.352) vs `1280` (P=0.757, R=0.846, mAP50=0.847, mAP50-95=0.490).
  - Selected `valorant_1280/weights/best.pt` while noting the +5-head difference on 32 `enemyhead` val instances is modest.

- [x] **4. Single Held-Out Test Split Run (56 Images, Chosen Model Only)**
  - Evaluated **only** `valorant_1280/weights/best.pt` once on `valorant_test.txt` (`56` images, `145` inst.); never ran test on `960`.
  - Test results (single-recording smoke-test only): All P=0.695, R=0.545, mAP50=0.601, mAP50-95=0.321 (`enemyhead` P=0.780, R=0.378, mAP50=0.500, mAP50-95=0.225; `enemy` P=0.760, R=0.791, mAP50=0.774, mAP50-95=0.406).

- [x] **5. Reliability Policy & Week 4 Fallback Plan (`enemyhead` R < 0.4)**
  - Stated verbatim: *"Valorant head detection is not reliable at this data size"*.
  - Planned Week 4 `enemy`-box fallback with `head_source` (`detected` vs `estimated`) and low-confidence labeling.

- [x] **6. Report Additions (Rules 6–9)**
  - Rule 6: Added CS:GO deathmatch enemy-only limitation & Week 4 options to `part04_report.md` and `docs/PROGRESS.md` (to be carried into `week3_summary.md`).
  - Rule 7: Paired CS:GO val 1.62 px head-centre error with `Head` recall (`0.755` PR / `79/102` matched at `IoU >= 0.50`, excluding 23 missed heads).
  - Rule 8: Labeled all Valorant val & test metrics as single-recording smoke-test results, not generalisation accuracy.
  - Rule 9: Noted epoch 19 (`960`) / epoch 32 (`1280`) plateaus and 125-scene bottleneck; recommended labelling 40–60 extra frames from different Sunain clips as an independent held-out test set.
