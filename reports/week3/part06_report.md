# Week 3 Part 6 Report — Formal Held-Out Test Comparison (`CS:GO` vs. `Valorant`)

**Date:** 2026-11-12  
**Part:** Week 3 Part 6 (Formal Evaluation & Class-Wise Comparison)  
**Status:** Completed (Compiled from Existing Single-Run Test Artifacts — Zero Re-Runs)  

---

## 1. Executive Summary

Part 6 compiles the formal class-wise comparison between the two independently trained YOLOv8 nano detectors using **their existing single-run held-out test evaluations** (strictly without re-running test evaluation):
- **CS:GO Detector (`data/derived/models/week3/csgo/weights/best.pt`, `imgsz=640`):** Evaluated once on `csgo_test.txt` (`53` unseen test images, `126` instances).
- **Valorant Detector (`data/derived/models/week3/valorant_1280/weights/best.pt`, `imgsz=1280`):** Evaluated once on `valorant_test.txt` (`56` unseen test images, `145` instances).

> [!NOTE]
> **Weekly Update & Feasibility Statement:** **Valorant detection is a feasibility result, with the held-out test on a single recording.** Both Valorant validation (`52` images) and test (`56` images) metrics are single-recording smoke-test results rather than generalisation accuracy. Furthermore, Valorant `enemyhead` recall on test (`0.378`) is a **documented limitation (recall < 0.40)**.

---

## 2. Side-by-Side Test Split Comparison (Single-Run Results)

Visual comparison chart: [`reports/figs/week3/part06_csgo_vs_valorant_test_comparison.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/part06_csgo_vs_valorant_test_comparison.png)

| Game & Model | Split Scope | Class | Images | Instances | Precision (P) | Recall (R) | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|---|---|
| **CS:GO (`640`)** | Held-out test (`53` img, Roboflow) | **All** | 53 | 126 | **0.939** | **0.889** | **0.922** | **0.513** |
| **CS:GO (`640`)** | Held-out test | **`Head` (0)** | 53 | 63 | **0.904** | **0.825** | **0.863** | **0.359** |
| **CS:GO (`640`)** | Held-out test | **`Target` (1)** | 53 | 63 | **0.974** | **0.952** | **0.982** | **0.668** |
| **Valorant (`1280`)** | Single-recording test* (`56` img) | **All** | 56 | 145 | **0.695** | **0.545** | **0.601** | **0.321** |
| **Valorant (`1280`)** | Single-recording test* | **`crosshair` (0)** | 48 | 48 | **0.742** | **0.539** | **0.633** | **0.313** |
| **Valorant (`1280`)** | Single-recording test* | **`enemy` (1)** | 40 | 43 | **0.760** | **0.791** | **0.774** | **0.406** |
| **Valorant (`1280`)** | Single-recording test* | **`enemyhead` (2)** | 35 | 37 | **0.780** | **0.378** | **0.500** | **0.225** |
| **Valorant (`1280`)** | Single-recording test* | **`teammate` (3)** | 13 | 17 | **0.497** | **0.471** | **0.496** | **0.339** |

*\*Valorant test numbers are single-recording smoke-test results, not generalisation accuracy.*

### Inference Latency Comparison
- **CS:GO (`640`):** 1.63 ms preprocess + **9.97 ms inference** + 1.48 ms postprocess (~13.1 ms total / >75 FPS on RTX 3050 6GB).
- **Valorant (`1280`):** 2.88 ms preprocess + **12.43 ms inference** + 3.18 ms postprocess (~18.5 ms total / ~54 FPS on RTX 3050 6GB).

---

## 3. Diagnostic Findings & Documented Limitations

1. **CS:GO Performance & Competitive Domain Limitation:**
   - On Roboflow deathmatch test frames, `Target` reaches **0.982 mAP@0.5** (`R=0.952`) and `Head` reaches **0.863 mAP@0.5** (`R=0.825`). On val (`85` images), `Head` centre localization error is **1.62 px mean / 1.29 px median** alongside **`0.755` PR-curve recall** (covering only the `79 / 102` heads matched at `IoU >= 0.50`, excluding the 23 missed heads).
   - **Documented Limitation:** Because Roboflow CS:GO deathmatch data labels enemies only with no `teammate` class, the detector fires on friendly teammates as `Target` in 5v5 competitive footage (`6` teammate detections across `4` of `20` frames). Week 4 must not treat `Target` in competitive clips as enemy-only (addressed via the time-boxed D2 competitive labelling set or deathmatch fallback).
2. **Valorant Feasibility & Documented Limitation (`enemyhead` recall < 0.40):**
   - `enemy` body localization reaches **0.774 mAP@0.5** (`R=0.791`, `P=0.760`) on the 56-image single-recording test split.
   - **Documented limitation (recall < 0.40):** `enemyhead` recall is **0.378** on test (`0.344` on val), so Valorant head detection is not reliable at this data size (`125` unique scenes). Week 4 will use an `enemy`-box fallback carrying a `head_source` flag (`detected` vs `estimated`) and treat Valorant head-based features as low-confidence.
   - **Stray Artifacts Note:** Ultralytics saved the Valorant test-eval visual folder under `runs/detect/data/derived/models/week3/valorant_1280/test_eval/` (due to a relative `project` argument). Per standing rules (no deleting or moving data), that folder is left in place and its figures were copied to [`reports/figs/week3/`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/).

---

## 4. Visual Test Artifacts (Copied to `reports/figs/week3/`)

- [`part06_csgo_vs_valorant_test_comparison.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/part06_csgo_vs_valorant_test_comparison.png)
- CS:GO Test: [`csgo_test_BoxPR_curve.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_test_BoxPR_curve.png), [`csgo_test_confusion_matrix_normalized.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_test_confusion_matrix_normalized.png), [`csgo_test_val_batch0_pred.jpg`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_test_val_batch0_pred.jpg)
- Valorant 1280 Test: [`valorant_1280_test_BoxPR_curve.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/valorant_1280_test_BoxPR_curve.png), [`valorant_1280_test_confusion_matrix_normalized.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/valorant_1280_test_confusion_matrix_normalized.png), [`valorant_1280_test_val_batch0_pred.jpg`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/valorant_1280_test_val_batch0_pred.jpg)
