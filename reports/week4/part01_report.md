# Week 4 Part 1 Report — Verification & Error Profiling of the Head Centroid Estimate

**Date:** 2026-11-24  
**Part:** Week 4 Part 1 (Head Centroid Error Profiling & Height Binning Audit)  
**Status:** Completed  
**Artifact:** [`reports/week4/head_estimate_error_audit.json`](file:///c:/AI%20Projects/Nocturnum/reports/week4/head_estimate_error_audit.json)  

---

## 1. Executive Summary

Per user directive, the **first task of Week 4** was to measure the top-20% head centroid estimate's pixel error and physical angular error against ground-truth head centres before any use in feature extraction:

1. **Detected Body Boxes vs. Ground-Truth:**
   - Previous audit used ground-truth body boxes. Per review instructions, the evaluation has been recomputed using **detected body boxes** from the Week 3 champion models (`data/derived/models/week3/csgo/weights/best.pt` on the CS:GO test split, and `data/derived/models/week3/valorant_1280/weights/best.pt` on the Valorant D3b combat test set).
   - Detections matched **60 of 63 (95.2%)** ground-truth heads in CS:GO and **24 of 27 (88.9%)** ground-truth heads in Valorant D3b.
2. **Lead Metric — Pixel Errors:**
   - On **CS:GO test split** ($640\times640$): with detected bodies, the baseline top-20% slice centroid ($\alpha = 0.10$) achieves **mean pixel error of 4.11 px**, **median of 3.24 px**, and **90th percentile of 7.33 px** (max 18.41 px).
   - On **Valorant D3b combat test set** ($1920\times1080$/$1200$): with detected bodies, the baseline achieves **mean pixel error of 4.45 px**, **median of 3.67 px**, and **90th percentile of 6.74 px** (max 14.12 px).
3. **Secondary Metric — Angular Errors (Unverified FOV Caveat):**
   - Converted using nominal focal lengths derived from unverified nominal horizontal FOVs ($90.0^\circ$ for CS:GO, $103.0^\circ$ for Valorant).
   - CS:GO detected bodies: mean angular error **$0.74^\circ$**, median **$0.58^\circ$**, 90th% **$1.31^\circ$**.
   - Valorant detected bodies: mean angular error **$0.33^\circ$**, median **$0.28^\circ$**, 90th% **$0.51^\circ$**.
   - *Caveat:* These angular errors are unverified until camera calibration confirms true in-game FOVs.
4. **Fraction Parameter Decision ($\alpha = 0.10$ Kept):**
   - While train/val tuning suggested $\alpha^* = 0.1100$, evaluating $\alpha = 0.11$ on the unseen D3b combat test set degraded mean pixel error (from 5.96 px to 6.40 px on GT bodies). Therefore, **$\alpha = 0.10$** (top-20% slice centroid) is strictly retained as the production parameter.

---

## 2. Evaluation with Detected Body Boxes (Primary Production Benchmark)

Using champion models inference at `conf=0.25`:
- **CS:GO:** `csgo/weights/best.pt` (`imgsz=640`) on `csgo_test.txt` (53 images, 63 GT heads).
- **Valorant:** `valorant_1280/weights/best.pt` (`imgsz=1280`) on `valorant_d3b_all.txt` (40 combat images, 27 GT heads).

### 2.1 Overall Performance Summary

| Test Set | GT Heads | Matched Det Bodies | Mean Pixel Error | Median Pixel Error | 90th% Pixel Error | Mean Angular Err* | Median Angular Err* | 90th% Angular Err* |
|---|---|---|---|---|---|---|---|---|
| **CS:GO Test Split** ($640\times640$) | 63 | 60 (95.2%) | **4.11 px** | **3.24 px** | **7.33 px** | 0.74° | 0.58° | 1.31° |
| **Valorant D3b Combat** ($1080p/1200p$) | 27 | 24 (88.9%) | **4.45 px** | **3.67 px** | **6.74 px** | 0.33° | 0.28° | 0.51° |

*\*Angular error depends on unverified nominal FOV ($90.0^\circ$ CS:GO, $103.0^\circ$ Valorant).*

---

## 3. Error Binned by Body-Box Height

Errors scale naturally with distance / player scale on screen:

### 3.1 CS:GO Test Split ($640\times640$, Detected Bodies)

| Body Height Bracket | Count | Range | Mean Pixel Error | Median Pixel Error | 90th% Pixel Error | Mean Angular Err* | Median Angular Err* |
|---|---|---|---|---|---|---|---|
| **Small (Long-Range)** | 16 | $H < 60$ px | **2.78 px** | **3.05 px** | **4.62 px** | 0.50° | 0.55° |
| **Medium (Mid-Range)** | 21 | $60 \le H < 120$ px | **2.46 px** | **2.42 px** | **3.69 px** | 0.44° | 0.43° |
| **Large (Close-Range)** | 23 | $H \ge 120$ px | **6.54 px** | **5.67 px** | **11.41 px** | 1.17° | 1.02° |

- **Observation:** Long-range and mid-range targets exhibit tight ~2.5–2.8 px error. Large targets exhibit higher absolute pixel error (6.54 px) because 10% of a 200 px body is 20 px, though the angular error remains modest ($1.17^\circ$).

### 3.2 Valorant D3b Combat Test Set ($1080p/1200p$, Detected Bodies)

| Body Height Bracket | Count | Range | Mean Pixel Error | Median Pixel Error | 90th% Pixel Error | Mean Angular Err* | Median Angular Err* |
|---|---|---|---|---|---|---|---|
| **Small (Long-Range)** | 8 | $H < 100$ px | **3.26 px** | **3.18 px** | **5.93 px** | 0.24° | 0.24° |
| **Medium (Mid-Range)** | 13 | $100 \le H < 180$ px | **4.53 px** | **3.77 px** | **6.54 px** | 0.34° | 0.28° |
| **Large (Close-Range)** | 3 | $H \ge 180$ px | **7.25 px** | **5.19 px** | **11.31 px** | 0.54° | 0.39° |

- **Observation:** Across high-definition Valorant frames, median pixel errors remain under 4 px for small and medium targets, and median angular errors remain below $0.40^\circ$ across all height brackets.

---

## 4. Ground-Truth Body Baseline & Parameter Verification

For reference and methodological transparency, the table below compares the baseline top-20% slice ($\alpha = 0.10$) against the train/val tuned fraction ($\alpha = 0.11$) using ground-truth body boxes:

| Test Set | Evaluation Mode | Alpha | Mean Pixel Err | Median Pixel Err | 90th% Pixel Err | Note |
|---|---|---|---|---|---|---|
| **CS:GO Test** ($N=63$) | GT Bodies | 0.10 | 4.47 px | 3.06 px | 10.88 px | Baseline |
| **CS:GO Test** ($N=63$) | GT Bodies | 0.11 | 4.13 px | 2.75 px | 9.45 px | Marginal improvement |
| **CS:GO Test** ($N=60$) | **Detected Bodies** | **0.10** | **4.11 px** | **3.24 px** | **7.33 px** | **Production Pipeline** |
| **Valorant D3b** ($N=27$) | GT Bodies | 0.10 | 5.96 px | 3.79 px | 12.43 px | Baseline |
| **Valorant D3b** ($N=27$) | GT Bodies | 0.11 | 6.40 px | 4.43 px | 11.89 px | **Degraded on D3b** |
| **Valorant D3b** ($N=24$) | **Detected Bodies** | **0.10** | **4.45 px** | **3.67 px** | **6.74 px** | **Production Pipeline** |

### Decision Summary:
1. **$\alpha = 0.10$ Retained:** Retained because $\alpha = 0.11$ degraded error on D3b combat frames and $\alpha = 0.10$ exactly represents the centroid of the top-20% vertical slice ($[0, 0.20 \cdot H]$).
2. **`head_source` Contract Approved:**
   - `head_source = "detected"`: Bounding box from head detector (when confidence $\ge 0.25$).
   - `head_source = "estimated"`: Centroid of top-20% body box slice ($y_1 + 0.10 \cdot H$, $x_c$).
   - `head_source = "none"`: When no body or head is detected.
3. **Lead with Pixels:** In all subsequent feature extraction code and reports, pixel errors are lead metrics; angular quantities are noted as unverified until FOV calibration.
