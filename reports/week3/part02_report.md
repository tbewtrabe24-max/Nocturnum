# Week 3 Part 2 Report — Annotation Audit, Bounding Box Validity, and Near-Duplicate Removal

**Date:** 2026-11-03  
**Part:** Week 3 Part 2 (Annotation Audit, Bounding Box Validity, and Duplicate / Leakage Removal)  
**Status:** Completed — Incorporating User Directions on D1, D2, and D3  

---

## 1. Executive Summary

Week 3 Part 2 conducted an exhaustive audit of all individual bounding boxes, annotation formats, coordinate validity, class distributions, and cross-split image similarity across both object detection datasets:
1. **Roboflow CS:GO YOLOv8 Dataset**
2. **Kaggle Valorant Object Detection Dataset**

Per your approved directions:
- **D1 (Out-of-Bounds Coordinates):** The 27 Valorant bounding boxes touching the border with microscopic floating-point rounding excess ($\le 0.0000046 \approx 0.005$ px) are left untouched; Ultralytics natively clamps them to $[0, 1]$ during data loading.
- **D2 (Cross-Split Near-Duplicate Removal):**
  - For **Valorant**, transitioned to a chronological **time-block split** (first 80% of video timestamps for train, middle 10% for val, final 10% for test). This eliminated near-duplicate leakage between train and eval splits. The single remaining near-duplicate between val and test was dropped from `test` only (**0 dropped from train**).
  - For **CS:GO**, identified all frames in `valid` and `test` sharing dHash Hamming distance $\le 2$ with `train`. Dropped 7 frames from `valid` and 4 from `test` (**0 dropped from train**).
  - **Result:** Cross-split near-duplicates across both datasets are now strictly **ZERO**.
- **D3 (Wrapper YAMLs & Path Lists):** Confirmed that [`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml) and [`configs/datasets/valorant.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/valorant.yaml) point explicitly to the cleaned path lists (`csgo_train.txt`, `csgo_val.txt`, `csgo_test.txt` and `valorant_train.txt`, `valorant_val.txt`, `valorant_test.txt`).
- **Edge-Touching Boxes:** Noted that 70 Valorant boxes touch the screen border (6.13%), which is completely normal for fast-paced gameplay where player models are partially clipped by the camera viewport.

---

## 2. Cleaned Split Sizes & Duplicate Audit

### Split Sizes After Near-Duplicate Removal

| Dataset | Split | Original Count | Frames Dropped | Cleaned Count | Cleaned Box Count | Empty Frames |
|---|---|---|---|---|---|---|
| **CS:GO** | `train` | 330 | 0 | **330** | 778 | 6 (1.8%) |
| | `valid` | 92 | 7 | **85** | 206 | 0 (0.0%) |
| | `test` | 57 | 4 | **53** | 125 | 0 (0.0%) |
| **CS:GO Total** | | **479** | **11** | **468** | **1,109** | **6** |
|---|---|---|---|---|---|---|
| **Valorant** | `train` | 511 (time-block) | 0 | **511** | 868 | 177 (34.6%) |
| | `val` | 52 (time-block) | 0 | **52** | 127 | 2 (3.8%) |
| | `test` | 57 (time-block) | 1 | **56** | 146 | 3 (5.4%) |
| **Valorant Total** | | **620** | **1** | **619** | **1,141** | **182** |

### Duplicate Audit Results (Cleaned Splits)

| Metric | CS:GO Cleaned | Valorant Cleaned | Notes |
|---|---|---|---|
| **Exact MD5 Duplicate Groups** | **0** | **0** | Every image file is byte-unique |
| **Exact Duplicates Crossing Splits** | **0** | **0** | Zero file-level leakage |
| **Cross-Split Near-Duplicates (dHash $\le 2$)** | **0** | **0** | **100% eliminated from evaluation splits** |
| **Within-Split Near-Duplicates (dHash $\le 2$)** | 7 | 43 | Retained in train split for training volume |

---

## 3. Bounding Box & Annotation Integrity Audit

### Summary Table

| Metric | Roboflow CS:GO | Kaggle Valorant |
|---|---|---|
| **Total Images Audited (Cleaned)** | 468 | 619 |
| **Images Containing Objects** | 462 (98.7%) | 437 (70.6%) |
| **Images with 0 Objects (Background)** | 6 (1.3%) | 182 (29.4%) |
| **Total Bounding Boxes Audited** | 1,109 | 1,141 |
| **Invalid / Zero-Area Boxes ($w \le 0$ or $h \le 0$)** | **0 (0.0%)** | **0 (0.0%)** |
| **Unknown / Unmapped Class IDs** | **0 (0.0%)** | **0 (0.0%)** |
| **Strict Out-of-Bounds Boxes** | **0 (0.0%)** | **27 (2.4%)** *(Max excess: $4.6 \times 10^{-6}$ px)* |
| **Boxes Touching Image Boundaries** | 13 (1.17%) | 70 (6.13%) *(Normal player edge-clipping)* |
| **Maximum Objects in a Single Image** | 6 (95th pct: 4.0) | 7 (95th pct: 4.0) |

### Class Distribution on Cleaned Splits

- **CS:GO (468 Cleaned Images):**
  - `Head` (Class 0): **552 instances** (49.8%)
  - `Target` (Class 1): **557 instances** (50.2%)
- **Valorant (619 Cleaned Images):**
  - `crosshair` (Class 0): **404 instances** (35.4%, 404 images)
  - `enemy` (Class 1): **215 instances** (18.8%, 192 images)
  - `enemyhead` (Class 2): **190 instances** (16.7%, 169 images)
  - `teammate` (Class 3): **332 instances** (29.1%, 235 images)

---

## 4. Visual Annotation Preview Gallery

Twenty visual preview figures are generated and verified in [`reports/figs/week3/`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/):
- **CS:GO Previews:** [`csgo_sample_01.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_sample_01.png) to [`10.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_sample_10.png)
  - Head: Green bounding box with `Head (0)` tag.
  - Target: Orange/Blue bounding box with `Target (1)` tag.
- **Valorant Previews:** [`valorant_sample_01.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/valorant_sample_01.png) to [`10.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/valorant_sample_10.png)
  - crosshair: Yellow box with `crosshair (0)` tag.
  - enemy: Red box with `enemy (1)` tag.
  - enemyhead: Green box with `enemyhead (2)` tag.
  - teammate: Cyan box with `teammate (3)` tag.
- Each figure includes a top metadata banner displaying filename, image dimensions, object count, and detected classes.

---

## 5. Wrapper YAML Confirmation

Both wrapper YAMLs point directly to the cleaned split path lists:
1. [`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml):
   ```yaml
   path: C:/AI Projects/Nocturnum/data/derived/detection
   train: csgo_train.txt
   val: csgo_val.txt
   test: csgo_test.txt
   nc: 2
   names:
     0: Head
     1: Target
   ```
2. [`configs/datasets/valorant.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/valorant.yaml):
   ```yaml
   path: C:/AI Projects/Nocturnum/data/derived/detection
   train: valorant_train.txt
   val: valorant_val.txt
   test: valorant_test.txt
   nc: 4
   names:
     0: crosshair
     1: enemy
     2: enemyhead
     3: teammate
   ```
Both were verified via Ultralytics `check_det_dataset` without warnings or errors.

---

## 6. Files Created or Changed

| File | Status | Description |
|---|---|---|
| `src/nocturnum/detection_data.py` | Updated | Added `create_time_block_valorant_splits` and `clean_cross_split_near_duplicates` |
| `scripts/inventory_detection_data.py` | Updated | Generates cleaned split path lists and wrapper YAMLs |
| `scripts/audit_detection_labels.py` | Updated | Audits cleaned datasets, verifies 0 cross-split duplicates, generates preview figures |
| `data/derived/detection/csgo_train.txt` | Created | Cleaned CS:GO train path list (330 images) |
| `data/derived/detection/csgo_val.txt` | Created | Cleaned CS:GO val path list (85 images; 7 near-dups dropped) |
| `data/derived/detection/csgo_test.txt` | Created | Cleaned CS:GO test path list (53 images; 4 near-dups dropped) |
| `data/derived/detection/valorant_train.txt` | Updated | Cleaned Valorant train path list (511 images; first 80% time-block) |
| `data/derived/detection/valorant_val.txt` | Updated | Cleaned Valorant val path list (52 images; middle 10% time-block) |
| `data/derived/detection/valorant_test.txt` | Updated | Cleaned Valorant test path list (56 images; 1 near-dup dropped) |
| `configs/datasets/csgo.yaml` | Updated | Points to cleaned CS:GO path lists |
| `configs/datasets/valorant.yaml` | Updated | Points to cleaned Valorant path lists |
| `data/derived/detection/csgo_label_audit.csv` | Updated | Audit table for cleaned CS:GO dataset (1,115 rows) |
| `data/derived/detection/valorant_label_audit.csv` | Updated | Audit table for cleaned Valorant dataset (1,323 rows) |
| `tests/test_week3_part01.py` | Updated | Tests verifying cleaned path lists and wrapper YAMLs |
| `tests/test_week3_part02.py` | Updated | Tests verifying cleaned audit counts, 0 cross-split duplicates, and box validity |
| `reports/week3/part02_checklist.md` | Updated | Part 2 verification checklist |
| `reports/week3/part02_report.md` | Updated | This detailed report |
| `docs/PROGRESS.md` | Updated | Progress log updated |

---

## 7. Verification Commands

```powershell
# 1. Run inventory and cleaned path list generation
.\venv\Scripts\python.exe scripts/inventory_detection_data.py

# 2. Run label audit and duplicate check
.\venv\Scripts\python.exe scripts/audit_detection_labels.py

# 3. Verify wrapper YAMLs with Ultralytics
.\venv\Scripts\python.exe -c "from ultralytics.data.utils import check_det_dataset; check_det_dataset('configs/datasets/csgo.yaml'); check_det_dataset('configs/datasets/valorant.yaml'); print('Both YAMLs Valid!')"

# 4. Run full test suite (55 passed)
.\venv\Scripts\python.exe -m pytest -q
```
