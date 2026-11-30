# Week 3 Part 1 Report — Dataset Inventory, Structural Inspection, and Leakage Audit

**Date:** 2026-11-03  
**Part:** Week 3 Part 1 (Dataset Inventory, Grouped Splitting, and Structural Inspection)  
**Status:** Completed — Incorporating Approved Decisions D1, D2, D3 & Resolution Correction  

---

## 1. Executive Summary

Week 3 Part 1 conducted a comprehensive, recursive inspection, structural validation, and leakage audit of both object detection datasets:
1. **Roboflow CS:GO YOLOv8 Dataset** (`CS-Go.v1i.yolov8`)
2. **Kaggle Valorant Object Detection Dataset** (`Valorant object detection image dataset`)

Following user approvals and directives on Decisions D1, D2, D3, and the resolution limitation correction:
- **Zero data modification:** Raw dataset directories remain strictly untouched and read-only.
- **CS:GO Split Integrity Audit:** Audited all 479 CS:GO images across Roboflow splits (`train`: 330, `valid`: 92, `test`: 57). Verified that all 479 filenames originate from 479 distinct source bases — **zero source image leakage across splits**.
- **Valorant Grouped 80/10/10 Split (Seed 42):** Discovered that the 620 raw Valorant images are up to 10 augmented variants of 125 distinct sampled frames taken from a continuous video clip at 30-frame (~1 sec) intervals. Implemented a deterministic group split by base video frame so that all augmented variants of any given frame stay strictly in the same split (**zero augmentation leakage**).
- **Per-Class Instance & Image Counts (D2):** Computed full instance and image distribution tables. Verified that `crosshair` is strictly centered at screen coordinates $(0.4999, 0.4999)$, occurring in 65.2% of images.
- **Ultralytics Wrapper YAMLs (D3):** Generated [`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml) and [`configs/datasets/valorant.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/valorant.yaml) using explicit paths and path lists, verified natively with Ultralytics `check_det_dataset`.
- **Bounding Box Size & Downscale Vanishing Audit (Correction on Limitation 3):** Discovered that after letterbox resizing 1080p Valorant frames to 640x640, **77.9% of `enemyhead` boxes fall below 8 pixels in size**, creating severe risk of small-object vanishing.

---

## 2. Decision D1: Split & Leakage Audit

### CS:GO Dataset (Roboflow Pre-split)
- **Total Images:** 479 (all 640x640, 100% readable, 100% matched `.txt` labels).
- **Split Distribution:**
  - `train`: 330 images (778 boxes; 6 empty negative frames)
  - `valid`: 92 images (223 boxes; 0 empty frames)
  - `test`: 57 images (134 boxes; 0 empty frames)
- **Roboflow Augmentation Leakage Check:** Checked source base filenames (`<stem>_jpg.rf.<hash>`). Exactly 479 distinct bases were identified. **Zero overlap across splits.** The Roboflow split is clean with respect to source images.

### Valorant Dataset (Grouped 80/10/10 Split)
- **Total Images:** 620 (all 1920x1080, 100% readable, 100% matched `.txt` labels).
- **Source Frame Grouping:** Filename analysis revealed 125 unique base frames (`frame_00001` through `frame_03781`), representing 125 distinct timestamps sampled at 30-frame intervals (every 1.0 second at 30 fps) from a continuous match clip.
- **Grouped Split Execution:** Using random seed 42, the 125 base frame groups were partitioned into:
  - `train`: 100 base frame groups $\rightarrow$ **476 images** (137 empty background frames, 28.8%)
  - `val`: 12 base frame groups $\rightarrow$ **70 images** (17 empty background frames, 24.3%)
  - `test`: 13 base frame groups $\rightarrow$ **74 images** (28 empty background frames, 37.8%)
- **Saved Path Lists:**
  - [`data/derived/detection/valorant_train.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_train.txt) (476 lines)
  - [`data/derived/detection/valorant_val.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_val.txt) (70 lines)
  - [`data/derived/detection/valorant_test.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_test.txt) (74 lines)
- > [!IMPORTANT]
  > **Temporal Proximity Caveat:** Although grouping by base frame prevents augmentation leakage, all 125 source frames originate from a single continuous 126-second recording. Adjacent sampled frames (spaced 1.0s apart) exhibit similar lighting, map layout, and agent skins. Consequently, validation and test metrics will be somewhat optimistic compared to testing on completely unseen gameplay matches.

---

## 3. Decision D2: Per-Class Counts and Crosshair Consistency

### CS:GO Class Distribution (Total 479 Images)

| Class ID | Class Name | Total Instances | Image Count | % of Images |
|---|---|---|---|---|
| 0 | `Head` | 565 | 472 | 98.5% |
| 1 | `Target` | 570 | 471 | 98.3% |

*Balance:* Almost perfectly 1:1 ratio between head and target body boxes.

### Valorant Class Distribution (Total 620 Images)

| Class ID | Class Name | Total Instances | Image Count | % of Images |
|---|---|---|---|---|
| 0 | `crosshair` | 404 | 404 | 65.2% |
| 1 | `enemy` | 216 | 193 | 31.1% |
| 2 | `enemyhead` | 190 | 169 | 27.3% |
| 3 | `teammate` | 332 | 235 | 37.9% |

*Empty Frames:* 182 out of 620 images (29.35%) have zero bounding boxes (negative background samples).

### Valorant Crosshair Consistency Check (N = 404)
- **Center X:** Mean = $0.4999$, Std = $0.0037$, Min = $0.4262$, Max = $0.5013$
- **Center Y:** Mean = $0.4999$, Std = $0.0037$, Min = $0.4551$, Max = $0.5394$
- **Original Dimensions:** Mean Width = $14.8$ px ($0.77\%$ of 1920), Mean Height = $15.5$ px ($1.43\%$ of 1080)
- **Consistency Finding:** In unaugmented frames, the crosshair is centered precisely at $(0.5000, 0.5000)$. Slight deviations in Min/Max arise strictly from Roboflow cropping and shifting augmentations. Because crosshair occurs in 65.2% of images with fixed geometry, training YOLOv8 on all 4 classes as approved is straightforward, and crosshairs will be filtered out before target-relative feature generation in Week 4.

---

## 4. Bounding Box Size & Downscale Analysis (Correction on Limitation 3)

When inputting images to YOLOv8, letterboxing scales the longest dimension to `imgsz` and pads the shorter dimension.

### CS:GO Box Sizes (640x640 Native $\rightarrow$ `imgsz = 640`, Scale = 1.0)

| Class Name | Total Instances | Median Width | Median Height | Boxes with $\min(w,h) < 8$ px | Boxes with Area $< 64\text{ px}^2$ |
|---|---|---|---|---|---|
| `Target` | 570 | 23.5 px | 95.2 px | 27 (4.7%) | 0 (0.0%) |
| `Head` | 565 | 9.0 px | 18.5 px | 228 (40.4%) | 131 (23.2%) |

### Valorant Box Sizes (1920x1080 Native $\rightarrow$ `imgsz = 640`, Scale = $1/3 \approx 0.3333$)

| Class Name | Instances | Original Med (W x H) | Resized 640 Med (W x H) | Boxes with $\min(w,h) < 8$ px at 640 | Boxes with Area $< 64\text{ px}^2$ at 640 |
|---|---|---|---|---|---|
| `teammate` | 332 | 130.0 x 240.0 px | 43.3 x 80.0 px | 5 (1.5%) | 2 (0.6%) |
| `crosshair` | 404 | 14.4 x 15.3 px | 4.8 x 5.1 px | 401 (99.3%) | 400 (99.0%) |
| `enemy` | 216 | 43.3 x 100.9 px | 14.4 x 33.6 px | 50 (23.1%) | 12 (5.6%) |
| `enemyhead` | 190 | 15.2 x 15.8 px | **5.1 x 5.3 px** | **148 (77.9%)** | **141 (74.2%)** |

### Impact of Image Resolution on Valorant `enemyhead`

| Target `imgsz` | Effective Scale | Median Width | Median Height | Boxes with $\min(w,h) < 8$ px | % Sub-8px |
|---|---|---|---|---|---|
| **640** | $0.333$ | 5.1 px | 5.3 px | 148 / 190 | **77.9%** |
| **960** | $0.500$ | 7.6 px | 7.9 px | 110 / 190 | **57.9%** |
| **1280** | $0.667$ | 10.1 px | 10.5 px | 68 / 190 | **35.8%** |
| **1920** | $1.000$ | 15.2 px | 15.8 px | 29 / 190 | **15.3%** |

> [!WARNING]
> **Resolution Finding:** At default `imgsz = 640`, more than three-quarters (77.9%) of `enemyhead` bounding boxes shrink to less than 8 pixels, where standard feature-map strides (P3 stride 8) lose spatial resolution. In Part 3/5, training Valorant at `imgsz = 960` or `1280` (with `batch = 4` on the 6 GB GPU) should be evaluated to retain head detectability.

---

## 5. Decision D3: Wrapper YAML Architectures

Two clean wrapper YAML files were generated in [`configs/datasets/`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/):
1. [`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml):
   ```yaml
   path: C:/AI Projects/Nocturnum/CS-Go.v1i.yolov8
   train: train/images
   val: valid/images
   test: test/images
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
Both were validated directly using Ultralytics' `check_det_dataset` utility and resolved without error.

---

## 6. Files Created or Changed

| File | Status | Description |
|---|---|---|
| `src/nocturnum/detection_data.py` | Updated | Added `create_grouped_valorant_splits`, manifest validation, and YOLO parsing |
| `scripts/inventory_detection_data.py` | Updated | Generates manifests, path lists, wrapper configs, per-class tables, and box size audits |
| `data/derived/detection/csgo_image_manifest.csv` | Updated | 479 CS:GO images with split, dimensions, classes, box counts |
| `data/derived/detection/valorant_image_manifest.csv` | Updated | 620 Valorant images with grouped split (`train: 476, val: 70, test: 74`) |
| `data/derived/detection/valorant_train.txt` | Created | Path list for 476 training images |
| `data/derived/detection/valorant_val.txt` | Created | Path list for 70 validation images |
| `data/derived/detection/valorant_test.txt` | Created | Path list for 74 test images |
| `configs/datasets/csgo.yaml` | Created | Ultralytics wrapper configuration for CS:GO |
| `configs/datasets/valorant.yaml` | Created | Ultralytics wrapper configuration for Valorant |
| `tests/test_week3_part01.py` | Updated | Tests verifying manifests, grouped splits, absence of leakage, wrapper YAMLs, and raw data protection |
| `reports/week3/part01_checklist.md` | Updated | Verification checklist reflecting completed audit |
| `reports/week3/part01_report.md` | Updated | This detailed report |
| `docs/PROGRESS.md` | Updated | Progress log updated |

---

## 7. Verification Commands

```powershell
# 1. Run full inventory, grouped split, and box audit
.\venv\Scripts\python.exe scripts/inventory_detection_data.py

# 2. Run Part 1 unit tests
.\venv\Scripts\python.exe -m pytest tests/test_week3_part01.py -v

# 3. Verify wrapper YAMLs with Ultralytics
.\venv\Scripts\python.exe -c "from ultralytics.data.utils import check_det_dataset; check_det_dataset('configs/datasets/csgo.yaml'); check_det_dataset('configs/datasets/valorant.yaml'); print('Both YAMLs Valid!')"

# 4. Run entire project test suite
.\venv\Scripts\python.exe -m pytest -q
```
