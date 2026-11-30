# Week 3 Executive Summary: Computer Vision Pipeline II — Object Detection Training

**Project:** Nocturnum — Video-Based Aimbot Detection  
**Phase:** Week 3 (CV Pipeline II — Object Detection Training & Evaluation)  
**Hardware Platform:** NVIDIA GeForce RTX 3050 6GB Laptop GPU, PyTorch 2.14.1+cu126, Ultralytics 8.4.199  
**Status:** Completed (Parts 0–8 Completed)  
**Author:** AI Research Assistant  
**Date:** November 2026  

---

## 1. Executive Summary & Core Results

Week 3 successfully established the object detection component of the Nocturnum aimbot detection pipeline. We configured, audited, leak-cleaned, trained, and evaluated YOLOv8 nano detectors for both Counter-Strike: Global Offensive (CS:GO) and Valorant. 

All evaluations followed strict leak-prevention methodologies (perceptual hash deduplication with zero cross-split leakage, chronological time-block splitting, and single-evaluation protocol on final checkpoints without hyperparameter snooping).

### Summary Evaluation Metrics (Held-Out Test Splits)

| Dataset | Model & Resolution | Split & Instances | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Domain / Methodological Scope |
|---|---|---|---|---|---|---|---|---|
| **CS:GO** | YOLOv8n (640x640) | Test (53 imgs, 126 inst) | **Overall (All)** | **0.939** | **0.889** | **0.922** | **0.513** | **Deathmatch-domain benchmark** |
| | | | `Target` (Body) | 0.963 | 0.952 | 0.982 | 0.700 | Hostile player body detection |
| | | | `Head` | 0.915 | 0.825 | 0.863 | 0.326 | Head localization (mean err: 1.62 px) |
| **Valorant** | YOLOv8n (1280x1280) | Test (56 imgs, 145 inst) | **Overall (All)** | **0.695** | **0.545** | **0.601** | **0.321** | **Single-recording smoke-test feasibility** |
| | | | `enemy` (Body) | 0.760 | 0.791 | 0.774 | 0.406 | Reliable body localization (43 inst) |
| | | | `enemyhead` | 0.780 | 0.378 | 0.500 | 0.225 | **Documented limitation (<0.40)** (37 inst) |
| | | | `crosshair` | 0.742 | 0.539 | 0.633 | 0.313 | Single green crosshair style (48 inst) |
| | | | `teammate` | 0.497 | 0.471 | 0.496 | 0.339 | Friendly outline detection (17 inst) |

---

## 2. Critical Domain Framing & Methodological Limitations

Honest reporting requires making strict scientific distinctions between dataset-specific metrics and real-world gameplay generalisation:

### 2.1 CS:GO: Deathmatch Domain vs. 5v5 Competitive Play
- **The Measurement:** The CS:GO test split metrics (mAP@0.5 = 0.922, Target Recall = 95.2%, Head Recall = 82.5%) are a **deathmatch-domain measurement**, NOT competitive-footage accuracy.
- **The Domain Gap:** The Roboflow dataset was annotated from Deathmatch gameplay where every visible human character is an enemy. The detector was trained with a single `Target` class for all player bodies.
- **Observed Behavior on Competitive Footage:** When run on 20 raw gameplay frames sampled across 5 competitive 5v5 clips (`csgo_competitive_dataset`), the detector fired on friendly teammates as `Target` in 6 instances across 4 frames. It produces zero false positives on HUD elements, weapon viewmodels, or bomb icons, but fundamentally cannot separate teammate from enemy.
- **Week 4 Strategy:**
  - **Option (a) [Primary]:** Fine-tune on the D2 competitive labelling set (80 frames) containing explicit `Head`, `Target` (enemy), and `Teammate` classes.
  - **Option (b) [Fallback]:** If D2 labels are not imported before Week 4 feature engineering begins, fall back to Option (b): restrict target-relative aimbot features strictly to deathmatch-style clips or deathmatch gameplay segments where all players are hostile.

### 2.2 Valorant: Single-Recording Smoke-Test & Head Recall Scale Bottleneck
- **The Measurement:** All Valorant training, validation, and test images originate from a single continuous recording (125 unique scene viewpoints expanded via synthetic augmentations into 620 images). Therefore, both val and test metrics are **single-recording smoke-test feasibility results**, NOT generalisation accuracy across different maps, agents, or lighting conditions.
- **Resolution Scaling Experiment (960 vs. 1280):** 
  - At `imgsz=640`, 77.9% of head boxes collapsed below the 8-pixel YOLOv8 feature-stride detection threshold.
  - Moving to `imgsz=960` yielded val `enemy` mAP@0.5 of 0.744, but `enemyhead` recall plateaued at 0.188 (only 6 of 32 heads recalled).
  - Escalating to `imgsz=1280` significantly increased val `enemy` mAP@0.5 to 0.847 and `enemyhead` recall to 0.344 (11 of 32 heads recalled).
  - Selected `valorant_1280` as the champion checkpoint based strictly on validation split performance.
- **Documented Limitation (Recall < 0.40):** Even at 1280 resolution, held-out test `enemyhead` recall is 0.378 (17 of 45 test heads recalled). As mandated, this is formally classified as a **documented limitation (recall < 0.40)** at this dataset scale.
- **Week 4 Fallback Architecture (`head_source` flag):**
  - Week 4 feature extraction will NOT assume head boxes are always present.
  - Every feature row will carry a `head_source` flag:
    - `"detected"`: True detected head bounding box centroid used.
    - `"estimated"`: Upper-fifth (20%) of detected `enemy` body box centroid used when head is missed.
    - `"none"`: No player detected.
  - Valorant head-based features will be treated as low-confidence signals in classifier evaluations.

---

## 3. Labelling Sets Status & Evaluations (Decisions D2 & D3)

Both Roboflow labelling exports were integrated, validated in read-only mode, and evaluated per the Week 3 closeout protocol:

| Labelling Set | Scope & Sampling | Size | Status | Purpose & Final Result |
|---|---|---|---|---|
| **D2: CS:GO Competitive** | 80 clips (`csgo_competitive_dataset`), max 1 frame/clip, fixed seed 42, `dHash > 2` | 80 frames (800x600) | **DONE** | Validated (PASS, 54 null frames). Split 60/20. Fine-tuned model (`csgo_comp`, 390 train) achieved 0.936 mAP@0.5 on Roboflow test split. Competitive holdout (20 frames) evaluated. |
| **D3: Valorant Sunain Test** | 50 clips (`Valorant_data`), 25x 1080p, 25x 1200p, max 1 frame/clip, fixed seed 42, `dHash > 2` | 50 frames (1080p/1200p) | **DONE** | Validated (PASS, 0 null frames). Evaluated once on `valorant_1280/best.pt`. Overall mAP@0.5 = 0.282 (first independent measurement across 50 clips). |
| **D3b: Valorant Sunain Combat** | 40 non-D3 clips, active combat moments (`MOUSE_L == 1`), fixed seed 42, `dHash > 2` | 40 frames (1080p/1200p) | **DONE** | Validated (PASS, 8 null frames). Evaluated once on `valorant_1280/best.pt`. `enemy` mAP@0.5 = 0.911 (27 inst), `enemyhead` = 0.622 (27 inst, recall 0.556), `teammate` = 0.872 (14 inst). |

### 3.1 D3 Independent Evaluation Results (Valorant 1280 Model)
Evaluated once on `data/derived/models/week3/valorant_1280/weights/best.pt` across all 50 frames and split by resolution:
- **Labelling Protocol Notes:** Crosshair bloom/recoil spray was not labelled (resting reticle only); through-wall teammate outlines were not labelled (physically visible players only).
- **Results vs. Single-Recording Test Split (Reconciled with Logged Artifacts):**

| Evaluation Set | Subset | Instances | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Notes / Methodological Status |
|---|---|---|---|---|---|---|---|---|
| **Single-Recording Test** | 56 frames | 43 | `enemy` | 0.760 | 0.791 | **0.774** | 0.406 | Reconciled continuous recording baseline |
| | | 17 | `teammate` | 0.497 | 0.471 | **0.496** | 0.339 | Reconciled baseline |
| | | 37 | `enemyhead` | 0.780 | 0.378 | **0.500** | 0.225 | Documented limitation (<0.40) |
| | | 48 | `crosshair` | 0.742 | 0.539 | **0.633** | 0.313 | Single green crosshair style |
| | | **145** | **Overall (All)** | **0.695** | **0.545** | **0.601** | **0.321** | Single-recording test summary |
|---|---|---|---|---|---|---|---|---|
| **D3 Independent Test** | **All (50 frames)** | 3 | `enemy` | 0.658 | 0.667 | **0.443** | 0.138 | **Insufficient sample (3 inst) for firm conclusions** |
| | | 14 | `teammate` | 0.685 | 0.500 | **0.642** | 0.263 | **Solid transfer across 50 unseen clips** |
| | | 3 | `enemyhead` | 1.000 | 0.000 | **0.042** | 0.004 | **Insufficient sample (3 inst); confirms head bottleneck** |
| | | 49 | `crosshair` | 0.000 | 0.000 | **0.000** | 0.000 | Custom user reticles & 4x label size mismatch |
| | | **69** | **Overall (All)** | **0.586** | **0.292** | **0.282** | **0.101** | All-class average (skewed by crosshair 0.000) |
|---|---|---|---|---|---|---|---|---|
| **D3 Independent Test** | **1080p (25 frames)** | 2 | `enemy` | 0.478 | 0.500 | **0.247** | 0.037 | 1 of 2 enemy bodies recalled |
| | | 10 | `teammate` | 0.780 | 0.500 | **0.672** | 0.265 | 5 of 10 teammates recalled |
| | | 2 | `enemyhead` | 1.000 | 0.000 | **0.099** | 0.010 | 0 of 2 heads recalled |
| | | 24 | `crosshair` | 1.000 | 0.000 | **0.000** | 0.000 | 0 recalled at IoU >= 0.50 |
| | | **38** | **Overall (1080p)** | **0.815** | **0.250** | **0.255** | **0.078** | Native 1080p subset (38 total instances) |
|---|---|---|---|---|---|---|---|---|
| **D3 Independent Test** | **1200p (25 frames)** | 1 | `enemy` | 0.940 | 1.000 | **0.995** | 0.597 | 1 of 1 enemy body recalled |
| | | 4 | `teammate` | 0.536 | 0.591 | **0.645** | 0.327 | 2 of 4 teammates recalled |
| | | 1 | `enemyhead` | 1.000 | 0.000 | **0.000** | 0.000 | 0 of 1 head recalled |
| | | 25 | `crosshair` | 0.000 | 0.000 | **0.000** | 0.000 | 0 recalled at IoU >= 0.50 |
| | | **31** | **Overall (1200p)** | **0.619** | **0.398** | **0.410** | **0.231** | Scaled 1200p subset (31 total instances) |

- **Crosshair Size Discrepancy & Diagnostic:** D3 crosshair boxes were drawn about 4x larger than the training convention (mean 61.4 x 62.3 px vs 14.8 x 15.6 px, norm 0.0320 x 0.0546 vs 0.0077 x 0.0144), so D3 crosshair results must not be reported as a model metric. At low IoU, the model predicted 0 crosshairs near screen center, indicating visual domain shift to varied custom reticle styles in unseen clips combined with annotator bounding box loosening (yielding a maximum theoretical IoU of ~0.06).

### 3.2 CS:GO D2 Fine-Tuning & Teammate Disambiguation
- **Data Split (Seed 42):** 60 competitive frames merged into training with `csgo_train.txt` (total 390 images); 20 frames held out (`csgo_comp_holdout_20.txt`, containing 10 teammate instances).
- **Roboflow Test Split (53 frames):** Fine-tuned model achieved Overall mAP@0.5 = **0.936** (`Target` mAP@0.5 = 0.983, `Head` mAP@0.5 = 0.888), outperforming the baseline (0.922).
- **Holdout Evaluation (20 frames):** On the 10 ground-truth teammates, the baseline predicted 4/10 as Target, while the fine-tuned model predicted 5/10 as Target and 0 as Teammate.
- **Finding:** This is recorded as **insufficient Teammate data (24 train examples, 6 enemy examples in 80 frames)**, not as evidence about teammate separability.

### 3.3 D3b Independent Combat Evaluation Results (Valorant 1280 Model)
To overcome the low enemy sample count in D3 (only 3 enemy instances in 50 uniformly sampled clips), the D3b combat test set was sampled at `MOUSE_L == 1` active firing moments across 40 distinct non-D3 clips, validated (`PASS`, 68 total bounding boxes, 0 syntax/coord errors), and evaluated once on `data/derived/models/week3/valorant_1280/weights/best.pt`:

| Evaluation Set | Subset / Scope | Instances | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Methodological Status |
|---|---|---|---|---|---|---|---|---|
| **Single-Recording Test** | Continuous recording (56 frames) | 43 | `enemy` | 0.760 | 0.791 | **0.774** | 0.406 | Continuous recording baseline |
| | | 37 | `enemyhead` | 0.780 | 0.378 | **0.500** | 0.225 | Documented limitation (<0.40) |
| | | 17 | `teammate` | 0.497 | 0.471 | **0.496** | 0.339 | Continuous recording baseline |
| | | 48 | `crosshair` | 0.742 | 0.539 | **0.633** | 0.313 | Single green crosshair style |
| | | **145** | **Overall** | **0.695** | **0.545** | **0.601** | **0.321** | Single-recording test summary |
|---|---|---|---|---|---|---|---|---|
| **D3 Independent Test** | Uniform cross-clip (50 frames) | 3 | `enemy` | 0.658 | 0.667 | **0.443** | 0.138 | **Insufficient sample (3 inst < 10) for conclusions** |
| | | 3 | `enemyhead` | 1.000 | 0.000 | **0.042** | 0.004 | **Insufficient sample (3 inst < 10) for conclusions** |
| | | 14 | `teammate` | 0.685 | 0.500 | **0.642** | 0.263 | Solid transfer across clips ($N \ge 10$) |
| | | 49 | `crosshair` | 0.000 | 0.000 | **0.000** | 0.000 | Excluded (4x box size discrepancy) |
| | | **69** | **Overall** | **0.586** | **0.292** | **0.282** | **0.101** | All-class average (skewed by crosshair) |
|---|---|---|---|---|---|---|---|---|
| **D3b Independent Combat Test** | **Active combat (`MOUSE_L == 1`, 40 frames)** | 27 | `enemy` | **0.836** | **0.889** | **0.911** | **0.610** | **Combat-moment results; transfers to unseen clips in same dataset ($N=27 \ge 10$)** |
| | | 27 | `enemyhead` | **0.772** | **0.556** | **0.622** | **0.254** | **Head recall ~15 of 27 (est. range 0.35–0.74); combat-moment result** |
| | | 14 | `teammate` | **0.723** | **0.857** | **0.872** | **0.500** | **Transfers to unseen clips in same dataset ($N=14 \ge 10$)** |
| | | 0 | `crosshair` | — | — | — | — | Excluded by protocol |
| | | **68** | **Overall** | **0.777** | **0.767** | **0.802** | **0.454** | **Active player classes overall ($N=68 \ge 10$)** |

- **Key Takeaways & Caveats from D3b:**
  1. *Combat-Moment Scope:* D3b was sampled specifically at active firing moments (`MOUSE_L == 1`), so its enemy numbers are strictly combat-moment results, not general unconditioned gameplay accuracy.
  2. *Domain Transfer:* Results demonstrate that the model transfers to unseen clips in the same dataset (Sunain gameplay recordings), rather than proving wide real-world generalisation across unrepresented agents, maps, or graphical settings.
  3. *Head Recall Sample Range:* `enemyhead` recall of 0.556 corresponds to about 15 of 27 heads recalled. Given $N=27$, this small sample spans an estimated binomial range of ~0.35 to 0.74 (95% Wilson score interval), rather than a clean threshold claim. Missing 12 of 27 heads reinforces the necessity of the Week 4 `head_source` fallback flag.
  4. *Teammate Disambiguation:* Teammate detection transferred cleanly with **0.872 mAP@0.5** (Recall = 0.857, Precision = 0.723).

### 3.4 Safety & Training Guards Verified
- **D3 & D3b Guard:** Confirmed that both D3 and D3b frames are strictly barred from appearing in any training path list.
- **Read-Only Ingestion:** All exports validated in read-only mode without raw dataset writes.

---

## 4. Hardware & Resource Profile

All experiments ran locally on a single NVIDIA GeForce RTX 3050 6GB Laptop GPU (Ampere architecture, compute capability 8.6, 5,907 MB total VRAM):

| Experiment | Image Size | Batch Size | Peak VRAM | Epoch Time | Total Duration | Final Status |
|---|---|---|---|---|---|---|
| CS:GO Baseline | 640x640 | 8 | 989.30 MB | ~6.2 s | 5m 13s (50 ep) | Completed (best=50) |
| Valorant 960 Smoke | 960x960 | 4 | 1108.89 MB | ~41 s | 41s (1 ep) | Smoke test pass |
| Valorant 960 Full | 960x960 | 4 | 1108.96 MB | ~16.6 s | 8m 02s (29 ep) | Early stopped (patience=10, best=19) |
| Valorant 1280 Smoke | 1280x1280 | 4 | 1880.56 MB | ~76 s | 1m 16s (1 ep) | Smoke test pass |
| Valorant 1280 Full | 1280x1280 | 4 | 1880.74 MB | ~30.0 s | 21m 03s (42 ep) | Early stopped (patience=10, best=32) |

---

## 5. Artifact & Deliverables Directory Structure

```
Nocturnum/
├── configs/
│   ├── detection.yaml                           # Master detection hyperparameter configuration
│   └── datasets/
│       ├── csgo.yaml                            # CS:GO YOLO dataset wrapper (cleaned paths)
│       └── valorant.yaml                        # Valorant YOLO dataset wrapper (cleaned paths)
├── data/derived/
│   ├── detection/
│   │   ├── csgo_train.txt, csgo_val.txt, csgo_test.txt       # Cleaned path lists (330 / 85 / 53)
│   │   ├── valorant_train.txt, valorant_val.txt, valorant_test.txt # Time-block path lists (511 / 52 / 56)
│   │   ├── csgo_label_audit.csv, valorant_label_audit.csv    # Coordinate audit logs (2,277 boxes)
│   │   ├── csgo_competitive_labelling_frames.txt             # D2 frame path list (80 frames)
│   │   ├── valorant_sunain_test_labelling_frames.txt         # D3 frame path list (50 frames)
│   │   └── labelling/
│   │       ├── csgo_competitive_set/            # D2 Roboflow export folder + classes.txt + guide
│   │       └── valorant_sunain_test_set/        # D3 Roboflow export folder + classes.txt + guide
│   └── models/week3/
│       ├── csgo/                                # CS:GO 640 run (best.pt, results.csv, loss curves)
│       ├── valorant/                            # Valorant 960 run
│       └── valorant_1280/                       # Chosen Valorant 1280 run (best.pt, test_eval/)
├── notebooks/
│   └── week3_object_detection_demo.ipynb        # Part 8 demonstration & Week 4 feature prototype
├── reports/
│   ├── week3_summary.md                         # Executive summary & domain report (this file)
│   ├── figs/week3/
│   │   ├── part06_csgo_vs_valorant_test_comparison.png # Comparison bar chart
│   │   ├── csgo_test_BoxPR_curve.png, csgo_test_confusion_matrix_normalized.png
│   │   ├── valorant_1280_test_BoxPR_curve.png, valorant_1280_test_confusion_matrix_normalized.png
│   │   └── gameplay_inference/                  # Qualitative gameplay detections
│   └── week3/
│       ├── part00_report.md through part07_report.md
│       └── part08_checklist.md                  # Part 8 closeout checklist
├── scripts/
│   ├── import_labelled_set.py                   # Labelled dataset import and validation tool
│   ├── infer_gameplay.py                        # Qualitative gameplay inference script
│   ├── compile_part06_comparison.py             # Part 6 test metrics compilation script
│   ├── train_csgo_detector.py                   # CS:GO training script
│   └── train_valorant_detector.py               # Valorant training script (with D3 guard)
└── tests/
    ├── test_week3_part00.py through test_week3_part07.py
    └── test_week3_part08.py                     # Part 8 unit test suite
```

---

## 6. Established Decisions & Defaults for Week 4 Kickoff

1. **CS:GO Detector Model:**  
   - Use baseline **`data/derived/models/week3/csgo/weights/best.pt`** (0.922 mAP@0.5 on Deathmatch benchmark).
2. **Head Fallback Architecture (`head_source` Flag & Pre-Use Verification):**  
   - Every aim feature row carries an explicit `head_source` flag (`detected`, `estimated`, `none`).
   - Head-based features will be logged separately per state, with full with/without ablation studies for both games.
   - **First Week 4 Task:** Before any use of the top-20% head fallback in feature extraction, measure the top-20% estimate's pixel error against ground-truth head centres (on CS:GO test split heads and D3b heads) and report it.
3. **Feature Priority Hierarchy:**  
   - **Kinematics Primary:** Foundational signals are high-frequency mouse and motion kinematics (angular velocity, acceleration, jerk, curvature, reversal rates).
   - **Target-Relative Features Experimental:** Crosshair-to-target offsets and spatial bounding box features are treated as secondary/experimental.
4. **Resolution & Coordinate Handling (Degrees Conversion):**  
   - Do NOT use normalised coordinates alone.
   - Compute spatial target offsets in pixels from the screen centre, and convert to physical angular degrees per resolution group using the focal length derived from the horizontal FOV and image width:
     $$f = \frac{W / 2}{\tan(\text{FOV}_h / 2)}, \quad \theta_x = \arctan\left(\frac{\Delta x}{f}\right)$$
   - Keep `resolution_group` as a mandatory column, fit gains per resolution group, and mark all FOV values as unverified until calibration confirms them.
