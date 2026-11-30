# Week 3 Part 4 Report — CS:GO YOLOv8 Detector Training

**Date:** 2026-11-11 (Revised with post-approval conditions 1–6)  
**Part:** Week 3 Part 4 (Train & Audit the CS:GO YOLOv8 Detector)  
**Status:** APPROVED (with conditions fulfilled)  

---

## 1. Executive Summary

Week 3 Part 4 fine-tuned a game-specific **YOLOv8 nano detector** on the Roboflow CS:GO dataset using the cleaned, leak-free split configurations established in Part 2. Training executed on the local **NVIDIA GeForce RTX 3050 6GB Laptop GPU** utilizing Automatic Mixed Precision (AMP), batch size 8, and native image resolution 640x640.

**Core Highlights:**
- **Held-Out Test Split Performance — Headline Results (`best.pt` evaluated once on 53 unseen test images, 126 instances):**
  - **Overall:** Precision = **93.9%**, Recall = **88.9%**, mAP@0.5 = **92.2%**, mAP@0.5:0.95 = **51.3%**
  - **`Head` (Class 0, 63 inst.):** Precision = **90.4%**, Recall = **82.5%**, mAP@0.5 = **86.3%**, mAP@0.5:0.95 = **35.9%**
  - **`Target` (Class 1, 63 inst.):** Precision = **97.4%**, Recall = **95.2%**, mAP@0.5 = **98.2%**, mAP@0.5:0.95 = **66.8%**
- **Validation Split (Model Selection Only, 85 images):** Precision = 92.9%, Recall = 84.3%, mAP@0.5 = 89.3%, mAP@0.5:0.95 = 48.6% (`Target` recall = 93.2%, meaning ~6.8% of body targets are still missed).
- **Val Head-Centre Pixel Error (`best.pt` on 85 val images at 640x640, `conf=0.25`):** Mean error = **1.62 px**, Median = **1.29 px**, P90 = **3.26 px** paired with **`Head` recall = 0.755** (PR curve) / **79 of 102 (`77.5%`) matched at $\text{IoU} \ge 0.50$** (the pixel error covers only those 79 matched heads and **excludes the 23 missed/unmatched heads**).
- **Overfitting Audit (330 train images):** Validation total loss decreased monotonically to its minimum at **epoch 50** (`3.0947` vs `3.1116` at epoch 45); no validation-loss divergence before epoch 50.
- **Training Duration & Efficiency:** 50 epochs completed in **5 minutes 13 seconds**; peak VRAM was **989.3 MB** (16.1% of 6,144 MiB).
- **Artifacts Persisted:** Checkpoints (`best.pt`, `last.pt`), training metrics (`results.csv`), test evaluation (`test_eval/`), curves, confusion matrices, and `csgo_competitive` sample overlays are saved under [`data/derived/models/week3/csgo/`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/) and [`reports/figs/week3/`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/).

---

## 2. Training Run & Hardware Telemetry

| Parameter / Resource | Setting / Observed Value | Notes |
|---|---|---|
| **Model Architecture** | YOLOv8n (`yolov8n.pt` baseline) | 129 layers, 3,011,238 parameters, 8.2 GFLOPs |
| **Dataset Configuration** | [`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml) | Pointed to `csgo_train.txt` (330) and `csgo_val.txt` (85) |
| **Image Resolution (`imgsz`)** | 640x640 | Native 1:1 scale for CS:GO dataset |
| **Batch Size / Workers** | Batch 8 / Workers 2 | Windows multiprocessing compliant |
| **Precision** | AMP (FP16 mixed) | Half-precision Tensor Cores enabled |
| **Optimizer** | AdamW (`lr=0.001667`, `momentum=0.9`) | Auto-determined cosine schedule |
| **Hardware** | NVIDIA GeForce RTX 3050 6GB Laptop GPU | CUDA 12.6, Driver 610.47 |
| **Peak GPU VRAM** | **989.3 MB** | ~5.1 GB headroom available |
| **Total Duration** | **5m 13s** (313.4s) | 50 full epochs completed |
| **Inference Latency** | **3.8 ms / image** | >260 FPS inference throughput |

---

## 3. Held-Out Test & Validation Performance (`best.pt`)

### 3.1 Held-Out Test Split — Headline Results (53 Images, 126 Instances — Evaluated Once)

| Class | Images | Instances | Precision (P) | Recall (R) | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|
| **All Classes** | 53 | 126 | **0.939** | **0.889** | **0.922** | **0.513** |
| **`Head` (Class 0)** | 53 | 63 | **0.904** | **0.825** | **0.863** | **0.359** |
| **`Target` (Class 1)** | 53 | 63 | **0.974** | **0.952** | **0.982** | **0.668** |

*Test evaluation saved under [`data/derived/models/week3/csgo/test_eval/`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/test_eval/). Inference speed on test: 1.6 ms preprocess, 10.0 ms inference, 1.5 ms postprocess.*

### 3.2 Validation Split (Model Selection Only — 85 Images, 205 Instances)

| Class | Instances | Precision (P) | Recall (R) | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| **All Classes** | 205 | **0.929** | **0.843** | **0.893** | **0.486** |
| **`Head` (Class 0)** | 102 | **0.911** | **0.755** | **0.807** | **0.326** |
| **`Target` (Class 1)** | 103 | **0.946** | **0.932** | **0.978** | **0.645** |

### Head vs. Target Performance & Week 4 Fallback Policy
1. **Target Detection:** On validation, `Target` achieves 94.6% precision, 93.2% recall, and 97.8% mAP@0.5 (meaning ~6.8% of ground truth targets are missed on val; on the unseen test split, recall is 95.2% with ~4.8% missed).
2. **Head Detection & Val Head-Centre Pixel Error:** `Head` achieves **0.755 recall** and 80.7% mAP@0.5 on val (82.5% recall and 86.3% mAP@0.5 on test). Because `Head` mAP@0.5:0.95 is low (0.326 val / 0.359 test), we measured Euclidean head-centre localization error on the 85 val images (640x640) at `conf=0.25`:
   - **Matched at IoU $\ge 0.50$ (79 / 102 GT heads, i.e., `77.5%` matched; `Head` PR-curve recall = `0.755`):** Mean = **1.62 px**, Median = **1.29 px**, Std = **1.05 px**, P90 = **3.26 px**, Max = **4.72 px** (mean matched GT head box max-dim = 27.76 px). **Note:** This 1.62 px metric covers **only the 79 of 102 heads matched at $\text{IoU} \ge 0.50$** and **excludes the 23 missed/unmatched heads**.
   - **Matched at IoU $\ge 0.10$ (85 / 102 GT heads; 17 GT heads had zero overlap $\ge 0.10$ at `conf=0.25`):** Mean = **1.71 px**, Median = **1.34 px**, Std = **1.15 px**, P90 = **3.31 px**, Max = **5.10 px**.
   - **Conclusion:** When a head is detected, its centre lies within ~1.3 px (median) / 1.62 px (mean) of ground truth; low `mAP@0.5:0.95` is driven by both IoU sensitivity on small boxes and the ~24.5% missed-head rate on val.
3. **Unverified Top-Fifth Head Fallback Policy (Week 4 Requirement):** Estimating a head centroid from the top fifth of a `Target` box when `Head` is missed is an **unverified heuristic assumption** (e.g., crouching, peeking, or partial occlusion shifts the true head position). If used in Week 4, **every row must carry a `head_source` flag (`detected` vs `estimated`)**, and all head-based aim features must be computed and reported separately for each case.

### 3.3 Training vs. Validation Loss Overfitting Check (330 Train Images)

Checked `results.csv` across all 50 epochs (`train/total_loss = box + cls + dfl`, `val/total_loss = box + cls + dfl`):
- **`val/total_loss`:** Decreases to its minimum at **epoch 50 (`3.0947`)**, improving slightly even after epoch 45 (`3.1116`). Does **not** rise before epoch 50.
- **`val/cls_loss`:** Decreases steadily to its minimum at **epoch 50 (`0.6630`)** vs epoch 45 (`0.6904`).
- **`val/box_loss` & `val/dfl_loss`:** Both reach minima at **epoch 45 (`1.3186` and `1.1026`)** and fluctuate within noise at epoch 50 (`1.3213` [+0.0027] and `1.1104` [+0.0078]).
- **Best Checkpoint (`best.pt`):** Selected around epoch 45–46 (`mAP50=0.8945` at epoch 46, `mAP50-95=0.4851` at epoch 45).
- **Conclusion:** Despite only 330 training images, augmentation and cosine LR decay prevented validation divergence before epoch 50. The final train-to-val total loss gap at epoch 50 is modest (`2.6524` train vs `3.0947` val).

---

## 4. Visual Validation, `csgo_competitive` Inference & Failure Mode Analysis

### 4.1 Roboflow Dataset Label Scope & `csgo_competitive` Sample Audit (20 Frames, 800x600)
1. **`Target` Class Definition in Roboflow CS:GO:** Visual inspection of Roboflow training/validation previews ([`csgo_sample_01.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_sample_01.png), [`csgo_sample_03.png`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_sample_03.png), `val_batch0_labels.jpg`) confirms the source clips were recorded in Valve Deathmatch where labeled `Target` boxes correspond to **enemy players only** (`Enemy: BOT ...`). There is **no `teammate` class** in the Roboflow CS:GO dataset.
2. **Inference on 20 Sampled `csgo_competitive` Frames (5 clips x 4 frames, `800x600`):**
   Saved annotated predictions and CSV under [`reports/figs/week3/csgo_competitive_sample/`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_competitive_sample/). Notice that the `csgo_competitive` demo recordings actually have most HUD elements hidden (`cl_draw_only_deathnotices 1`: only crosshair, top-right killfeed/deathnotices, and first-person weapon viewmodel are rendered).
   Across all 20 frames (10 total detections: 7 `Target`, 3 `Head`):
   - **HUD & Weapon Viewmodel False Positives:** **0 false positives** on the top-right killfeed/deathnotices, crosshair, or weapon viewmodels (AWP, AK-47, M4A1-S, knife, gloves), and 0 false positives across all 15 empty frames.
   - **Teammate False Positives (Known Limitation):** Because the CS:GO detector was trained on Roboflow deathmatch data where every labeled player is an enemy (`Target` has no `teammate` class), it detects friendly teammates as `Target` in 5v5 competitive footage (**6 teammate instances across 4 of the 20 sampled competitive frames**, accounting for 6 of the 7 `Target` detections):
     - `comp_01` (T spawn): 3 T teammates detected as `Target` (`0.76, 0.68, 0.55`) and 2 `Head` (`0.64, 0.63`).
     - `comp_06` (T side long doors): 1 T teammate detected as `Target` (`0.49`).
     - `comp_09` (CT side CT ramp): 1 CT teammate detected as `Target` (`0.65`).
     - `comp_15` (T side): 1 T teammate detected as `Target` (`0.63`) + **1 `Head` false positive (`0.34`) on his backpack/rifle strap** instead of his actual head.
   - **Week 4 Impact & Options (CRITICAL):** Week 4 **must NOT treat `Target` detections in competitive clips as enemy-only**. Two mitigation options exist going forward:
     1. **Fine-tune on a small set of labelled competitive frames** that explicitly include a `teammate` class (matching Valorant's 4-class separation), OR
     2. **Restrict target-relative features to deathmatch-style footage** where all visible player models are valid enemies.

### 4.2 General Failure Modes on Validation
Visual inspection of validation batches ([`reports/figs/week3/csgo_val_batch0_pred.jpg`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_val_batch0_pred.jpg) vs. [`csgo_val_batch0_labels.jpg`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/csgo_val_batch0_labels.jpg)):
1. **Extreme Distance Heads:** Heads under 4 pixels wide on long sightlines are occasionally missed (`Head` recall 75.5% val / 82.5% test).
2. **Backpack / Prop Confusion:** As seen in `comp_15`, close behind-the-back gear/weapon straps can trigger low-confidence `Head` false positives.

---

## 5. Artifacts and Model Deliverables

All training artifacts are preserved under [`data/derived/models/week3/csgo/`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/):
- **Weights:**
  - Best model: [`weights/best.pt`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/weights/best.pt) (6,507,242 bytes)
  - Last checkpoint: [`weights/last.pt`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/weights/last.pt) (6,507,242 bytes)
- **Training Curves & Metrics:**
  - Training metrics log: [`results.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/results.csv)
  - Loss and metric curves: [`results.png`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/results.png)
  - Precision-Recall curves: [`BoxPR_curve.png`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/BoxPR_curve.png)
  - Normalized confusion matrix: [`confusion_matrix_normalized.png`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/confusion_matrix_normalized.png)
- **Configuration & Environment:**
  - Training summary JSON: [`training_summary.json`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/training_summary.json)
  - Environment metadata: [`environment.yaml`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/environment.yaml)
  - Resolved config copy: [`resolved_train_config.yaml`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week3/csgo/resolved_train_config.yaml)

---

## 6. Files Created or Changed

| File | Status | Description |
|---|---|---|
| `src/nocturnum/train_detector.py` | Created | Reusable detector training and profiling module |
| `scripts/train_csgo_detector.py` | Created | CS:GO training execution CLI |
| `data/derived/models/week3/csgo/weights/best.pt` | Generated | Best model checkpoint (6.2 MB) |
| `data/derived/models/week3/csgo/weights/last.pt` | Generated | Epoch 50 checkpoint (6.2 MB) |
| `data/derived/models/week3/csgo/results.csv` | Generated | Complete 50-epoch training and validation loss history |
| `data/derived/models/week3/csgo/training_summary.json` | Generated | Run summary with peak VRAM, duration, and final metrics |
| `reports/figs/week3/csgo_results.png` | Saved | Training loss & mAP curves |
| `reports/figs/week3/csgo_confusion_matrix_normalized.png` | Saved | Normalized confusion matrix |
| `reports/figs/week3/csgo_val_batch0_pred.jpg` | Saved | Validation batch prediction overlay |
| `tests/test_week3_part04.py` | Created | Unit test suite covering checkpoints, results schema, and config integrity |
| `reports/week3/part04_checklist.md` | Created | Part 4 verification checklist |
| `reports/week3/part04_report.md` | Created | This detailed report |
| `docs/PROGRESS.md` | Updated | Progress log updated |

---

## 7. Next Steps for Part 5 (Valorant Detector Training)

1. Review this CS:GO run and confirm approval.
2. In Part 5, execute the planned **1-epoch smoke test for Valorant at `imgsz = 960`, `batch = 4`** to verify VRAM headroom on the RTX 3050.
3. If memory headroom is confirmed ($< 4.5\text{ GB}$), train the full 50 epochs at `imgsz = 960` to maximize `enemyhead` recall.

