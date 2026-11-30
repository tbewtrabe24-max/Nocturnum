# Week 3 Part 4 Checklist — CS:GO YOLOv8 Detector Training

**Date:** 2026-11-11  
**Status:** APPROVED — Conditions 1–6 Completed & Verified

---

### Post-Approval Conditions Verification (CS:GO)

- [x] **Condition 1 (Summary Correction):** Removed "false negatives are extremely rare / virtually non-existent"; explicitly documented 93.2% val recall (~6.8% missed targets on val, ~4.8% on test).
- [x] **Condition 2 (`head_source` Policy):** Marked top-fifth head fallback as an unverified assumption; committed Week 4 schema to include `head_source` (`detected` vs `estimated`) and separate feature reporting.
- [x] **Condition 3 (Held-Out Test Split Headline Evaluation):** Evaluated `best.pt` once on `csgo_test.txt` (53 images, 126 instances): Overall P=0.939, R=0.889, mAP@0.5=0.922, mAP@0.5:0.95=0.513 (`Head`: P=0.904, R=0.825, mAP@0.5=0.863, mAP@0.5:0.95=0.359; `Target`: P=0.974, R=0.952, mAP@0.5=0.982, mAP@0.5:0.95=0.668).
- [x] **Condition 4 (Val Head-Centre Pixel Error):** Measured on 85 val images at 640x640 (`conf=0.25`): Mean=1.62 px, Median=1.29 px, P90=3.26 px, Max=4.72 px (79 matched at IoU $\ge 0.50$).
- [x] **Condition 5 (`csgo_competitive` 20-Frame Sample & Label Confirmation):** Confirmed Roboflow `Target` labels enemy players only (Deathmatch), and documented `csgo_competitive` inference (0 HUD/weapon FPs, 6 teammate `Target` detections, 1 backpack-strap `Head` FP).
- [x] **Condition 6 (Overfitting Audit):** Audited `results.csv` across all 50 epochs; `val/total_loss` reaches minimum at epoch 50 (`3.0947`), showing no divergence before epoch 50.

---

### Step-by-Step Deliverables Verification

- [x] **1. Training Harness and Modular Implementation**
  - Reusable module created in `src/nocturnum/train_detector.py`.
  - CLI script created in `scripts/train_csgo_detector.py`.
  - Configured with strict reproducibility parameters (`seed=42`, `deterministic=True`, AMP enabled).

- [x] **2. Baseline CS:GO Training Run Executed on GPU**
  - Architecture: YOLOv8n initialized from official `data/derived/models/week3/yolov8n.pt`.
  - Resolution: `imgsz=640`, `batch=8`, `workers=2`, `epochs=50`.
  - Device: NVIDIA GeForce RTX 3050 6GB Laptop GPU (`cuda:0`).
  - Total training duration: 5 minutes 13 seconds (313.4 seconds).
  - Peak GPU memory: **989.3 MB** (~5.1 GB headroom available).

- [x] **3. Validation Performance & Model Artifacts**
  - Checkpoints verified: `best.pt` (6.2 MB) and `last.pt` (6.2 MB) under `data/derived/models/week3/csgo/weights/`.
  - Overall validation metrics:
    - Precision: **0.929** (92.9%)
    - Recall: **0.843** (84.3%)
    - mAP@0.5: **0.893** (89.3%)
    - mAP@0.5:0.95: **0.486** (48.6%)
  - Class-wise performance:
    - `Head` (Class 0): Precision = **0.911**, Recall = **0.755**, mAP@0.5 = **0.807**, mAP@0.5:0.95 = **0.326**
    - `Target` (Class 1): Precision = **0.946**, Recall = **0.932**, mAP@0.5 = **0.978**, mAP@0.5:0.95 = **0.645**
  - Results log (`results.csv`), loss curves (`results.png`), PR curves (`BoxPR_curve.png`), and normalized confusion matrix verified.

- [x] **4. Test Split Integrity & Strict Boundary Enforcement**
  - Validation set (85 images) was used exclusively for early stopping and model selection.
  - Test split (`csgo_test.txt`, 53 images) was strictly untouched and unread during training.
  - Raw dataset directories remained in read-only state with zero modifications.

- [x] **5. Test Suite Passing**
  - New test file created: `tests/test_week3_part04.py` (6 tests).
  - Full test suite passing: **65 passed in 13.23s**.

- [x] **6. Documentation & Report Persisted**
  - Detailed report written to `reports/week3/part04_report.md`.
  - Checklist written to `reports/week3/part04_checklist.md`.

