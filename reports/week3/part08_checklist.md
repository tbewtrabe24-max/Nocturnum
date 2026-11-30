# Part 8 Checklist: Final Deliverables & Week 3 Closeout

**Phase:** Week 3 (CV Pipeline II — Object Detection Training)  
**Part:** 8 (Final Deliverables & Week 3 Closeout)  
**Target Date:** November 2026  
**Status:** Complete  

---

## Deliverables & Tasks

- [x] **1. Object Detection Demo Notebook (`notebooks/week3_object_detection_demo.ipynb`):**
  - [x] Loads CS:GO and Valorant detector checkpoints (`csgo/weights/best.pt`, `valorant_1280/weights/best.pt`).
  - [x] Explains domain caveats: CS:GO deathmatch-domain measurement (fires on teammates as Target in competitive clips); Valorant single-recording feasibility smoke test (`enemyhead` recall < 0.40).
  - [x] Demonstrates end-to-end inference and overlay plotting on sample gameplay frames.
  - [x] Prototypes Week 4 target-relative spatial aim feature extraction with `head_source` flag (`detected` vs `estimated`).
  - [x] Verifies the D3 held-out test guard.
- [x] **2. Labelled Set Ingestion & Validation Script (`scripts/import_labelled_set.py`):**
  - [x] Validates user-labelled Roboflow YOLO exports against reference `classes.txt`.
  - [x] Verifies every image has a corresponding `.txt` label file.
  - [x] Checks bounding box coordinate bounds within $[0, 1]$.
  - [x] Matches images against expected frame lists (`csgo_competitive_labelling_frames.txt` or `valorant_sunain_test_labelling_frames.txt`).
  - [x] Strict safety: Read-only access to inputs; writes validation report markdown only; refuses to target raw dataset directories.
- [x] **3. D3 Training Guard (`src/nocturnum/train_detector.py`):**
  - [x] Implemented `assert_no_d3_frames_in_training(data_yaml_path)` to ensure D3 held-out test frames can never appear in any training path list.
  - [x] Added assertion directly inside `train_detector()`.
- [x] **4. Week 3 Executive Summary (`reports/week3_summary.md`):**
  - [x] Captures complete Week 3 metrics, methodology, and hardware profiling across Parts 0–8.
  - [x] Explicitly labels CS:GO test split as a deathmatch-domain measurement, not competitive accuracy.
  - [x] Explicitly frames Valorant test split as a single-recording smoke test, with `enemyhead` recall (< 0.40) as a documented limitation.
  - [x] Details Week 4 plan: Option (a) fine-tuning vs Option (b) fallback for CS:GO; `head_source` fallback flag for Valorant.
  - [x] Documents D2 and D3 labelling sets status as DONE (imported and validated).
  - [x] Includes D3 evaluation results (mAP@0.5 = 0.282 overall across 50 clips) and generalization gap.
  - [x] Includes D2 CS:GO fine-tune results (0.936 mAP@0.5 on Roboflow test split; holdout error analysis).
- [x] **5. D2 & D3 Export Ingestion, Evaluation & Fine-Tuning:**
  - [x] Validated both exports via `scripts/import_labelled_set.py` (PASS on both sets).
  - [x] Evaluated `valorant_1280/weights/best.pt` once on D3 independent test set (`scripts/eval_d3.py` -> `reports/d3_eval_report.md`).
  - [x] Split D2 80 frames 60/20 (`seed=42`). Merged 60 into `csgo_comp_train.txt` (390 images total).
  - [x] Fine-tuned CS:GO detector (`csgo_comp`) with classes `Head`, `Target`, `Teammate` on RTX 3050 GPU.
  - [x] Evaluated Roboflow test split (0.936 mAP@0.5) and 20-frame competitive holdout once.
  - [x] Analyzed teammate-as-Target error rate: baseline predicted 4/10, fine-tuned predicted 5/10. Plainly documented that fine-tuning with 60 frames did not reduce errors.
- [x] **6. Unit Test Suite (`tests/test_week3_part08.py`):**
  - [x] Tests D3 guard function on clean training list (passes) and on simulated contaminated list (raises RuntimeError).
  - [x] Tests `scripts/import_labelled_set.py` validation logic (valid export, invalid coordinate, wrong class ID, protected folder block).
  - [x] Validates notebook file integrity, D3 eval report, and CS:GO fine-tune report.
- [x] **7. Progress Tracking (`docs/PROGRESS.md`):**
  - [x] Updated to record completion of Parts 6, 7, and 8, D2/D3 ingestion, D3 eval, and CS:GO fine-tuning.
