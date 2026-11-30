# Nocturnum — 8-Week Project Plan & Execution Roadmap

**Updated:** Week 5 Execution Baseline & Empirical Findings (2026-12-01)  
**Status:** Weeks 1–5 Fully Executed & Validated; Weeks 6–8 Ready for Modeling  
**Test Suite:** 153 / 153 Passing (`pytest`)

---

## Executive Summary & Core Hypothesis

Nocturnum reconstructs tick-level angular camera velocity and target-relative aiming telemetry directly from video recordings (`.mp4`/`.mkv`) of CS:GO and Valorant without client hooks or anti-cheat hooks. The pipeline extracts **29 Tier-1 features** (24 dimensionless kinematic ratios/rates and 5 missingness-aware target dynamics), carefully purging domain shortcuts (FPS, resolution, flow estimator, and teammate ambiguity flags).

The system evaluates three distinct modeling architectures:
1. **Unsupervised One-Class Anomaly Detection (Primary Differentiator):** Isolation Forest, One-Class SVM, and Deep Autoencoders trained strictly on clean gameplay, measuring false-positive rates (FPR) on expert human aim.
2. **Supervised Tabular ML:** Random Forest and XGBoost classifiers trained on balanced window datasets with group-aware cross-validation.
3. **Deep Sequence Models:** LSTM, GRU, 1D-CNN, and Temporal Transformers trained on raw angular trajectory sequences to catch micro-corrections and linear humanized aimlock paths.

---

## Project Phase Overview & Weekly Status

| Week | Phase | Status | Primary Focus & Actual Scope Executed |
|---|---|---|---|
| **1** | **Foundation** | **APPROVED** | Environment setup (PyTorch CUDA 12.6, RTX 3050 GPU), dataset acquisition, probe verification across 3 domains, literature review, and HDF5 action telemetry inspection. |
| **2** | **CV Pipeline I** | **APPROVED** | Full probe of 539 clean clips (834,738 frames). Telemetry audit: discovered 49.1% recentering spike rate in Valorant mouse deltas; established continuous kinematics from optical flow only; defined game-specific central ROIs (CS:GO 4:3 vs 16:9). |
| **3** | **CV Pipeline II** | **APPROVED** | Trained champion detectors: CS:GO YOLOv8 nano (`best.pt`, mAP50=89.3%, Target=97.8%) and Valorant 1280 (`best.pt`, enemy mAP50=84.7%). Addressed CS:GO teammate ambiguity; evaluated D2/D3/D3b independent held-out combat benchmarks; calibrated top-20% head fallback (&alpha;=0.10). |
| **4** | **Reconstruction & Clean Curation** | **APPROVED** | Calibrated optical flow against mouse codebooks (0.032-0.035 deg/count empirical response). Large-displacement saturation benchmark. Extracted all 539 clean files. Spectator segment cluster extension (121 clips, 88 min excluded). Grouped leakage-free splits (CS:GO Plan A, 21 Steam IDs + 3 LOMO folds; Valorant 8 sessions; TeaPearce 45 files). Assembled 12,042 clean 2s windows. Defined 29 model features and excluded 7 domain shortcuts. |
| **5** | **Cheat Ingestion & Pre-Processing** | **COMPLETED (PROVISIONAL)** | Ingested 21 cheat clips (32,003 CS:GO frames, 25,302 Valorant frames). Provenance CSV created (12 human-only columns unpopulated). Audited CFR atoms; identified 30-in-60 telecine duplication (collapsed 8 clips with true dt). Adopted Option B domain-specific ROIs. Sliced flow, ran YOLO inference, gated 8 overlay/menu clips to kinematics-only. Excluded montage cuts (`cheat_valorant_07`). Capped windows to max 35 per clip (`seed=42`). Assembled 275 cheat 2s windows, 167 4s windows, and 9 CS2 exploratory windows. Zero clean data alteration. Zero model training. |
| **6** | **Modeling I: One-Class & Baselines** | **PLANNED (NEXT)** | Train Unsupervised One-Class Anomaly Detectors (Isolation Forest, One-Class SVM, Deep Autoencoders) strictly on clean-gameplay splits. Benchmark FPR on expert human aim. Train supervised baselines (Random Forest, XGBoost) on 29 Tier-1 features with group-aware cross-validation. |
| **7** | **Modeling II: Sequence & Transfer** | **PLANNED** | Train Deep Sequence Models (LSTM, GRU, 1D-CNN, Temporal Transformer) on raw angular trajectory time-series. Evaluate sensitivity to micro-corrections and linear aimbot paths. Cross-game generalization testing (CS:GO &harr; Valorant) on domain-invariant kinematics. |
| **8** | **Evaluation, Ablation & Defense** | **PLANNED** | Cross-model evaluation on held-out test sets. Feature ablation (kinematics vs target-relative). Confound sensitivity analysis (resolution scale, telecine artifacts, static noise floors). Full limitations writeup and final capstone thesis presentation. |

---

## Datasets Used in This Project (Final Audited Corpus)

| Dataset | Format & Scope | Role in Pipeline & Actual Usage |
|---|---|---|
| **Roboflow cs-go-1zu75** | Static images (479 imgs, 640x640, YOLOv8) | Trained champion CS:GO YOLOv8 detector (`best.pt`) for Head and Target localization. Evaluated on 53 held-out test images. |
| **Kaggle Valorant (dasunoutis)** | Static images (620 imgs, 1920x1080, YOLOv8) | Trained champion Valorant 1280 YOLOv8 detector (`best.pt`) for enemy, enemyhead, and teammate localization. |
| **csgo_competitive_dataset (Kaggle)** | 355 video clips (800x600, 32 fps, 612k frames) | Clean CS:GO baseline: Farnebäck flow, 198 train / 97 val / 60 test match-grouped splits (21 unique Steam IDs, zero player leakage) + 3 LOMO folds. |
| **CS:GO Expert (meta.csv)** | 13 video clips (800x600, 32 fps, 21k frames) | High-skill aim benchmark. Designated evaluation-only benchmark for False Positive Rate auditing. |
| **Sunain Gameplay (Hugging Face)** | 126 video clips (1080p/1200p, 60 fps, 102k frames) | Clean Valorant baseline: 8-session split (59 train / 14 val / 53 test). Continuous kinematics from optical flow; MOUSE_L combat indicators. |
| **TeaPearce dataset_aim_expert** | 45 HDF5 files (280x150, 16 fps, 98k frames) | Discrete mouse count codebook calibration source ($f_x=140, f_y=100$). Formally classified as separate 2D benchmark domain; 45-file split. |
| **Scraped Cheat Clips Corpus** | 21 video clips (11 CS:GO, 10 Valorant, 57k frames) | Provisional cheat evaluation set (275 2s windows, 167 4s windows). Pre-processed with dedup collapse, 35-window cap, and overlay gating. |
| **D2 / D3 / D3b Labelled Sets** | 170 combat frames across CS:GO and Valorant | Strictly held-out combat evaluation test sets for object detector field validation (D3b: 40 MOUSE_L frames at dHash > 2). |

---

## Detailed Weekly Execution & Forward Roadmap

### Week 1: Foundation, Dataset Acquisition & Verification (APPROVED)
- **Scope & Architecture:** Established CS:GO, Valorant, and TeaPearce aim-expert as target domains.
- **GPU Setup:** PyTorch CUDA 12.6, Ultralytics YOLOv8, OpenCV on NVIDIA RTX 3050 Laptop GPU (6GB VRAM).
- **Probed Corpus:** Roboflow CS:GO, Kaggle Valorant, 355 CS:GO competitive clips, 126 Sunain clips, 45 TeaPearce HDF5 files.
- **Telemetry Analysis:** Discovered non-physical jumps in Sunain raw mouse annotations and discrete binning in TeaPearce actions.

### Week 2: CV Pipeline I: Frame Extraction & Optical Flow Prototyping (APPROVED)
- **Video Probing:** Probed all 539 clean clips (834,738 frames).
- **Telemetry Audit:** Discovered 49.14% spike rate and 70.63% sign reversal in Valorant mouse deltas (cursor re-centering jumps); continuous kinematics derived from optical flow only.
- **Central ROIs:** Clean CS:GO 4:3 baseline `(0.20, 0.75, 0.20, 0.80)`; Valorant `(0.25, 0.72, 0.25, 0.75)` masking radar, killfeed, timer, and viewmodels.
- **Sobel Texture Mask:** &nabla; > 5.0 to suppress low-texture sky/wall noise.

### Week 3: CV Pipeline II: Object Detection Training & Validation (APPROVED)
- **CS:GO Detector:** YOLOv8 nano (`best.pt`, mAP50=89.3%, Target=97.8%, Head=80.7%). Mean head center error = 1.62 px.
- **Valorant Detector:** Selected `valorant_1280` (`best.pt`, enemy mAP50=84.7%). Documented head recall (<0.40) limitation.
- **Top-20% Head Fallback:** Profiled head location within Target/enemy boxes (&alpha;=0.10); evaluated on test split (CS:GO 4.11 px / 0.74&deg;, Valorant D3b 4.45 px / 0.33&deg;); tagged `head_source`.
- **Field Evaluations:** Evaluated held-out test sets D2, D3, and D3b (40 MOUSE_L frames). Tagged CS:GO competitive with `teammate_ambiguity = True`.

### Week 4: Telemetry Calibration, Full Extraction & Clean Window Dataset (APPROVED)
- **Flow Calibration:** Calibrated against discrete mouse count codebooks on TeaPearce files ($f_x=140, f_y=100$); linear regime agreed within 9.3% (0.0318&deg; vs 0.0350&deg; / count).
- **Large-Displacement Saturation Benchmark:** Tuned parameters (`csgo_w25_p7_s1.5` and `valorant_w31_p5_s1.1`) resolving saturation on 200–300 deg/s flicks (>99.8% accuracy up to 60+ px).
- **Full Clean Extraction:** Batch-extracted all 539 files (834,738 frames).
- **Spectator Cut Extension:** Excluded 121 CS:GO clips (5,294.9s / 88.25 min, 169,436 frames); covered 100% of quality-gate-flagged clips.
- **Grouped Leakage-Free Splits:** CS:GO Plan A (198 train / 97 val / 60 test, 21 Steam IDs) + 3 LOMO folds; Valorant 8 sessions; TeaPearce 45 files.
- **Clean Window Dataset:** Generated `windows_2s.parquet` (12,042 windows) and `windows_4s.parquet` (5,774 windows) with 29 Tier-1 features and 7 excluded domain shortcuts.

### Week 5: Cheat-Clip Ingestion, Pre-Processing Audits & Provisional Windows (COMPLETED / PROVISIONAL)
- **21-Clip Cheat Ingestion:** 11 CS:GO clips (32,003 frames) and 10 Valorant clips (25,302 frames). Populated `cheat_clip_provenance.csv` (12 human-only columns unpopulated).
- **CFR & Frame Duplication Audit:** Audited CFR atoms. Identified 30-in-60 telecine duplication in 5 CS:GO flush clips (49%–60%) and dropped frames in 3 Valorant clips (11%–20%).
- **Deduplication Collapse:** Collapsed 8 clips using true elapsed $dt = \Delta	ext{frame} / fps_{	ext{container}}$, preserving physical angular velocities.
- **Domain-Specific ROIs (Option B Adopted):** Clean 4:3 CS:GO retains `(0.20, 0.75, 0.20, 0.80)`; 16:9 cheat CS:GO uses Option A `(0.20, 0.70, 0.22, 0.78)`. Canonical widths: CS:GO 800px, Valorant 960px (`cv2.INTER_AREA`).
- **Overlay Safety Gating:** 8 clips with visible ESP or menus gated to kinematics-only; target features set to NaN.
- **Montage Exclusion:** `cheat_valorant_07` had 99.9% frames excluded by cut cluster rule (0 windows).
- **35-Window Cap:** Capped long clips (`cheat_valorant_06` and `08`) at 35 windows sampled evenly across clip duration (`seed=42`).
- **Assembled Provisional Windows:** `windows_2s_cheat.parquet` (275 rows) and `windows_4s_cheat.parquet` (167 rows). Quarantined `cheat_csgo_04` into `cs2_exploratory/` (9 2s windows, 4 4s windows). Zero clean data alteration. Zero model training. 153/153 tests pass.

### Week 6: Modeling I: One-Class Anomaly Detection & Supervised Baselines (NEXT PHASE)
- **Primary Track (Unsupervised One-Class Anomaly Detectors):**
  - Train Isolation Forest, One-Class SVM, Minimum Covariance Determinant, and Deep Feature Autoencoders strictly on clean-gameplay windows (CS:GO Plan A match-grouped train split and Valorant session train split).
  - Tune anomaly thresholds strictly on clean validation splits.
  - Measure False Positive Rate (FPR) on clean held-out test play and the CS:GO expert evaluation set (13 clips) to verify high-skill human flicks are not flagged as cheats.
- **Secondary Track (Provisional Supervised ML Baselines):**
  - Train Random Forest, XGBoost, and LightGBM classifiers on the 29 Tier-1 features across clean (12,042 windows) and provisional cheat (275 windows) sets.
  - Enforce GroupKFold on `source_group` (`cluster_flush_4_7` and match/session IDs never leak between folds).
  - Missingness-aware target handling: native NaN routing in XGBoost / missingness indicators.
- **Cross-Game Transfer Baseline:** Evaluate cross-game transfer (train CS:GO &rarr; test Valorant; train Valorant &rarr; test CS:GO) using dimensionless kinematic ratios.

### Week 7: Modeling II: Deep Sequence Models & Temporal Trajectories (PLANNED)
- **Trajectory Sequence Formulation:** Extract multi-step temporal kinematic sequences (length $T = 60\dots120$ frames at 60Hz) containing raw normalized motion vectors (`norm_med_dx`, `norm_med_dy`, `norm_mag`, `nominal_ang_speed`, `reversal_rate`).
- **Deep Sequence Architectures:**
  - Bi-directional LSTM and GRU networks with temporal attention mechanisms.
  - 1D Temporal Convolutional Networks (TCN) and Temporal Transformers.
  - Self-supervised sequence autoencoder pretraining on clean trajectories.
- **Sensitivity to Micro-Corrections:** Test detection against unnatural constant-velocity segments, sharp linear inflection points, and zero-jerk snapping.
- **Cross-Game Generalization:** Evaluate zero-shot cross-game transfer to verify learned physical aiming invariants.
- **Sub-Type Breakdown:** Incorporate human provenance annotations when completed and evaluate sub-types (aimlock, smooth aim assist, triggerbot).

### Week 8: Final Evaluation, Confound Ablation & Defense Deliverables (PLANNED)
- **Unified Benchmark:** Cross-model comparison across all 3 families (One-Class, Supervised ML, Deep Sequence) on held-out test sets.
- **Feature Ablation Study:** Kinematics-only vs Target-relative vs Combined; dimensionless ratios vs raw speeds; YOLO head source ablation.
- **Confound Sensitivity Audit:** Error analysis against resolution scale factor (800px vs 960px), telecine duplicate cadences, compression artifacts, and static noise floors.
- **Exhaustive Limitations Defense:** Document provisional cheat labels lacking same-source clean pairs, single-creator Valorant baseline (Sunain), 2D TeaPearce aim benchmark boundary, and CS2 exploratory status.
- **Final Deliverables:** Final research thesis report (PDF), executive slide presentation, and standalone open-source Jupyter demonstration notebook.

---

## Operational Notes for Project Execution

1. **Professor / Advisor Updates:** Each week's Deliverable box provides a self-contained summary suitable for direct weekly status reporting.
2. **Clean Baseline Primacy:** Clean window datasets and leakage-free splits are frozen; no model training may modify `data/derived/windows/`.
3. **Provisional Label Integrity:** All cheat detection metrics remain provisional until verified same-source clean clips are ingested.
4. **Zero Codebook Guessing:** Ground truth calibrations and provenance fields remain empirical and uninvented.
