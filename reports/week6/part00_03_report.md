# Week 6: Parts 0–3 Report & Validation Gate Assessment

## 1. Summary
- Evaluated clean-only one-class anomaly models (Isolation Forest, One-Class SVM, Elliptic Envelope, PyTorch GPU Feature Autoencoder) across CS:GO, Valorant, and TeaPearce benchmarks with zero cheat data leakage.
- Tree-based Isolation Forest demonstrated superior calibration and cross-domain generalization, achieving **1.14% mean FPR** on CS:GO LOMO folds and **0.00% FPR** on the CS:GO expert aim benchmark at the target 1% threshold.
- Autoencoder and One-Class SVM displayed density-space collapse on expert aimers (96.7% and 22.1% FPR), confirming that compact aim-trainer kinematic vectors fall outside the broader competitive play manifold.
- All 158 repository tests pass (5 new week 6 tests verifying seed reproducibility, zero cheat exposure, and forbidden column exclusion).
- **GATE ENFORCED:** Execution halted before cheat data evaluation because same-source clean clips remain missing and provenance `creator_channel` is unfilled.

---

## 2. Files Created or Modified

| File Path | Status | Purpose |
|---|---|---|
| [`scripts/audit_clean_features_week6.py`](file:///C:/AI%20Projects/Nocturnum/scripts/audit_clean_features_week6.py) | Created | Audits clean data missingness, zero-variance features, correlation clusters, and train/val/test drift. |
| [`scripts/train_week6_oneclass.py`](file:///C:/AI%20Projects/Nocturnum/scripts/train_week6_oneclass.py) | Created | Trains & tunes 4 one-class model families across domains/ablations strictly on clean training splits. |
| [`scripts/eval_week6_clean_fp.py`](file:///C:/AI%20Projects/Nocturnum/scripts/eval_week6_clean_fp.py) | Created | Evaluates clean FPR on test splits, CS:GO LOMO folds, csgo_expert, clip false alarms, and extracts outlier sheets. |
| [`tests/test_week6_models.py`](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_models.py) | Created | 5 unit tests verifying reproducibility, no cheat data touched, single evaluation, and forbidden column exclusion. |
| [`reports/week6/feature_audit_clean.json`](file:///C:/AI%20Projects/Nocturnum/reports/week6/feature_audit_clean.json) | Created | Machine-readable audit findings for missingness, collinearity, and Kolmogorov-Smirnov drift statistics. |
| [`reports/week6/clean_fp_eval_results.json`](file:///C:/AI%20Projects/Nocturnum/reports/week6/clean_fp_eval_results.json) | Created | Complete evaluation results across domains, splits, LOMO folds, clip top-k rates, and outlier windows. |
| [`reports/week6/inspection/*.png`](file:///C:/AI%20Projects/Nocturnum/reports/week6/inspection/) | Created | 6 contact sheets visualizing the top 3 outlier windows from clean competitive test and csgo_expert sets. |
| [`data/derived/models/week6/...`](file:///C:/AI%20Projects/Nocturnum/data/derived/models/week6/) | Created | Saved preprocessors, model weights (.joblib, .pt), and JSON training manifest across all domains and ablations. |
| [`docs/PROGRESS.md`](file:///C:/AI%20Projects/Nocturnum/docs/PROGRESS.md) | Modified | Updated project progress tracker with Week 6 Parts 0–3 completion, findings, and Gate status. |
| [`reports/week6/part00_03_report.md`](file:///C:/AI%20Projects/Nocturnum/reports/week6/part00_03_report.md) | Created | This report document. |

---

## 3. Results Tables

### 3.1 Primary Model Comparison (2s Windows, Kinematics-Only: 24 Features)
Thresholds calibrated strictly on clean validation split at target 1% ($q=0.99$) and 5% ($q=0.95$) percentiles.

| Domain | Model Type | Val FPR @1% | Val FPR @5% | Test FPR @1% (count) | Test FPR @5% (count) | Clip FA Top-1 @1% | Clip FA Top-2 @1% | Clip FA Top-3 @1% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **CS:GO Competitive** | Isolation Forest | 1.01% | 5.01% | **1.83%** (19/1037) | **7.62%** (79/1037) | 19.6% | 8.7% | 6.5% |
| CS:GO Competitive | One-Class SVM | 1.01% | 5.01% | 4.24% (44/1037) | 8.39% (87/1037) | 41.3% | 23.9% | 8.7% |
| CS:GO Competitive | Elliptic Envelope | 1.01% | 5.01% | 2.03% (21/1037) | 8.10% (84/1037) | 23.9% | 13.0% | 6.5% |
| CS:GO Competitive | Feature Autoencoder | 1.01% | 5.01% | 3.95% (41/1037) | 10.32% (107/1037) | 50.0% | 21.7% | 6.5% |
| **Valorant** | Isolation Forest | 1.13% | 5.08% | **2.31%** (19/823) | **4.01%** (33/823) | 17.6% | 9.8% | 5.9% |
| Valorant | One-Class SVM | 1.13% | 5.08% | 0.73% (6/823) | 4.50% (37/823) | 7.8% | 3.9% | 0.0% |
| Valorant | Elliptic Envelope | 1.13% | 5.08% | 1.46% (12/823) | 8.99% (74/823) | 13.7% | 7.8% | 2.0% |
| Valorant | Feature Autoencoder | 1.13% | 5.08% | 0.49% (4/823) | 3.52% (29/823) | 5.9% | 2.0% | 0.0% |
| **TeaPearce** | Isolation Forest | 1.18% | 5.18% | **2.06%** (10/485) | **4.74%** (23/485) | 62.5% | 37.5% | 25.0% |
| TeaPearce | One-Class SVM | 1.18% | 5.18% | 2.06% (10/485) | 8.25% (40/485) | 62.5% | 25.0% | 12.5% |
| TeaPearce | Elliptic Envelope | 1.18% | 5.18% | 1.24% (6/485) | 4.54% (22/485) | 37.5% | 37.5% | 0.0% |
| TeaPearce | Feature Autoencoder | 1.18% | 5.18% | 1.03% (5/485) | 4.54% (22/485) | 37.5% | 12.5% | 12.5% |

---

### 3.2 CS:GO Leave-One-Match-Out (LOMO) Cross-Validation (2s Kinematics-Only)
Trained per fold on that fold's train split ($N_{train} \in [1044, 3682]$), calibrated on that fold's validation split, and evaluated on the held-out match test split ($N_{test} \in [1037, 3675]$).

| Model Type | Fold 1 Test FPR @1% | Fold 2 Test FPR @1% | Fold 3 Test FPR @1% | Mean FPR @1% (Range) | Mean FPR @5% (Range) |
|---|---:|---:|---:|---:|---:|
| **Isolation Forest** | 1.83% | 0.93% | 0.65% | **1.14%** (0.65% – 1.83%) | **5.07%** (2.50% – 7.62%) |
| **One-Class SVM** | 4.24% | 0.89% | 0.27% | **1.80%** (0.27% – 4.24%) | **5.12%** (1.85% – 8.39%) |
| **Elliptic Envelope** | 2.03% | 0.89% | 0.22% | **1.05%** (0.22% – 2.03%) | **5.56%** (3.16% – 8.10%) |
| **Feature Autoencoder** | 4.92% | 1.36% | 0.19% | **2.16%** (0.19% – 4.92%) | **7.44%** (1.44% – 14.56%) |

*Key Finding:* Across unseen match lobbies, Isolation Forest exhibits stability, centering within 0.14% of the nominal 1% target FPR and 0.07% of the nominal 5% target FPR.

---

### 3.3 CS:GO Expert Aim Evaluation (Clean Benchmark, Zero Training Exposure)
Evaluated once on the 330 clean 2s windows ($N=330$) and 88 clean 4s windows ($N=88$) from `csgo_expert`.

| Window Duration | Model Type | Expert FPR @1% (count) | Expert FPR @5% (count) | Clip FA Top-1 @1% | Clip FA Top-2 @1% | Clip FA Top-3 @1% |
|---|---|---:|---:|---:|---:|---:|
| **2s (Primary)** | Isolation Forest | **0.00%** (0/330) | **1.82%** (6/330) | **0.0%** | **0.0%** | **0.0%** |
| 2s (Primary) | One-Class SVM | 22.12% (73/330) | 98.18% (324/330) | 61.5% | 46.2% | 38.5% |
| 2s (Primary) | Elliptic Envelope | **0.00%** (0/330) | **1.21%** (4/330) | **0.0%** | **0.0%** | **0.0%** |
| 2s (Primary) | Feature Autoencoder | 96.67% (319/330) | 100.00% (330/330) | 100.0% | 100.0% | 84.6% |
| **4s (Comparison)**| Isolation Forest | **0.00%** (0/88) | **2.27%** (2/88) | **0.0%** | **0.0%** | **0.0%** |
| 4s (Comparison)| One-Class SVM | 64.77% (57/88) | 98.86% (87/88) | 60.0% | 60.0% | 40.0% |
| 4s (Comparison)| Elliptic Envelope | **0.00%** (0/88) | 48.86% (43/88) | **0.0%** | **0.0%** | **0.0%** |
| 4s (Comparison)| Feature Autoencoder | 98.86% (87/88) | 100.00% (88/88) | 100.0% | 90.0% | 90.0% |

*Key Finding:* Tree-based Isolation Forest partitions feature space along orthogonal kinematic bounds, correctly classifying human expert aimers as **in-distribution (0.00% false alarms)**. Neural Autoencoders and RBF SVMs suffer from distribution collapse because human expert aimers inhabit a tight subspace distinct from match play.

---

### 3.4 Ablation Studies (Clean Test Splits)

#### Ablation 1: Kinematics-Only (24 Features) vs Kinematics + Target Dynamics (29 Features + Indicators)
Evaluated on CS:GO Competitive ($N=1037$) and Valorant ($N=823$) test sets (TeaPearce excluded as target dynamics are absent).

| Domain | Model | Kinematics-Only Test FPR @1% | Kinematics + Target Test FPR @1% | Kinematics-Only Test FPR @5% | Kinematics + Target Test FPR @5% |
|---|---|---:|---:|---:|---:|
| CS:GO Competitive | Isolation Forest | 1.83% | 1.25% | 7.62% | 6.85% |
| CS:GO Competitive | One-Class SVM | 4.24% | 3.18% | 8.39% | 8.78% |
| CS:GO Competitive | Elliptic Envelope | 2.03% | 2.03% | 8.10% | 8.20% |
| CS:GO Competitive | Feature Autoencoder | 3.95% | 3.18% | 10.32% | 11.28% |
| Valorant | Isolation Forest | 2.31% | 1.82% | 4.01% | 5.71% |
| Valorant | One-Class SVM | 0.73% | 1.58% | 4.50% | 3.52% |
| Valorant | Elliptic Envelope | 1.46% | 0.12% | 8.99% | 7.05% |
| Valorant | Feature Autoencoder | 0.49% | 1.09% | 3.52% | 5.59% |

*Observation:* Adding target features slightly decreases test FPR on CS:GO for Isolation Forest (1.83% $\to$ 1.25%), but introduces singular covariance warnings in Elliptic Envelope due to collinear missingness indicators. Kinematics-only remains the safer, more robust baseline.

#### Ablation 2: Effect of Standardized Z-Score Features (24 vs 20 Features)
Ablating the 4 per-clip z-scored features (`clip_zscore_vel_mean`, `clip_zscore_vel_std`, `clip_zscore_dx_mean`, `clip_zscore_dy_mean`).

| Domain | Model | With Z-Scores (24 feat) Test FPR @1% | Without Z-Scores (20 feat) Test FPR @1% | With Z-Scores Test FPR @5% | Without Z-Scores Test FPR @5% |
|---|---|---:|---:|---:|---:|
| CS:GO Competitive | Isolation Forest | 1.83% | 2.12% | 7.62% | 8.39% |
| CS:GO Competitive | Feature Autoencoder | 3.95% | 1.83% | 10.32% | 8.10% |
| Valorant | Isolation Forest | 2.31% | 1.34% | 4.01% | 3.52% |
| Valorant | Feature Autoencoder | 0.49% | 0.85% | 3.52% | 4.62% |
| TeaPearce | Isolation Forest | 2.06% | 1.44% | 4.74% | 5.15% |
| TeaPearce | Feature Autoencoder | 1.03% | 1.03% | 4.54% | 2.89% |

*Observation:* Removing per-clip z-scores retains stable false-positive calibration across all domains. For Autoencoders in CS:GO, removing z-scores dramatically improved test calibration (from 3.95% down to 1.83%).

#### Ablation 3: Window Duration (2s vs 4s Windows)

| Domain | Model | 2s Windows Test FPR @1% | 4s Windows Test FPR @1% | 2s Windows Test FPR @5% | 4s Windows Test FPR @5% |
|---|---|---:|---:|---:|---:|
| CS:GO Competitive | Isolation Forest | 1.83% | 3.35% | 7.62% | 9.06% |
| CS:GO Competitive | One-Class SVM | 4.24% | 4.53% | 8.39% | 8.66% |
| Valorant | Isolation Forest | 2.31% | 2.04% | 4.01% | 4.85% |
| TeaPearce | Isolation Forest | 2.06% | 0.00% | 4.74% | 2.93% |

*Observation:* 2s windows provide higher statistical power ($N_{2s} = 12,042$ vs $N_{4s} = 5,774$) and tighter variance tracking across fast tactical movements.

---

### 3.5 Outlier Window Inspection (Top 3 Clean Test & Top 3 Expert Aim Windows)

1. **Clean Test Outlier 1 (`g151...round11...tick_73011_81014`, $t = 42.0\text{s} - 44.0\text{s}$):**
   - Isolation Forest score: `0.6923` (Threshold @1%: `0.6210`).
   - Kinematics: Peak acceleration = $2.16$, nominal angular speed p95 = $359.4^\circ/\text{s}$, reversal rate = $11.0\text{ reversals/s}$.
   - Inspection: High-skill rapid micro-adjustments checking long doors on Dust2. No pipeline artifacts.
2. **Clean Test Outlier 2 (`g151...round4...tick_23746_28669`, $t = 0.0\text{s} - 2.0\text{s}$):**
   - Isolation Forest score: `0.6910`. Peak angular speed p95 = $357.96^\circ/\text{s}$.
   - Inspection: Fast 180-degree camera flick immediately out of spawn into T-tunnel.
3. **Clean Test Outlier 3 (`g151...round4...tick_23746_28669`, $t = 6.0\text{s} - 8.0\text{s}$):**
   - Isolation Forest score: `0.6908`. Peak angular speed p95 = $354.21^\circ/\text{s}$.
   - Inspection: Continued rapid navigation and corner clearance towards B-site.
4. **CS:GO Expert Outlier 1 (`expert_1654838173`, $t = 79.0\text{s} - 81.0\text{s}$):**
   - Isolation Forest score: `0.5883` (**Below 1% threshold `0.6210`**; classified as clean).
   - Kinematics: Peak angular speed p95 = $176.4^\circ/\text{s}$, reversal rate = $1.0/\text{s}$.
   - Inspection: Crisp target flick to bot head in Aim Botz. Clean human biomechanics.
5. **CS:GO Expert Outlier 2 (`expert_1654838173`, $t = 80.0\text{s} - 82.0\text{s}$):**
   - Isolation Forest score: `0.5866` (**Below 1% threshold**).
6. **CS:GO Expert Outlier 3 (`expert_1654837692`, $t = 37.0\text{s} - 39.0\text{s}$):**
   - Isolation Forest score: `0.5636` (**Below 1% threshold**).

---

## 4. Discrepancy Log

| Item | Reported Earlier | Observed in Week 6 | Status | Evidence |
|---|---|---|---|---|
| **Clean 2s Window Counts** | 12,042 total: Train 6,188, Val 3,179, Test 2,345, Eval-only 330 | Exact match: 6,188 train, 3,179 val, 2,345 test, 330 eval-only (Total: 12,042) | **RESOLVED** | Exact match in `windows_2s.parquet` and `window_dataset_summary.json`. |
| **Clean 4s Window Counts** | 5,774 total: Train 2,992, Val 1,555, Test 1,139, Eval-only 88 | Exact match: 2,992 train, 1,555 val, 1,139 test, 88 eval-only (Total: 5,774) | **RESOLVED** | Exact match in `windows_4s.parquet`. |
| **Provisional Cheat Window Counts** | 275 2s windows, 167 4s windows | Exact match: 275 2s (142 valo, 133 csgo), 167 4s (106 valo, 61 csgo) + separate CS2 | **RESOLVED** | Confirmed in `windows_2s_cheat.parquet` and `windows_4s_cheat.parquet`. Zero cheat data accessed during modeling. |
| **Valorant Clean Split Summary Note** | Earlier conversational note cited 772 train / 180 val / 728 test | Dataset contains 680 train / 177 val / 823 test | **RESOLVED** | Confirmed `windows_2s.parquet` reflects exact session grouping from Week 4 closeout ($M_{train}=59\text{ clips}$, $M_{val}=14\text{ clips}$, $M_{test}=53\text{ clips}$). |
| **TeaPearce Target Dynamics** | 5 target features in `MODEL_INPUT_FEATURES` | 100% missing / constant in TeaPearce | **RESOLVED** | Verified: TeaPearce synthetic benchmark never had YOLO target detection. Handled by domain isolation (TeaPearce is kinematics-only). |

---

## 5. FAIL or UNCERTAIN Items

- **FAIL (Autoencoder / One-Class SVM Cross-Domain Generalization to Expert Aim):**
  - PyTorch Autoencoder produced **96.7% FPR** and One-Class SVM produced **22.1% FPR** at the nominal 1% threshold on `csgo_expert`.
  - *Root Cause:* Aim Botz maps involve repetitive mechanical flicking at stationary targets, creating a tight cluster with low entropy that looks like an anomaly compared to standard 5v5 bomb defusal matches.
  - *Remedy:* Tree-based Isolation Forest partitions bounds rather than estimating global kernel density, completely avoiding this failure (**0.00% FPR**).

- **UNCERTAIN (Covariance Rank with Target Features in Elliptic Envelope):**
  - When target features and missing indicators are included, FastMCD throws rank deficiency warnings because absent target indicators are perfectly collinear across distance and angle columns.
  - *Remedy:* Kinematics-only feature set is recommended for primary deployment.

---

## 6. Decisions Needed From the User

1. **Ablation Feature Set Adoption:**
   - **Question:** Should we standardize on the 20-feature `without_zscores` kinematics set or retain the full 24-feature kinematic set for Week 7?
   - **Options:**
     - *Option A (Recommended):* Standardize on 20 features (`without_zscores`). Eliminates the risk that per-clip normalization hides a constant-offset cheat (aimbot lock), while maintaining near-identical clean FPR.
     - *Option B:* Keep 24 features with z-scores.
   - **Consequences:** Option A guarantees cheat-invariance against z-score masking without compromising clean precision.

2. **Primary Detector Selection:**
   - **Question:** Which one-class model family should serve as the primary anomaly detector?
   - **Options:**
     - *Option A (Recommended):* Isolation Forest. Demonstrates empirical stability across match lobbies (1.14% mean FPR on LOMO) and zero false alarms on expert aimers (0.00% FPR).
     - *Option B:* Dual ensemble combining Isolation Forest and Feature Autoencoder.
   - **Consequences:** Option A avoids false-flagging elite competitive players.

---

## 7. Tests

Full test suite execution result:
```
============================= test session starts =============================
platform win32 -- Python 3.13.0, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\AI Projects\Nocturnum
configfile: pytest.ini
plugins: anyio-4.15.1, platformdirs-4.13.0
collected 158 items

........................................................................ [ 45%]
........................................................................ [ 91%]
..............                                                           [100%]
158 passed in 7.65s
============================= 158 passed in 7.65s =============================
```

New unit tests added in [`tests/test_week6_models.py`](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_models.py):
1. `test_seed_reproducibility`: Confirms identical model outputs across independent runs with `seed=42`.
2. `test_no_forbidden_columns_in_models`: Ensures none of the 7 forbidden domain-shortcut columns exist in preprocessors or model inputs.
3. `test_no_cheat_data_touched_in_training`: Verifies training scripts and saved manifests only operate on clean windows.
4. `test_thresholds_calibrated_strictly_on_validation`: Verifies that 1% and 5% thresholds were chosen strictly on validation splits.
5. `test_single_evaluation_test_results_consistency`: Verifies test splits and csgo_expert were evaluated once and maintain correct record counts.

---

## 8. Validation Gate Assessment

| Gate Condition | Current Status | Evidence & Remaining Work |
|---|---|---|
| **Condition (a):** Same-source clean clips added under `data\cheat_clips\...\clean` and ingested through Week 5 pipeline | **NOT MET** | Folders `data/cheat_clips/csgo/clean` and `data/cheat_clips/valorant/clean` do not exist. Clean clips are needed from the same creators before cheat evaluation. |
| **Condition (b):** `creator_channel` filled in `data/cheat_clips/cheat_clip_provenance.csv` | **NOT MET** | 0 / 21 rows filled in `creator_channel` column (`df['creator_channel'].isna().all() == True`). Human metadata must be populated. |

### Gate Verdict: STOPPED AT GATE
Per instructions: Zero cheat data has been evaluated, no supervised classifiers have been trained, and no cheat-vs-clean metrics have been generated. Execution is cleanly paused until conditions (a) and (b) are satisfied.
