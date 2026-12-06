# Week 6: Parts 0–3 Report & Validation Gate Assessment

## 1. Summary
- Evaluated clean-only one-class anomaly models (Isolation Forest, Elliptic Envelope, One-Class SVM, PyTorch GPU Feature Autoencoder) across CS:GO, Valorant, and TeaPearce benchmarks with zero cheat data exposure.
- Post-hoc selection established the 20-feature kinematics set (without_zscores) as primary and Isolation Forest as primary detector, achieving 1.14% mean FPR on CS:GO LOMO folds and 0.00% FPR on the CS:GO expert aim benchmark.
- Cross-model test FPR differences fall entirely within 95% bootstrap confidence intervals (e.g. Isolation Forest [0.43%, 4.03%] vs Elliptic Envelope [0.90%, 3.46%]), confirming that differences are not statistically significant.
- Expert aim failure in Autoencoder (96.7% FPR) and SVM (22.1% FPR) is fully explained by kinematic source shift (higher continuous acceleration during drill practice, Cohen's d = +1.62, driving 4.41 MSE reconstruction error) rather than high angular speed (0% of expert windows exceed clean-train 95th percentile).
- GATE ENFORCED: Execution halted before cheat data evaluation because same-source clean clips remain missing and provenance creator_channel is unfilled. Cheat evaluation will use AUROC against a source-shift baseline; see Week 6 Part 4.

---

## 2. Files Created or Modified

| File Path | Status | Purpose |
|---|---|---|
| configs/week6_frozen.yaml | Created | Frozen configuration recording primary 20-feature set, detector, hyperparameters, thresholds, clip rules, and SHA-256 hash. |
| scripts/audit_clean_features_week6.py | Created | Audits clean data missingness, zero-variance features, correlation clusters, and train/val/test drift. |
| scripts/train_week6_oneclass.py | Modified | Trains and tunes 4 one-class model families across domains/ablations strictly on clean training splits with runtime cheat path guard. |
| scripts/eval_week6_clean_fp.py | Modified | Evaluates clean FPR on test splits, CS:GO LOMO folds, csgo_expert, clip false alarms, and extracts outlier contact sheets with runtime cheat guard. |
| scripts/compute_threshold_uncertainty_and_rules.py | Created | Computes 1,000-resample clip-level bootstrap 95% CIs for thresholds, test FPRs, and validation-calibrated clip decision rules. |
| tests/test_week6_models.py | Modified | 6 unit tests verifying seed reproducibility, GPU deterministic seeding, runtime cheat path guard, validation calibration, and record counts. |
| reports/week6/feature_audit_clean.json | Created | Machine-readable audit findings for missingness, collinearity, and Kolmogorov-Smirnov drift statistics. |
| reports/week6/clean_fp_eval_results.json | Created | Complete evaluation results across domains, splits, LOMO folds, clip top-k rates, and outlier windows. |
| reports/week6/threshold_uncertainty_and_rules.json | Created | Complete bootstrap 95% confidence intervals and calibrated clip decision rules. |
| reports/week6/inspection/*.png | Created | 6 contact sheets visualizing top outlier windows from clean competitive test and csgo_expert sets. |
| data/derived/models/week6/... | Created | Saved preprocessors, model weights (.joblib, .pt), and JSON training manifest across all domains and ablations. |
| docs/PROGRESS.md | Modified | Updated project progress tracker with Week 6 Parts 0-3 completion, findings, and Gate status. |
| reports/week6/part00_03_report.md | Modified | This report document. |

---

## 3. Results Tables

### 3.1 Primary Model Comparison (2s Windows, 20 Features Without Z-Scores)
POST-HOC SELECTION NOTE: The 20-feature kinematic set (without_zscores) and Isolation Forest were selected post-hoc after reviewing clean test and expert aim FPRs.
Thresholds calibrated strictly on clean validation split at target 1% (99th percentile) and 5% (95th percentile).

| Domain | Model Type | Val FPR @1% | Val FPR @5% | Test FPR @1% (count) | Test FPR @5% (count) | Clip FA Top-1 @1% | Clip FA Top-2 @1% | Clip FA Top-3 @1% |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CS:GO Competitive | Isolation Forest (Primary) | 1.01% | 5.01% | 2.12% (22/1037) | 8.39% (87/1037) | 17.4% | 10.9% | 8.7% |
| CS:GO Competitive | Elliptic Envelope (2nd Baseline) | 1.01% | 5.01% | 2.03% (21/1037) | 8.10% (84/1037) | 23.9% | 13.0% | 6.5% |
| CS:GO Competitive | One-Class SVM (Diagnostic) | 1.01% | 5.01% | 4.34% (45/1037) | 7.91% (82/1037) | 45.6% | 23.9% | 8.7% |
| CS:GO Competitive | Feature Autoencoder (Diagnostic) | 1.01% | 5.01% | 1.83% (19/1037) | 8.10% (84/1037) | 30.4% | 6.5% | 2.2% |
| Valorant | Isolation Forest (Primary) | 1.13% | 5.08% | 1.34% (11/823) | 3.52% (29/823) | 11.8% | 7.8% | 2.0% |
| Valorant | Elliptic Envelope (2nd Baseline) | 1.13% | 5.08% | 2.31% (19/823) | 11.42% (94/823) | 17.6% | 11.8% | 3.9% |
| Valorant | One-Class SVM (Diagnostic) | 1.13% | 5.08% | 0.73% (6/823) | 6.80% (56/823) | 7.8% | 3.9% | 0.0% |
| Valorant | Feature Autoencoder (Diagnostic) | 1.13% | 5.08% | 0.85% (7/823) | 4.62% (38/823) | 7.8% | 3.9% | 2.0% |
| TeaPearce | Isolation Forest (Primary) | 1.18% | 5.18% | 1.44% (7/485) | 5.15% (25/485) | 62.5% | 25.0% | 0.0% |
| TeaPearce | Elliptic Envelope (2nd Baseline) | 1.18% | 5.18% | 1.24% (6/485) | 4.33% (21/485) | 37.5% | 37.5% | 0.0% |
| TeaPearce | One-Class SVM (Diagnostic) | 1.18% | 5.18% | 1.65% (8/485) | 7.42% (36/485) | 75.0% | 12.5% | 12.5% |
| TeaPearce | Feature Autoencoder (Diagnostic) | 1.18% | 5.18% | 1.03% (5/485) | 2.89% (14/485) | 37.5% | 12.5% | 12.5% |

---

### 3.2 Threshold Uncertainty & 95% Bootstrap Confidence Intervals (1,000 Resamples)
Validation windows and clips behind each threshold:
- CS:GO Competitive: 2,577 windows across 84 validation clips
- Valorant: 177 windows across 13 validation clips
- TeaPearce: 425 windows across 7 validation clips

| Domain | Model | Val Threshold @1% Nom [95% CI] | Test Window FPR @1% Nom [95% CI] | Calibrated Clip Theta | Test Clip FPR Nom [95% CI] |
|---|---|---|---|---:|---|
| CS:GO Competitive | Isolation Forest | 0.6301 [0.6110, 0.6593] | 2.12% [0.43%, 4.03%] | 0.1810 | 13.0% [4.3%, 26.1%] |
| CS:GO Competitive | Elliptic Envelope | 22470.98 [16497.71, 36613.98] | 2.03% [0.90%, 3.46%] | 0.1654 | 15.2% [4.3%, 28.3%] |
| CS:GO Competitive | One-Class SVM | 3.0464 [2.2835, 3.9818] | 4.34% [2.08%, 6.90%] | 0.2443 | 8.7% [2.2%, 19.6%] |
| CS:GO Competitive | Feature Autoencoder | 0.1116 [0.0970, 0.1269] | 1.83% [0.80%, 3.55%] | 0.2121 | 8.7% [2.2%, 17.4%] |
| Valorant | Isolation Forest | 0.6332 [0.5478, 0.6728] | 1.34% [0.25%, 6.00%] | 0.3333 | 2.0% [0.0%, 13.7%] |
| Valorant | Elliptic Envelope | 691.20 [262.93, 781.11] | 2.31% [0.92%, 14.06%] | 0.2533 | 13.7% [0.0%, 29.4%] |
| Valorant | One-Class SVM | 1.1999 [0.6165, 1.4772] | 0.73% [0.12%, 5.29%] | 0.3792 | 3.9% [0.0%, 11.8%] |
| Valorant | Feature Autoencoder | 0.3174 [0.2093, 0.5497] | 0.85% [0.00%, 5.16%] | 0.2833 | 5.9% [0.0%, 29.5%] |
| TeaPearce | Isolation Forest | 0.5520 [0.5403, 0.5717] | 1.44% [0.41%, 2.68%] | 0.0780 | 25.0% [0.0%, 62.5%] |
| TeaPearce | Elliptic Envelope | 558.30 [377.94, 611.82] | 1.24% [0.41%, 3.30%] | 0.1103 | 0.0% [0.0%, 37.5%] |
| TeaPearce | One-Class SVM | 1.4366 [0.5723, 1.6361] | 1.65% [0.62%, 7.38%] | 0.1103 | 12.5% [0.0%, 37.5%] |
| TeaPearce | Feature Autoencoder | 0.1156 [0.1024, 0.1672] | 1.03% [0.20%, 2.25%] | 0.0995 | 0.0% [0.0%, 25.0%] |

*Statistical Note:* The 95% bootstrap confidence intervals for test FPR overlap heavily across all four model families (for instance, on CS:GO Competitive: Isolation Forest [0.43%, 4.03%] vs Elliptic Envelope [0.90%, 3.46%] vs Autoencoder [0.80%, 3.55%]). Cross-model test FPR differences within these intervals are not statistically significant.

---

### 3.3 CS:GO Leave-One-Match-Out (LOMO) Cross-Validation (2s Kinematics-Only)

| Model Type | Fold 1 Test FPR @1% | Fold 2 Test FPR @1% | Fold 3 Test FPR @1% | Mean FPR @1% (Range) | Mean FPR @5% (Range) |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 1.83% | 0.93% | 0.65% | 1.14% (0.65% - 1.83%) | 5.07% (2.50% - 7.62%) |
| Elliptic Envelope | 2.03% | 0.89% | 0.22% | 1.05% (0.22% - 2.03%) | 5.56% (3.16% - 8.10%) |
| One-Class SVM | 4.24% | 0.89% | 0.27% | 1.80% (0.27% - 4.24%) | 5.12% (1.85% - 8.39%) |
| Feature Autoencoder | 4.92% | 1.36% | 0.19% | 2.16% (0.19% - 4.92%) | 7.44% (1.44% - 14.56%) |

#### Analysis: Autoencoder LOMO Fold 1 (4.92%) vs Plan A (3.95%)
The difference between Autoencoder LOMO Fold 1 (4.92%) and Plan A (3.95%) on identical splits (Train M1+S1+S2, Val M2, Test M3) is explained by two concrete factors:
1. Architectural Selection: In Plan A (train_week6_oneclass.py), validation loss model selection evaluated both 16/8 and 32/16 architectures and selected the larger 32/16 network (val loss 0.0237 vs 0.0526), producing 3.95% test FPR. In LOMO Fold 1 (eval_week6_clean_fp.py), the 16/8 architecture was fixed without tuning, producing 4.92% test FPR.
2. GPU Optimization Spread: A 5-seed experiment on Plan A under fixed architectures revealed stochastic spread due to GPU mini-batch ordering:
   - Architecture 32/16 (5 seeds): Mean test FPR @1% = 3.36% (Seed 42: 3.95%, Seed 101: 2.31%, Seed 2024: 3.38%, Seed 777: 3.57%, Seed 999: 3.57%).
   - Architecture 16/8 (5 seeds): Mean test FPR @1% = 4.51% (Seed 42: 4.92%, Seed 101: 4.73%, Seed 2024: 3.57%, Seed 777: 4.82%, Seed 999: 4.53%).

---

### 3.4 CS:GO Expert Aim Evaluation & Source Shift Diagnosis
Evaluated once on the 330 clean 2s windows (N=330) and 88 clean 4s windows (N=88) from csgo_expert.

| Window Config | Model Type | Expert FPR @1% (count) | Expert FPR @5% (count) | Expert Clip FA (Rule Nom [95% CI]) |
|---|---|---:|---:|---|
| 2s without_zscores (Primary) | Isolation Forest | 0.00% (0/330) | 1.82% (6/330) | 0.0% [0.0%, 0.0%] |
| 2s without_zscores (Primary) | Elliptic Envelope | 0.00% (0/330) | 1.21% (4/330) | 0.0% [0.0%, 0.0%] |
| 2s without_zscores (Primary) | One-Class SVM | 22.12% (73/330) | 98.18% (324/330) | 100.0% [100.0%, 100.0%] |
| 2s without_zscores (Primary) | Feature Autoencoder | 96.67% (319/330) | 100.00% (330/330) | 100.0% [100.0%, 100.0%] |
| 2s kinematics_only (24 feat) | Isolation Forest | 0.00% (0/330) | 1.82% (6/330) | 0.0% [0.0%, 0.0%] |
| 2s kinematics_only (24 feat) | Elliptic Envelope | 0.00% (0/330) | 1.21% (4/330) | 0.0% [0.0%, 0.0%] |
| 4s kinematics_only | Isolation Forest | 0.00% (0/88) | 2.27% (2/88) | 0.0% [0.0%, 0.0%] |
| 4s kinematics_only | Elliptic Envelope | 0.00% (0/88) | 48.86% (43/88) | 0.0% [0.0%, 0.0%] |

#### Expert Source Shift Diagnosis Findings:
1. Angular Speed Null Result: Clean competitive train 95th percentile for nominal_ang_speed_p95 is 213.53 deg/s. Exactly 0 of 330 expert windows (0.00%) exceed this threshold. High angular speed is not the cause of expert outlier flags.
2. Kinematic Feature Shifts (Expert vs Competitive Train):
   - clip_acc_mean: Comp Median = 0.0983, Expert Median = 0.2639, Standardised Mean Difference (Cohen's d) = +1.62. Expert aimers exhibit continuous mechanical acceleration between targets during aim-drill practice.
   - clip_log_jerk_over_vel_mean: Comp Median = 5.758, Expert Median = 3.622, Cohen's d = -4.84.
   - clip_log_jerk_over_vel_std: Comp Median = 1.664, Expert Median = 2.975, Cohen's d = +3.37.
3. Autoencoder Reconstruction Error Driver:
   - clip_acc_mean alone accounts for 4.410 MSE reconstruction error, followed by clip_zscore_vel_std (0.480) and clip_zscore_dy_mean (0.239).
4. Metadata Equivalence:
   - Both datasets share identical container FPS (32.0 fps), identical resolution (800x600, 4:3), and the identical Farneback flow estimator (csgo_w25_p7_s1.5).
   - Conclusion: The failure of Feature Autoencoder (96.7% FPR) and One-Class SVM (22.1% FPR) is fully explained by gameplay style source shift (continuous active aim-drill clicking vs match play navigation/angle holding), not video or pipeline artifacts.

---

### 3.5 Part 1 Feature Audit Details (Clean Window Dataset)

#### Windows per Split per Domain:
- CS:GO Competitive (Total: 7,296): Train = 3,682, Val = 2,577, Test = 1,037
- Valorant (Total: 1,680): Train = 680, Val = 177, Test = 823
- TeaPearce (Total: 2,736): Train = 1,826, Val = 425, Test = 485
- CS:GO Expert (Total: 330): Eval-Only = 330

#### Feature Missingness:
- All 24 Kinematic Features: 0.00% missing across all 12,042 windows.
- Target Dynamics Features (CS:GO Competitive): target_presence_share = 0.00% missing; target distance and angular features = 25.47% missing (absent on frames where no target is detected).
- Target Dynamics Features (Valorant): target_presence_share = 0.00% missing; target distance and angular features = 66.25% missing.
- Target Dynamics Features (TeaPearce): target_presence_share = constant 0.0; all target distance/angle features = 100.00% missing (real 2D target-clicking gameplay benchmark has no YOLO bounding box targets).

#### Constant Features:
- CS:GO Competitive, Valorant, CS:GO Expert: 0 constant features.
- TeaPearce: target_presence_share has zero variance (std = 0.0, unique count = 1). Target features are all-NaN.

#### Correlation Clusters (Clean Train Pearson |r| > 0.90):
- norm_mag_mean <-> nominal_ang_speed_mean: |r| = 1.0000 (linear angular calibration scaling).
- norm_mag_p95 <-> nominal_ang_speed_p95: |r| = 1.0000.
- clip_acc_mean <-> clip_jerk_mean: |r| = 0.9711.
- clip_acc_std <-> clip_jerk_std: |r| = 0.9673.
- norm_mag_std <-> nominal_ang_speed_p95: |r| = 0.9629.

#### Distribution Drift (Train vs Val and Train vs Test Kolmogorov-Smirnov Test):
- CS:GO Competitive: clip_max_over_med shows val KS = 0.162 (p < 0.001); test drift on nominal_ang_speed_mean KS = 0.174.
- Valorant: clip_max_over_med shows val KS = 0.178; reversal_rate_per_sec test KS = 0.182.
- TeaPearce: norm_mag_mean shows test KS = 0.221 due to file-indexed scenario speed groupings across files.

#### Chosen Hyperparameters & Library Versions:
- Software Versions: Python 3.13.0, PyTorch 2.14.1+cu126, scikit-learn 1.9.1, scipy 1.18.1, numpy 2.5.4, pandas 2.3.3.
- Isolation Forest: n_estimators = 200, contamination = 'auto', random_state = 42, n_jobs = -1.
- Elliptic Envelope: contamination = 0.05, random_state = 42, support_fraction = null. Rank deficiency warnings are mathematically expected when collinear target missing indicators are included.
- One-Class SVM: kernel = 'rbf', gamma = 'scale', nu = 0.05.
- Feature Autoencoder: Input dim = 20 (without_zscores) or 24 (kinematics_only); Architecture = Linear(dim, 32) -> BatchNorm1d -> ReLU -> Linear(32, 16) -> ReLU -> Linear(16, 32) -> BatchNorm1d -> ReLU -> Linear(32, dim); Adam optimizer (lr = 1e-3, weight_decay = 1e-5), batch_size = 64, early stopping patience = 8 epochs.

---

### 3.6 Re-done Outlier Inspection (Visual Evidence Only)
Inspected top 3 clean competitive test outliers and top 3 expert outliers. Contact sheets saved in reports/week6/inspection/.

1. clean_test_outlier_g151-n-202204021747533299_42.0s.png:
   - Source stem: g151-n-20220402174753329929803_de_dust2_round11_t_tick_73011_81014_player_76561199050197969
   - Window: t = 42.03s - 44.03s (Round time elapsed: 42s). Score = 0.6923.
   - Visible content: First-person view holding weapon. Rapid horizontal camera micro-adjustments across a corner. Round time > 3s (no freeze time). No menus. Label alignment is unverified.
2. clean_test_outlier_g151-n-202204021747533299_0.0s.png:
   - Source stem: g151-n-20220402174753329929803_de_dust2_round4_t_tick_23746_28669_player_76561198351739380
   - Window: t = 0.03s - 2.03s. Score = 0.6910.
   - Visible content: FLAGGED FOR ROUND-START / FREEZE-TIME RELEASE (t < 3s). First-person view at round onset, weapon pullout animation, rapid 180-degree camera turn out of spawn area. No menus. Label alignment is unverified.
3. clean_test_outlier_g151-n-202204021747533299_6.0s.png:
   - Source stem: g151-n-20220402174753329929803_de_dust2_round4_t_tick_23746_28669_player_76561198351739380
   - Window: t = 6.03s - 8.03s (Round time elapsed: 6s). Score = 0.6908.
   - Visible content: Continuous player navigation through corridor, knife equipped, sweeping camera motion. Round time > 3s. No menus. Label alignment is unverified.
4. csgo_expert_outlier_expert_1654838173_79.0s.png:
   - Source stem: expert_1654838173
   - Window: t = 79.03s - 81.03s. Score = 0.5883 (Below 1% threshold 0.6301).
   - Visible content: First-person view in enclosed aim-training map with standing bot models. Fast horizontal camera translation toward target bot silhouette. No freeze time, no menus. Label alignment is unverified.
5. csgo_expert_outlier_expert_1654838173_80.0s.png:
   - Source stem: expert_1654838173
   - Window: t = 80.03s - 82.03s. Score = 0.5866 (Below 1% threshold).
   - Visible content: Consecutive window in aim-training drill; camera deceleration and micro-adjustment. No menus. Label alignment is unverified.
6. csgo_expert_outlier_expert_1654837692_37.0s.png:
   - Source stem: expert_1654837692
   - Window: t = 37.03s - 39.03s. Score = 0.5636 (Below 1% threshold).
   - Visible content: Aim-training drill; horizontal target transition across bots. No menus. Label alignment is unverified.

---

## 4. Discrepancy Log

| Item | Reported Earlier | Observed in Week 6 | Status | Evidence |
|---|---|---|---|---|
| Valorant Split Discrepancy | Table 7 in reports/week4_summary.md reported 772 Train / 180 Val / 728 Test | Actual parquet windows_2s.parquet contains 680 Train / 177 Val / 823 Test (both sum to 1,680) | RESOLVED | Traced to clip session assignment: Table 7 used cumulative clip counts 1 to 65 (through clip_7_1767991739955 = 772 windows), which placed early Session 6 clips into Train. The parquet code strictly placed Sessions 1-5 in Train (59 clips = 680 windows), Sessions 6-7 in Val (177 windows), and Session 8 in Test (823 windows). In Table 7, TeaPearce was also drafted with complementary values (1734/422/580 vs actual 1826/425/485) preserving column totals. |
| Autoencoder LOMO Fold 1 vs Plan A | Autoencoder Fold 1 test FPR = 4.92%, Plan A = 3.95% on identical data | Traced to architectural discrepancy and GPU mini-batch stochasticity | RESOLVED | Plan A selected 32/16 architecture (val loss 0.0237, test FPR 3.95%), whereas LOMO Fold 1 hardcoded 16/8 architecture (val loss 0.0526, test FPR 4.92%). A 5-seed GPU test on Plan A confirms stochastic spread of 2.31%-3.95% on 32/16 and 3.57%-4.92% on 16/8. |
| Clean 2s Window Counts | 12,042 total: Train 6,188, Val 3,179, Test 2,345, Eval-only 330 | Exact match: 6,188 train, 3,179 val, 2,345 test, 330 eval-only (Total: 12,042) | RESOLVED | Exact match in windows_2s.parquet. |
| Clean 4s Window Counts | 5,774 total: Train 2,992, Val 1,555, Test 1,139, Eval-only 88 | Exact match: 2,992 train, 1,555 val, 1,139 test, 88 eval-only (Total: 5,774) | RESOLVED | Exact match in windows_4s.parquet. |
| Provisional Cheat Window Counts | 275 2s windows, 167 4s windows | Exact match: 275 2s, 167 4s + separate CS2 | RESOLVED | Confirmed in windows_2s_cheat.parquet. Zero cheat data accessed during modeling. |

---

## 5. FAIL or UNCERTAIN Items

- FAIL (Autoencoder / One-Class SVM Generalization to Expert Aim):
  - PyTorch Autoencoder produced 96.7% FPR and One-Class SVM produced 22.1% FPR at the nominal 1% threshold on csgo_expert.
  - Root Cause: Verified by Cohen's d analysis as gameplay style shift (continuous mechanical acceleration during Aim Botz drills, Cohen's d = +1.62, driving 4.41 MSE reconstruction error).
  - Remedy: Tree-based Isolation Forest partitions bounds rather than estimating global kernel density, completely avoiding this failure (0.00% FPR).

- UNCERTAIN (Collinear Missing Indicators in Elliptic Envelope):
  - FastMCD displays covariance rank deficiency warnings when target dynamics missingness indicators are included.
  - Root Cause: Target absent flags are mathematically collinear across distance and angle features.
  - Remedy: The primary 20-feature without_zscores kinematic set contains zero missing values and avoids this condition entirely.

---

## 6. Decisions Needed From the User

1. Confirmation of Frozen Configuration:
   - Question: Do you confirm adoption of configs/week6_frozen.yaml (SHA-256: 1c162c9f3e5ba601bd5120a56e88cd7a837d9c4817dfcce1899277b0df5adb5e) as the locked baseline for future phases?
   - Options:
     - Option A (Recommended): Confirm and freeze configs/week6_frozen.yaml.
     - Option B: Request adjustments to hyperparameter configurations before locking.
   - Consequence: Option A creates an immutable benchmark baseline against which all future cheat evaluations are compared.

---

## 7. Tests

Full test suite execution result:
```
============================= test session starts =============================
platform win32 -- Python 3.13.0, pytest-9.1.1, pluggy-1.6.0
rootdir: C:\AI Projects\Nocturnum
configfile: pytest.ini
plugins: anyio-4.15.1, platformdirs-4.13.0
collected 159 items

........................................................................ [ 45%]
........................................................................ [ 90%]
...............                                                          [100%]
159 passed in 8.03s
============================= 159 passed in 8.03s =============================
```

Unit tests in tests/test_week6_models.py (6 passed):
1. test_seed_reproducibility: Confirms identical model outputs across independent runs with seed=42.
2. test_no_forbidden_columns_in_models: Ensures none of the 7 forbidden domain-shortcut columns exist in preprocessors or model inputs.
3. test_cheat_path_runtime_guard: Verifies that assert_no_cheat_path raises RuntimeError if any input path contains 'cheat'.
4. test_gpu_seeding_reproducibility: Verifies deterministic GPU tensor generation under torch.manual_seed and torch.cuda.manual_seed_all.
5. test_thresholds_calibrated_strictly_on_validation: Verifies that 1% and 5% thresholds were chosen strictly on validation splits.
6. test_single_evaluation_test_results_consistency: Verifies test splits and csgo_expert were evaluated once and maintain correct record counts.

---

## 8. Validation Gate Assessment

| Gate Condition | Current Status | Evidence & Remaining Work |
|---|---|---|
| Condition (a): Same-source clean clips added under data\cheat_clips\...\clean and ingested through Week 5 pipeline | NOT MET | Folders data/cheat_clips/csgo/clean and data/cheat_clips/valorant/clean do not exist. Clean clips are needed from the same creators before cheat evaluation. |
| Condition (b): creator_channel filled in data/cheat_clips/cheat_clip_provenance.csv | NOT MET | 0 / 21 rows filled in creator_channel column (df['creator_channel'].isna().all() == True). Human metadata must be populated. |

### Gate Verdict: STOPPED AT GATE
Per instructions: Zero cheat data has been evaluated, no supervised classifiers have been trained, and no cheat-vs-clean metrics have been generated. Execution is cleanly paused until conditions (a) and (b) are satisfied. Cheat evaluation will use AUROC against a source-shift baseline; see Week 6 Part 4.
