# Week 4: Final Closeout Summary & Clean Dataset Milestone

**Status:** Completed & Validated  
**Date:** November 30, 2026  
**Artifact Path:** [`reports/week4_summary.md`](file:///c:/AI%20Projects/Nocturnum/reports/week4_summary.md)  
**Demonstration Notebook:** [`notebooks/week4_clean_dataset_demo.ipynb`](file:///c:/AI%20Projects/Nocturnum/notebooks/week4_clean_dataset_demo.ipynb)  
**Primary Parquet Datasets:**  
- 2.0s Windows (1.0s hop): [`data/derived/windows/windows_2s.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows/windows_2s.parquet) (12,042 windows, 1.54 MB)  
- 4.0s Windows (2.0s hop): [`data/derived/windows/windows_4s.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows/windows_4s.parquet) (5,774 windows, 0.87 MB)  
- Summary Metrics: [`reports/week4/window_dataset_summary.json`](file:///c:/AI%20Projects/Nocturnum/reports/week4/window_dataset_summary.json)  
- Clean Baseline Audit: [`reports/week4/clean_clip_baselines_recomputation.json`](file:///c:/AI%20Projects/Nocturnum/reports/week4/clean_clip_baselines_recomputation.json)  
- Test Suite: **139 / 139 passed** in `5.95s` ([`tests/test_week4_windows.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week4_windows.py))  

---

## 1. Executive Overview

Week 4 completes the feature engineering, quality gating, spectator segmentation, detector inference, clean baseline recomputation, and window dataset assembly for the Nocturnum project. 

The resulting datasets provide an experimentally sound, leakage-free benchmark across **4 distinct domains** (CS:GO Competitive, CS:GO Expert Aim, Valorant, and TeaPearce). Per project guidelines, **zero model training has been conducted** in Week 4; all datasets and baseline kinematics represent the empirical null distribution of human aim.

---

## 2. Item 1: CS:GO Match Frame Counts Reconciliation

A complete audit of video decoding (`data/derived/manifest.csv`) and optical flow extraction (`data/derived/features/full_with_detector/`) resolves the discrepancy with earlier draft notes:

1. **Decoded Video Frames (`manifest.csv`):** Exactly **612,690 frames** across all 355 CS:GO competitive MP4 clips.
2. **Flow Feature Rows (`full_with_detector/*.parquet`):** Exactly **612,335 rows**.
   - *Mathematical Relationship:* Because Farnebäck dense optical flow calculates displacement vectors between consecutive pairs of frames, each clip of length $N$ yields exactly $N - 1$ flow rows.
   - Across 355 clips: $612,690 - 355 = 612,335$ rows.
3. **Draft Note Reconciliation:** The earlier draft figure of `(335,849 / 172,323 / 102,126 / 999 / 1,038)` was an unverified scratch allocation that summed to the correct total (612,335) but misallocated frames across match IDs. The true counts from decoded frames and derived flow rows are used everywhere.

### Final CS:GO Competitive Match Reconciliation Table:

| Match ID | Match Key | Clips | Decoded Video Frames (`manifest.csv`) | Flow Feature Rows (Parquet) | Frame Share | Unique Players | Match Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `g151-c-20220408101229287323360_de_dust2` | **$M_1$** | 196 | **332,825** | **332,629** | 54.32% | 10 | Primary Lobby |
| `g151-c-20220402212855368210429_de_dust2` | **$M_2$** | 97 | **199,278** | **199,181** | 32.53% | 6 | Validation Lobby |
| `g151-n-20220402174753329929803_de_dust2` | **$M_3$** | 60 | **78,634** | **78,574** | 12.83% | 4 | Held-Out Test |
| `g151-c-20220408093547288403881_de_dust2` | **$S_1$** | 1 | **1,454** | **1,453** | 0.24% | 1 | Single-Clip Match |
| `g151-c-20220403132450318523519_de_dust2` | **$S_2$** | 1 | **499** | **498** | 0.08% | 1 (unlabeled) | Single-Clip Match |
| **Total CS:GO Competitive** | | **355** | **612,690** | **612,335** | **100.0%** | **22** | Zero Match/Player Leakage |

---

## 3. Item 2: Clean Baseline Recomputation & Feature Shifts

Clip-level baselines (median velocity, z-scores, peak-over-median, max-over-median) were recomputed across all 539 files in `data/derived/features/full/` and `data/derived/features/full_with_detector/`.

### Methodology:
Baselines are computed strictly over valid clean moving frames:
$$\text{clean\_moving\_mask} = (\neg \text{static\_period}) \land (\neg \text{low\_texture}) \land (\neg \text{scene\_cut}) \land (\neg \text{exclude\_window})$$
This strictly excludes extended spectator segments (121 clips, 169,436 frames) and quality-gate-failed clips from the denominator and normalization parameters.

### Feature Shift Results (Evaluated on Clean Frames):
As documented in [`reports/week4/clean_clip_baselines_recomputation.json`](file:///c:/AI%20Projects/Nocturnum/reports/week4/clean_clip_baselines_recomputation.json):
- **Velocity Z-Score (`clip_zscore_vel`):**
  - *Before:* Mean = $0.0060$, Std = $1.0095$
  - *After:* Mean = **$0.0002$**, Std = **$1.0000$** (perfect unit standard deviation and zero mean on clean play).
- **Peak over Median (`clip_peak_over_med`):**
  - *Before:* Mean = $2.1068$, Median = $1.0014$, P95 = $7.9459$
  - *After:* Mean = **$2.0936$**, Median = **$1.0000$**, P95 = **$7.8733$** (removes spectator camera cut inflation).
- **Max over Median (`clip_max_over_med`):**
  - *Before:* Mean = $16.4389$, Median = $15.2579$, P95 = $33.0006$
  - *After:* Mean = **$16.3747$**, Median = **$15.1515$**, P95 = **$32.8437$**.

---

## 4. Item 3: Model-Input Feature Definition & Domain Isolation

To prevent machine learning models from learning trivial domain shortcuts (e.g., distinguishing games by framerate or UI labels rather than aim kinematics), model inputs are strictly separated in [`src/nocturnum/features.py`](file:///c:/AI%20Projects/Nocturnum/src/nocturnum/features.py) and [`configs/modelling_features.json`](file:///c:/AI%20Projects/Nocturnum/configs/modelling_features.json).

### The Approved 29 Model-Input Features:
1. **Kinematics (24 features):**
   - Log Jerk / Velocity: `clip_log_jerk_over_vel_mean`, `clip_log_jerk_over_vel_std`
   - Acceleration: `clip_acc_mean`, `clip_acc_std`, `clip_acc_p95`
   - Jerk: `clip_jerk_mean`, `clip_jerk_std`, `clip_jerk_p95`
   - Peak / Max over Median: `clip_peak_over_med_mean`, `clip_peak_over_med_p95`, `clip_max_over_med`
   - Standardized Kinematics: `clip_zscore_vel_mean`, `clip_zscore_vel_std`, `clip_zscore_dx_mean`, `clip_zscore_dy_mean`
   - Normalized Flow: `norm_med_dx_mean`, `norm_med_dy_mean`, `norm_mag_mean`, `norm_mag_std`, `norm_mag_p95`
   - Nominal Angular Speed ($^\circ/\text{s}$): `nominal_ang_speed_mean`, `nominal_ang_speed_median`, `nominal_ang_speed_p95`
   - Directional Reversals: `reversal_rate_per_sec` (physical reversals per second)
2. **Missingness-Aware Target Dynamics (5 features):**
   - `target_presence_share`
   - `target_dist_mean_present` (evaluated strictly on target-present frames; `NaN` if absent)
   - `target_dist_p95_present`
   - `target_ang_speed_present`
   - `nominal_target_ang_deg_mean`

### Forbidden Domain Columns (Strictly Excluded):
- `teammate_ambiguity`
- `fps`
- `resolution_group`
- `flow_estimator`
- `head_source_detected_frac`
- `head_source_estimated_frac`
- `head_source_none_frac`

> **Enforcement:** Verified by `test_model_input_features_exclude_domain_shortcuts` in [`tests/test_week4_windows.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week4_windows.py). The test automatically fails if any forbidden or metadata column is present in `MODEL_INPUT_FEATURES`.

---

## 5. Item 4: Dataset Splits Across All Domains

### 1. CS:GO Competitive (Match- & Player-Grouped):
- **Plan A (Default Split):**
  - **Train:** $M_1 + S_1 + S_2$ (198 clips, 334,778 decoded frames, 12 players)
  - **Val:** $M_2$ (97 clips, 199,278 decoded frames, 6 players)
  - **Test:** $M_3$ (60 clips, 78,634 decoded frames, 4 players)
- **Leave-One-Match-Out (LOMO) Cross-Validation Folds:**
  - *Fold 1:* Test = $M_3$, Val = $M_2$, Train = $M_1 + S_1 + S_2$
  - *Fold 2:* Test = $M_2$, Val = $M_1$, Train = $M_3 + S_1 + S_2$ (62 clips, 80,587 frames, 6 players)
  - *Fold 3:* Test = $M_1$, Val = $M_3$, Train = $M_2 + S_1 + S_2$ (99 clips, 201,231 frames, 8 players)

### 2. Valorant (Grouped by 8 Temporal Recording Sessions):
- Captured from a single recording account across 8 distinct temporal sessions (zero temporal leakage):
  - **Train:** Sessions 1–5 (59 clips, 46.83%)
  - **Val:** Sessions 6–7 (14 clips, 11.11%)
  - **Test:** Session 8 (53 clips, 42.06%)

### 3. TeaPearce (Grouped by File Index):
- 45 HDF5-derived files from a single expert subject:
  - **Train:** Files `expert_1` to `expert_30` (30 files, 66.67%)
  - **Val:** Files `expert_31` to `expert_37` (7 files, 15.56%)
  - **Test:** Files `expert_38` to `expert_45` (8 files, 17.78%)

### 4. CS:GO Expert (Evaluation-Only Benchmark):
- All 13 clips (34,281 decoded frames, 34,268 flow rows) are labeled **`eval_only`**.
- They are excluded from all training and validation sets and reserved exclusively as an expert-aim benchmark.

---

## 6. Item 5: Domain Boundary Statement for TeaPearce

> [!IMPORTANT]
> **TeaPearce is a separate domain and must be modelled per domain.**
>
> 1. **Capture Format:** TeaPearce (`Counter-Strike_Deathmatch`) is real CS:GO Deathmatch gameplay recorded in HDF5 format at 16 fps with $280 \times 150$ resolution, where YOLO target detection was not run.
> 2. **Calibration Discrepancy:** Ground-truth mouse counts yield an empirical calibration of $0.032\text{--}0.035^\circ/\text{count}$ (vs. nominal $0.056^\circ/\text{count}$).
> 3. **Single Rig / Subject:** All 45 files originate from a single human subject on one hardware setup.
> 4. **Modeling Policy:** TeaPearce cannot be pooled naively with full-resolution CS:GO competitive or Valorant video. Downstream models must train per-domain.

---

## 7. Clean Window Dataset Inventory

The window dataset was generated with 50% temporal overlap under the exclusion rule:
$$\text{exclude\_window} \lor (\neg \text{quality\_gate\_passed}) \lor (\text{moving\_frames\_pct} < 0.50)$$

### Window Distribution by Domain and Split:

| Domain | Total Candidates (2s) | Kept Valid (2s) | Kept Share | Default Train | Default Val | Default Test | Eval Only |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CS:GO Competitive** | 18,596 | **7,296** | 39.23% | 3,682 | 2,577 | 1,037 | — |
| **CS:GO Expert** | 1,050 | **330** | 31.43% | — | — | — | 330 |
| **Valorant** | 2,175 | **1,680** | 77.24% | 680 | 177 | 823 | — |
| **TeaPearce** | 2,745 | **2,736** | 99.67% | 1,826 | 425 | 485 | — |
| **Total Dataset** | **24,566** | **12,042** | **49.02%** | **6,188** | **3,179** | **2,345** | **330** |

*Note on Valorant and TeaPearce counts:* Corrected in Week 6 Closeout 2 audit. Earlier draft figures (Valorant 772/180/728, TeaPearce 1,734/422/580) were scratch estimates whose complementary errors (+92, +3, -95 vs -92, -3, +95) summed to identical column totals. The actual parquets (`windows_2s.parquet`) and all models have strictly used the true parquet counts (Valorant 680/177/823, TeaPearce 1,826/425/485).

*Note on 4.0s Windows (`windows_4s.parquet`):* Total candidate windows = 11,897; Kept valid = **5,774** (Train: 2,992, Val: 1,555, Test: 1,139, Eval Only: 88). Breakdown: CS:GO Competitive 1,770 / 1,262 / 508; Valorant 322 / 83 / 392; TeaPearce 900 / 210 / 239; CS:GO Expert eval_only 88.

---

## 8. Five Core Limitations Summary

1. **Single-Player Source Bias (Valorant & TeaPearce):** Clean Valorant (126 clips) and TeaPearce (45 files) represent single-subject data; cross-player generalization must be established within CS:GO competitive.
2. **Sparse Target Coverage in Valorant (~8.25%):** Only 8.25% of Valorant frames have targets present; missingness-aware features protect against NaN distortion.
3. **Teammate vs. Enemy Ambiguity in CS:GO Competitive:** Standard visual detectors detect friendly heads as well as enemy heads; competitive features carry `teammate_ambiguity = True`.
4. **Unverified Event Alignment & Scale Calibration:** CS:GO clips have nominal offset 0 without sub-pixel event locking; models rely on scale-invariant dimensionless ratios.
5. **Clean Data Only (Zero Cheat Labels Yet):** No positive cheat labels exist in Week 4 windows; all data represents clean human play.

---

## 9. Open Items & Key Decisions Needed Before Week 5

Before Week 5 modeling commences, the following strategic decisions must be resolved:

1. **Cheat Data Sourcing & Injection Strategy:**
   - Sourcing real recorded aimbot gameplay vs. synthetically injecting aimbot kinematic trajectories into clean frames (e.g. constant velocity flicks, linear interpolation, spline smoothing, instantaneous angle snaps).
2. **Modeling Paradigm Selection:**
   - **Semi-Supervised / Anomaly Detection:** Train One-Class SVMs, Isolation Forests, Autoencoders, or Normalizing Flows strictly on the clean null distributions, flagging outliers as cheat candidates.
   - **Supervised Classification:** Train Gradient Boosted Trees (LightGBM/XGBoost) or 1D-CNN/Transformers on labeled clean vs. injected cheat windows.
3. **Primary Window Duration Selection:**
   - Choose whether the primary modeling experiments will evaluate 2.0s windows (12,042 samples, higher temporal reactivity) or 4.0s windows (5,774 samples, richer context) or a dual-head ensemble.
4. **Target Feature Missingness Architecture:**
   - For tree-based models, native NaN routing is preferred. For neural networks, decide between zero-imputation with mask indicator or temporal cross-attention over target-present tokens.
