# Week 4: Clean Window Dataset Limitations & Boundary Analysis

**Status:** Complete & Audited  
**Date:** November 30, 2026  
**Artifact Path:** [`reports/week4/limitations.md`](file:///c:/AI%20Projects/Nocturnum/reports/week4/limitations.md)  
**Associated Datasets:**  
- [`data/derived/windows/windows_2s.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows/windows_2s.parquet) (12,042 windows, 1.55 MB)  
- [`data/derived/windows/windows_4s.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows/windows_4s.parquet) (5,774 windows, 0.87 MB)  
- [`reports/week4/window_dataset_summary.json`](file:///c:/AI%20Projects/Nocturnum/reports/week4/window_dataset_summary.json)  

---

## 1. Executive Summary & Purpose

The Week 4 milestone delivers a fully preprocessed, quality-gated, and feature-engineered clean baseline dataset for video-based aimbot detection research across four domains:
1. **CS:GO Competitive** (355 clips, 612,335 frames, 21 unique Steam players across 5 matches)
2. **CS:GO Expert Aim** (13 benchmark clips, 34,268 frames)
3. **Valorant** (126 clips, 143,180 frames, 8 capture sessions)
4. **TeaPearce Benchmark Aim** (45 synchronized files, 44,955 frames)

Before model training commences, rigorous experimental rigor demands formal documentation of the physical, architectural, and dataset-level boundaries. This document formalizes the five core limitations governing the clean window datasets.

---

## 2. Five Core Dataset & Architectural Limitations

### Limitation 1: Single-Player / Single-Rig Source Bias in Valorant & TeaPearce

* **Valorant Domain:**
  - The 126 clips (143,180 frames) were recorded across 8 temporal sessions from a **single player account / POV**.
  - While cross-session temporal validation is possible (sessions 1–6 train, 7 val, 8 test), **cross-player generalization cannot be evaluated within clean Valorant data**.
  - Kinematic quirks (e.g., specific mouse sensitivity, mouse pad friction, personal flick-settle profiles) are entangled with the game domain itself.
* **TeaPearce Domain:**
  - The 45 files (44,955 frames) originate from a **single human subject on a single hardware configuration** performing benchmark aim drills.
  - While TeaPearce provides high-precision ground-truth mouse counts for optical flow calibration, it has zero inter-subject biometric variance.
* **Research Boundary & Mitigation:**
  - **Cross-player generalization must be established within CS:GO Competitive**, where 21 distinct Steam IDs are present and distributed across matches.
  - Plan A (match-grouped) and Leave-One-Match-Out (LOMO) cross-validation folds strictly enforce zero player and zero match leakage between train, val, and test partitions.
  - Downstream models must not report multi-player generalization on Valorant or TeaPearce.

---

### Limitation 2: Sparse Target Coverage in Valorant (~8.25% Target Presence)

* **Empirical Target Distribution in Valorant:**
  - Across 143,180 frames decoded:
    - `head_source = "detected"`: 3,543 frames (**2.47%**)
    - `head_source = "estimated"` (from body bounding box): 8,278 frames (**5.78%**)
    - `head_source = "none"`: 131,359 frames (**91.74%**)
  - Total frames containing a valid target: **8.25%**.
* **Impact on Temporal Windows:**
  - In a 2.0-second or 4.0-second window, the majority of frames depict movement, pathing, angle-holding, or utility usage without an active enemy visible on screen.
* **Research Boundary & Mitigation:**
  - Target features cannot be computed via naive window averaging (which would be dominated by zeros and NaNs).
  - All window datasets enforce **missingness-aware feature engineering**:
    - `target_presence_share`: fraction of window frames where a target was detected or estimated.
    - `target_dist_mean_present` / `target_dist_p95_present`: computed **strictly over frames where a target is present**; `NaN` if zero targets appeared.
    - Explicit target presence indicators (`head_source_detected_frac`, `head_source_estimated_frac`, `head_source_none_frac`).
  - Downstream models must use missingness-tolerant architectures (e.g., LightGBM / XGBoost with native NaN handling, or masked attention / imputation).

---

### Limitation 3: Teammate vs. Enemy Ambiguity in CS:GO Competitive

* **Nature of the Ambiguity:**
  - The champion CS:GO 640 YOLO detector detects human heads (`head`) and bodies (`person`) from in-game video without access to internal demo engine state or team metadata.
  - In competitive 5v5 bomb defusal matches, players frequently cross paths with, look toward, or follow teammates.
  - Consequently, detected heads in `csgo_competitive` include both **enemies and friendly teammates**.
* **Contrast with Benchmark Sets:**
  - `csgo_expert`: Recorded in dedicated Aim Botz / deathmatch scenarios where all target heads are enemies (`teammate_ambiguity = False`).
  - `valorant`: Filtered strictly to `enemy` and `enemyhead` classes; `teammate` and `crosshair` detections were explicitly discarded (`teammate_ambiguity = False`).
* **Research Boundary & Mitigation:**
  - All feature rows and window rows for CS:GO competitive are permanently annotated with `teammate_ambiguity = True`.
  - Target-relative kinematics (e.g., target-locking, snap-to-target speed) in competitive matches reflect general visual-object tracking, not strictly adversarial aim engagement.
  - Primary target-relative clean baselines rely on `csgo_expert` (75.7% clean enemy detection) and `valorant`.

---

### Limitation 4: Unverified CS:GO Event Label Alignment & Sub-Pixel Sync

* **Status of Labels:**
  - As established in earlier audits, CS:GO competitive clips are marked **UNVERIFIED** with nominal offset 0.
  - There is no event-locked use of `is_fire` or sub-pixel event synchronization in the competitive dataset.
* **Nominal Geometry & Scale Conversion:**
  - Absolute angular conversion ($^\circ/\text{s}$) relies on nominal geometric assumptions:
    - CS:GO: 800x600 nominal $90^\circ$ horizontal FOV (square-pixel equivalent $0.150^\circ/\text{px}$).
    - Valorant: 1920x1080 half-res central ROI ($0.107^\circ/\text{px}$).
    - TeaPearce: 280x150 nominal $0.056^\circ/\text{count}$ (vs. empirical $0.032\text{--}0.035^\circ/\text{count}$).
  - Estimator differences: polynomial order $n=5$ vs $n=7$ in Farnebäck flow introduces domain-specific damping.
* **Research Boundary & Mitigation:**
  - Absolute speed values are **not directly comparable across games** without estimator scale factors.
  - Feature engineering strictly emphasizes **within-clip dimensionless kinematic invariants**:
    - `clip_log_jerk_over_vel` (scale-invariant jerk/velocity ratio)
    - `clip_zscore_vel`, `clip_zscore_dx`, `clip_zscore_dy` (clip-standardized kinematics)
    - `clip_peak_over_med`, `clip_max_over_med`
    - `reversal_rate_per_sec` (expressed in physical reversals per second, rate-invariant)
  - Downstream models must rely on these dimensionless ratios for cross-game transfer.

---

### Limitation 5: Clean-Data Scope (Zero Cheat Clips / No Cheat Labels Yet)

* **Dataset Purpose:**
  - The Week 4 dataset (`windows_2s.parquet` and `windows_4s.parquet`) represents **clean human play only**.
  - It contains **zero cheat clips, zero aimbot gameplay, and no positive anomaly labels**.
* **Research Boundary & Mitigation:**
  - This dataset cannot be evaluated with standard supervised binary classification metrics ($F_1$, precision/recall against cheats) during Week 4.
  - The clean dataset is designed for:
    1. Unsupervised / semi-supervised baseline modeling (One-Class SVM, Isolation Forest, Autoencoders, Normalizing Flows trained strictly on clean play).
    2. Establishing empirical null distributions of human aim kinematics (P05, P50, P95, P99 velocity, jerk, and reversal rates).
    3. Benchmark cross-validation under match and player grouping.
  - Integration of cheat datasets (e.g., synthetically injected aimbot curves, public cheat recordings, smoothed mouse injection) is strictly scoped for Week 5+.

---

## 3. Window Dataset Summary Table

| Metric / Dimension | 2.0-Second Windows (`windows_2s.parquet`) | 4.0-Second Windows (`windows_4s.parquet`) |
| :--- | :---: | :---: |
| **Window Duration** | 2.0 s | 4.0 s |
| **Window Hop / Stride** | 1.0 s (50% overlap) | 2.0 s (50% overlap) |
| **Total Candidate Windows** | 24,566 | 11,897 |
| **Total Valid Kept Windows** | **12,042** (49.02%) | **5,774** (48.53%) |
| **Total Excluded Windows** | **12,524** (50.98%) | **6,123** (51.47%) |
| **Output File Size** | 1.55 MB | 0.87 MB |
| **CS:GO Competitive Windows** | 7,296 (Train: 3,682, Val: 2,577, Test: 1,037) | 3,540 (Train: 1,770, Val: 1,262, Test: 508) |
| **CS:GO Expert Windows** | 330 (Test: 330) | 88 (Test: 88) |
| **Valorant Windows** | 1,680 (Train: 1,031, Val: 180, Test: 469) | 797 (Train: 488, Val: 85, Test: 224) |
| **TeaPearce Windows** | 2,736 (Train: 2,162, Val: 422, Test: 152) | 1,349 (Train: 1,062, Val: 210, Test: 77) |

---

## 4. Exclusion Rule Audit Breakdown

The strict quality gate and spectator exclusion rule:
$$\text{exclude\_window} \lor (\neg \text{quality\_gate\_passed}) \lor (\text{moving\_frames\_pct} < 0.50)$$

### 2.0-Second Windows Exclusion Breakdown:
- **CS:GO Competitive (18,596 candidates):**
  - Kept: **7,296** (39.23%)
  - Total Excluded: **11,300** (60.77%)
  - *Independent Rule Overlap:*
    - Failed Quality Gate: 197 windows (1.06%)
    - Spectator / Camera Transition: 5,314 windows (28.58%)
    - Static / Low Motion (< 50% moving): 7,735 windows (41.59%)
  - *Hierarchical Primary Reason:* Quality Gate = 1.06%, Spectator = 27.52%, Low Motion = 32.19%.
- **CS:GO Expert (1,050 candidates):**
  - Kept: **330** (31.43%) | Excluded: **720** (68.57%, 100% low motion during target resets).
- **Valorant (2,175 candidates):**
  - Kept: **1,680** (77.24%) | Excluded: **495** (22.76%: 48 quality gate [2.21%], 447 low motion [20.55%]).
- **TeaPearce (2,745 candidates):**
  - Kept: **2,736** (99.67%) | Excluded: **9** (0.33%, low motion).

---

## 5. Verification Sign-Off

- [x] All 539 parquet files processed across all 4 domains.
- [x] Both 2.0 s and 4.0 s window parquet files generated and validated with zero missing features.
- [x] Full test suite (136/136 tests) passing.
- [x] No models trained; pipeline halted for user review.
