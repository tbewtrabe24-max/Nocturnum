# Nocturnum: Video-Only Aimbot Anomaly Detection via Calibrated Optical-Flow Kinematics and Unsupervised One-Class Learning

**Comprehensive Technical Project Report (Weeks 1–6 Executed; Week 6 Part 4 & Weeks 7–8 In Progress)**  
**Date:** 2026-12-01  
**Automated Verification:** `169 / 169` unit tests passing (`pytest`)  
**Validation Gate Status:** `NOT MET` (Conditions `a` and `b` enforced; zero premature cheat scoring)  
**Companion Slide Deck:** [`Nocturnum_Research_Deck.pdf`](file:///c:/AI%20Projects/Nocturnum/reports/presentation/Nocturnum_Research_Deck.pdf)  
**Typeset PDF Edition:** [`Nocturnum_Comprehensive_Technical_Report.pdf`](file:///c:/AI%20Projects/Nocturnum/reports/presentation/Nocturnum_Comprehensive_Technical_Report.pdf)

---

## 1. Executive Summary & Core Research Hypothesis

### 1.1 Problem Motivation
Modern competitive first-person shooter (FPS) anti-cheat systems (e.g., Riot Vanguard, FACEIT AC) rely on invasive ring-0 kernel drivers to inspect system memory and running processes. While effective against traditional internal memory hacks, kernel-level instrumentation suffers from three structural limitations: (1) it raises significant privacy and OS stability concerns, (2) it cannot audit tournament VODs or replay recordings post-hoc, and (3) it is structurally blind to external Direct Memory Access (DMA) cards and computer-vision hardware aimbots that operate on a secondary machine without modifying game memory.

**Nocturnum** investigates a non-invasive alternative: **reconstructing tick-level angular aiming kinematics purely from raw gameplay video (`.mp4` / `.mkv` / HDF5) and detecting anomalous aiming mechanics via unsupervised one-class anomaly detection trained strictly on clean human gameplay.**

### 1.2 Core Verified Findings Through Week 6
1. **Video-Only Kinematic Reconstruction Works:** After auditing raw Valorant mouse telemetry and discovering a `49.14%` cursor re-centering spike rate (`70.63%` immediate sign reversals; non-spike correlation `r = -0.0023`), Nocturnum derives all continuous kinematics exclusively from tuned large-displacement Farnebäck optical flow (`>99.8%` tracking accuracy up to `60+ px` shifts; linear agreement within `9.3%` against TeaPearce mouse codebooks: `0.0318°` vs `0.0350°/count`).
2. **Leakage-Free Multi-Domain Clean Corpus:** Extracted `834,738` frames across `539` clean files (`0` failures), assembling `12,042` clean `2.0s` windows (`5,774` `4.0s` windows) across CS:GO Competitive (`21` Steam IDs, match-grouped + 3 LOMO folds), Valorant (`8` sessions), TeaPearce (`45` files, separate 2D domain), and CS:GO Expert (`13` clips, `330` evaluation-only windows).
3. **Resolving the "Pro-Player Paradox" (`csgo_expert`):** On the held-out high-skill `csgo_expert` benchmark (`330` windows), the primary **20-feature Isolation Forest** achieves **`0.00%` FPR @1%** (`0/330`) and **`3.64%` FPR @5%** (`12/330`), and **Elliptic Envelope** achieves **`0.00%` @1%** (`0.61%` @5%), whereas tight joint-density manifold models collapse (**One-Class SVM `32.12%` @1%**, **Feature Autoencoder `90.61%` @1%**). A pipeline-artifact audit ruled out encoding bias and attributed the shift (`clip_log_jerk_over_vel_mean` Cohen's `d = -4.84`) to continuous mechanical aim-map target tracking.
4. **Cross-Match Generalization & Clip-Level Calibration:** Across CS:GO 3-fold Leave-One-Match-Out (LOMO) validation, Isolation Forest averages **`1.21%` FPR @1%** (range `0.38%–2.12%`) and Elliptic Envelope averages **`1.05%`**. Dropping 2 collinear magnitude/speed features reduces Elliptic Envelope's MCD condition number by **>4 orders of magnitude** (`9.32 × 10^7` → `1,532.7`) with identical LOMO performance (`1.08%`). Tuning a minimum-count clip rule (`M = 5` windows @5%) lowers CS:GO test clip FPR from `63.04%` (`Top-1 @5%`) to `10.87%` (`5/46`) while maintaining `0.00%` (`0/13`) on `csgo_expert`.
5. **Scientific Discipline & Confound Gating:** Provisional cheat windows (`275` 2s / `167` 4s) and exploratory clean-control windows (`253` 2s / `123` 4s) remain **strictly unscored**. Nuisance separability diagnostics (confound size only; zero model training or detection metrics) reveal **`20/20` complete disjoint separation** on Valorant video bitrate (`|Cliff's delta| = 1.00`) and CS:GO container FPS (`|Cliff's delta| = 1.00`) when using single-video external clean controls. **Exploratory clean ingestion is a pipeline check only and is NOT evidence of detection.**

---

## 2. Corpus Architecture, Telemetry Audits & Leakage-Free Splits (Weeks 1–2 & 4)

### 2.1 Audited Datasets and Domain Boundaries

| Dataset | Format & Volume | Resolution & FPS | Domain Role & Split Strategy |
|---|---|---|---|
| **Roboflow `cs-go-1zu75`** | `479` static images (`1,135` boxes) | `640×640` | CS:GO YOLOv8n detector training (`330` train / `85` val / `53` test after dHash `<=2` dedup) |
| **Kaggle Valorant (`dasunoutis`)** | `620` static images (`1,142` boxes) | `1920×1080` | Valorant YOLOv8n (`1280px`) detector training (`511` train / `52` val / `56` test chronological time-block) |
| **`csgo_competitive` (Kaggle)** | `355` MP4 clips (`612,690` decoded frames) | `800×600` (4:3), `32.0 fps` | Clean CS:GO Plan A match-grouped (`198/97/60` clips, `21` Steam IDs, 0 player leakage) + 3 LOMO folds |
| **`csgo_expert` (`meta.csv`)** | `13` MP4 clips (`21,000+` frames) | `800×600` (4:3), `32.0 fps` | Held-out **evaluation-only** high-skill aim benchmark (`330` 2s windows) for FPR auditing |
| **Valorant Sunain (HF)** | `126` MP4 clips (`102,000+` frames) | `1920×1080` / `1920×1200`, `60 fps` | Clean Valorant baseline; 8-session grouped split (`59/14/53` clips); `MOUSE_L` combat labels retained |
| **TeaPearce `aim_expert`** | `45` HDF5 files (`98,000+` frames) | `280×150`, `16 fps` | Empirical mouse-codebook calibration + **separate 2D gameplay domain** (`30/7/8` files; never pooled) |
| **D2 / D3 / D3b Labelled Sets** | `170` combat frames (`80` CS:GO, `90` Val) | Native | Independent held-out field evaluation sets for YOLOv8 detectors (`dHash > 2` deduped) |
| **Provisional Cheat Corpus** | `21` MP4 clips (`57,478` raw frames) | `848×478` / `720p` / `1080p`, `30–60 fps` | Provisional cheat evaluation (`10` CS:GO, `10` Val, `1` quarantined CS2); **unscored pending gate** |
| **Exploratory Clean Controls** | `20` MP4 clips (`25,782` raw frames) | `720p` (`59.94 fps`) / `1080p` (`60 fps`) | `data/clean_clips/` (`1` source video/game); **exploratory pipeline check only** (`clean_external`) |

### 2.2 Key Telemetry & Quality-Gate Audits
- **Valorant Raw Mouse Spike Discovery:** Auditing 20 Valorant combat clips revealed `49.14%` of frames contained non-physical `±0.6` cursor re-centering spikes (`70.63%` reversing sign on the immediately following frame; non-spike correlation with optical flow `r = -0.0023`). All continuous aiming kinematics are therefore extracted exclusively from optical flow.
- **CS:GO Demo Tick Alignment Audit:** Permutation testing (50 permutations over `±90s` lag windows) across 20 exact-stem CS:GO clips yielded `0/20` statistically significant alignments over null noise; offsets were locked at `0` (`UNVERIFIED`) with no event-locked `is_fire` assumptions.
- **Spectator Cut-Cluster Extension Rule:** Any cluster of `>= 5` scene cuts (`mean |Δframe| > 25` or `mag > 0.25 W`) within `10.0s` triggers `spectator_segment = True` from earliest cluster onset through clip end. On clean CS:GO, this safely excluded `121` clips (`5,294.9 s` / `88.25 min`, `169,436` frames), covering `100%` of quality-gate-flagged clips.

### 2.3 Audited Window Dataset Splits (`2.0s` / `1.0s` Hop & `4.0s` / `2.0s` Hop)

| Domain / Partition | Train Windows (2s) | Val Windows (2s) | Test / Eval Windows (2s) | Total 2s Windows | Total 4s Windows | Status |
|---|---:|---:|---:|---:|---:|---|
| **CS:GO Competitive (Plan A)** | 3,682 | 2,577 | 1,037 | 7,296 | 3,522 | Frozen Clean Baseline |
| **TeaPearce (Separate 2D)** | 1,826 | 425 | 485 | 2,736 | 1,303 | Frozen Clean Baseline |
| **Valorant (Sunain 8-Session)** | 680 | 177 | 823 | 1,680 | 773 | Frozen Clean Baseline |
| **CS:GO Expert (`eval_only`)** | — | — | 330 | 330 | 176 | Evaluation-Only Benchmark |
| **Clean Subtotal (`windows_2s.parquet`)** | **6,188** | **3,179** | **2,675** | **12,042** | **5,774** | **100% Untouched** |
| **Provisional Cheat (excl. CS2)** | — | — | 275 (`160` CS:GO, `115` Val) | 275 | 167 | Unscored (Gate Closed) |
| **CS2 Exploratory (`cheat_csgo_04`)** | — | — | 9 | 9 | 4 | Quarantined Exploratory |
| **Exploratory Clean (`clean_external`)** | — | — | 253 (`156` CS:GO, `97` Val) | 253 | 123 | Pipeline Check Only (Unmerged) |

![Corpus Splits](presentation/figs/fig01_corpus_splits.png)

---

## 3. Computer Vision Pipeline: YOLOv8 Detectors & Optical-Flow Calibration (Weeks 3–4)

### 3.1 Champion YOLOv8 Object Detectors
Trained on local NVIDIA GeForce RTX 3050 6GB Laptop GPU (`PyTorch 2.14.1+cu126`, `Ultralytics 8.4.199`, `seed=42`, AMP enabled, `workers=2`):

| Detector Checkpoint | Resolution & Batch | Held-Out Test Split | Overall P / R / mAP@50 / mAP@50:95 | Body / Enemy mAP@50 | Head mAP@50 (Recall) | Head Localization & Caveats |
|---|---|---|---|---|---|---|
| **CS:GO `best.pt`** | `640×640`, batch 8 (`50` ep, `5m 13s`, `989 MB` VRAM) | `53` images (`126` inst.) | `93.9%` / `88.9%` / **`92.2%`** / `51.3%` | **`98.2%`** (`Target`) | **`86.3%`** (`82.5%`) | Val head-center error: mean **`1.62 px`**, median `1.29 px`, P90 `3.26 px`. Deathmatch-trained (`teammate_ambiguity = True` in competitive). |
| **Valorant `valorant_1280/best.pt`** | `1280×1280`, batch 4 (`42/50` ep, `21m 03s`, `1,881 MB` VRAM) | `56` images (single-rec. smoke test) | — / — / **`60.1%`** / — | **`77.4%`** (`enemy`) | **`50.0%`** (`37.8%`) | Head recall `< 0.40` documented limitation; D3 independent field test: `enemy` `0.443`, `teammate` `0.642`, `head` `0.042`. |

**Top-20% Head Fallback Policy (`alpha = 0.10`):** When an enemy body box is detected without a head box, the head centroid is estimated at `y_head = y_top + 0.10 * (y_bottom - y_top)`. Audited against ground-truth heads on CS:GO test (`mean 4.11 px / 0.74°`) and Valorant D3b combat frames (`40` `MOUSE_L` frames: `mean 4.45 px / 0.33°`). Every frame logs `head_source` (`detected`, `estimated`, `none`).

### 3.2 Optical-Flow Saturation Benchmark & Codebook Calibration
- **Large-Displacement Saturation Fix:** Synthetic known-shift tests (`1..60 px`) revealed baseline Farnebäck collapses at `>= 40 px`, missing rapid `200–300 deg/s` CS:GO flicks at `32 fps` (`43.8–66.0 px`). Tuning to `levels=5, winsize=25, poly_n=7, poly_sigma=1.5` (CS:GO) and `winsize=31, poly_n=5, poly_sigma=1.1` (Valorant) achieved **`>99.8%` tracking accuracy up to `60+ px`** with zero small-shift degradation.
- **Empirical Mouse-Codebook Calibration (TeaPearce):** Using anisotropic focal lengths (`f_x = 140 px`, `f_y = 100 px`) at optimal lag `-1`, optical flow agrees with discrete mouse counts within **`9.3%`** in the linear regime (`|c| <= 30/20`: `0.0318°` vs `0.0350°/count`, ratio `0.9072`).
- **Domain-Specific Central ROIs & Texture Masking:** Sobel gradient texture mask (`|Gx| + |Gy| > 5.0`) suppresses sky/wall noise inside central HUD-free ROIs: Clean CS:GO 4:3 `(0.20, 0.75, 0.20, 0.80)`, 16:9 CS:GO Option A `(0.20, 0.70, 0.22, 0.78)`, and Valorant `(0.25, 0.72, 0.25, 0.75)`.

![YOLOv8 and Covariance Conditioning](presentation/figs/fig02_yolo_and_flow.png)

---

## 4. Canonical Feature Space & Anti-Shortcut Discipline

Nocturnum defines **29 canonical Tier-1 features** in `src/nocturnum/features.py` and strictly excludes **7 forbidden domain-shortcut columns** (`fps`, `resolution`, `scale_factor`, `flow_estimator`, `teammate_ambiguity`, `game`, `domain` — enforced by `tests/test_week6_models.py`):

1. **Primary 20-Feature Set (`without_zscores`, Post-Hoc Decision 1):**
   - *Dimensionless Kinematic Ratios & Rates (11):* `clip_log_jerk_over_vel_mean`, `clip_log_jerk_over_vel_std`, `clip_acc_mean`, `clip_acc_std`, `clip_acc_p95`, `clip_jerk_mean`, `clip_jerk_std`, `clip_jerk_p95`, `clip_peak_over_med_mean`, `clip_peak_over_med_p95`, `clip_max_over_med`.
   - *Normalized Flow & Angular Velocity Kinematics (9):* `norm_med_dx_mean`, `norm_med_dy_mean`, `norm_mag_mean`, `norm_mag_std`, `norm_mag_p95`, `nominal_ang_speed_mean`, `nominal_ang_speed_median`, `nominal_ang_speed_p95`, `reversal_rate_per_sec`.
2. **24-Feature Ablation (`kinematics_only`):** Adds 4 within-clip z-scores (`clip_zscore_vel_mean`, `clip_zscore_vel_std`, `clip_zscore_dx_mean`, `clip_zscore_dy_mean`).
3. **29-Feature Ablation (`kinematics_plus_target`):** Adds 5 missingness-aware target dynamics (`target_presence_share`, `target_dist_mean_present`, `target_dist_p95_present`, `nominal_target_ang_deg_mean`, `target_ang_speed_present`).
4. **Elliptic Envelope Covariance Conditioning (18-Feature De-Collinearization):** Because `norm_mag_mean` / `nominal_ang_speed_mean` (`r = 0.999997`) and `norm_mag_p95` / `nominal_ang_speed_p95` (`r = 0.999993`) are nearly collinear, 20-feature FastMCD condition numbers reach `9.32 × 10^7` (CS:GO), `3.05 × 10^7` (Valorant), and `3.59 × 10^7` (TeaPearce). Dropping `norm_mag_mean` and `norm_mag_p95` reduces condition numbers by **>4 orders of magnitude** (`1,532.7`, `1,698.8`, `941.5`) while preserving identical CS:GO LOMO FPR (`1.08%` vs `1.05%`).

---

## 5. Provisional Cheat-Clip Corpus & Pre-Processing Audits (Week 5)

Twenty-one cheat clips (`11` CS:GO [`32,003` frames] + `10` Valorant [`25,302` frames]) were ingested read-only under `data/cheat_clips/` and processed into separate provisional window files (`windows_2s_cheat.parquet` [`275` rows], `windows_4s_cheat.parquet` [`167` rows], and `cs2_exploratory/` [`9` 2s / `4` 4s rows]):

- **CFR & 30-in-60 Telecine Deduplication:** MP4 `stts`/`mdhd` atom audits confirmed CFR containers, while frame-diff analysis uncovered 30-in-60 telecine duplication in 5 CS:GO `flush` clips (`48.7%–60.3%` duplicate pairs) and dropped frames in 3 Valorant clips (`10.4%–24.7%`). Eight clips (`>10%` duplicates) were collapsed to unique frames with true elapsed `dt = delta_frames / fps_container`.
- **Canonical Width Resizing & Option B ROIs:** Clips were resized via `cv2.INTER_AREA` to canonical processing widths (`800 px` CS:GO, `960 px` Valorant). After CS:GO ROI Option A vs B sensitivity testing triggered the `5%` velocity-ratio stop gate (`expert_1654766145` ratio `0.9433`, `-5.67%` discrepancy despite `r >= 0.9875`), Option B domain-specific ROIs were adopted.
- **Overlay Gating, Montage Exclusion & Window Cap:** Eight clips with visible ESP overlays (`5` Valorant) or cheat menus (`4` Valorant, `1` CS:GO) were gated to kinematics-only (`target_* = NaN`). Spectator cut-cluster gating safely excluded `99.9%` of montage clip `cheat_valorant_07` (`0` windows). Long clips (`cheat_valorant_06`, `08`) were capped at `35` evenly sampled windows (`seed=42`). `cheat_csgo_04` (confirmed Source 2 CS2 HUD) was quarantined in `cs2_exploratory/`.

---

## 6. Week 6 Unsupervised One-Class Modeling & Evaluation (Parts 0–3 & Closeouts 1–2)

### 6.1 Primary 20-Feature Clean Test Benchmark (`2.0s` Windows, Single Evaluation)

All 44 models across domains and ablations were trained strictly on clean train splits (`seed=42`), calibrated strictly on clean validation splits, and evaluated **once** on held-out test splits. Methodological selections (20-feature primary set; Isolation Forest primary detector; Elliptic Envelope second baseline; no ensemble) are explicitly labeled **post-hoc**.

| Domain | Model | Val `tau` @1% | Val `tau` @5% | Test Window FPR @1% `[Clopper-Pearson 95% CI]` | Test Window FPR @5% `[Clopper-Pearson 95% CI]` | Calibrated Clip `theta` | Test Clip FPR `[95% CI]` |
|---|---|---:|---:|---:|---:|---:|---:|
| **CS:GO Comp.** | **Isolation Forest (Primary)** | `0.6301` | `0.5548` | **`2.12%`** (`22/1037`) `[1.33%, 3.19%]` | `8.39%` (`87/1037`) `[6.77%, 10.25%]` | `0.1810` | `13.04%` (`6/46`) `[4.94%, 26.26%]` |
| **CS:GO Comp.** | **Elliptic Envelope (2nd Base)** | `22470.98` | `5315.88` | **`2.03%`** (`21/1037`) `[1.26%, 3.08%]` | `8.10%` (`84/1037`) `[6.51%, 9.94%]` | `0.1654` | `15.22%` (`7/46`) `[6.34%, 28.87%]` |
| **CS:GO Comp.** | One-Class SVM (Diagnostic) | `3.0464` | `1.8920` | `4.34%` (`45/1037`) `[3.18%, 5.76%]` | `7.91%` (`82/1037`) `[6.34%, 9.73%]` | `0.2443` | `8.70%` (`4/46`) `[2.42%, 20.79%]` |
| **CS:GO Comp.** | Feature Autoencoder (Diag.) | `0.1116` | `0.0554` | `1.83%` (`19/1037`) `[1.11%, 2.85%]` | `8.10%` (`84/1037`) `[6.51%, 9.94%]` | `0.2121` | `8.70%` (`4/46`) `[2.42%, 20.79%]` |
| **Valorant** | **Isolation Forest (Primary)** | `0.6332` | `0.5782` | **`1.34%`** (`11/823`) `[0.67%, 2.38%]` | `3.52%` (`29/823`) `[2.37%, 5.01%]` | `0.3333` | `1.96%` (`1/51`) `[0.05%, 10.45%]` |
| **Valorant** | **Elliptic Envelope (2nd Base)** | `691.20` | `297.70` | **`2.31%`** (`19/823`) `[1.40%, 3.58%]` | `11.42%` (`94/823`) `[9.33%, 13.78%]` | `0.2533` | `13.73%` (`7/51`) `[5.70%, 26.26%]` |
| **Valorant** | One-Class SVM (Diagnostic) | `1.2000` | `0.8124` | `0.73%` (`6/823`) `[0.27%, 1.58%]` | `6.80%` (`56/823`) `[5.18%, 8.74%]` | `0.3792` | `3.92%` (`2/51`) `[0.48%, 13.46%]` |
| **Valorant** | Feature Autoencoder (Diag.) | `0.3174` | `0.1582` | `0.85%` (`7/823`) `[0.34%, 1.74%]` | `4.86%` (`40/823`) `[3.49%, 6.55%]` | `0.2833` | `5.88%` (`3/51`) `[1.23%, 16.24%]` |
| **TeaPearce** | **Isolation Forest (Primary)** | `0.5520` | `0.5139` | **`1.44%`** (`7/485`) `[0.58%, 2.95%]` | `5.15%` (`25/485`) `[3.37%, 7.50%]` | `0.0780` | `25.00%` (`2/8`) `[3.19%, 65.09%]` |
| **TeaPearce** | **Elliptic Envelope (2nd Base)** | `558.30` | `292.43` | **`1.24%`** (`6/485`) `[0.46%, 2.67%]` | `4.54%` (`22/485`) `[2.86%, 6.78%]` | `0.1103` | `0.00%` (`0/8`) `[0.00%, 36.94%]` |
| **TeaPearce** | One-Class SVM (Diagnostic) | `1.4366` | `0.9421` | `1.65%` (`8/485`) `[0.71%, 3.22%]` | `5.57%` (`27/485`) `[3.70%, 7.99%]` | `0.1103` | `12.50%` (`1/8`) `[0.32%, 52.65%]` |
| **TeaPearce** | Feature Autoencoder (Diag.) | `0.1156` | `0.0731` | `1.03%` (`5/485`) `[0.34%, 2.39%]` | `5.36%` (`26/485`) `[3.54%, 7.76%]` | `0.0995` | `0.00%` (`0/8`) `[0.00%, 36.94%]` |

![Clean Test FPR](presentation/figs/fig03_week6_clean_fpr.png)

### 6.2 CS:GO 3-Fold Leave-One-Match-Out (LOMO), Autoencoder Seed Stability & Clip Rules

| Model | Fold 1 (M3) @1% | Fold 2 (M2) @1% | Fold 3 (M1) @1% | LOMO Mean @1% | LOMO Range @1% | LOMO Mean @5% |
|---|---:|---:|---:|---:|---:|---:|
| **Isolation Forest** | `2.12%` | `1.13%` | `0.38%` | **`1.21%`** | `0.38%–2.12%` | `5.27%` |
| **Elliptic Envelope (20-feat)** | `2.03%` | `0.90%` | `0.22%` | **`1.05%`** | `0.22%–2.03%` | `5.59%` |
| **Elliptic Envelope (18-feat de-collinearized)** | `2.03%` | `0.99%` | `0.22%` | **`1.08%`** | `0.22%–2.03%` | — |
| **One-Class SVM** | `4.34%` | `0.89%` | `0.33%` | `1.85%` | `0.33%–4.34%` | `5.09%` |
| **Autoencoder (32–16, Seed 42)** | `1.83%` | `2.44%` | `0.38%` | `1.55%` | `0.38%–2.44%` | `5.59%` |
| **Autoencoder (32–16, Seed 101)** | `1.35%` | `0.89%` | `0.46%` | `0.90%` | `0.46%–1.35%` | `4.63%` |
| **Autoencoder (32–16, Seed 2024)** | `1.83%` | `0.97%` | `0.46%` | `1.09%` | `0.46%–1.83%` | `4.67%` |

- **Clip-Level Decision Rules (CS:GO Isolation Forest, `n = 46` test clips):** Naive `Top-1 @5%` explodes to **`63.04%`** (`29/46`); `Top-1 @1%` flags `17.39%` (`8/46`); validation-calibrated fractional `theta = 0.1810` flags `13.04%` (`6/46`); the proposed **minimum-count rule (`M = 5` windows @5%)** achieves `5.95%` (`5/84`) val FPR, **`10.87%` (`5/46`) test FPR** `[3.62%, 23.56%]`, and **`0.00%` (`0/13`) on `csgo_expert`** `[0.00%, 24.71%]`.
- **Reported Feature & Window-Length Ablations:** `24-feat` IF (`2.12%` CS:GO, `1.34%` Val, `0.00%` Expert); `29-feat (+Target)` IF (`1.93%` CS:GO, `1.70%` Val, `0.00%` Expert); `4.0s` IF (`1.97%` CS:GO, `1.28%` Val, `0.00%` Expert).

![LOMO and Clip Rules](presentation/figs/fig04_lomo_stability.png)

---

## 7. Diagnostic Deep-Dives: The Pro-Player Paradox (`csgo_expert`) & Qualitative Audits

### 7.1 `csgo_expert` Source-Shift Analysis (`n = 330` Windows, `13` Clips)

| Model (20-Feature Primary) | Expert FPR @1% (`n=330`) | Expert FPR @5% (`n=330`) | Behavior Under Expert Tracking Shift |
|---|---:|---:|---|
| **Isolation Forest (Primary)** | **`0.00%` (`0/330`)** | **`3.64%` (`12/330`)** | Orthogonal marginal splits ignore sustained acceleration shift (`Δ = 0.00056`) |
| **Elliptic Envelope (2nd Base)** | **`0.00%` (`0/330`)** | **`0.61%` (`2/330`)** | Robust FastMCD covariance maintains tight null calibration |
| **One-Class SVM (Diagnostic)** | `32.12%` (`106/330`) | `50.00%` (`165/330`) | RBF density boundary collapses on continuous tracking |
| **Feature Autoencoder (Diag.)** | `90.61%` (`299/330`) | `97.27%` (`321/330`) | Reconstruction MSE explodes on `clip_acc_mean` (`1.835`), `clip_peak_over_med_mean` (`0.724`), `clip_acc_std` (`0.440`) |

- **Pipeline-Artifact Audit:** Both `csgo_expert` and `csgo_competitive` share identical `800×600` resolution, constant `32.0 fps`, and `0.0 ms` `dt` standard deviation. Static-frame flow magnitudes are comparable (`2.896` vs `3.239`), ruling out container/codec artifacts. The massive distributional shift (`clip_log_jerk_over_vel_mean` Cohen's `d = -4.84`; `clip_acc_mean` `d = +1.62`) reflects continuous mechanical aim-map target tracking vs angle-holding tactical play.
- **Round-Start Windows (`t < 3.0s`):** Early-round windows comprise `0.73%` of CS:GO Competitive (`53/7,296`) and only `10.0%` (`2/20`) of Isolation Forest's top-20 clean-test outliers—valid spawn/buy movement retained in full.

![Expert Source Shift](presentation/figs/fig05_expert_source_shift.png)

### 7.2 Qualitative Calibration & Visual Outlier Verification
Visual inspection of the tuned TeaPearce optical-flow calibration curve and top 20-feature Isolation Forest clean-test outlier contact sheets (`Score = 0.6993` at `42.0s–44.0s` vs `1%` threshold `0.6301`) confirms that top clean anomalies are genuine rapid high-skill flicks and micro-adjustments—not scene cuts, HUD glitches, or static-frame noise.

![Flow Calibration](presentation/figs/qual_flow_calibration.png)
![Outlier Contact Sheet](presentation/figs/qual_outlier_contact_sheet.png)

---

## 8. Validation Gate, Provenance Governance & Nuisance Confound Audit (Week 6 Gate Steps 1–2)

### 8.1 Recorded Governance Decisions & Provenance Updates
- **Decision 1A (Manual `creator_channel`):** User populated `creator_channel` (`21/21` rows) in `data/cheat_clips/cheat_clip_provenance.csv` (backed up to `cheat_clip_provenance.backup_20261201_111955.csv` and left untouched).
- **Decision 3A (`flush` Source Grouping):** Derived table `data/derived/windows_clean_controls/cheat_source_groups_derived.csv` applies `source_group = creator_channel if filled else source_url else clip_id` with `group_basis`, uniting all 7 `flush` clips (`cheat_csgo_05`–`11`) under `Gaming Flavorz`. Total independent cheat groups: **`3` CS:GO** (`Gaming Flavorz`, `Varizio`, `cs2tracker`), **`1` CS2** (`SanjiVins0`), and **`8` Valorant** (`frozenwatermelon` x2, `duiorawcheese` x2, `VOIDWIN`, `SysInfo Software`, `afuwin`, `摄影师骥彬在京都`, `Díganme mi LIC 💎`, `Nurat`).
- **Decision 2C (Multi-Source Clean Controls & Exploratory Ingestion):** Created `data/clean_clips/clean_clip_provenance.csv` (`20` `clean_external` rows, `review_status = clean_candidate_unverified`, zero invented creators) and processed all `20` clips through the exact Week 5 cheat pipeline into `data/derived/windows_clean_controls/windows_{2s,4s}_exploratory_clean_external.parquet` (`253` 2s / `123` 4s windows; `1/20` clip `clean_ext_valorant_07` triggered `>10%` dup collapse at `14.10%`; unmerged and unscored). **Exploratory results are a pipeline check only and are NOT evidence of detection.**
- **Extended Provenance Validator (`scripts/validate_cheat_provenance.py`):** Accepts `clean_external` across dual schemas and enforces valid `creator_channel` (or explicit `unknown_*` token; rejecting empty strings, bare `unknown`, and generic platform names repeated as creator) plus `>= 2` independent `clean_same_source` groups per game before `gate_status` can become `MET`.

### 8.2 Nuisance Separability Diagnostic (Confound Size Only — Not Detection)
Using **only** container/encoding nuisance features (zero model training; zero `AUROC`/`FPR`/`accuracy`), single nuisance variables completely separate `20/20` candidate-clean vs cheat clips in both games. With only **`1` clean source group per game** (`csgo_overpass_snapyt` and `valorant_clean_single_recording`), **group-aware CV is impossible on the clean side**.

| Game (Groups: Clean vs Cheat) | Nuisance Feature | Clean Mean `[Min, Max]` | Cheat Mean `[Min, Max]` | Disjoint? | Cohen's `d` | Cliff's `delta` | Mann-Whitney `p` | Single-Cutpoint Split |
|---|---|---|---|---|---:|---:|---:|---|
| **CS:GO (`1` vs `3`)** | `fps` | `59.94` `[59.94, 59.94]` | `60.00` `[60.00, 60.00]` | **Yes** | `-inf` | **`-1.000`** | `0.000016` | **`20/20` (`59.97`)** |
| **CS:GO (`1` vs `3`)** | `bitrate_kbps` | `7,725.2` `[5,486.2, 9,322.4]` | `2,794.0` `[1,576.7, 5,865.2]` | No | `+3.103` | **`+0.960`** | `0.000330` | **`19/20` (`6,151.1`)** |
| **CS:GO (`1` vs `3`)** | `dup_frac_lt_0_5` | `0.0104` `[0.0000, 0.1042]` | `0.3337` `[0.0040, 0.6994]` | No | `-1.509` | **`-0.920`** | `0.000309` | **`19/20` (`0.0020`)** |
| **CS:GO (`1` vs `3`)** | `resolution_width_px` | `1,280.0` `[1280, 1280]` | `1,041.6` `[848, 1920]` | No | `+0.944` | `+0.600` | `0.009673` | `17/20` (`1,064 px`) |
| **CS:GO (`1` vs `3`)** | `static_noise_floor` | `0.000175` `[8e-6, 2.86e-4]` | `0.000132` `[0, 3.25e-4]` | No | `+0.381` | `+0.190` | `0.495968` | `13/20` (`1.9e-5`) |
| **Valorant (`1` vs `8`)** | `bitrate_kbps` | `9,622.5` `[7,302.8, 11,188.4]` | `5,190.6` `[3,124.1, 6,250.9]` | **Yes** | **`+3.705`** | **`+1.000`** | `0.000183` | **`20/20` (`6,776.9`)** |
| **Valorant (`1` vs `8`)** | `static_noise_floor` | `0.000121` `[5e-6, 2.62e-4]` | `0.000098` `[0, 2.64e-4]` | No | `+0.250` | `+0.160` | `0.570025` | `13/20` (`3e-6`) |
| **Valorant (`1` vs `8`)** | `dup_frac_lt_0_5` | `0.0523` `[0.0000, 0.1523]` | `0.0784` `[0.0000, 0.3246]` | No | `-0.321` | `-0.120` | `0.676204` | `13/20` (`0.1092`) |

![Nuisance Confounds](presentation/figs/fig06_nuisance_confounds.png)

### 8.3 Read-Only Label-Evidence Audit & Gate Status
- **`label_evidence` Missing:** `21 / 21` cheat clips have blank `label_evidence` in `cheat_clip_provenance.csv`.
- **Flagged `WEAK_EVIDENCE` (`3` clips):** `cheat_csgo_01` and `cheat_csgo_02` (generic `https://cs2tracker.gg/overwatch` landing page, platform repeated as `creator_channel`, no verdict permalink) and `cheat_csgo_04` (Reddit `r/VACsucks` accusation, empty `claimed_cheat_type`, quarantined CS2 HUD).
- **Current Gate Status:** **Condition (a): `NOT MET`** (`0` `clean_same_source` clips; only `1` unverified `clean_external` video/game) · **Condition (b): `NOT MET`** (`clean_clip_provenance.csv` is `0/20`; `cheat_csgo_01..02` repeat `cs2tracker` instead of `unknown_cs2tracker`).

---

## 9. Discrepancy Resolution Log, Limitations & Reproducibility

### 9.1 Discrepancy Log Summary
- **RESOLVED (Week 6 Closeout 2):** Valorant (`680/177/823`) & TeaPearce (`1,826/425/485`) Week 4 Table 7 draft count mismatch corrected; Autoencoder LOMO Fold 1 vs Plan A architecture/seed mismatch resolved (`1.83%` @1%); all stale 24-feature scores replaced with SHA-256-verified 20-feature outputs; `flush1–7` unified under `Gaming Flavorz`.
- **OPEN (Gate & Provenance):** Gate Conditions (a) & (b) remain `NOT MET`; `label_evidence`, `cheat_strength`, `menu_or_overlay_visible`, and `esp_visible` remain `0/21` in `cheat_clip_provenance.csv`; candidate `configs/week6_frozen.yaml` awaits final confirmation.

### 9.2 Key Documented Limitations
1. **Single-Player Valorant Clean Baseline:** Sunain clean Valorant data comes from a single player across 8 sessions; cross-player generalization requires multi-creator clean controls.
2. **Valorant Head Recall (`< 0.40`):** `valorant_1280` head recall (`37.8%`) limits target-head-only features, motivating kinematics-primary (`20`-feature) modeling with `head_source` tracking.
3. **Small Clip-Level Validation Sets:** Valorant (`13` val clips) and TeaPearce (`7` val clips) cannot calibrate continuous `5%` clip-level FPRs without additional sessions.
4. **Provisional Cheat Labels:** Unverified `label_evidence` and weak accusation clips (`cheat_csgo_01`, `02`, `04`) must be stratified in Part 4 reporting.

### 9.3 Automated Verification & Protected Artifact Integrity
- **Pytest Suite:** `169 passed in 15.32s` (`0` failed, `0` skipped) covering scaffold, probing, YOLOv8, Week 4 features/shortcut guards, Week 5 provenance/processing, Week 6 models/manifest SHA-256/cheat-path guards, and Week 6 Gate Steps 1–2.
- **Frozen Candidate Config:** `configs/week6_frozen.yaml` (SHA-256: `bc9f87e6bccafcd47cff72cf99849a9e0fbb226fdb2e4f2a3b0f29aa4d65dcf8`).

---

## 10. Overall Conclusions & Forward Roadmap (Today & Weeks 7–8)

### 10.1 Overall Conclusions
Nocturnum demonstrates through Weeks 1–6 that **non-invasive, video-only aiming telemetry reconstruction and clean-only one-class anomaly detection are both feasible and robust against high-skill human false positives**. Specifically, Isolation Forest on 20 scale-invariant optical-flow kinematics resolves the Pro-Player Paradox (`0.00%` expert FPR @1%) where manifold density models fail catastrophically (`32.1%–90.6%`), while rigorous confound auditing prevents invalid detection claims driven by video bitrate or framerate shortcuts.

### 10.2 Immediate Execution Plan (In Progress Today — Week 6 Part 4)
1. Confirm `configs/week6_frozen.yaml`, adopt the 18-feature de-collinearized Elliptic Envelope, and lock the `M = 5` clip decision rule.
2. Satisfy Gate Conditions (a) and (b): add `>= 3` independent bitrate-matched clean YouTube sources per game (`2,500–6,500` kbps, `60 fps`, `16:9`, plus same-creator pairs where available), update `cheat_csgo_01..02` to `unknown_cs2tracker`, and complete `label_evidence`.
3. Execute **Week 6 Part 4**: single-shot frozen evaluation of Isolation Forest and Elliptic Envelope on cheat vs multi-source clean controls (group-aware AUROC, clip recall @1%/5% FPR, weak-evidence stratified ablation) alongside supervised tabular baselines (Random Forest, XGBoost under `GroupKFold`).

### 10.3 Weeks 7–8 Roadmap (Sequence Modeling & Final Defense)
- **Week 7 (Deep Sequence Models & Transfer):** Train Bi-LSTM, GRU, 1D-TCN, and Temporal Transformers on raw 60 Hz angular trajectories (`T = 60–120` frames) to catch humanized linear aimlock paths and micro-corrections, plus zero-shot `CS:GO <-> Valorant` cross-game transfer.
- **Week 8 (Final Benchmark, Ablations & Capstone Defense):** Unified 3-family evaluation (One-Class vs Supervised Tabular vs Deep Sequence), feature & confound sensitivity ablations, final thesis PDF, and reproducible demo notebook.
