"""scripts/build_comprehensive_report.py
Generates the comprehensive Nocturnum Technical Project Report (Weeks 1-6 executed +
Week 6 Part 4 in progress today + Weeks 7-8 roadmap) in two formats:
  1. Markdown: reports/Nocturnum_Comprehensive_Technical_Report.md
  2. Typeset Academic PDF: reports/presentation/Nocturnum_Comprehensive_Technical_Report.pdf
     (rendered via headless Google Chrome with embedded 300-DPI figures and crisp tables).
"""

from __future__ import annotations

import pathlib
import subprocess

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MD_PATH = _REPO_ROOT / "reports" / "Nocturnum_Comprehensive_Technical_Report.md"
PRES_DIR = _REPO_ROOT / "reports" / "presentation"
HTML_PATH = PRES_DIR / "nocturnum_comprehensive_report.html"
PDF_PATH = PRES_DIR / "Nocturnum_Comprehensive_Technical_Report.pdf"

CHROME_EXE = pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_EXE = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def build_markdown() -> str:
    return """# Nocturnum: Video-Only Aimbot Anomaly Detection via Calibrated Optical-Flow Kinematics and Unsupervised One-Class Learning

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
"""


def build_report_html() -> str:
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Nocturnum — Comprehensive Technical Report</title>
<style>
  @page {
    size: A4 portrait;
    margin: 18mm 16mm 18mm 16mm;
    @top-left {
      content: "NOCTURNUM · Comprehensive Technical Project Report";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      color: #64748B;
    }
    @top-right {
      content: "Weeks 1–6 Executed · W6 Part 4 & W7–8 Roadmap";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      color: #64748B;
    }
    @bottom-left {
      content: "Video-Only Aimbot Anomaly Detection · Student ML Research";
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 8pt;
      color: #64748B;
    }
    @bottom-right {
      content: "Page " counter(page) " of " counter(pages);
      font-family: "Consolas", monospace;
      font-size: 8pt;
      color: #475569;
    }
  }
  @page :first {
    margin: 0;
    @top-left { content: none; }
    @top-right { content: none; }
    @bottom-left { content: none; }
    @bottom-right { content: none; }
  }
  * { box-sizing: border-box; }
  body {
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Inter", Arial, sans-serif;
    font-size: 9.6pt;
    line-height: 1.52;
    color: #1E293B;
    margin: 0;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }

  /* Cover Page */
  .cover {
    width: 210mm;
    height: 297mm;
    background: #0B1120;
    background-image: radial-gradient(rgba(148, 163, 184, 0.14) 1px, transparent 1px);
    background-size: 22px 22px;
    color: #F8FAFC;
    padding: 26mm 22mm 22mm 22mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    page-break-after: always;
    break-after: page;
    position: relative;
    overflow: hidden;
  }
  .cov-accent {
    position: absolute; top: 0; left: 0; right: 0; height: 6px;
    background: linear-gradient(90deg, #4F46E5, #0D9488, #D97706);
  }
  .cov-pills { display: flex; gap: 8px; flex-wrap: wrap; }
  .cpill {
    font-size: 8pt; font-weight: 700; letter-spacing: 1px;
    padding: 4px 10px; border-radius: 999px; border: 1px solid;
  }
  .cp-ind { background: rgba(79,70,229,0.22); color: #A5B4FC; border-color: rgba(129,140,248,0.4); }
  .cp-tl { background: rgba(13,148,136,0.22); color: #5EEAD4; border-color: rgba(45,212,191,0.4); }
  .cp-amb { background: rgba(217,119,6,0.22); color: #FCD34D; border-color: rgba(251,191,36,0.4); }

  .cov-mid { margin-top: 10mm; }
  .cov-kicker { font-size: 9pt; font-weight: 700; letter-spacing: 2.2px; color: #818CF8; margin-bottom: 8px; }
  .cov-title { font-size: 40pt; font-weight: 800; letter-spacing: -1px; color: #FFFFFF; line-height: 1.05; margin: 0 0 12px 0; }
  .cov-rule { width: 70px; height: 4px; background: linear-gradient(90deg, #6366F1, #14B8A6); border-radius: 2px; margin-bottom: 16px; }
  .cov-sub { font-size: 14pt; color: #CBD5E1; line-height: 1.45; margin: 0 0 22px 0; }
  .cov-abstract {
    background: rgba(30, 41, 59, 0.72);
    border: 1px solid rgba(148,163,184,0.22);
    border-left: 4px solid #6366F1;
    border-radius: 8px;
    padding: 14px 16px;
    font-size: 9.5pt;
    color: #E2E8F0;
    line-height: 1.55;
  }
  .cov-kpis {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;
    margin-top: 18px;
  }
  .ck {
    background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(148,163,184,0.2);
    border-radius: 8px; padding: 10px 12px;
  }
  .ck strong { display: block; font-family: "Consolas", monospace; font-size: 15pt; color: #FFFFFF; }
  .ck strong.tl { color: #2DD4BF; }
  .ck span { display: block; font-size: 7.6pt; color: #94A3B8; margin-top: 2px; }

  .cov-foot {
    border-top: 1px solid rgba(148,163,184,0.22);
    padding-top: 12px;
    display: grid; grid-template-columns: 1fr 1fr; gap: 8px;
    font-size: 8.5pt; color: #94A3B8;
  }
  .cov-foot strong { color: #F8FAFC; }

  /* Body Typography */
  h1 {
    font-size: 15pt; font-weight: 800; color: #0F172A;
    border-bottom: 2px solid #4F46E5; padding-bottom: 4px;
    margin: 18px 0 10px 0; page-break-after: avoid; break-after: avoid;
  }
  h2 {
    font-size: 11.5pt; font-weight: 700; color: #1E293B;
    margin: 13px 0 6px 0; page-break-after: avoid; break-after: avoid;
  }
  p { margin: 0 0 8px 0; text-align: justify; }
  ul, ol { margin: 4px 0 9px 0; padding-left: 18px; }
  li { margin-bottom: 4px; }
  code {
    font-family: "Consolas", monospace; font-size: 8.4pt;
    background: #F1F5F9; padding: 1px 4px; border-radius: 3px; color: #0F172A;
  }

  /* Callouts */
  .callout {
    border-radius: 7px; padding: 10px 13px; margin: 10px 0 12px 0;
    font-size: 9.1pt; line-height: 1.48; break-inside: avoid;
  }
  .c-ind { background: #EEF2FF; border: 1px solid #C7D2FE; border-left: 4px solid #4F46E5; }
  .c-amb { background: #FFFBEB; border: 1px solid #FDE68A; border-left: 4px solid #D97706; }
  .c-rose { background: #FFF1F2; border: 1px solid #FECDD3; border-left: 4px solid #E11D48; }
  .c-teal { background: #F0FDFA; border: 1px solid #99F6E4; border-left: 4px solid #0D9488; }

  /* Tables */
  table {
    width: 100%; border-collapse: collapse; margin: 8px 0 12px 0;
    font-size: 8.1pt; break-inside: avoid;
  }
  th {
    background: #0F172A; color: #F8FAFC; font-weight: 700;
    text-align: left; padding: 5.5px 7px; border: 1px solid #0F172A;
  }
  td {
    padding: 5px 7px; border: 1px solid #E2E8F0; vertical-align: top;
  }
  tr:nth-child(even) td { background: #F8FAFC; }
  .num { font-family: "Consolas", monospace; text-align: right; white-space: nowrap; }
  .hi { background: #EEF2FF !important; color: #3730A3; font-weight: 700; }
  .bad { color: #BE123C; font-weight: 700; }
  .good { color: #0F766E; font-weight: 700; }

  /* Figures */
  figure {
    margin: 10px 0 13px 0; padding: 8px; background: #FFFFFF;
    border: 1px solid #E2E8F0; border-radius: 8px; text-align: center;
    break-inside: avoid;
  }
  figure img { max-width: 100%; max-height: 78mm; object-fit: contain; display: block; margin: 0 auto; }
  figcaption { font-size: 8.2pt; color: #475569; margin-top: 6px; text-align: left; line-height: 1.4; }
  .fig-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 10px 0 12px 0; break-inside: avoid; }
  .fig-row figure { margin: 0; }
  .fig-row figure img { max-height: 62mm; }

  /* TOC */
  .toc-box {
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px;
    padding: 12px 16px; margin-bottom: 14px;
  }
  .toc-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px 18px; font-size: 8.8pt; }
  .toc-item { color: #334155; }
  .toc-item strong { color: #4F46E5; font-family: "Consolas", monospace; margin-right: 5px; }

  .pb { page-break-before: always; break-before: page; }
</style>
</head>
<body>

<!-- COVER PAGE -->
<section class="cover">
  <div class="cov-accent"></div>
  <div class="cov-pills">
    <span class="cpill cp-ind">TECHNICAL RESEARCH REPORT</span>
    <span class="cpill cp-tl">WEEKS 1–6 EXECUTED</span>
    <span class="cpill cp-amb">WEEK 6 PART 4 IN PROGRESS TODAY</span>
  </div>

  <div class="cov-mid">
    <div class="cov-kicker">NON-INVASIVE GAMEPLAY TELEMETRY &amp; ANOMALY DETECTION</div>
    <h1 class="cov-title" style="border:none;color:#FFF;margin:0 0 12px 0;padding:0;">NOCTURNUM</h1>
    <div class="cov-rule"></div>
    <p class="cov-sub">
      Video-Only Aimbot Anomaly Detection via Calibrated Optical-Flow Kinematics<br/>
      and Unsupervised One-Class Learning Across CS:GO and Valorant
    </p>
    <div class="cov-abstract">
      <strong>Abstract.</strong> Kernel-level anti-cheat systems require invasive ring-0 privileges, cannot audit replay VODs post-hoc, and remain blind to external DMA or computer-vision hardware aimbots. <strong>Nocturnum</strong> reconstructs angular camera velocity and target-relative aiming telemetry directly from gameplay video without client hooks. Across 539 clean files (834,738 frames; 12,042 leakage-free 2.0s windows), we calibrate large-displacement Farnebäck optical flow (&gt;99.8% accuracy at 60+ px), train domain-specific YOLOv8 detectors, purge 7 domain-shortcut features, and benchmark 4 unsupervised one-class model families. Our primary 20-feature <strong>Isolation Forest</strong> resolves the high-skill "Pro-Player Paradox," achieving <strong>0.00% FPR @1%</strong> (3.64% @5%) on the held-out <code>csgo_expert</code> aim benchmark and <strong>1.21%</strong> mean CS:GO LOMO FPR, while One-Class SVM (32.1%) and Autoencoder (90.6%) collapse under continuous expert tracking shift (<em>d</em> = −4.84). Finally, we enforce a strict pre-evaluation Validation Gate showing that single-video external clean controls exhibit 20/20 disjoint bitrate/FPS confounds (|Cliff's δ| = 1.00), establishing the exact multi-source protocol required to unlock Week 6 Part 4 today.
    </div>
    <div class="cov-kpis">
      <div class="ck"><strong>834,738</strong><span>Clean Frames (539 Files)</span></div>
      <div class="ck"><strong>12,042</strong><span>Clean 2s Windows (0 Leaks)</span></div>
      <div class="ck"><strong class="tl">0.00%</strong><span>CS:GO Expert IF FPR @1%</span></div>
      <div class="ck"><strong class="tl">169/169</strong><span>Automated Pytest Passing</span></div>
    </div>
  </div>

  <div class="cov-foot">
    <div><strong>Project Date:</strong> 2026-12-01</div>
    <div><strong>Validation Gate:</strong> NOT MET (Zero Premature Cheat Scoring)</div>
    <div><strong>Primary Model:</strong> 20-Feature Isolation Forest (Post-Hoc)</div>
    <div><strong>Hardware:</strong> NVIDIA RTX 3050 6GB · PyTorch 2.14.1+cu126</div>
  </div>
</section>

<!-- TABLE OF CONTENTS + SECTION 1 -->
<div class="toc-box">
  <div style="font-weight:800;font-size:10pt;color:#0F172A;margin-bottom:7px;">Table of Contents</div>
  <div class="toc-grid">
    <div class="toc-item"><strong>01</strong> Motivation, Hypothesis &amp; Executive Findings</div>
    <div class="toc-item"><strong>06</strong> Week 6 Clean One-Class Benchmark &amp; LOMO</div>
    <div class="toc-item"><strong>02</strong> Multi-Domain Corpus &amp; Leakage-Free Splits</div>
    <div class="toc-item"><strong>07</strong> Pro-Player Paradox &amp; Qualitative Audits</div>
    <div class="toc-item"><strong>03</strong> CV Pipeline: YOLOv8 &amp; Optical-Flow Calibration</div>
    <div class="toc-item"><strong>08</strong> Validation Gate &amp; Nuisance Confound Audit</div>
    <div class="toc-item"><strong>04</strong> Canonical 29-Feature Space &amp; Conditioning</div>
    <div class="toc-item"><strong>09</strong> Discrepancies, Limitations &amp; Reproducibility</div>
    <div class="toc-item"><strong>05</strong> Provisional Cheat Corpus &amp; Telecine Handling</div>
    <div class="toc-item"><strong>10</strong> Overall Conclusions &amp; Roadmap (Today + W7–8)</div>
  </div>
</div>

<h1>1. Motivation, Core Hypothesis &amp; Executive Findings</h1>
<p>
  Competitive FPS anti-cheat deployment faces an escalating trade-off between detection power and invasiveness.
  Ring-0 kernel drivers (Riot Vanguard, FACEIT AC) inspect system memory and hardware interrupts, yet remain
  structurally unable to audit post-hoc tournament VODs or detect external DMA/computer-vision hardware aimbots
  that synthesize mouse movements off-host. <strong>Nocturnum</strong> tests whether biomechanical aiming
  invariants—ballistic flick acceleration, deceleration profiles, directional reversal cadence, and
  target-relative kinematics—can be reconstructed purely from gameplay video pixels and modeled using
  <strong>clean-only unsupervised one-class anomaly detection</strong>.
</p>
<div class="callout c-ind">
  <strong>Core Scientific Design Principles:</strong> (1) <em>Zero client hooks</em>—standard <code>.mp4</code>/<code>.mkv</code>/HDF5 inputs only;
  (2) <em>Clean-only training</em>—one-class models learn normal human play without overfitting to known cheat signatures;
  (3) <em>Anti-shortcut discipline</em>—7 domain-identifying shortcut columns (FPS, resolution, scale factor, flow estimator,
  teammate ambiguity) are purged by automated unit tests; (4) <em>Confound-first gating</em>—cheat windows remain strictly
  unscored until multi-source, bitrate-matched clean controls satisfy Gate Conditions (a) and (b).
</div>

<h1>2. Multi-Domain Corpus, Telemetry Audits &amp; Leakage-Free Splits (Weeks 1–2 &amp; 4)</h1>
<p>
  Across Weeks 1–4, all 539 clean gameplay files (<code>834,738</code> frames) were probed, audited for telemetry integrity,
  extracted with zero failures, and partitioned into leakage-free grouped splits. TeaPearce (<code>280×150</code>, <code>16 fps</code>)
  was formally separated as an independent 2D gameplay domain and never pooled with 3D CS:GO or Valorant play.
</p>
<ul>
  <li><strong>Valorant Raw Mouse Telemetry Audit (FAIL):</strong> Auditing 20 Valorant combat clips uncovered <code>49.14%</code> non-physical <code>±0.6</code> cursor re-centering spikes (<code>70.63%</code> reversing sign on the next frame; non-spike correlation <code>r = -0.0023</code>). All continuous kinematics are therefore extracted strictly from optical flow.</li>
  <li><strong>CS:GO Demo Tick Alignment Audit (UNCERTAIN):</strong> 50-permutation lag tests across 20 exact-stem CS:GO clips yielded <code>0/20</code> significant alignments; offsets are locked at <code>0</code> (<code>UNVERIFIED</code>) with no event-locked firing features.</li>
  <li><strong>Spectator Cut-Cluster Rule:</strong> Any cluster of <code>&ge;5</code> scene cuts within <code>10.0s</code> extends <code>spectator_segment = True</code> to clip end, safely removing <code>121</code> clean CS:GO clips (<code>5,294.9s</code> / <code>88.25 min</code>, <code>169,436</code> frames) and montage cheat clip <code>cheat_valorant_07</code> (<code>0</code> windows retained).</li>
</ul>

<table>
  <thead>
    <tr><th>Domain / Dataset</th><th>Grouping Unit</th><th class="num">Train (2s)</th><th class="num">Val (2s)</th><th class="num">Test / Eval (2s)</th><th class="num">Total 2s</th><th class="num">Total 4s</th><th>Role</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>CS:GO Competitive</strong> (355 clips)</td><td>Match (21 Steam IDs)</td><td class="num">3,682</td><td class="num">2,577</td><td class="num">1,037</td><td class="num">7,296</td><td class="num">3,522</td><td>Clean Baseline + 3 LOMO</td></tr>
    <tr><td><strong>TeaPearce</strong> (45 HDF5 files)</td><td>File (45 files)</td><td class="num">1,826</td><td class="num">425</td><td class="num">485</td><td class="num">2,736</td><td class="num">1,303</td><td>Separate 2D Domain</td></tr>
    <tr><td><strong>Valorant Sunain</strong> (126 clips)</td><td>Session (8 sessions)</td><td class="num">680</td><td class="num">177</td><td class="num">823</td><td class="num">1,680</td><td class="num">773</td><td>Clean Baseline</td></tr>
    <tr><td><strong>CS:GO Expert</strong> (13 clips)</td><td>Eval-Only</td><td class="num">—</td><td class="num">—</td><td class="num">330</td><td class="num">330</td><td class="num">176</td><td>High-Skill FPR Benchmark</td></tr>
    <tr><td><strong>Clean Subtotal</strong></td><td><code>windows_2s.parquet</code></td><td class="num"><strong>6,188</strong></td><td class="num"><strong>3,179</strong></td><td class="num"><strong>2,675</strong></td><td class="num"><strong>12,042</strong></td><td class="num"><strong>5,774</strong></td><td><strong>Frozen &amp; Untouched</strong></td></tr>
    <tr><td><strong>Provisional Cheat</strong> (excl. CS2)</td><td>Creator (3 CS:GO / 8 Val)</td><td class="num">—</td><td class="num">—</td><td class="num">275</td><td class="num">275</td><td class="num">167</td><td>Unscored (Gate Closed)</td></tr>
    <tr><td><strong>CS2 Exploratory</strong> (<code>cheat_csgo_04</code>)</td><td>Quarantined</td><td class="num">—</td><td class="num">—</td><td class="num">9</td><td class="num">9</td><td class="num">4</td><td>Excluded from CS:GO</td></tr>
    <tr><td><strong>Exploratory Clean</strong> (<code>clean_external</code>)</td><td>1 Video / Game</td><td class="num">—</td><td class="num">—</td><td class="num">253</td><td class="num">253</td><td class="num">123</td><td>Pipeline Check Only</td></tr>
  </tbody>
</table>

<figure>
  <img src="figs/fig01_corpus_splits.png" alt="Corpus Splits" />
  <figcaption><strong>Figure 1.</strong> Audited 2.0-second window corpus across all clean domains, held-out expert benchmark, unscored provisional cheat clips, and unmerged exploratory clean controls.</figcaption>
</figure>

<h1 class="pb">3. Computer Vision Pipeline: YOLOv8 Detectors &amp; Optical-Flow Calibration</h1>
<h2>3.1 Champion YOLOv8 Detectors &amp; Head Fallback</h2>
<p>
  Game-specific YOLOv8 nano detectors were fine-tuned on an NVIDIA RTX 3050 6GB GPU (<code>seed=42</code>, AMP enabled,
  dHash <code>&le;2</code> cross-split deduplication enforced). CS:GO <code>best.pt</code> (640px, 50 epochs, 5m 13s, 989 MB VRAM)
  achieved <strong>92.2%</strong> overall mAP@0.5 on 53 held-out test images (<code>Target</code> 98.2%, <code>Head</code> 86.3%,
  val head-center localization error <strong>1.62 px</strong>). Valorant <code>valorant_1280/best.pt</code> (1280px, 42 epochs,
  21m 03s, 1,881 MB VRAM) raised <code>enemy</code> mAP@0.5 to <strong>77.4%</strong> and <code>enemyhead</code> to 50.0%
  (recall <strong>37.8%</strong>, formally documented as unreliable &lt;40%). When a head box is missed, an audited top-20%
  fallback (<code>&alpha;=0.10</code>) estimates head center with mean error <code>4.11 px</code> (CS:GO test) and <code>4.45 px</code>
  (Valorant D3b combat set, 40 <code>MOUSE_L</code> frames), tracked via <code>head_source</code>.
</p>

<h2>3.2 Large-Displacement Farnebäck Calibration &amp; ROI Geometry</h2>
<p>
  Synthetic known-shift tests (<code>1..60 px</code>) exposed severe saturation in baseline Farnebäck flow at <code>&ge;40 px</code>,
  which breaks on <code>200–300°/s</code> CS:GO flicks at 32 fps (<code>43.8–66.0 px</code>). Tuning pyramid depth and window size
  (<code>levels=5, winsize=25, poly_n=7, poly_sigma=1.5</code> for CS:GO; <code>winsize=31</code> for Valorant) achieved
  <strong>&gt;99.8%</strong> accuracy up to <code>60+ px</code>. Against TeaPearce mouse codebooks (<code>f_x=140, f_y=100</code>, lag −1),
  linear small-count response agreed within <strong>9.3%</strong> (<code>0.0318°</code> vs <code>0.0350°/count</code>). Sobel gradient
  texture masking (<code>&nabla; &gt; 5.0</code>) inside HUD-free central ROIs suppresses sky/wall noise.
</p>

<figure>
  <img src="figs/fig02_yolo_and_flow.png" alt="YOLOv8 and Conditioning" />
  <figcaption><strong>Figure 2.</strong> (A) Held-out YOLOv8 test mAP@0.5 for CS:GO (640px) and Valorant (1280px). (B) Elliptic Envelope FastMCD covariance condition number before (20-feat) and after (18-feat) dropping 2 collinear speed/magnitude pairs (&gt;4-OOM improvement).</figcaption>
</figure>

<h1>4. Canonical 29-Feature Space &amp; Anti-Shortcut Discipline</h1>
<p>
  Twenty-nine Tier-1 features are defined in <code>src/nocturnum/features.py</code>, while <strong>7 domain-shortcut columns</strong>
  (<code>fps</code>, <code>resolution</code>, <code>scale_factor</code>, <code>flow_estimator</code>, <code>teammate_ambiguity</code>,
  <code>game</code>, <code>domain</code>) are strictly forbidden from model inputs (verified by <code>tests/test_week6_models.py</code>):
</p>
<ul>
  <li><strong>Primary 20-Feature Set (<code>without_zscores</code>, Post-Hoc):</strong> 11 dimensionless kinematic ratios/rates (<code>clip_log_jerk_over_vel_{mean,std}</code>, <code>clip_acc_{mean,std,p95}</code>, <code>clip_jerk_{mean,std,p95}</code>, <code>clip_peak_over_med_{mean,p95}</code>, <code>clip_max_over_med</code>) + 9 normalized flow/angular velocity statistics (<code>norm_med_{dx,dy}_mean</code>, <code>norm_mag_{mean,std,p95}</code>, <code>nominal_ang_speed_{mean,median,p95}</code>, <code>reversal_rate_per_sec</code>).</li>
  <li><strong>Ablations:</strong> 24-feature (<code>+4</code> within-clip z-scores) and 29-feature (<code>+5</code> missingness-aware target dynamics).</li>
  <li><strong>De-Collinearized 18-Feature Elliptic Envelope:</strong> Removing redundant <code>norm_mag_mean</code> and <code>norm_mag_p95</code> (<code>r &gt; 0.99999</code> with angular speed) cuts FastMCD condition number from <code>9.32×10^7</code> to <code>1,532.7</code> with virtually identical CS:GO LOMO FPR (<code>1.08%</code> vs <code>1.05%</code>).</li>
</ul>

<h1>5. Provisional Cheat-Clip Corpus &amp; Pre-Processing Audits (Week 5)</h1>
<p>
  Twenty-one cheat clips (<code>11</code> CS:GO, <code>10</code> Valorant; <code>57,478</code> raw frames) were ingested read-only
  and processed into separate provisional window files (<code>windows_2s_cheat.parquet</code>: <code>275</code> rows;
  <code>windows_4s_cheat.parquet</code>: <code>167</code> rows; <code>cs2_exploratory/</code>: <code>9</code> 2s / <code>4</code> 4s rows):
</p>
<ul>
  <li><strong>30-in-60 Telecine &amp; Duplicate Collapse:</strong> MP4 <code>stts</code>/<code>mdhd</code> audits confirmed CFR containers, while frame-diff checks found <code>48.7%–60.3%</code> duplicate frames in 5 CS:GO <code>flush</code> clips and <code>10.4%–24.7%</code> in 3 Valorant clips. All 8 clips (<code>&gt;10%</code> duplicates) were collapsed to unique frames with true elapsed <code>dt = &Delta;frame / fps</code>.</li>
  <li><strong>Domain-Specific ROIs (Option B) &amp; Canonical Widths:</strong> Clips are resized via <code>cv2.INTER_AREA</code> to <code>800 px</code> (CS:GO) / <code>960 px</code> (Valorant). Clean 4:3 CS:GO keeps <code>(0.20, 0.75, 0.20, 0.80)</code>; 16:9 cheat CS:GO uses Option A <code>(0.20, 0.70, 0.22, 0.78)</code> after Option A sensitivity testing flagged a <code>5.67%</code> velocity ratio discrepancy on <code>expert_1654766145</code>.</li>
  <li><strong>Overlay Gating &amp; 35-Window Cap:</strong> Eight clips with visible ESP (<code>5</code> Val) or menus (<code>4</code> Val, <code>1</code> CS:GO) were gated to kinematics-only (<code>target_* = NaN</code>). Long clips were capped at <code>35</code> evenly sampled windows (<code>seed=42</code>).</li>
</ul>

<h1 class="pb">6. Week 6 Unsupervised One-Class Benchmark &amp; LOMO (Parts 0–3)</h1>
<p>
  Four one-class families (Isolation Forest, Elliptic Envelope, One-Class SVM, PyTorch MLP Feature Autoencoder) were trained strictly per domain on clean train windows (<code>seed=42</code>), with thresholds calibrated exclusively on clean validation and evaluated <strong>once</strong> on held-out test splits. All 44 saved models were SHA-256 audited in <code>models_manifest.json</code> to eliminate stale 24-feature leakage.
</p>

<table>
  <thead>
    <tr><th>Domain</th><th>Model (20-Feat Primary)</th><th class="num">Val τ @1%</th><th class="num">Test FPR @1% [95% CI]</th><th class="num">Test FPR @5% [95% CI]</th><th class="num">Clip FPR [95% CI]</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>CS:GO Comp.</strong></td><td><strong>Isolation Forest (Primary)</strong></td><td class="num">0.6301</td><td class="num hi">2.12% [1.33, 3.19]</td><td class="num">8.39% [6.77, 10.25]</td><td class="num">13.04% [4.94, 26.26]</td></tr>
    <tr><td><strong>CS:GO Comp.</strong></td><td><strong>Elliptic Envelope (2nd Base)</strong></td><td class="num">22470.98</td><td class="num">2.03% [1.26, 3.08]</td><td class="num">8.10% [6.51, 9.94]</td><td class="num">15.22% [6.34, 28.87]</td></tr>
    <tr><td><strong>CS:GO Comp.</strong></td><td>One-Class SVM (Diag.)</td><td class="num">3.0464</td><td class="num bad">4.34% [3.18, 5.76]</td><td class="num">7.91% [6.34, 9.73]</td><td class="num">8.70% [2.42, 20.79]</td></tr>
    <tr><td><strong>CS:GO Comp.</strong></td><td>Feature Autoencoder (Diag.)</td><td class="num">0.1116</td><td class="num">1.83% [1.11, 2.85]</td><td class="num">8.10% [6.51, 9.94]</td><td class="num">8.70% [2.42, 20.79]</td></tr>
    <tr><td><strong>Valorant</strong></td><td><strong>Isolation Forest (Primary)</strong></td><td class="num">0.6332</td><td class="num hi">1.34% [0.67, 2.38]</td><td class="num">3.52% [2.37, 5.01]</td><td class="num">1.96% [0.05, 10.45]</td></tr>
    <tr><td><strong>Valorant</strong></td><td><strong>Elliptic Envelope (2nd Base)</strong></td><td class="num">691.20</td><td class="num">2.31% [1.40, 3.58]</td><td class="num">11.42% [9.33, 13.78]</td><td class="num">13.73% [5.70, 26.26]</td></tr>
    <tr><td><strong>Valorant</strong></td><td>One-Class SVM (Diag.)</td><td class="num">1.2000</td><td class="num">0.73% [0.27, 1.58]</td><td class="num">6.80% [5.18, 8.74]</td><td class="num">3.92% [0.48, 13.46]</td></tr>
    <tr><td><strong>Valorant</strong></td><td>Feature Autoencoder (Diag.)</td><td class="num">0.3174</td><td class="num">0.85% [0.34, 1.74]</td><td class="num">4.86% [3.49, 6.55]</td><td class="num">5.88% [1.23, 16.24]</td></tr>
    <tr><td><strong>TeaPearce</strong></td><td><strong>Isolation Forest (Primary)</strong></td><td class="num">0.5520</td><td class="num hi">1.44% [0.58, 2.95]</td><td class="num">5.15% [3.37, 7.50]</td><td class="num">25.00% [3.19, 65.09]</td></tr>
    <tr><td><strong>TeaPearce</strong></td><td><strong>Elliptic Envelope (2nd Base)</strong></td><td class="num">558.30</td><td class="num">1.24% [0.46, 2.67]</td><td class="num">4.54% [2.86, 6.78]</td><td class="num">0.00% [0.00, 36.94]</td></tr>
    <tr><td><strong>TeaPearce</strong></td><td>One-Class SVM (Diag.)</td><td class="num">1.4366</td><td class="num">1.65% [0.71, 3.22]</td><td class="num">5.57% [3.70, 7.99]</td><td class="num">12.50% [0.32, 52.65]</td></tr>
    <tr><td><strong>TeaPearce</strong></td><td>Feature Autoencoder (Diag.)</td><td class="num">0.1156</td><td class="num">1.03% [0.34, 2.39]</td><td class="num">5.36% [3.54, 7.76]</td><td class="num">0.00% [0.00, 36.94]</td></tr>
  </tbody>
</table>

<figure>
  <img src="figs/fig03_week6_clean_fpr.png" alt="Clean Test FPR" />
  <figcaption><strong>Figure 3.</strong> Primary 20-feature clean test false-positive rates at the validation-calibrated 1% nominal threshold with exact Clopper-Pearson 95% confidence intervals across all three domains.</figcaption>
</figure>

<h2>6.1 Cross-Match LOMO Generalization &amp; Clip-Level Decision Rules</h2>
<p>
  Across CS:GO 3-fold LOMO (M1: 3,682 win; M2: 2,577 win; M3: 1,037 win), <strong>Isolation Forest</strong> averages
  <strong>1.21% FPR @1%</strong> (0.38%–2.12%) and <strong>Elliptic Envelope</strong> averages <strong>1.05%</strong> (1.08% with 18-feat de-collinearization).
  Fixing the 32–16 Autoencoder bottleneck across 3 seeds (42, 101, 2024) eliminated earlier Fold 1 divergence (4.92% → 1.83%),
  yielding stable mean LOMO FPR of <code>0.90%–1.55%</code> (mean 1.18%). At the clip level, naive <code>Top-1 @5%</code> inflates
  CS:GO test clip FPR to <code>63.04%</code> (29/46); tuning a minimum-count rule (<strong><code>M = 5</code> windows @5%</strong>) stabilizes
  test clip FPR to <strong>10.87%</strong> (5/46) and achieves <strong>0.00%</strong> (0/13) on <code>csgo_expert</code>.
</p>

<figure>
  <img src="figs/fig04_lomo_stability.png" alt="LOMO and Clip Rules" />
  <figcaption><strong>Figure 4.</strong> (A) CS:GO 3-fold LOMO FPR @1% across models and 3 Autoencoder seeds. (B) Clip-level FPR stabilization from naive Top-1 (63.0%) down to the M=5 count rule (10.9% test, 0.0% expert).</figcaption>
</figure>

<h1 class="pb">7. Diagnostic Deep-Dives: The Pro-Player Paradox &amp; Qualitative Audits</h1>
<p>
  Evaluating frozen CS:GO competitive models on the 330-window held-out <code>csgo_expert</code> benchmark revealed the
  central methodological insight of Week 6: <strong>Isolation Forest (0.00% @1%, 3.64% @5%)</strong> and
  <strong>Elliptic Envelope (0.00% @1%, 0.61% @5%)</strong> resist high-skill tracking shift, whereas
  <strong>One-Class SVM (32.12% @1%, 50.00% @5%)</strong> and <strong>Autoencoder (90.61% @1%, 97.27% @5%)</strong> collapse.
</p>
<div class="callout c-teal">
  <strong>Root-Cause Verification:</strong> Both <code>csgo_expert</code> and <code>csgo_competitive</code> share identical <code>800×600</code>
  resolution, constant <code>32.0 fps</code> (<code>dt std = 0.0 ms</code>), and comparable static-frame flow (<code>2.896</code> vs <code>3.239</code>),
  ruling out pipeline/codec artifacts. Continuous mechanical aim-map tracking shifts <code>clip_log_jerk_over_vel_mean</code>
  (<strong>Cohen's d = −4.84</strong>) and <code>clip_acc_mean</code> (<strong>d = +1.62</strong>; AE #1 MSE = <code>1.835</code>), pushing expert windows
  off tight SVM/AE manifolds while remaining within Isolation Forest's orthogonal marginal bounds (acceleration perturbation <code>&Delta; = 0.00056</code>).
</div>

<figure>
  <img src="figs/fig05_expert_source_shift.png" alt="Expert Source Shift" />
  <figcaption><strong>Figure 5.</strong> (A) CS:GO Expert FPR @1% and @5% demonstrating manifold collapse in SVM/AE vs 0.0% @1% in IF/EE. (B) Feature perturbation drivers explaining why IF ignores continuous acceleration shift.</figcaption>
</figure>

<div class="fig-row">
  <figure>
    <img src="figs/qual_flow_calibration.png" alt="Flow Calibration" />
    <figcaption><strong>Figure 6A.</strong> Tuned Farnebäck optical flow vs TeaPearce discrete mouse counts (linear tracking within 9.3% up to ~100 counts).</figcaption>
  </figure>
  <figure>
    <img src="figs/qual_outlier_contact_sheet.png" alt="Outlier Contact Sheet" />
    <figcaption><strong>Figure 6B.</strong> Clean-test IF outlier contact sheet (#2 score 0.6993 vs 0.6301 cutoff) confirming legitimate rapid flicks, not pipeline bugs.</figcaption>
  </figure>
</div>

<h1 class="pb">8. Validation Gate, Provenance Governance &amp; Nuisance Confound Audit</h1>
<p>
  In Week 6 Gate Steps 1–2, three governance decisions were formally recorded: manual <code>creator_channel</code> curation (Decision 1A),
  unifying all 7 CS:GO <code>flush</code> clips under one <code>source_group</code> (<code>Gaming Flavorz</code>, Decision 3A), and requiring
  multiple independent clean sources per game for real Part 4 evaluation while restricting existing <code>data/clean_clips/</code> to an
  exploratory pipeline check (Decision 2C). All 20 candidate clean clips were registered in <code>data/clean_clips/clean_clip_provenance.csv</code>
  (<code>clean_external</code>) and processed via the exact Week 5 pipeline into <code>data/derived/windows_clean_controls/</code>
  (<code>253</code> 2s / <code>123</code> 4s exploratory windows; unmerged, unscored).
</p>
<div class="callout c-rose">
  <strong>Gate Status: NOT MET (Conditions a &amp; b).</strong> Exploratory ingestion is a pipeline check only and is <strong>NOT evidence of detection</strong>.
  Condition (a) is <code>NOT MET</code> because <code>0</code> <code>clean_same_source</code> clips exist and <code>data/clean_clips/</code> holds only
  <strong>1 unverified video per game</strong> (making clean-side group-aware CV mathematically impossible). Condition (b) is <code>NOT MET</code> because
  <code>clean_clip_provenance.csv</code> is <code>0/20</code> on <code>creator_channel</code> and <code>cheat_csgo_01..02</code> repeat platform name
  <code>cs2tracker</code> rather than an individual creator or explicit <code>unknown_cs2tracker</code> token.
</div>

<table>
  <thead>
    <tr><th>Game (Groups)</th><th>Nuisance Feature</th><th>Clean Mean [Min, Max]</th><th>Cheat Mean [Min, Max]</th><th>Disjoint?</th><th class="num">Cohen's d</th><th class="num">Cliff's δ</th><th class="num">Split</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>CS:GO (1 vs 3)</strong></td><td><code>fps</code></td><td>59.94 [59.94, 59.94]</td><td>60.00 [60.00, 60.00]</td><td class="bad">Yes</td><td class="num">−∞</td><td class="num bad">−1.000</td><td class="num bad">20/20</td></tr>
    <tr><td><strong>CS:GO (1 vs 3)</strong></td><td><code>bitrate_kbps</code></td><td>7,725 [5,486, 9,322]</td><td>2,794 [1,577, 5,865]</td><td>No</td><td class="num">+3.103</td><td class="num bad">+0.960</td><td class="num">19/20</td></tr>
    <tr><td><strong>CS:GO (1 vs 3)</strong></td><td><code>dup_frac_lt_0_5</code></td><td>0.010 [0.000, 0.104]</td><td>0.334 [0.004, 0.699]</td><td>No</td><td class="num">−1.509</td><td class="num bad">−0.920</td><td class="num">19/20</td></tr>
    <tr><td><strong>CS:GO (1 vs 3)</strong></td><td><code>resolution_width</code></td><td>1,280 [1280, 1280]</td><td>1,042 [848, 1920]</td><td>No</td><td class="num">+0.944</td><td class="num">+0.600</td><td class="num">17/20</td></tr>
    <tr><td><strong>Valorant (1 vs 8)</strong></td><td><code>bitrate_kbps</code></td><td>9,623 [7,303, 11,188]</td><td>5,191 [3,124, 6,251]</td><td class="bad">Yes</td><td class="num bad">+3.705</td><td class="num bad">+1.000</td><td class="num bad">20/20</td></tr>
    <tr><td><strong>Valorant (1 vs 8)</strong></td><td><code>static_noise_floor</code></td><td>1.21e−4 [5e−6, 2.6e−4]</td><td>9.8e−5 [0, 2.6e−4]</td><td>No</td><td class="num">+0.250</td><td class="num">+0.160</td><td class="num">13/20</td></tr>
    <tr><td><strong>Valorant (1 vs 8)</strong></td><td><code>dup_frac_lt_0_5</code></td><td>0.052 [0.000, 0.152]</td><td>0.078 [0.000, 0.325]</td><td>No</td><td class="num">−0.321</td><td class="num">−0.120</td><td class="num">13/20</td></tr>
  </tbody>
</table>

<figure>
  <img src="figs/fig06_nuisance_confounds.png" alt="Nuisance Confounds" />
  <figcaption><strong>Figure 7.</strong> Nuisance Confound Size Diagnostic (|Cliff's δ|, zero ML models trained, zero detection metrics). Bitrate (Valorant) and FPS (CS:GO) completely separate 20/20 clips on encoding properties alone.</figcaption>
</figure>

<p>
  <strong>Read-Only Label-Evidence Audit:</strong> All <code>21/21</code> cheat rows currently have blank <code>label_evidence</code>.
  <code>cheat_csgo_01</code> and <code>cheat_csgo_02</code> (generic <code>cs2tracker.gg/overwatch</code> URL) and
  <code>cheat_csgo_04</code> (Reddit accusation, empty <code>claimed_cheat_type</code>, quarantined CS2) are flagged <code>WEAK_EVIDENCE</code>.
</p>

<h1>9. Discrepancy Log, Documented Limitations &amp; Reproducibility</h1>
<ul>
  <li><strong>Resolved Discrepancies:</strong> Corrected Week 4 Table 7 draft split counts (Valorant <code>680/177/823</code>, TeaPearce <code>1,826/425/485</code>); fixed Autoencoder LOMO Fold 1 bottleneck/seed mismatch (<code>4.92% → 1.83%</code>); regenerated all stale 24-feature scores from SHA-256-verified 20-feature models; unified <code>flush1–7</code> under <code>Gaming Flavorz</code>.</li>
  <li><strong>Documented Limitations:</strong> Single-player Valorant clean baseline (Sunain); Valorant head recall <code>&lt;0.40</code>; small clip-level validation counts in Valorant (<code>13</code>) and TeaPearce (<code>7</code>); provisional cheat labels with unstated <code>label_evidence</code>.</li>
  <li><strong>Verification &amp; Guardrails:</strong> Full repository suite passes <strong><code>169 / 169</code> tests in 15.32s</strong> (<code>pytest</code>), enforcing forbidden domain-shortcut exclusion, runtime cheat-path safety guards, manifest SHA-256 locks, and extended provenance gate validation.</li>
</ul>

<h1>10. Overall Conclusions &amp; Forward Roadmap (In Progress Today &amp; Weeks 7–8)</h1>
<p>
  Weeks 1–6 establish that <strong>non-invasive video-only aiming telemetry and clean-only one-class detection are empirically
  viable and solve the high-skill false-positive barrier</strong>: Isolation Forest achieves <code>0.00%</code> expert FPR @1% and
  <code>1.21%</code> CS:GO LOMO FPR where density manifolds collapse, while strict confound auditing prevents invalid codec-driven AUROC.
</p>
<div class="callout c-amb">
  <strong>In Progress Today (Unlocking &amp; Running Week 6 Part 4):</strong>
  (1) Confirm <code>configs/week6_frozen.yaml</code>, adopt 18-feature de-collinearized Elliptic Envelope, and lock the <code>M=5</code> clip rule;
  (2) Add <code>&ge;3</code> independent bitrate-matched clean YouTube sources/game (<code>2,500–6,500 kbps</code>, 60 fps 16:9 + same-creator pairs where available), set <code>unknown_cs2tracker</code>, and fill <code>label_evidence</code> to turn Gate (a) &amp; (b) to <strong>MET</strong>;
  (3) Execute single-shot frozen evaluation (group-aware AUROC, clip recall @1%/5% FPR, weak-evidence stratified ablation) + supervised RF/XGBoost baselines under <code>GroupKFold</code>.
</div>
<p>
  <strong>Weeks 7–8 Planned Scope:</strong> Week 7 trains deep sequence architectures (Bi-LSTM, GRU, 1D-TCN, Temporal Transformer) on
  raw 60 Hz angular motion sequences (<code>T = 60–120</code> frames) to catch humanized linear aimlock micro-corrections and evaluates
  zero-shot <code>CS:GO &harr; Valorant</code> cross-game transfer. Week 8 delivers the unified 3-family benchmark, feature/confound
  ablations, final capstone thesis PDF, and standalone demonstration notebook.
</p>

</body>
</html>
"""


def main() -> None:
    MD_PATH.write_text(build_markdown(), encoding="utf-8")
    print(f"Wrote Markdown technical report -> {MD_PATH}")

    PRES_DIR.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(build_report_html(), encoding="utf-8")
    print(f"Wrote HTML technical report -> {HTML_PATH}")

    browser = CHROME_EXE if CHROME_EXE.is_file() else EDGE_EXE
    if not browser.is_file():
        raise RuntimeError("Neither Google Chrome nor Microsoft Edge found for PDF export.")

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        HTML_PATH.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_PATH.is_file():
        raise RuntimeError(f"PDF export failed (rc={res.returncode}): {res.stderr}")

    size_kb = PDF_PATH.stat().st_size / 1024.0
    print(f"Exported typeset technical report PDF -> {PDF_PATH} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
