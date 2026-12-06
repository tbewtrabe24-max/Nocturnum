# Nocturnum: Video-Based Behavioral Modeling of Aimbot-Assisted Aiming in CS:GO and Valorant

**Author:** Nocturnum Project Lead  
**Document Type:** Technical Research Report (Methods, Execution Audit, and Empirical Results)  
**Checkpoint Date:** 2026-12-02 (Weeks 1–7, Parts 0–3 Complete; Part 4 Stopped at Fail-Closed Gate)  
**Repository Root:** `c:\AI Projects\Nocturnum`  
**Verification Suite:** `182 passed, 0 failed` (`reports/week7/pytest_week7_output.txt`)

---

## Table of Contents

1. [Title Page and Abstract](#1-title-page-and-abstract)
2. [Research Question, Scope, and Contributions](#2-research-question-scope-and-contributions)
3. [Background and Related Work](#3-background-and-related-work)
4. [Original Workflow and Evolution of the Research Design](#4-original-workflow-and-evolution-of-the-research-design)
5. [Datasets and Provenance](#5-datasets-and-provenance)
6. [Video Processing and Feature Methodology](#6-video-processing-and-feature-methodology)
7. [Window Construction and Leakage Controls](#7-window-construction-and-leakage-controls)
8. [Week-by-Week Execution Record](#8-week-by-week-execution-record)
9. [Week 6 Modeling and Evaluation](#9-week-6-modeling-and-evaluation)
10. [Week 7 Sequence Design and Results](#10-week-7-sequence-design-and-results)
11. [Discussion and Threats to Validity](#11-discussion-and-threats-to-validity)
12. [Future Work and Decision Gates](#12-future-work-and-decision-gates)
13. [Conclusion, References, and Appendices](#13-conclusion-references-and-appendices)

---

## 1. Title Page and Abstract

### Abstract

**Problem.** Competitive first-person shooters (FPS) such as *Counter-Strike: Global Offensive* (CS:GO) and *Valorant* rely heavily on invasive kernel-level anti-cheat drivers or proprietary server-side telemetry to detect aimbots. Both approaches are game-specific, opaque to external auditors, and unavailable for post-hoc analysis of standard video recordings (VODs). *Nocturnum* investigates whether raw first-person gameplay video alone can support calibrated, cadence-invariant one-class behavioral models of human aiming kinematics.

**Approach.** Following empirical telemetry audits that invalidated raw mouse-delta logs across both games, the pipeline pivoted to a video-first architecture: read-only decoding, capture-duplicate detection and true elapsed-time ($\Delta t$) rescaling, domain-specific regions of interest (ROIs), tuned Farnebäck dense optical flow, optional YOLOv8 target localization (gated off on ESP/menu overlays), spectator cut-cluster exclusion, and strictly grouped train/validation/test partitions. Two modeling paradigms were trained exclusively on clean human gameplay (`0` cheat frames used in training, scaling, tuning, or threshold calibration): (i) Week 6 tabular one-class baselines (Isolation Forest, Elliptic Envelope, One-Class SVM, MLP Autoencoder) on 20 kinematic summary features (`12,042` 2 s windows across `468` clips); and (ii) Week 7 cadence-normalised sequence modeling using a compact 2,971-parameter `SmallGRUAutoencoder` (`h=16, z=8`) trained on 30 Hz and 16 Hz velocity grids.

**Principal Documented Findings *(executed and documented)*.**
- **Tabular One-Class Baselines (Week 6):** On held-out CS:GO Leave-One-Match-Out (LOMO) folds (`7,289` windows, `286` clips), Isolation Forest achieved `1.21%` mean window false-positive rate (FPR) at the 1% validation threshold (range `0.38%–2.12%`) and `5.27%` at the 5% threshold (`reports/week6/part00_03_report.md`, Table 4.2). Elliptic Envelope achieved `1.05%` mean LOMO FPR @1% (`0.22%–2.03%`).
- **Telecine Confound Discovery & Resolution (Weeks 6–7):** Stored-flow auditing across all `539` clean clips revealed that `13/13` `csgo_expert` clips suffered `16-in-32` half-rate telecine (`43.38%` median capture duplicates, `18.12 Hz` median effective unique-frame rate), **invalidating** Week 6 `csgo_expert` results as a skill benchmark (`reports/week6/gate_step4_report.md`, Task 3). After removing capture duplicates and rescaling by true $\Delta t$, Week 7's `SmallGRUAutoencoder` achieved **`0.00%` FPR (`0/330` windows, exact 95% CI `[0.00%, 1.11%]`; `0/13` clips)** on corrected-input `csgo_expert` at both `30 Hz` and `16 Hz` (`reports/week7/week7_gru_results.json`).
- **Cadence-Normalised Sequence Modeling (Week 7):** All three domains passed pre-test embedding cadence probes (`pulldown_present` AUROC `0.5608–0.5760`, below the `0.65` failure cutoff). Across three seeds (`42, 43, 44`), `SmallGRUAutoencoder` achieved `2.44%` (`csgo_competitive`, `n=1,037`), `2.63%` (`valorant`, `n=823`), and `0.00%` (`teapearce`, `n=485`) clean test window FPR @1%, and `1.26%` mean CS:GO LOMO FPR @1% (`0.49%–2.51%`).

**Main Limitation.** No cheat detection recall, AUROC, or precision-recall metric has been measured. Part 4 (cheat evaluation) remains **blocked** by a fail-closed provenance gate (**Gate (a): `NOT MET`** — `csgo: 1/4` and `valorant: 2/5` independent multi-creator clean control groups; **Gate (b): `MET`** — `21/21` cheat and `28/28` clean external clips have valid `creator_channel` labels). Furthermore, a high anomaly score from a one-class model indicates statistical deviation from the clean training distribution and never constitutes proof of cheating.

---

## 2. Research Question, Scope, and Contributions

### 2.1 Core Research Question
*Can standard first-person gameplay video—processed without kernel hooks or game-engine telemetry—yield cadence-invariant aiming representations that sustain calibrated, near-nominal false-positive rates across unseen matches, sessions, and recording cadences under one-class anomaly detection?*

### 2.2 Operational Definition of Inputs, Outputs, and Claims
- **What the system observes:** Consecutive video frames inside a domain-specific central ROI, converted to dense optical flow displacements $(dx, dy)$ and rescaled via nominal Hor+ camera geometry into angular velocities $(\omega_x, \omega_y, \|\omega\|)$ in $^\circ/\text{s}$, optionally augmented by 2D YOLOv8 player/head bounding boxes where overlays are absent (`src/nocturnum/features.py`, `src/nocturnum/sequence_builder.py`).
- **What the system outputs:** A continuous window-level anomaly score $s(w) \in \mathbb{R}$ (negative Isolation Forest path depth, Mahalanobis $D^2$, or GRU reconstruction MSE) compared against a frozen clean-validation quantile threshold $\tau_\alpha$ ($\alpha \in \{0.01, 0.05\}$), plus clip-level exceedance rates.
- **Scope of detection claims:** Strictly **one-class behavioral anomaly scoring** trained on clean play. Because no cheat windows have been scored (`0` cheat evaluations executed), this report makes **zero claims** regarding aimbot recall, AUROC, or classification accuracy. Even after Part 4 is unblocked, elevated anomaly scores will indicate distributional novelty (which can arise from high skill, unusual hardware sensitivity, or capture artifacts), not ground-truth cheating.

### 2.3 Initial Project Goals vs. Delivered Work
| Dimension | Initial Plan (`docs/Nocturnum_8_Week_Project_Plan.md`) | Delivered at Checkpoint (`2026-12-02`) | Evidence Status |
|---|---|---|---|
| **Primary Input** | Paired mouse-delta telemetry + 60 Hz video | Video-only optical flow (+ `MOUSE_L` firing flag in Valorant) | Executed & documented |
| **Learning Paradigm** | Supervised binary cheat-vs-clean + self-supervised | Strictly clean-only one-class anomaly detection | Executed & documented |
| **Week 7 Architectures** | LSTM, GRU, 1D-CNN, Temporal Transformer @ 60 Hz | Single `SmallGRUAutoencoder` (`h=16, z=8`, `2,971` params) @ 30 Hz + 16 Hz ablation | Executed & documented |
| **Cross-Game Transfer** | Cross-game cheat transfer & micro-correction tests | Per-domain models only (no pooling); cross-game transfer deferred | Planned |
| **Cheat Evaluation** | Week 6–7 cheat AUROC / FPR evaluation | Fail-closed script prepared (`scripts/eval_week7_part4_cheat_prepared.py`); **NOT RUN** | Blocked by Gate (a) |

---

## 3. Background and Related Work

Each methodological component in Nocturnum maps to an established signal-processing or machine-learning principle:

1. **Video-Derived Aim Kinematics & Behavioral Cloning:** Pearce & Zhu (2022) demonstrated large-scale behavioral cloning in *Counter-Strike: Global Offensive* deathmatch using raw frames and discretized mouse-count action codebooks (`dataset_aim_expert`, 16 fps HDF5). Nocturnum uses this dataset (referred to as `TeaPearce`) as an independent 2D calibration and per-domain benchmark to empirically verify optical-flow-to-angle monotonicity (`reports/week4_summary.md`; `docs/PROGRESS.md`, Week 4 Part 2).
2. **Dense Optical Flow:** Farnebäck (2003) approximates local image neighborhoods with quadratic polynomials across an image pyramid to estimate dense 2D displacement fields. In FPS gameplay, rapid flicks (`200–300 deg/s` at `32 fps` = `43.8–66.0 px/frame`) saturate default small-window optical flow (`>=40 px`). Nocturnum therefore benchmarked multi-scale pyramid parameters (`levels=5, winsize=25/31, poly_n=5/7`) on synthetic known shifts up to `60 px` (`docs/PROGRESS.md`, Week 4 Part 4).
3. **2D Player & Head Localization:** Ultralytics YOLOv8 (Jocher et al., 2023) provides real-time single-stage object detection suitable for 6 GB laptop GPUs (`yolov8n.pt`, 6.25 MB). Nocturnum trained domain-specific CS:GO (`imgsz=640`) and Valorant (`imgsz=1280`) detectors to evaluate whether target-relative angular dynamics improve behavioral modeling, while isolating detector mAP from behavioral FPR (`reports/week3_summary.md`).
4. **Tabular One-Class Anomaly Detection:** Isolation Forest (Liu et al., 2008) isolates anomalies via random axis-aligned partitions without assuming Gaussianity, making it robust to collinear kinematic ratios; Elliptic Envelope (FastMCD) estimates a robust Mahalanobis ellipse sensitive to covariance conditioning; One-Class SVM (RBF kernel) and MLP Feature Autoencoders learn nonlinear boundaries that can overfit local training densities (`reports/week6/part00_03_report.md`).
5. **Sequence Reconstruction with Compact Bottlenecks:** Gated Recurrent Units (Cho et al., 2014) model temporal dependencies with fewer parameters than LSTMs. Conditioning a decoder solely on a low-dimensional latent vector ($z \in \mathbb{R}^8$) plus a fixed sinusoidal schedule—without skip connections or teacher forcing—forces the network to learn low-frequency motor-control structure rather than memorizing high-frequency capture artifacts (`src/nocturnum/sequence_models.py`).

---

## 4. Original Workflow and Evolution of the Research Design

The project began as a telemetry-first supervised pipeline (`docs/Nocturnum_8_Week_Project_Plan.md`) and evolved through six evidence-driven course corrections documented in `docs/PROGRESS.md`.

### Table 1: Major Methodological Revisions (Before $\rightarrow$ Evidence $\rightarrow$ Decision $\rightarrow$ Consequence)
| # | Stage | Original Assumption | Quantitative Evidence | Decision Taken | Effect on Validity |
|---|---|---|---|---|---|
| 1 | **Input Signal** (Weeks 2–4) | Frame-aligned mouse-delta logs provide ground-truth kinematics | Valorant: `49.14%` $\pm 0.6$ cursor-reset spikes, `70.63%` reversals, non-spike $r=-0.0023$; CS:GO Comp: `0/20` clips significant in $\pm 90\text{ s}$ 50-perm test; CS:GO Expert: `clockTime/tick` all zeros (`docs/PROGRESS.md`, W2 P2, W4 P3) | Pivot to video-only optical flow; retain `MOUSE_L` in Valorant only | Eliminated corrupted telemetry; introduced nominal/unverified FOV caveat |
| 2 | **Flow & ROIs** (Weeks 4–5) | Default Farnebäck and uniform central ROI across videos | Default Farnebäck saturates $\ge 40\text{ px}$; CS:GO clean is `4:3` `800x600` vs cheat `16:9` `720p/1080p`; Option A uniform ROI shifted `expert_1654766145` by `5.67%` (`docs/PROGRESS.md`, W4 P4, W5 P1b–2) | Tuned Farnebäck (`>99.8%` to `60 px`) + Option B domain-specific ROIs + Hor+ $f_x = 0.375 W$ | Eliminated flick saturation; preserved clean 4:3 baseline |
| 3 | **Feature Set** (Week 6) | 24 kinematic features (including per-clip z-scores) + 5 target dynamics | TeaPearce lacks YOLO targets; per-clip z-scores leak clip-level distribution; `norm_mag` vs `nominal_ang_speed` collinear ($r=0.999997$, MCD $\kappa = 9.32 \times 10^7$) (`reports/week6/part00_03_report.md`, Sec. 4.3) | Post-hoc selection of 20-feature `without_zscores` set as primary; target dynamics kept as ablation | Standardized cross-domain kinematics; documented post-hoc selection bias |
| 4 | **Cheat Controls** (Weeks 5–6) | Direct evaluation of 21 cheat clips vs existing clean corpora | Severe capture mismatch (`4:3 32 fps` vs `16:9 60 fps`), single-player Valorant clean set, static noise-floor gap (`d=+0.976` CS:GO, `+1.060` Val), 500-frame dedup bug (`reports/week6/gate_step4_report.md`) | Enforced fail-closed Gate (a) (multi-creator clean controls) & Gate (b) (valid creators); full-clip dedup `*_v2` | Prevented confounded cheat-vs-clean claims; blocked Part 4 until Gate (a) met |
| 5 | **Expert Benchmark** (Week 6–7) | `csgo_expert` (`13` clips, `330` windows) measures high-skill FPR | Stored-flow audit found `13/13` clips have `38.8%–48.3%` capture duplicates (`16-in-32` telecine, median `18.12 Hz`) (`reports/week6/gate_step4_report.md`, Task 3) | **Invalidated** Week 6 `csgo_expert` skill benchmark; built Week 7 cadence-normalised sequences | Week 7 `SmallGRUAutoencoder` dropped to `0.00%` (`0/330`) on corrected-input `csgo_expert` |
| 6 | **Week 7 Models** (Week 7) | 4 high-capacity architectures (LSTM, GRU, 1D-CNN, Transformer) @ 60 Hz | Clean `n_train` is `680–3,682` windows; Week 6 MLP-AE overfit and collapsed (`90.61%` on expert) (`reports/week6/part00_03_report.md`; `reports/week7/part00_03_report.md`) | Narrowed to single `SmallGRUAutoencoder` (`h=16, z=8`, `2,971` params) @ 30 Hz + 16 Hz ablation | Fast GPU fit (`83.88 s` for 20 runs); passed all embedding cadence probes |

### Project Timeline (`docs/PROGRESS.md`)
- **2026-10-13 (Week 2, Parts 0–1):** Repository scaffold, video inventory, mixed-resolution Valorant presets, CS:GO competitive label pairing.
- **2026-11-03 (Week 2 Part 2 – Week 3 Part 4):** Telemetry alignment audit; GPU setup (`RTX 3050 6 GB`); YOLOv8 dataset audits (`0` cross-split near-dups); CS:GO detector trained.
- **2026-11-11 – 2026-11-24 (Week 3 Parts 5–8 & D2/D3/D3b):** Valorant `960`/`1280` detectors trained; independent held-out D3 (`50` frames) and D3b combat (`40` frames) evaluations; Week 4 Parts 1–3 calibration and saturation audits.
- **2026-11-28 – 2026-11-30 (Week 4 Parts 4–7):** Full extraction (`539` files, `834,738` frames); spectator cut extension (`121` CS:GO clips); clean window assembly (`12,042` 2 s, `5,774` 4 s windows); `139/139` tests passing.
- **2026-11-30 – 2026-12-01 (Week 5 & Week 6 Parts 0–3):** Provisional ingestion of `21` cheat clips (`275` 2 s windows, unscored); Week 6 clean-only baselines (`44` models); Closeout 2 stale-result audit; Gate enforcement.
- **2026-12-02 (Week 6 Gate Steps 2–4 & Week 7 Parts 0–3):** Full-clip `*_v2` dedup fix; `539`-clip telecine discovery; `8` new clean external clips appended (`28` total); Week 7 cadence-normalised sequences & `20` `SmallGRUAutoencoder` checkpoints trained and evaluated on clean splits; `182/182` tests passing; **STOPPED** at Gate (a).

---

## 5. Datasets and Provenance

A core methodological principle of Nocturnum is distinguishing **window counts** (autocorrelated 2 s / 4 s slices) from **independent recording units** (unique players, matches, temporal sessions, or creator channels). Cutting one YouTube montage into multiple clips does not create multiple independent sources.

![Figure 1: Dataset Map — 2s Windows vs. Independent Clips](presentation_defense/charts/chart_dataset_map.png)  
*Figure 1. Distribution of 2 s windows (left) and independent clips contributing to 2 s windows (right) across clean, diagnostic, provisional cheat, and quarantined CS2 corpora (`reports/week7/sequence_build_report.json`; `docs/PROGRESS.md`, Week 5 Part 2).*

### Table 2: Complete Corpus Inventory, Independence Units, and Provenance Status
| Corpus | Role | Game / Domain | Raw Files / Clips | Clips in 2s Win | 2s Windows | 4s Windows | Independent Unit | Status & Provenance Notes |
|---|---|---|---:|---:|---:|---:|---|---|
| **CS:GO Competitive** | Clean train/val/test | CS:GO (`4:3`, `800x600`, `32 fps`) | 355 | 287 | 7,296 | 3,540 | `5` matches (`M1–M3, S1–S2`), `21–22` Steam IDs | **Executed & documented** (`reports/week4_summary.md`, Sec. 2) |
| **Valorant (Sunain)** | Clean train/val/test | Valorant (`1080p/1200p`, `60 fps`) | 126 | 123 | 1,680 | 797 | `8` temporal sessions (`1` player/rig) | **Executed & documented** (`reports/week4_summary.md`, Sec. 5) |
| **TeaPearce HDF5** | Clean per-domain benchmark | CS:GO DM (`280x150`, `16 fps`) | 45 | 45 | 2,736 | 1,349 | `45` HDF5 files (`1` agent/capture rig) | **Executed & documented** (`reports/week4_summary.md`) |
| **CS:GO Expert** | Eval-only diagnostic | CS:GO (`4:3`, `32 fps` cont., `18.12 Hz` eff.) | 13 | 13 | 330 | 88 | `13` clips (`16-in-32` half-rate telecine) | **Week 6 Invalidated / Week 7 Corrected Diagnostic** (`reports/week6/gate_step4_report.md`) |
| **Roboflow CS:GO Det.** | Object detector train/val/test | CS:GO Deathmatch (`640x640`) | 479 imgs (`468` clean) | — | — | — | `330` train / `85` val / `53` test (0 cross-split dups) | **Executed & documented** (`docs/PROGRESS.md`, W3 P2) |
| **Kaggle Valorant Det.** | Object detector train/val/test | Valorant (`1920x1080`, `1` recording) | 620 imgs (`619` clean) | — | — | — | `511` train / `52` val / `56` test (time-block) | **Executed & documented**; + D3 (`50`) & D3b (`40`) held-out tests |
| **Provisional Cheat (v1 / v2)** | Unscored cheat evaluation pool | CS:GO (`10`) & Valorant (`10`) | 20 | 18–20 | 275 (v1) / 274 (v2) | 167 (v1) / 170 (v2) | `21/21` valid creators; `cheat_csgo_05–11` = `1` group (`flush`) | **Provisional (UNSCORED)** (`reports/week6/gate_step4_report.md`, Sec. 2) |
| **CS2 Exploratory** | Quarantined Source 2 clip | CS2 (`cheat_csgo_04`) | 1 | 1 | 9 | 4 | `1` clip | **Provisional / Quarantined** (`windows_2s_cs2_v2.parquet`) |
| **Clean External Controls** | Gate (a) multi-creator controls | CS:GO (`14`) & Valorant (`14`) | 28 | 20 processed (v2) + 8 appended | 253 (v2, first 20) | 123 (v2, first 20) | CS:GO `1/4` (`AJ \| CS2`); Val `2/5` (`ChaoticCoffee`, `dessirous`) | **Exploratory / Gate (a) NOT MET** (`data/clean_clips/clean_clip_provenance.csv`) |

### Unresolved Provenance & Count Reconciliations
1. **Valorant Raw Frame Totals:** `reports/week4_summary.md` reconciles CS:GO decoded frames (`612,690`) vs. flow rows (`612,335 = 612,690 - 355`), and `docs/PROGRESS.md` (Week 4 Part 5) reports `834,738` total frames across all `539` files. An explicit per-clip decoded-vs-flow reconciliation table for Valorant (analogous to CS:GO Table 1 in `reports/week4_summary.md`) is not separately tabulated in `reports/week4_summary.md`; resolving it requires summing `n_frames` from `data/derived/manifest.csv` against `len(parquet)` for the `126` Valorant files.
2. **Week 5 v1 vs. Week 6 Step 4 v2 Cheat Window Counts:** Week 5 v1 produced `275` 2 s (`133` CS:GO, `142` Val) and `167` 4 s (`61` CS:GO, `106` Val) windows; Step 4 v2 (full-clip `>10%` dedup trigger) produced `274` 2 s (`133` CS:GO, `141` Val) and `170` 4 s (`64` CS:GO, `106` Val) windows (`reports/week6/gate_step4_report.md`, Sec. 1–2). Both sets are preserved separately; Part 4 will apply the seeded per-group cap (`35` windows/group) via `src/nocturnum/group_sampling.py`.
3. **Clean External Controls (`8` newly appended clips):** `clean_ext_csgo_11..14` (`AJ | CS2`) and `clean_ext_valorant_11..14` (`dessirous`) were appended to `data/clean_clips/clean_clip_provenance.csv` on `2026-12-02` but have not yet been run through the exploratory window ingestion script (`20/28` clips have `*_v2` parquets).

---

## 6. Video Processing and Feature Methodology

### 6.1 End-to-End Processing Pipeline
```
Raw Video (Read-Only)
  -> [1] CFR & Resolution Check (OpenCV; ffprobe unavailable -> PTS unverified)
  -> [2] Capture-Duplicate Audit & True Elapsed-Time dt = delta_frames / fps_container
  -> [3] Canonical Resize (CS:GO 800 px, Valorant 960 px, INTER_AREA) + Domain-Specific ROI
  -> [4] Tuned Farneback Dense Optical Flow (CS:GO/TP: w=25,p7; Val: w=31,p5; levels=5)
  -> [5] Quality & Texture Flags (low_texture: Lap var < 30; static_period; scene_cut)
  -> [6] Optional YOLOv8 Target Detection (stride 2, forward-fill; OFF on ESP/menu overlays)
  -> [7] Spectator Segment Extension (>=5 cuts in 10s -> exclude to clip end)
  -> [8] Windowing (2s/4s, >=50% moving) OR Cadence-Normalised Sequences (30 Hz / 16 Hz)
```

### 6.2 Core Mathematical Definitions (Actually Computed in Code)
1. **Hor+ Nominal Focal Length & Angular Velocity** (`docs/PROGRESS.md`, Week 5 Part 1b; `src/nocturnum/sequence_builder.py`):
   $$f_x = 0.375 \cdot W, \qquad \omega_x(t) = \frac{180}{\pi} \arctan\!\left(\frac{\Delta x(t)}{f_x}\right) \cdot \frac{1}{\Delta t(t)}, \qquad \omega_y(t) = \frac{180}{\pi} \arctan\!\left(\frac{\Delta y(t)}{f_y}\right) \cdot \frac{1}{\Delta t(t)}$$
   $$\|\omega(t)\| = \sqrt{\omega_x(t)^2 + \omega_y(t)^2}$$
   where $W$ is canonical frame width (`800 px` CS:GO, `960 px` Valorant, `280 px` TeaPearce) and $\Delta t(t) = \Delta\text{frames}(t) / \text{fps}_{\text{container}}$. **Nominal Unit Caveat:** Because exact player FOV settings are not encoded in video files, all angular speeds in $^\circ/\text{s}$ are **nominal** (`nominal_ang_speed_*`). Empirical calibration on TeaPearce (`fx=140 px, fy=100 px` nominal; fitted `fy/fx=0.8966`) confirmed linear monotonicity for small counts ($|c| \le 30/20$: $0.0318^\circ$ vs. $0.0350^\circ$/count, `9.3%` agreement; `docs/PROGRESS.md`, Week 4 Part 2–4).
2. **Width-Normalized Flow & Scale-Invariant Kinematics** (`src/nocturnum/features.py`):
   $$v_{\text{norm}}(t) = \frac{\sqrt{\Delta x(t)^2 + \Delta y(t)^2}}{W}, \qquad a(t) = \frac{dv_{\text{norm}}}{dt}, \qquad j(t) = \frac{da}{dt}, \qquad \text{clip\_log\_jerk\_over\_vel} = \log\!\left(\frac{|j(t)| + \epsilon}{v_{\text{norm}}(t) + \epsilon}\right)$$
3. **Capture-Duplicate vs. Near-Static Disjoint Taxonomy** (`reports/week6/gate_step4_report.md`, Task 2):
   - *Capture Duplicate:* Pairwise canonical-gray mean absolute difference $\text{mad} < 0.50$ that is either near-bit-identical ($\text{mad} < 0.05 \land \max|\Delta I| \le 15$) or a 1–2 frame dip immediately bracketed by active motion ($\text{mad}_{t-1} \ge 1.0 \land \text{mad}_{t+1} \ge 1.0$).
   - *Near-Static Genuine:* Remaining $\text{mad} < 0.50$ frames (e.g., sustained angle holds or buy-phase pauses), which are **preserved** rather than collapsed.
4. **Stored-Flow Dedup Identity** (`src/nocturnum/sequence_builder.py`; `reports/week7/sequence_build_report.json`):
   Removing active-bracketed stored-flow dips (`norm_mag < 5e-5` between `norm_mag >= 0.0005`) and dividing stored `nominal_ang_vel_{x,y}_deg_s` by $\Delta\text{frames}$ reproduces direct unique-frame optical-flow re-decoding to **$r_x = 0.999975$, $r_y = 0.999471$, $\text{MAE}_x = 0.030^\circ/\text{s}$** on `expert_1654766145`.

### 6.3 Object Detection, Head Fallback, and Teammate Ambiguity
- **CS:GO YOLOv8n (`imgsz=640`, `best.pt`):** Held-out Roboflow test (`53` images): Overall `mAP@0.5 = 0.922`, `mAP@0.5:0.95 = 0.513`, `Target mAP@0.5 = 0.982`, `Head mAP@0.5 = 0.863` (`docs/PROGRESS.md`, Week 3 Part 4). Because Roboflow CS:GO is Deathmatch (enemies only), competitive 5v5 inference fires on teammates (`6` teammate instances in `20` audited frames); all CS:GO competitive rows are tagged `teammate_ambiguity = True`.
- **Valorant YOLOv8n (`imgsz=1280`, `best.pt`):** Single-recording test (`56` images): Overall `mAP@0.5 = 0.601`, `enemy = 0.774`, `enemyhead = 0.500` (`R = 0.378 < 0.40`, documented limitation). On the independent held-out D3b combat set (`40` frames at `MOUSE_L == 1`): `enemy mAP@0.5 = 0.911` (`R = 0.889`), `enemyhead mAP@0.5 = 0.622` (`R = 0.556`), `teammate = 0.872` (`docs/PROGRESS.md`, Week 3 D3b Closeout).
- **Head Fallback (`head_source`):** When a body box is detected without a head box, the head center is estimated at the top-20% ($\alpha = 0.10$) of the body box; audited mean error against ground-truth heads is `4.11 px` (`0.74°`) on CS:GO test and `4.45 px` (`0.33°`) on Valorant D3b (`docs/PROGRESS.md`, Week 4 Part 1).
- **Overlay Gating (Week 5):** `8` cheat clips with ESP boxes or cheat menus (`5` Valorant ESP, `4` Valorant / `1` CS:GO menus, overlapping) were gated to **kinematics-only** so detectors cannot fire on synthetic ESP overlays.

### Table 3: Feature Families (`src/nocturnum/features.py` & `src/nocturnum/sequence_builder.py`)
| Feature Family | Count | Exact Columns | Modeling Role |
|---|---:|---|---|
| **Primary Kinematics (Week 6)** | 20 | `clip_log_jerk_over_vel_{mean,std}`, `clip_acc_{mean,std,p95}`, `clip_jerk_{mean,std,p95}`, `clip_peak_over_med_{mean,p95}`, `clip_max_over_med`, `norm_med_{dx,dy}_mean`, `norm_mag_{mean,std,p95}`, `nominal_ang_speed_{mean,median,p95}`, `reversal_rate_per_sec` | Primary Week 6 (`without_zscores`) |
| **Per-Clip Z-Scores (Ablation)** | 4 | `clip_zscore_vel_{mean,std}`, `clip_zscore_{dx,dy}_mean` | Week 6 24-feat ablation only |
| **Target Dynamics (Ablation)** | 5 | `target_presence_share`, `target_dist_{mean,p95}_present`, `target_ang_speed_present`, `nominal_target_ang_deg_mean` | Week 6 29-feat ablation (absent in TeaPearce & overlay-gated clips) |
| **Week 7 Sequence Channels** | 4 | `ang_vel_x_deg_s`, `ang_vel_y_deg_s`, `ang_vel_mag_deg_s`, `moving_mask` | Primary Week 7 (`3` ch no-mask; `4` ch with-mask ablation) |
| **Forbidden Shortcuts** | 7 (W6) / 13 (W7) | `fps`, `dt`, `delta_frames`, `resolution_group`, `flow_estimator`, `teammate_ambiguity`, `head_source_*_frac` | **Strictly excluded** (enforced by unit tests) |

---

## 7. Window Construction and Leakage Controls

- **Window Definitions:** Sliding windows of `2.0 s` (`1.0 s` hop, canonical) and `4.0 s` (`2.0 s` hop, ablation) are retained iff `moving_fraction >= 0.50` (`scripts/assemble_window_dataset.py:L261`; `scripts/process_cheat_clips_full.py:L469`; note that Step 3 prose erroneously wrote `0.30`, corrected in `reports/week6/gate_step4_report.md`, Task 5) and zero overlap with extended spectator segments (`121` CS:GO clips, `169,436` frames).
- **Train-Only Preprocessing:** All scalers (`StandardScaler` in Week 6, `SequenceStandardScaler` in Week 7), model weights, and validation quantile thresholds are fit strictly on clean training/validation partitions.
- **Missingness as a Shortcut:** Target-relative features (`target_dist_*_present`) are `NaN` when no target is detected and `100%` missing in TeaPearce (`reports/week6/part00_03_report.md`). Including target missingness across domains would create a trivial domain shortcut; therefore, models are fit **per-domain** and kinematics-only is primary.

### Table 4: Clean Partition Sizes (2 s Windows and Independent Groups)
| Domain | Independent Split Unit | Train (Windows / Clips) | Val (Windows / Clips) | Test (Windows / Clips) | Val Threshold Resolution |
|---|---|---:|---:|---:|---|
| **CS:GO Comp (Plan A)** | Match & Steam ID (`21–22` IDs) | 3,682 / 156 | 2,577 / 84 | 1,037 / 46 | Adequate (`n_val = 2,577`) |
| **CS:GO LOMO Fold 1** | Match `M3` held out | 3,682 / 156 | 2,577 / 84 | 1,037 / 46 | Adequate (`n_val = 2,577`) |
| **CS:GO LOMO Fold 2** | Match `M2` held out | 1,044 / 47 | 3,675 / 155 | 2,577 / 84 | Adequate (`n_val = 3,675`) |
| **CS:GO LOMO Fold 3** | Match `M1` held out | 2,584 / 85 | 1,037 / 46 | 3,675 / 156 | Adequate (`n_val = 1,037`) |
| **Valorant (Sunain)** | `8` Temporal Sessions (`1` player) | 680 / 59\* | 177 / 14\* | 823 / 51 | **Low-res flag** (`n_val = 177 < 500`) |
| **TeaPearce** | `45` HDF5 Files | 1,826 / 30 | 425 / 7 | 485 / 8 | **Low-res flag** (`n_val = 425 < 500`) |
| **CS:GO Expert** | `13` Clips (Eval-Only) | 0 | 0 | 330 / 13 (Diag) | Never used for selection |

*\*Valorant total raw clips = 126 (59 train / 14 val / 53 test); 123 clips contributed 2 s windows (`reports/week4_summary.md`, Sec. 5; `reports/week7/week7_gru_results.json`).*

- **Frozen Artifacts Verified Untouched (SHA-256):** `configs/week6_frozen.yaml`, `data/derived/models/week6/models_manifest.json`, `data/derived/windows/windows_2s.parquet`, and `data/derived/windows/windows_4s.parquet` remained byte-identical through Week 7 (`reports/week7/sequence_build_report.json`). All Week 7 derivatives live under `data/derived/sequences/` and `data/derived/models/week7_gru/`.

---

## 8. Week-by-Week Execution Record

| Week | Objectives | Quantitative Outputs | Key Decisions | Artifacts & Tests |
|---|---|---|---|---|
| **Week 1–2** | Video inventory & telemetry alignment audit | `539` clean files cataloged; CS:GO `334` paired / `21` unlabeled; Val `49.14%` reset spikes | OpenCV backend (no `ffprobe`); fractional resolution ROIs; telemetry rejected as ground truth | `data/derived/manifest.csv`; `reports/week1/week1_closeout.md` |
| **Week 3** | YOLOv8 player/head detector training & held-out eval | CS:GO `0.922` mAP@0.5 (`n=53`); Val `1280` `0.601` single-rec (`n=56`), `0.911` enemy / `0.622` head on D3b (`n=40`) | Selected `valorant_1280/best.pt`; documented Val head recall `<0.40`; D3/D3b training guards | `reports/week3_summary.md`; `data/derived/models/week3/` |
| **Week 4** | Flow calibration, full extraction & clean window assembly | `539` files (`834,738` frames, `0` corrupt); `12,042` 2 s & `5,774` 4 s windows; `clip_zscore_vel` std=`1.0000` | Tuned Farnebäck (`>99.8%` to `60 px`); spectator extension (`121` clips); `29` features, `7` shortcuts excluded | `reports/week4_summary.md`; `windows_{2s,4s}.parquet`; `139/139` tests |
| **Week 5** | Provisional cheat ingestion & domain-mismatch audit | `21` cheat clips (`57,478` frames); `275` 2 s / `167` 4 s windows; `9` CS2 windows isolated | Option B domain ROIs; Hor+ $f_x=0.375W$; overlay gating (`8` clips); `35`-win cap; **0 scoring** | `data/cheat_clips/cheat_clip_provenance.csv`; `153/153` tests |
| **Week 6** | Clean-only one-class baselines, stale audit & gate steps 2–4 | `44` models; IF LOMO `1.21%` @1%; `*_v2` dedup fix (`41` clips); `539`-clip audit found `13/13` expert telecine | Post-hoc `20`-feat primary; **invalidated** W6 `csgo_expert`; fail-closed Gate (a)/(b); `cap_windows_per_source_group` | `reports/week6/part00_03_report.md`; `gate_step4_report.md`; `176/176` tests |
| **Week 7 (P0–3)** | Cadence-normalised sequences & `SmallGRUAutoencoder` | `3` sequence tensors (`30/16 Hz`); `20` GPU checkpoints (`83.88 s`); all embedding probes PASS; expert `0.00%` | Capture-dup removal at any fraction; single `2,971`-param GRU; **STOPPED** at Gate (a) | `reports/week7/part00_03_report.md`; `week7_gru_results.json`; `182/182` tests |

---

## 9. Week 6 Modeling and Evaluation

### 9.1 Experimental Protocol & Post-Hoc Selection Disclosure
All Week 6 models were trained exclusively on clean `train` splits (`seed=42`) using the 20-feature `without_zscores` kinematic set (`configs/week6_frozen.yaml`). Thresholds $\tau_{1\%}$ and $\tau_{5\%}$ were frozen from clean `val` splits. As explicitly recorded in `configs/week6_frozen.yaml:L9–12`, both the 20-feature primary set and the Isolation Forest / Elliptic Envelope hierarchy were selected **post-hoc** after inspecting clean test and `csgo_expert` false-positive rates (`status: PROPOSED_CANDIDATE_AWAITING_USER_CONFIRMATION`). **Zero provisional supervised cheat-vs-clean models were trained.**

### Table 5: Week 6 Primary 20-Feature Clean Test Evaluation (`reports/week6/part00_03_report.md`, Table 4.1)
| Domain | Model | Val $\tau_{1\%}$ / $\tau_{5\%}$ | Test Win FPR @1% [Clopper-Pearson 95% CI] | Test Win FPR @5% [Clopper-Pearson 95% CI] | Test Clip FPR @5% [95% CI] |
|---|---|---:|---:|---:|---:|
| **CS:GO Comp** (`n=1,037`, `46` clips) | Isolation Forest | 0.6301 / 0.5548 | **2.12%** (22) [1.33%, 3.19%] | **8.39%** (87) [6.77%, 10.25%] | 13.04% (6/46) [4.94%, 26.26%] |
| **CS:GO Comp** (`n=1,037`, `46` clips) | Elliptic Envelope | 22,470.98 / 5,315.88 | **2.03%** (21) [1.26%, 3.08%] | **8.10%** (84) [6.51%, 9.94%] | 15.22% (7/46) [6.34%, 28.87%] |
| **CS:GO Comp** (`n=1,037`, `46` clips) | One-Class SVM | 3.0464 / 1.8920 | 4.34% (45) [3.18%, 5.76%] | 7.91% (82) [6.34%, 9.73%] | 8.70% (4/46) [2.42%, 20.79%] |
| **CS:GO Comp** (`n=1,037`, `46` clips) | Feature AE (`32-16`) | 0.1116 / 0.0554 | 1.83% (19) [1.11%, 2.85%] | 8.10% (84) [6.51%, 9.94%] | 8.70% (4/46) [2.42%, 20.79%] |
| **Valorant** (`n=823`, `51` clips) | Isolation Forest | 0.6332 / 0.5782 | **1.34%** (11) [0.67%, 2.38%] | **3.52%** (29) [2.37%, 5.01%] | 1.96% (1/51) [0.05%, 10.45%] |
| **Valorant** (`n=823`, `51` clips) | Elliptic Envelope | 691.20 / 297.70 | 2.31% (19) [1.40%, 3.58%] | 11.42% (94) [9.33%, 13.78%] | 13.73% (7/51) [5.70%, 26.26%] |
| **TeaPearce** (`n=485`, `8` clips) | Isolation Forest | 0.5520 / 0.5139 | **1.44%** (7) [0.58%, 2.95%] | **5.15%** (25) [3.37%, 7.50%] | 25.00% (2/8) [3.19%, 65.09%] |
| **TeaPearce** (`n=485`, `8` clips) | Elliptic Envelope | 558.30 / 292.43 | 1.24% (6) [0.46%, 2.67%] | 4.54% (22) [2.86%, 6.78%] | 0.00% (0/8) [0.00%, 36.94%] |

- **CS:GO LOMO (20-feat, `reports/week6/part00_03_report.md`, Table 4.2):** Isolation Forest achieved **`1.21%`** mean @1% (`0.38%–2.12%`) and `5.27%` @5% (`2.78%–8.39%`); Elliptic Envelope achieved **`1.05%`** mean @1% (`0.22%–2.03%`) and `5.59%` @5%; Feature AE across 3 seeds (`42, 101, 2024`) averaged `1.18%` (`0.90%–1.55%`).
- **Elliptic Envelope Conditioning:** Collinear pairs (`norm_mag_mean` vs. `nominal_ang_speed_mean`, $r=0.999997$) inflated FastMCD condition numbers to `9.32 x 10^7` (CS:GO); dropping the 2 redundant magnitude columns reduced $\kappa$ to `1,532.7` with virtually identical LOMO FPR (`1.08%` vs. `1.05%`).
- **Invalidation of Week 6 `csgo_expert` Skill Benchmark *(INVALIDATED)*:** On `csgo_expert` (`n=330`), Week 6 20-feat models yielded `0.00%` (IF/EE), `32.12%` (OCSVM, `106/330`), and `90.61%` (Feature AE, `299/330`) at @1% (`reports/week6/part00_03_report.md`, Table 3). Because `13/13` `csgo_expert` clips contain `38.8%–48.3%` half-rate telecine duplicates (`16-in-32`, `18.12 Hz` effective), these numbers reflect **capture-cadence corruption** (`clip_log_jerk_over_vel_mean` Cohen's $d = -4.84$), not expert human skill, and are **officially invalidated**.
- **Gate Status:** **Gate (a): `NOT MET`** (`csgo: 1/4`, `valorant: 2/5`); **Gate (b): `MET`** (`21/21` cheat, `28/28` clean).

---

## 10. Week 7 Sequence Design and Results

### 10.1 Cadence-Normalised Sequence Construction (`src/nocturnum/sequence_builder.py`)
To eliminate capture-cadence confounds at the representation level, Week 7 replaced aggregate window statistics with fixed-grid velocity trajectories aligned 1-to-1 with `windows_2s.parquet` (`12,042` rows) and `windows_4s.parquet` (`5,774` rows):
1. **Unconditional Capture-Duplicate Removal:** Remove active-bracketed capture duplicates at **any fraction** while retaining genuine near-static frames.
2. **True Elapsed-Time Rescaling:** Rescale angular velocity by true $\Delta t = \Delta\text{frames} / \text{fps}_{\text{container}}$ (validated $r_x = 0.999975$, $\text{MAE}_x = 0.030^\circ/\text{s}$ vs. direct re-decoding).
3. **Fixed-Grid Resampling:** Linearly interpolate onto `30 Hz` (`60` steps for 2 s, `120` steps for 4 s) and `16 Hz` (`32` steps for 2 s, ablation) with strictly 4 channels: `[ang_vel_x_deg_s, ang_vel_y_deg_s, ang_vel_mag_deg_s, moving_mask]`. Zero `fps`, `dt`, `delta_frames`, `clip_zscore_*`, or `target_*` channels (`reports/week7/sequence_build_report.json`).

### 10.2 `SmallGRUAutoencoder` Architecture & Training (`src/nocturnum/sequence_models.py`)
- **Architecture:** 1-layer unidirectional GRU encoder (`hidden=16`) $\rightarrow$ Linear bottleneck (`16 -> 8`, $z \in \mathbb{R}^8$) $\rightarrow$ 1-layer unidirectional GRU decoder (`hidden=16`) conditioned **only** on $z$ + fixed sinusoidal positional schedule (`(1, T, 16)`) with **no skip connections and no teacher forcing** $\rightarrow$ Linear output (`16 -> 3`) reconstructing `[vx, vy, mag]`. Window anomaly score = mean squared reconstruction error (MSE).
- **Capacity & Compute:** `2,971` parameters (`3`-channel no-mask) / `3,019` parameters (`4`-channel with-mask). Trained with `AdamW(lr=0.001)`, `batch_size=64`, `max_epochs=30`, `patience=5`, train-only `SequenceStandardScaler`. All `20` checkpoints + probes + evaluations completed in **`83.88 s`** on an **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`torch 2.14.1+cu126`, peak VRAM `<= 62.91 MB`).
- **Threshold Rule:** `np.quantile(val_scores, q, method='higher')`; flag iff `score > tau`; `low_resolution_threshold_flag = True` when `n_val < 500`.

### 10.3 Pre-Test Cadence Probes (`reports/week7/week7_gru_results.json`)
![Figure 2: Week 7 Pre-Test Cadence Probes](presentation_defense/charts/chart_cadence_probes.png)  
*Figure 2. Linear probe AUROC predicting `pulldown_present` from raw input sequences vs. `SmallGRUAutoencoder` 8-D latent embeddings (`seed=42`) against the `0.65` FAIL threshold and `0.50` chance baseline (`reports/week7/week7_gru_results.json`).*

- All three domains **PASSED** embedding cadence probes across Primary (`30 Hz` no-mask), With-Mask, and `16 Hz` configurations (`pulldown_present` embedding AUROC `0.5473–0.6018`; `dup_fraction_bucket` `0.5181–0.5570`; CS:GO `source_identity` balanced accuracy `0.3670–0.3718` vs. `0.3333` chance).
- **Input-level warning (non-blocking):** Valorant `30 Hz` raw input sequences scored `0.6719` (no-mask) and `0.6818` (with-mask) on `pulldown_present` (`> 0.65` FAIL), whereas its `z=8` GRU embedding PASSED (`0.5760` / `0.5844`) and `16 Hz` input PASSED (`0.6236`).

### 10.4 Clean Test, LOMO, Ablations & Corrected `csgo_expert` Results *(executed and documented)*
![Figure 3: Week 6 IF vs. Week 7 SmallGRUAutoencoder Clean Test FPR](presentation_defense/charts/chart_week6_vs_week7_fpr.png)  
*Figure 3. Clean test and CS:GO LOMO window FPR at 1% (left) and 5% (right) validation thresholds comparing Week 6 Isolation Forest (20-feat) and Week 7 `SmallGRUAutoencoder` (`30 Hz`, 3-seed mean) (`reports/week6/part00_03_report.md`; `reports/week7/week7_gru_results.json`).*

### Table 6: Week 7 `SmallGRUAutoencoder` Primary (`2s, 30 Hz, no-mask`) & LOMO Results
| Evaluation Split | Denom (Win / Clips) | 3-Seed Win FPR @1% Mean [Range] | Seed 42 Win @1% [95% CI] | 3-Seed Win FPR @5% Mean [Range] | Seed 42 Clip @5% [95% CI] |
|---|---:|---:|---:|---:|---:|
| **CS:GO Comp Test** | 1,037 / 46 | **2.44%** [2.31, 2.51] | 2.51% [1.41, 3.90] | **8.33%** [7.91, 8.78] | 15.22% [6.52, 26.09] |
| **Valorant Test**\* | 823 / 51 | **2.63%** [2.19, 3.04] | 3.04% [1.34, 5.15] | **18.51%** [18.10, 19.20] | 17.65% [7.84, 27.45] |
| **TeaPearce Test**\* | 485 / 8 | **0.00%** [0.00, 0.00] | 0.00% [0.00, 0.76]† | **1.03%** [1.03, 1.03] | 0.00% [0.00, 36.94]† |
| **CS:GO LOMO (s42)** | 7,289 / 286 | **1.26%** [0.49, 2.51] | — | **5.39%** [2.50, 8.78] | 6.08% [0.64, 15.22] |
| **`csgo_expert` 30 Hz (s42)** | 330 / 13 | — | **0.00%** [0.00, 1.11]† | — | **0.00%** [0.00, 24.71]† |
| **`csgo_expert` 16 Hz (s42)** | 330 / 13 | — | **0.00%** [0.00, 1.11]† | — | **0.00%** [0.00, 24.71]† |

*\*Low-resolution validation threshold (`n_val < 500`). †Exact binomial 95% CI at 0 flags; all other CIs are clip-level bootstrap (2,000 resamples).*

![Figure 4: Half-Rate Telecine Confound & Corrected-Input Resolution](presentation_defense/charts/chart_telecine_diagnostic.png)  
*Figure 4. Left: Container vs. effective unique frame rates across clean domains (`csgo_expert` = `18.12 Hz` vs. `32 Hz` container). Right: Invalidated Week 6 `csgo_expert` flag rates vs. Week 7 corrected-input `SmallGRUAutoencoder` (`0.00%` at `30 Hz` and `16 Hz`) (`reports/week7/sequence_build_report.json`; `reports/week7/week7_gru_results.json`).*

![Figure 5: Week 7 One-Factor Ablations](presentation_defense/charts/chart_week7_ablations.png)  
*Figure 5. One-factor ablations (`4s`, `with-mask`, `16 Hz`) at `seed=42` on clean test @1% (`reports/week7/week7_gru_results.json`).*

- **Top-3 Clean Test Outliers (`reports/week7/inspection/top3_clean_test_*_small_gru_seed42.png`):** Visual inspection confirmed all top-flagged windows are legitimate rapid flicks (`261–362 deg/s` in CS:GO; `443–474 deg/s` in Valorant `val_clip_2_1768096231873`; `capture_dup <= 0.46%`). No TeaPearce test window exceeded $\tau_{1\%}$ (`max MSE = 2.47 < 2.82`).
- **Part 4 Status:** **BLOCKED / NOT RUN.** `scripts/eval_week7_part4_cheat_prepared.py` is verified fail-closed (`tests/test_week7_part00_03.py`). Zero cheat evaluation metrics exist.

---

## 11. Discussion and Threats to Validity

| Threat / Limitation | Empirical Mechanism | Specific Claim Affected |
|---|---|---|
| **Unmet Gate (a) (Blocked Part 4)** | Only `1/4` CS:GO and `2/5` Valorant independent clean external creators exist | **No cheat detection claim** (recall, AUROC, or precision) can be made |
| **Single-Player Valorant & Low-Res Val** | `1` player (`Sunain`), `n_val = 177` (`low_resolution_threshold_flag = True`) | Valorant @5% clean test FPR drifts to `18.51%` (GRU) / `3.52%–11.42%` (W6); poor generalization across players |
| **Recording & Noise-Floor Confounds** | Dead-zone zero-flow frames (`< 1e-5`) are `2.0x–3.1x` higher in YouTube cheat clips (`r = -0.8743`, `d = +0.976` CS:GO, `+1.060` Val) | Any uncalibrated cheat-vs-clean comparison risks detecting encoder bitrate/skip-blocks rather than aimbot kinematics |
| **Half-Rate Telecine & Resample Pulldown** | `13/13` `csgo_expert` (`16-in-32`), `285/355` `csgo_competitive` (`30->32`), `6/41` cheat/ext clips (`>5%` cap dup) | Invalidated Week 6 `csgo_expert` benchmark; requires cadence-normalised extraction for all future runs |
| **Nominal / Unverified FOV & Lack of `ffprobe`** | Horizontal FOV assumed via Hor+ (`f_x = 0.375 W`); `ffprobe` absent so packet PTS unverified | Absolute $^\circ/\text{s}$ values are nominal; scale-invariant within-clip ratios remain safer cross-rig |
| **Post-Hoc Selection (Week 6) & Non-Pickle Blocker** | W6 `20`-feat IF/EE selected post-hoc; `.joblib` files cannot be loaded under Week 7 no-pickle guardrail | W6 clean test FPRs carry mild selection optimism; W6 models could not be re-scored on `csgo_expert_dedup` |
| **Interpretation of Anomaly Scores** | One-class models flag distributional rarity (e.g., `474 deg/s` clean flicks) | **A high anomaly score alone never proves cheating** |

---

## 12. Future Work and Decision Gates

### Table 7: Prioritized Experimental Roadmap
| Priority | Experiment / Action | Problem Addressed | Required Inputs & Success Criterion | Dependencies / Approvals |
|---|---|---|---|---|
| **P0 (Gate)** | Expand clean external controls in `data/clean_clips/` & `clean_clip_provenance.csv` | **Gate (a) `NOT MET`** (`csgo: 1/4`, `val: 2/5`) | Add `>= 3` independent clean creators per game; `validate_cheat_provenance.py` reports Gate (a) & (b) `MET` | **Requires Decision 1 A** (user supplies clips) |
| **P1 (Freeze)** | Freeze Week 7 primary model (`2s, 30 Hz, no-mask`, `SmallGRUAutoencoder`) | Lock model before opening cheat test set | Zero post-hoc tuning on cheat data; SHA-256 recorded | **Requires Decision 2 A** |
| **P2 (Part 4)** | Execute `scripts/eval_week7_part4_cheat_prepared.py` | First unbiased measurement of cheat vs. multi-creator clean external anomaly rates | Per-group reporting with seeded `35`-window cap/group (`src/nocturnum/group_sampling.py`); report cheat & external clean FPR side-by-side | Blocked until P0 & P1 |
| **P3 (Independent)** | Non-pickle tabular IF/EE refit on `csgo_expert_dedup_windows_2s.parquet` & `18`-feat de-collinearized EE | Resolves Week 6 `.joblib` non-pickle blocker & MCD conditioning ($\kappa: 9.3\times 10^7 \to 1,533$) | Reproduces W6 clean LOMO within `0.1%` and evaluates `csgo_expert_dedup` cleanly | Can run **independently** of Gate (a) |
| **P4 (Independent)** | Multi-player Valorant clean expansion & `ffprobe` PTS verification | Resolves single-player Valorant bias (`n_val=177`) & unverified packet PTS | `n_val >= 500` across `>= 5` Valorant players; CFR verified at packet level | Can run **independently** of Gate (a) |
| **P5 (Later)** | Cross-game transfer, CS2 Source 2 corpus expansion | Evaluates generalization beyond CS:GO / Valorant | Multi-creator CS2 clean + cheat sets (currently `1` quarantined clip, `9` windows) | Post-Part 4 |

---

## 13. Conclusion, References, and Appendices

### 13.1 Conclusion
Nocturnum demonstrates that rigorous forensic auditing of raw gameplay video is indispensable before behavioral modeling. Empirical evidence invalidated direct telemetry logs, exposed severe capture-source confounds (aspect ratio, static noise floor, overlay contamination, and `16-in-32` half-rate telecine), and motivated a clean-only, cadence-normalised pipeline. At the `2026-12-02` checkpoint (`182/182` tests passing), both Week 6 Isolation Forest (`1.21%` CS:GO LOMO FPR @1%) and Week 7's compact `2,971`-parameter `SmallGRUAutoencoder` (`1.26%` CS:GO LOMO FPR @1%, `0.00%` on corrected-input `csgo_expert`, and passing embedding cadence probes across all three domains) establish a calibrated, reproducible foundation. Resolving Gate (a) with three additional independent clean creators per game is the sole remaining prerequisite to authorized Part 4 evaluation.

### 13.2 References
- **External Literature (Checked & Cited for Methodological Context):**
  1. Cho, K., van Merriënboer, B., Gulcehre, C., et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP 2014. (Basis for GRU architecture.)
  2. Farnebäck, G. (2003). *Two-Frame Motion Estimation Based on Polynomial Expansion*. Scandinavian Conference on Image Analysis (SCIA), pp. 363–370. (Basis for dense optical flow.)
  3. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8*. (Basis for CS:GO and Valorant object detectors.)
  4. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. IEEE International Conference on Data Mining (ICDM), pp. 413–422. (Basis for Week 6 primary tabular detector.)
  5. Pearce, T., & Zhu, J. (2022). *Counter-Strike Deathmatch with Large-Scale Behavioural Cloning*. IEEE Conference on Games (CoG). (Source of TeaPearce HDF5 dataset and mouse-count action codebooks.)
- **Primary Internal Project Artifacts:**
  - `docs/Nocturnum_8_Week_Project_Plan.md`; `docs/PROGRESS.md`
  - `configs/week6_frozen.yaml`; `configs/detection.yaml`; `src/nocturnum/features.py`; `src/nocturnum/sequence_builder.py`; `src/nocturnum/sequence_models.py`; `src/nocturnum/group_sampling.py`
  - `reports/week1/week1_closeout.md`; `reports/week3_summary.md`; `reports/week4_summary.md`
  - `reports/week6/part00_03_report.md`; `reports/week6/closeout2_lomo_and_ee_audit.json`; `reports/week6/gate_step4_report.md`
  - `reports/week7/part00_03_report.md`; `reports/week7/sequence_build_report.json`; `reports/week7/week7_gru_results.json`; `reports/week7/pytest_week7_output.txt`

---

### Appendix A: Reproducibility Checklist & Key Artifact Index
- **Deterministic Seeds:** `42` (primary across Weeks 3–7); `43, 44` (Week 7 multi-seed stability); `101, 2024` (Week 6 AE LOMO seed stability).
- **Hardware & Software:** Windows, Python 3.13 (`.\venv\Scripts\python.exe`), NVIDIA GeForce RTX 3050 6GB Laptop GPU, `torch 2.14.1+cu126`, `numpy 2.5.4`, `pandas 2.3.3`, `scikit-learn 1.9.1`, `opencv-python 4.14.0`, `scipy 1.18.1`, `ultralytics 8.4.199`.
- **Frozen SHA-256 Hashes (`reports/week7/sequence_build_report.json`):**
  - `configs/week6_frozen.yaml`: `bc9f87e6bccafcd47cff72cf99849a9e0fbb226fdb2e4f2a3b0f29aa4d65dcf8`
  - `data/derived/models/week6/models_manifest.json`: `4b3993e52e978abfe00514490280c1e8d973432d9b088c03f09b0ba8a0b0b65f`
  - `data/derived/windows/windows_2s.parquet`: `ff56c5006d469a7dbc2d960ec7c89526c2df6b1ef471e6f5c5f8e654dde3be96`
  - `data/derived/windows/windows_4s.parquet`: `899dd93288bb0afe83bb94c27638b21108ae196d1b294c84752c61e992795586`
- **Verification Command:** `.\venv\Scripts\pytest.exe -q` $\rightarrow$ `182 passed in 9.44s` (`reports/week7/pytest_week7_output.txt`).

### Appendix B: Discrepancy Log (`RESOLVED` and `OPEN`)
| ID | Discrepancy | Conflicting Sources | Resolution / Status |
|---|---|---|---|
| **D1** | CS:GO frame count (`612,690` vs. `612,335`) | `manifest.csv` vs. flow parquets | **RESOLVED:** $612,690 - 355\text{ clips} = 612,335$ frame-pair flow rows (`reports/week4_summary.md`, Sec. 2) |
| **D2** | Week 6 `csgo_expert` & LOMO numbers (`PROGRESS.md` Closeout 1 vs. Closeout 2) | `docs/PROGRESS.md:L123` (`96.7%` AE, `22.1%` OCSVM, `1.14%` IF LOMO) vs. `reports/week6/part00_03_report.md` (`90.61%`, `32.12%`, `1.21%`) | **RESOLVED:** Closeout 2 regenerated 20-feat values supersede Closeout 1; all W6 `csgo_expert` numbers subsequently **INVALIDATED** by telecine |
| **D3** | Window moving-frame threshold (`0.30` vs. `0.50`) | Step 3 prose (`0.30`) vs. code (`0.50`) | **RESOLVED:** Code enforces `0.50` (`reports/week6/gate_step4_report.md`, Task 5) |
| **D4** | Week 5 v1 (`275`/`167`) vs. Step 4 v2 (`274`/`170`) cheat window counts | `windows_*_cheat.parquet` vs. `*_v2.parquet` | **RESOLVED:** Full-clip `>10%` trigger in v2 fixed 500-frame prefix bug; both preserved (`reports/week6/gate_step4_report.md`, Task 1) |
| **D5** | Week 7 plan (4 models @ 60 Hz + transfer) vs. execution (1 GRU @ 30 Hz clean-only) | `docs/Nocturnum_8_Week_Project_Plan.md` vs. `reports/week7/part00_03_report.md` | **RESOLVED:** Followed narrowed Week 7 prompt |
| **D6** | Valorant decoded-vs-flow frame reconciliation table | `reports/week4_summary.md` (CS:GO tabulated; Valorant not separately tabulated) | **OPEN:** Requires summing `manifest.csv` vs. `126` Valorant parquets |
| **D7** | Valorant `30 Hz` input `pulldown_present` probe (`0.6719` / `0.6818` > `0.65`) | `reports/week7/week7_gru_results.json` | **OPEN (non-blocking):** GRU embedding PASSED (`0.5760` / `0.5844`); monitor in Part 4 |
| **D8** | Week 6 `.joblib` models cannot score `csgo_expert_dedup` under no-pickle rule | `reports/week7/week7_gru_results.json` | **OPEN:** Blocked by guardrail; requires optional non-pickle tabular refit |

### Appendix C: Missing Evidence Needed to Finalize Unresolved Claims
1. **Three additional independent clean creators per game** (CS:GO and Valorant) in `data/clean_clips/` and `clean_clip_provenance.csv` to satisfy **Gate (a)** and unlock Part 4 cheat evaluation.
2. **Exploratory `*_v2` window ingestion** for the `8` newly appended clean external clips (`clean_ext_csgo_11..14`, `clean_ext_valorant_11..14`).
3. **Packet-level PTS verification** via `ffprobe` (currently unavailable on `PATH`) to upgrade CFR verification from OpenCV-inferred to container-verified.
4. **Per-clip Valorant decoded-vs-flow frame reconciliation** (matching CS:GO Table 1 in `reports/week4_summary.md`).
5. **User confirmation of `configs/week6_frozen.yaml` and Week 7 `SmallGRUAutoencoder` (`2s, 30 Hz, no-mask`)** prior to running Part 4.
