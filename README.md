<div align="center">

<h1>NOCTURNUM</h1>
<p><strong>Video-Only Behavioral Modeling of Human Aiming Kinematics in CS:GO &amp; Valorant</strong></p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.14.1%2Bcu126-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch CUDA"></a>
  <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/YOLOv8n-Object%20Detection-00BFA5?style=for-the-badge" alt="YOLOv8n"></a>
  <a href="reports/week7/pytest_week7_output.txt"><img src="https://img.shields.io/badge/pytest-182%20passed-0D9488?style=for-the-badge&logo=pytest&logoColor=white" alt="182 Passed"></a>
  <a href="reports/week7/part00_03_report.md"><img src="https://img.shields.io/badge/Part%204%20Gate-BLOCKED%20(Gate%20a)-DC2626?style=for-the-badge" alt="Part 4 Blocked"></a>
</p>

<p>
  <a href="reports/Nocturnum_Technical_Research_Report.pdf"><strong>Research Report (PDF)</strong></a> &nbsp;&bull;&nbsp;
  <a href="reports/Nocturnum_Technical_Research_Report.md"><strong>Research Report (MD)</strong></a> &nbsp;&bull;&nbsp;
  <a href="reports/presentation_defense/Nocturnum_Research_Defense_Deck.pptx"><strong>Defense Deck (PPTX)</strong></a> &nbsp;&bull;&nbsp;
  <a href="docs/PROGRESS.md"><strong>Decision Log</strong></a> &nbsp;&bull;&nbsp;
  <a href="reports/week7/part00_03_report.md"><strong>Week 7 Checkpoint</strong></a>
</p>

<br/>

<table>
  <tr>
    <td align="center"><strong>834,738</strong><br/><sub>Clean Frames Audited</sub></td>
    <td align="center"><strong>12,042</strong><br/><sub>Aligned 2 s Windows</sub></td>
    <td align="center"><strong>2,971</strong><br/><sub>SmallGRU Parameters</sub></td>
    <td align="center"><strong>1.26%</strong><br/><sub>CS:GO LOMO FPR @1%</sub></td>
    <td align="center"><strong>0.00%</strong><br/><sub>Corrected Expert FPR</sub></td>
    <td align="center"><strong>182 / 182</strong><br/><sub>Guardrail Tests</sub></td>
  </tr>
</table>

</div>

---

## Overview

**Nocturnum** investigates a core research question in game security and behavioral modeling:

> *Can raw first-person gameplay video alone—without kernel-level anti-cheat drivers or game-engine telemetry—support calibrated, cadence-invariant one-class models of human aiming kinematics?*

Human aiming exhibits distinct motor-control dynamics: ballistic flicks followed by closed-loop visual micro-corrections. Rather than training a naive supervised `cheat vs. clean` classifier (which trivially memorizes YouTube compression, static noise floor, or 4:3 vs. 16:9 aspect ratios), Nocturnum enforces:
- **Zero cheat data** in feature scaling, model training, hyperparameter tuning, or threshold calibration.
- **Cadence-normalised trajectories** that remove capture duplicates at any fraction while preserving genuine motionless holds.
- **Pre-test linear cadence probes** verifying that learned latent representations do not encode capture pulldown or source identity.
- **Fail-closed provenance gates** blocking cheat evaluation (`Part 4`) until multi-creator clean external controls are complete.

> [!IMPORTANT]
> **Scientific Scope:** Nocturnum outputs continuous window-level anomaly scores calibrated to clean validation `1%` and `5%` false-positive thresholds. **A high anomaly score indicates statistical novelty relative to clean training data—never proof of cheating.** Zero cheat windows have been scored (`Part 4` is strictly blocked by Gate (a)).

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Gameplay Video<br/>(Read-Only)"] --> B["Cadence Audit<br/>Remove Capture Dups<br/>True dt = dF / fps"]
    B --> C["Domain-Specific ROI<br/>Tuned Farnebäck Flow<br/>(&gt;99.8% to 60 px)"]
    C --> D["Optional YOLOv8n<br/>Stride 2 + Head Fallback<br/>(OFF on ESP / Menus)"]
    D --> E["Quality Gates<br/>Moving &ge; 50%<br/>Spectator Cut Ext."]
    E --> F["Grouped Splits<br/>Steam ID / Match / Session<br/>Zero Window Leakage"]
    F --> G1["Week 6 Tabular<br/>20-Feat Kinematics<br/>IF / EE / OCSVM / AE"]
    F --> G2["Week 7 Sequences<br/>30 Hz &amp; 16 Hz Grids<br/>SmallGRU (2,971 params)"]
    G1 --> H["Clean Val Calibration<br/>1% &amp; 5% FPR + LOMO"]
    G2 --> H
    H --> I["Fail-Closed Gate (a)<br/>Part 4 Blocked Until<br/>Multi-Creator Controls Met"]
```

---

## Visual Results & Empirical Highlights

### 1. Clean-Only Benchmarks: Week 6 Isolation Forest vs. Week 7 `SmallGRUAutoencoder`

<p align="center">
  <img src="reports/presentation_defense/charts/chart_week6_vs_week7_fpr.png" alt="Week 6 vs Week 7 Clean Test FPR" width="92%"/>
</p>

| Model & Feature Representation | Evaluation Split (Denominator) | Window FPR @1% | Window FPR @5% | Status |
|---|---|---:|---:|---|
| **Week 6 Isolation Forest** (`20`-feat) | CS:GO LOMO (`3` folds, `7,289` win / `286` clips) | **1.21%** `[0.38, 2.12]` | **5.27%** `[2.78, 8.39]` | Verified Clean |
| **Week 6 Elliptic Envelope** (`20`-feat) | CS:GO LOMO (`3` folds, `7,289` win / `286` clips) | **1.05%** `[0.22, 2.03]` | **5.59%** `[3.16, 8.10]` | Verified Clean |
| **Week 7 `SmallGRUAutoencoder`** (`2,971` params) | CS:GO LOMO (`seed=42`, `7,289` win / `286` clips) | **1.26%** `[0.49, 2.51]` | **5.39%** `[2.50, 8.78]` | Verified Clean |
| **Week 7 `SmallGRUAutoencoder`** (`3`-seed mean) | CS:GO Comp Test (`1,037` win / `46` clips) | **2.44%** `[2.31, 2.51]` | **8.33%** `[7.91, 8.78]` | Verified Clean |
| **Week 7 `SmallGRUAutoencoder`** (`3`-seed mean) | Valorant Test (`823` win / `51` clips)\* | **2.63%** `[2.19, 3.04]` | **18.51%** `[18.10, 19.20]` | Verified Clean\* |
| **Week 7 `SmallGRUAutoencoder`** (`3`-seed mean) | TeaPearce Test (`485` win / `8` clips)\* | **0.00%** `[0.00, 0.00]` | **1.03%** `[1.03, 1.03]` | Verified Clean\* |

<sub>*Valorant (`n_val=177`) and TeaPearce (`n_val=425`) are explicitly flagged `low_resolution_threshold_flag=True` (`n_val < 500`).</sub>

---

### 2. Half-Rate Telecine Discovery & Corrected-Input Resolution

Auditing stored optical flow across all `539` clean clips uncovered that `13/13` `csgo_expert` clips suffered **16-in-32 half-rate telecine** (`43.38%` median duplicate frames, `18.12 Hz` effective unique FPS), which corrupted fixed-$\Delta t$ derivatives and caused Week 6's MLP Autoencoder to flag `90.61%` of windows. Removing capture duplicates and rescaling by true $\Delta t$ (validated `r_x = 0.999975`, `MAE = 0.030 deg/s` vs. raw video re-decoding) dropped `SmallGRUAutoencoder` to **`0.00%` (`0/330` windows, `0/13` clips)** at both `30 Hz` and `16 Hz`.

<p align="center">
  <img src="reports/presentation_defense/charts/chart_telecine_diagnostic.png" alt="Half-Rate Telecine Diagnostic" width="92%"/>
</p>

---

### 3. Pre-Test Cadence Probes & Dataset Map

Before opening any clean test split, linear probes verified that the `8`-D GRU bottleneck strips out capture pulldown across all three domains (`pulldown_present` embedding AUROC `0.5473–0.6018 < 0.65` FAIL threshold).

<p align="center">
  <img src="reports/presentation_defense/charts/chart_cadence_probes.png" alt="Week 7 Pre-Test Cadence Probes" width="92%"/>
</p>

<p align="center">
  <img src="reports/presentation_defense/charts/chart_dataset_map.png" alt="Dataset Map" width="92%"/>
</p>

---

## Five Evidence-Driven Course Corrections

| Stage | Original Assumption | Empirical Evidence | Course Correction |
|---|---|---|---|
| **1. Input Signal** | Frame-aligned mouse telemetry + `60 Hz` video | Valorant `49.14%` reset spikes (`r = -0.0023`); CS:GO `0/20` significant lag matches; Expert `tick = 0` | Pivoted to **video-only optical flow** (+ `MOUSE_L` flag in Valorant) |
| **2. Motion & ROI** | Default Farnebäck; uniform central ROI | Saturates `>= 40 px/frame`; `4:3` vs. `16:9` HUD mismatch | **Tuned Farnebäck** (`>99.8%` to `60 px`) + **Option B domain ROIs** + Hor+ $f_x = 0.375 W$ |
| **3. Expert Benchmark** | `csgo_expert` as high-skill FPR test | `13/13` clips had `38.8%–48.3%` capture duplicates (`16-in-32` telecine) | **Invalidated** Week 6 expert numbers; built Week 7 **cadence-normalised sequences** |
| **4. Deep Modeling** | 4 high-capacity models (LSTM, GRU, CNN, Transformer) @ `60 Hz` | Small clean `n_train` (`680–3,682`); Week 6 MLP-AE overfit | Narrowed to single **`2,971`-param `SmallGRUAutoencoder`** (`83.88 s` total for `20` GPU runs) |
| **5. Cheat Eval** | Direct supervised cheat-vs-clean AUROC | `2.0x–3.1x` dead-zone noise-floor gap (`r = -0.8743`); single-player Valorant | **Clean-only one-class** + **fail-closed Gate (a)/(b)** blocking Part 4 until multi-creator controls exist |

---

## Technical Specifications (Expandable)

<details>
<summary><strong>Model Architecture &amp; Feature Schema (Click to expand)</strong></summary>

- **Week 6 Primary Tabular Features (`20` kinematics, `without_zscores`):** `clip_log_jerk_over_vel_{mean,std}`, `clip_acc_{mean,std,p95}`, `clip_jerk_{mean,std,p95}`, `clip_peak_over_med_{mean,p95}`, `clip_max_over_med`, `norm_med_{dx,dy}_mean`, `norm_mag_{mean,std,p95}`, `nominal_ang_speed_{mean,median,p95}`, `reversal_rate_per_sec`. Seven domain shortcuts (`fps`, `resolution_group`, `flow_estimator`, `teammate_ambiguity`, `head_source_*_frac`) are strictly excluded by unit test.
- **Week 7 Sequence Channels (strictly `4`):** `["ang_vel_x_deg_s", "ang_vel_y_deg_s", "ang_vel_mag_deg_s", "moving_mask"]` (`13` forbidden channels verified absent).
- **`SmallGRUAutoencoder` (`src/nocturnum/sequence_models.py`):**
  - **Encoder:** 1-layer unidirectional GRU (`hidden_dim=16`) $\to$ final state projected via `Linear(16, 8)`.
  - **Decoder:** 1-layer unidirectional GRU (`hidden_dim=16`) conditioned strictly on latent `z` + fixed sinusoidal time schedule (`no skip connections`, `no teacher forcing`) $\to$ `Linear(16, 3)` reconstructing `[vx, vy, mag]`.
  - **Scoring:** Mean Squared Reconstruction Error (MSE); thresholds frozen on clean validation (`np.quantile(..., method='higher')`, flag iff `score > tau`).
  - **Training:** `AdamW(lr=0.001)`, `batch_size=64`, `max_epochs=30`, `patience=5`, `RTX 3050 6 GB Laptop GPU` (`<= 62.91 MB` peak VRAM).

</details>

<details>
<summary><strong>Gate Status &amp; Reproducibility Audit (Click to expand)</strong></summary>

| Audit Check | Status | Verified Evidence |
|---|---|---|
| **Gate (a) — Independent Clean Creators** | **NOT MET** | `csgo: 1/4` (`AJ \| CS2`); `valorant: 2/5` (`ChaoticCoffee`, `dessirous`) |
| **Gate (b) — Valid Creator Provenance** | **MET** | `21/21` cheat clips &amp; `28/28` clean clips have human-verified `creator_channel` |
| **Part 4 Fail-Closed Script** | **VERIFIED** | `scripts/eval_week7_part4_cheat_prepared.py` exits non-zero while Gate (a) is NOT MET |
| **Frozen Week 4/6 Immutability** | **UNCHANGED** | SHA-256 verified on `configs/week6_frozen.yaml`, `models_manifest.json`, `windows_{2s,4s}.parquet` |
| **Full Test Suite** | **182 PASSED, 0 FAILED** | `reports/week7/pytest_week7_output.txt` (`9.44 s`) |

</details>

<details>
<summary><strong>Repository Directory Map (Click to expand)</strong></summary>

```text
Nocturnum/
├── configs/
│   ├── paths.yaml                      # Local raw dataset roots
│   ├── detection.yaml                  # YOLOv8n CS:GO (640) & Valorant (1280) profiles
│   └── week6_frozen.yaml               # Proposed Week 6 20-feat candidate config (SHA-256 guarded)
├── src/nocturnum/
│   ├── probe.py                        # Read-only video inventory & resolution_group presets
│   ├── labels.py                       # Telemetry & HDF5 codebook loaders
│   ├── detection_data.py               # dHash deduplication & grouped YOLO split guards
│   ├── train_detector.py               # YOLOv8 trainer with D3/D3b held-out test guard
│   ├── features.py                     # 29 model features & 7 strictly excluded domain shortcuts
│   ├── group_sampling.py               # Deterministic seeded 35-window/group sampler for Part 4
│   ├── sequence_builder.py             # Cadence-normalised 30 Hz / 16 Hz sequence builder
│   └── sequence_models.py              # SmallGRUAutoencoder (2,971 params) & JSON scaler
├── scripts/
│   ├── build_week7_sequences.py        # Builds aligned 2s/4s 30 Hz & 16 Hz sequence tensors
│   ├── run_week7_gru_parts2_3.py       # End-to-end GPU training, cadence probes, LOMO & diagnostics
│   ├── eval_week7_part4_cheat_prepared.py  # Fail-closed Part 4 script (blocks while Gate a NOT MET)
│   └── validate_cheat_provenance.py    # Enforces Gate (a) & Gate (b) provenance rules
├── tests/                              # 182 automated unit, leakage, SHA-256 & gate tests
├── docs/
│   ├── PROGRESS.md                     # Complete decision & milestone log (Weeks 1–7)
│   └── Nocturnum_8_Week_Project_Plan.md
└── reports/
    ├── Nocturnum_Technical_Research_Report.pdf
    ├── Nocturnum_Technical_Research_Report.md
    ├── presentation_defense/Nocturnum_Research_Defense_Deck.pptx
    └── week1/ ... week7/               # Full weekly audit reports, JSON metrics & contact sheets
```

</details>

---

## Quickstart & Reproducibility

```powershell
# 1. Run the full 182-test guardrail, leakage, SHA-256 & gate suite
.\venv\Scripts\pytest.exe -q

# 2. Build Week 7 cadence-normalised sequences (30 Hz & 16 Hz)
.\venv\Scripts\python.exe scripts\build_week7_sequences.py

# 3. Train & evaluate all 20 SmallGRUAutoencoder checkpoints on CUDA GPU (~84 s on RTX 3050)
.\venv\Scripts\python.exe scripts\run_week7_gru_parts2_3.py

# 4. Verify the fail-closed Part 4 gate (exits non-zero while Gate (a) is NOT MET)
.\venv\Scripts\python.exe scripts\eval_week7_part4_cheat_prepared.py
```

---

## Roadmap to Part 4

- [x] **Weeks 1–4:** Telemetry audit, tuned Farnebäck calibration, YOLOv8 detectors, `834,738`-frame extraction & `12,042` clean windows
- [x] **Week 5:** Provisional ingestion of `21` cheat clips, Option B domain ROIs, overlay gating & CS2 quarantine (`0` scoring)
- [x] **Week 6:** Clean-only one-class baselines (`IF`, `EE`, `OCSVM`, `MLP-AE`), LOMO CV, `*_v2` dedup fix & telecine audit
- [x] **Week 7 (Parts 0–3):** Cadence-normalised sequences, `SmallGRUAutoencoder` (`20` checkpoints), cadence probes & corrected `csgo_expert` (`0.00%`)
- [ ] **P0 — Satisfy Gate (a):** Add `3` more independent clean creators per game (`CS:GO: 1/4 -> 4/4`, `Valorant: 2/5 -> 5/5`)
- [ ] **P1 — Freeze & Run Part 4:** Execute `scripts/eval_week7_part4_cheat_prepared.py` with per-group reporting (`35`-window cap/group)

---

## References & Citation

- **Farnebäck, G. (2003).** *Two-Frame Motion Estimation Based on Polynomial Expansion.* SCIA 2003.
- **Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008).** *Isolation Forest.* IEEE ICDM.
- **Cho, K., et al. (2014).** *Learning Phrase Representations using RNN Encoder–Decoder.* EMNLP.
- **Pearce, T., & Zhu, J. (2022).** *Counter-Strike Deathmatch with Large-Scale Behavioural Cloning.* IEEE CoG.
- **Jocher, G., et al. (2023).** *Ultralytics YOLOv8.*

```bibtex
@misc{nocturnum2026,
  title  = {Nocturnum: Video-Only Behavioral Modeling of Human Aiming Kinematics in CS:GO and Valorant},
  year   = {2026},
  note   = {Checkpoint: Weeks 1--7 (Parts 0--3) Clean-Only Modeling and Cadence-Normalised Sequence Analysis}
}
```
