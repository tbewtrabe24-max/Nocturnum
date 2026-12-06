<div align="center">

# NOCTURNUM
### Video-Only Behavioral Modeling of Human Aiming Kinematics in CS:GO & Valorant

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu126-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-182%20passed-0D9488?style=flat-square)](reports/week7/pytest_week7_output.txt)
[![Part 4 Gate](https://img.shields.io/badge/Part%204%20Cheat%20Eval-BLOCKED%20(Gate%20a)-DC2626?style=flat-square)](reports/week7/part00_03_report.md)
[![License: Research](https://img.shields.io/badge/Status-Weeks%201--7%20(Parts%200--3)%20Complete-2563EB?style=flat-square)](docs/PROGRESS.md)

*Can raw first-person gameplay video—without kernel drivers or game-engine telemetry—support calibrated, cadence-invariant one-class models of human aiming?*

[Technical Research Report (PDF)](reports/Nocturnum_Technical_Research_Report.pdf) • [Technical Report (MD)](reports/Nocturnum_Technical_Research_Report.md) • [Defense Deck (PPTX)](reports/presentation_defense/Nocturnum_Research_Defense_Deck.pptx) • [Progress Log](docs/PROGRESS.md)

</div>

---

## Why Nocturnum Exists

Modern FPS anti-cheat systems rely on invasive kernel-level drivers or proprietary server-side telemetry. Neither is transparent, portable across titles, or usable for post-hoc analysis of standard VODs.

**Nocturnum** treats aiming as a **video-derived motor-control signal**: human aiming combines ballistic flicks with closed-loop micro-corrections, while aimbots perturb velocity, acceleration, and jerk profiles. Rather than rushing into a confounded supervised `cheat vs. clean` classifier (which would trivially memorize YouTube compression or aspect ratio), Nocturnum enforces **clean-only one-class anomaly modeling**, **cadence normalisation**, and **fail-closed provenance gates**.

> **Scientific Scope Disclaimer:** Nocturnum outputs continuous window-level anomaly scores calibrated to clean validation 1% and 5% false-positive thresholds. **A high anomaly score indicates statistical novelty relative to clean training data—never proof of cheating.** Zero cheat windows have been scored yet (`Part 4` is intentionally blocked by Gate (a)).

---

## End-to-End Architecture

```mermaid
flowchart LR
    A["Raw Gameplay Video<br/>(Read-Only)"] --> B["Cadence Audit<br/>Remove Capture Dups<br/>True dt = dF / fps"]
    B --> C["Domain-Specific ROI<br/>Tuned Farnebäck Flow<br/>(&gt;99.8% to 60 px)"]
    C --> D["Optional YOLOv8n<br/>Stride 2 + Head Fallback<br/>(OFF on ESP/Menus)"]
    D --> E["Quality Gates<br/>Moving &ge; 50%<br/>Spectator Cut Ext."]
    E --> F["Grouped Splits<br/>Steam ID / Match / Session<br/>Zero Window Leakage"]
    F --> G1["Week 6 Tabular<br/>20-Feat Kinematics<br/>IF / EE / OCSVM / AE"]
    F --> G2["Week 7 Sequences<br/>30 Hz &amp; 16 Hz Grids<br/>SmallGRU (2,971 params)"]
    G1 --> H["Clean Val Calibration<br/>1% &amp; 5% FPR + LOMO"]
    G2 --> H
    H --> I["Fail-Closed Gate (a)<br/>Part 4 Blocked Until<br/>Multi-Creator Controls Met"]
```

---

## Headline Verified Findings

| Milestone / Model | Evaluation Split (Denominator) | Window FPR @1% | Window FPR @5% | Status |
|---|---|---:|---:|---|
| **Week 6 Isolation Forest** (`20`-feat) | CS:GO LOMO (`3` folds, `7,289` win / `286` clips) | **1.21%** `[0.38, 2.12]` | **5.27%** `[2.78, 8.39]` | Verified Clean |
| **Week 6 Elliptic Envelope** (`20`-feat) | CS:GO LOMO (`3` folds, `7,289` win / `286` clips) | **1.05%** `[0.22, 2.03]` | **5.59%** `[3.16, 8.10]` | Verified Clean |
| **Week 7 `SmallGRUAutoencoder`** (`2,971` params) | CS:GO LOMO (`seed=42`, `7,289` win / `286` clips) | **1.26%** `[0.49, 2.51]` | **5.39%** `[2.50, 8.78]` | Verified Clean |
| **Week 7 `SmallGRUAutoencoder`** (`3`-seed mean) | CS:GO Comp Test (`1,037` win / `46` clips) | **2.44%** `[2.31, 2.51]` | **8.33%** `[7.91, 8.78]` | Verified Clean |
| **Week 7 `SmallGRUAutoencoder`** (`3`-seed mean) | Valorant Test (`823` win / `51` clips)\* | **2.63%** `[2.19, 3.04]` | **18.51%** `[18.10, 19.20]` | Verified Clean\* |
| **Week 7 `SmallGRUAutoencoder`** (`3`-seed mean) | TeaPearce Test (`485` win / `8` clips)\* | **0.00%** `[0.00, 0.00]` | **1.03%** `[1.03, 1.03]` | Verified Clean\* |
| **Corrected `csgo_expert` Diagnostic** (`30 Hz` & `16 Hz`) | `csgo_expert` (`330` win / `13` clips) | **0.00%** (`0/330`) | **0.00%** (`0/330`) | Corrected Diagnostic |

*\*Valorant (`n_val=177`) and TeaPearce (`n_val=425`) are flagged `low_resolution_threshold_flag=True` (`n_val < 500`).*

---

## Five Evidence-Driven Course Corrections

What makes this project interesting is not just the final models, but **what empirical auditing caught before modeling**:

1. **Telemetry Failed Ground-Truth Checks (Weeks 1–2):** Valorant mouse logs had `±0.6` cursor-reset spikes in `49.14%` of frames (`r = -0.0023`); CS:GO Competitive had `0/20` significant clips in a `±90 s` 50-permutation lag test; CS:GO Expert had all-zero timestamps. **Pivot:** Video-only optical flow.
2. **Optical Flow Saturated on Fast Flicks (Week 4):** Default Farnebäck collapsed at `>= 40 px/frame` (missing `200–300 deg/s` CS:GO flicks). **Fix:** Domain-tuned multi-scale Farnebäck (`levels=5, winsize=25/31`) achieving `>99.8%` tracking accuracy up to `60+ px`.
3. **Half-Rate Telecine Invalidated the Week 6 Expert Benchmark (Week 6 $\to$ 7):** Auditing stored flow across all `539` clean clips revealed `13/13` `csgo_expert` clips had `43.38%` median duplicate frames (`16-in-32` telecine, `18.12 Hz` effective), explaining Week 6's `90.61%` MLP-AE collapse. **Fix:** Unconditional capture-duplicate removal + true $\Delta t$ rescaling (validated `r_x = 0.999975`, `MAE = 0.030 deg/s` vs. raw re-decoding) dropped `csgo_expert` FPR to **`0.00%` (`0/330`)**.
4. **Compact Bottleneck Beat High-Capacity Models (Week 7):** With `680–3,682` clean training windows per domain, a `2,971`-parameter unidirectional `SmallGRUAutoencoder` (`h=16, z=8`, no skip connections, no teacher forcing) trained all `20` checkpoints in **`83.88 s`** on an **RTX 3050 6 GB Laptop GPU** (`<= 63 MB` VRAM) and **passed all pre-test embedding cadence probes** (`pulldown_present` AUROC `0.5608–0.5760 < 0.65`).
5. **Fail-Closed Provenance Gates Prevented Confounded Cheat Claims (Weeks 5–7):** Cheat clips (`16:9`, `60 fps`, YouTube re-encoded) have `2.0x–3.1x` more dead-zone zero-flow frames than clean local captures. **Gate (b)** is **`MET`** (`21/21` cheat, `28/28` clean valid creators), while **Gate (a)** remains **`NOT MET`** (`csgo: 1/4`, `valorant: 2/5` independent clean creators), keeping `scripts/eval_week7_part4_cheat_prepared.py` fail-closed.

---

## Repository Structure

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

---

## Reproducibility & Quickstart

```powershell
# 1. Verify the full guardrail, leakage, SHA-256 & gate test suite (182/182 passing)
.\venv\Scripts\pytest.exe -q

# 2. Rebuild Week 7 cadence-normalised sequences (requires clean derived flow parquets)
.\venv\Scripts\python.exe scripts\build_week7_sequences.py

# 3. Train & evaluate all 20 SmallGRUAutoencoder checkpoints on CUDA GPU (~84s on RTX 3050)
.\venv\Scripts\python.exe scripts\run_week7_gru_parts2_3.py

# 4. Verify fail-closed Part 4 gate (exits non-zero while Gate (a) is NOT MET)
.\venv\Scripts\python.exe scripts\eval_week7_part4_cheat_prepared.py
```

---

## Next Steps to Unlock Part 4
1. **Satisfy Gate (a):** Add `3` more independent clean creators per game (`CS:GO: 1/4 -> 4/4`, `Valorant: 2/5 -> 5/5`) to `data/clean_clips/` and `clean_clip_provenance.csv`.
2. **Freeze Week 7 Candidate:** Lock `SmallGRUAutoencoder` (`2s, 30 Hz, no-mask`) alongside Week 6 Isolation Forest.
3. **Run Controlled Part 4 Evaluation:** Report per-group anomaly rates (`35`-window cap/group, `seed=42`) side-by-side against multi-creator clean external controls.

---

## References
- **Farnebäck (2003)** — *Two-Frame Motion Estimation Based on Polynomial Expansion* (SCIA).
- **Liu, Ting & Zhou (2008)** — *Isolation Forest* (IEEE ICDM).
- **Cho et al. (2014)** — *Learning Phrase Representations using RNN Encoder–Decoder* (EMNLP).
- **Pearce & Zhu (2022)** — *Counter-Strike Deathmatch with Large-Scale Behavioural Cloning* (IEEE CoG).
- **Jocher et al. (2023)** — *Ultralytics YOLOv8*.
