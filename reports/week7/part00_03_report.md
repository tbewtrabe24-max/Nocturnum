# Nocturnum — Week 7 (Parts 0–3) Clean-Only Sequence Modeling Report

**Date:** 2026-12-02  
**Hardware:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`torch 2.14.1+cu126`, `CUDA available: True`)  
**Guardrails:** Zero cheat data read, trained, tuned, or evaluated; zero pickle/joblib loading; frozen Week 4 parquets, Week 6 models, `configs/week6_frozen.yaml`, and `cheat_clip_provenance.csv` verified untouched via SHA-256.

---

## 1. Executive Summary & Part Status

1. Appended 8 newly added clean external clips (`4` CS:GO from `AJ | CS2`, `4` Valorant from `dessirous`) to `data/clean_clips/clean_clip_provenance.csv` (`28` total clean rows) and confirmed via Part 0 readiness check that **Gate (a) remains `NOT MET`** (`csgo: 1/4`, `valorant: 2/5`) while **Gate (b) is `MET`** (`21/21` cheat, `28/28` clean).
2. Built cadence-normalised per-window sequences aligned 1-to-1 with `windows_2s.parquet` (`12,042` rows) and `windows_4s.parquet` (`5,774` rows) at `30 Hz` and `16 Hz`, removing capture duplicates at any fraction while keeping near-static frames and rescaling angular velocity by true `delta_frames / fps` (validated `r_x = 0.999975`, `MAE = 0.030 deg/s` against direct unique-frame re-decode).
3. Trained the single `SmallGRUAutoencoder` (`1-layer GRU enc h=16 -> z=8 -> 1-layer GRU dec h=16 + fixed sinusoidal schedule -> 3ch MSE`, `2,971` params no-mask / `3,019` params with-mask) on GPU across all 3 domains (`seeds 42, 43, 44`), one-factor ablations (`4s`, `with-mask`, `16 Hz`), and CS:GO LOMO folds (`20` checkpoints total in `83.88 s`).
4. All 3 domains **PASSED** the embedding cadence probe (`pulldown_present` AUROC `0.5608–0.5760`, `dup_fraction_bucket` AUROC `0.5181–0.5570`); on clean test, `SmallGRUAutoencoder` achieved `2.44%` (`csgo_competitive`), `2.63%` (`valorant`), and `0.00%` (`teapearce`) window FPR at the 1% threshold, `1.26%` mean CS:GO LOMO FPR at 1%, and **`0.00%` FPR (`0/330` windows, `0/13` clips)** on the corrected-input `csgo_expert` diagnostic at both `30 Hz` and `16 Hz`.
5. Prepared the fail-closed Part 4 cheat-evaluation script (`scripts/eval_week7_part4_cheat_prepared.py`), verified it blocks execution while Gate (a) is `NOT MET`, passed all `182/182` repository tests, and **STOPPED** at the cheat-evaluation gate.

| Part | Scope | Status |
|---|---|---|
| **Clean Provenance Update** | Append 8 new clean clips (`AJ \| CS2`, `dessirous`) | **COMPLETE** |
| **Part 0** | Readiness, GPU check, plan-vs-prompt diff, effective unique-frame rates | **COMPLETE** |
| **Part 1** | Cadence-normalised sequence builder (`2s/4s @ 30 Hz`, `2s @ 16 Hz`) + `csgo_expert_dedup` | **COMPLETE** |
| **Part 2** | `SmallGRUAutoencoder` training (3 seeds, 3 ablations, 3 LOMO folds) + cadence probes | **COMPLETE** |
| **Part 3** | Clean test eval (once per model), Week 6 comparison, `csgo_expert` diagnostic, top-3 contact sheets | **COMPLETE** |
| **Part 4** | Cheat evaluation (fail-closed script prepared; **NOT RUN** — blocked by Gate (a)) | **BLOCKED (GATE NOT MET)** |

### Plan vs. Prompt Differences (Part 0)
- `docs/Nocturnum_8_Week_Project_Plan.md` (Week 7) listed supervised/self-supervised LSTM, GRU, 1D-CNN, and Temporal Transformers at `60 Hz`, micro-correction tests, and cross-game cheat transfer.
- This run follows the Week 7 prompt strictly: **clean-only one-class** `SmallGRUAutoencoder` (`h=16, z=8`) at `30 Hz` (+ `16 Hz` ablation), per-domain models with no pooling, zero cheat data, and a hard stop at the cheat-evaluation gate.

---

## 2. Files Created & Modified

### Active Week 7 Deliverables
| File Path | Action | Purpose |
|---|---|---|
| `data/clean_clips/clean_clip_provenance.csv` | Modified | Appended 8 newly added clean clips (`clean_ext_csgo_11..14`, `clean_ext_valorant_11..14`); backup saved to `data/clean_clips/clean_clip_provenance.backup_20261202_085618.csv`. |
| `tests/test_week6_gate_check.py` | Modified | Updated clean clip-count assertion from `== 10` to `>= 10` to support newly appended clean clips. |
| `src/nocturnum/sequence_builder.py` | Created | Cadence-normalised sequence builder: capture-duplicate removal at any fraction, true `dt` angular velocity rescaling, fixed-grid resampling (`30 Hz`/`16 Hz`), strictly 4 channels. |
| `scripts/build_week7_sequences.py` | Created | Builds `sequences_2s_30hz.npz`, `sequences_4s_30hz.npz`, `sequences_2s_16hz.npz`, aligned metadata parquets, `csgo_expert_dedup_windows_2s.parquet`, and `reports/week7/sequence_build_report.json`. |
| `src/nocturnum/sequence_models.py` | Created/Updated | Implements `SmallGRUAutoencoder` (`h=16, z=8`, fixed sinusoidal decoding schedule, no skip/teacher forcing), JSON `SequenceStandardScaler`, and strict CUDA guard. |
| `scripts/run_week7_gru_parts2_3.py` | Created | End-to-end GPU runner for Part 2 (20 checkpoints + cadence probes) and Part 3 (clean test, LOMO, ablations, `csgo_expert` diagnostic, top-3 contact sheets). |
| `scripts/eval_week7_part4_cheat_prepared.py` | Created | Fail-closed Part 4 cheat-evaluation stub that checks Gate (a)/(b) and exits non-zero if NOT MET (not run on cheat data). |
| `data/derived/sequences/sequences_{2s_30hz,4s_30hz,2s_16hz}.npz` | Created | Cadence-normalised float32 sequence tensors (`(12042,60,4)`, `(5774,120,4)`, `(12042,32,4)`). |
| `data/derived/sequences/meta_{2s_30hz,4s_30hz,2s_16hz}.parquet` | Created | 1-to-1 aligned window metadata parquets. |
| `data/derived/sequences/csgo_expert_dedup_windows_2s.parquet` | Created | Deduplicated 2s tabular window features (`330` rows) for `csgo_expert`. |
| `data/derived/models/week7_gru/*.pt` | Created | 20 frozen `SmallGRUAutoencoder` PyTorch weight checkpoints (`.pt`, `weights_only=True` compatible). |
| `reports/week7/sequence_build_report.json` | Created | Sequence build manifest, effective unique-frame rates, and frozen Week 4/6 SHA-256 verification. |
| `reports/week7/week7_gru_results.json` | Created | Complete Part 2 & Part 3 metrics, thresholds, cadence probes, CIs, and outlier metadata. |
| `reports/week7/inspection/top3_clean_test_*_small_gru_seed42.png` | Created | Top-3 clean test outlier contact sheets for `csgo_competitive`, `valorant`, and `teapearce`. |
| `tests/test_week7_part00_03.py` | Created | 6 unit/integrity tests for sequence alignment, forbidden channels, determinism, `SmallGRUAutoencoder`, Part 4 fail-closed guard, and frozen artifact immutability. |
| `reports/week7/pytest_week7_output.txt` | Created | Verbatim full `pytest` output (`182 passed`). |
| `reports/week7/part00_03_report.md` | Created | This report. |
| `docs/PROGRESS.md` | Modified | Appended Week 7 Parts 0–3 progress entry. |

### Pre-Existing / Superseded Files (Not Used by Final Pipeline)
- `scripts/train_week7_sequence_models.py` and `scripts/eval_week7_clean_and_diagnostics.py` were drafted for the initial 3-architecture prompt prior to narrowing Part 2 to `SmallGRUAutoencoder` only (`task-6569` was canceled). Neither is invoked by the final pipeline.

---

## 3. Sequence Coverage, Effective Frame Rates, Model Specs & Results

### 3.1 Sequence Coverage & Effective Unique-Frame Rates
| Domain | Clips in 2s | 2s Windows (`30 Hz` / `16 Hz`) | 4s Windows (`30 Hz`) | Container FPS | Capture Dup Median (Max) | Effective Unique FPS Median [Min, Max] |
|---|---:|---:|---:|---:|---:|---:|
| `csgo_competitive` | 287 | 7,296 | 3,540 | 32.0 | 3.33% (5.56%) | 30.93 [30.22, 32.00] |
| `valorant` | 123 | 1,680 | 797 | 60.0 | 0.51% (40.00%) | 59.69 [36.00, 60.00] |
| `teapearce` | 45 | 2,736 | 1,349 | 16.0 | 1.70% (3.90%) | 15.73 [15.38, 15.89] |
| `csgo_expert` (diag only) | 13 | 330 | 88 | 32.0 | 43.38% (48.26%) | 18.12 [16.56, 19.57] |
| **Total** | **468** | **12,042** | **5,774** | — | — | — |

- **Channels (strictly 4):** `["ang_vel_x_deg_s", "ang_vel_y_deg_s", "ang_vel_mag_deg_s", "moving_mask"]`. Zero `fps`, `dt`, `delta_frames`, `clip_zscore_*`, or `target_*` channels.
- **No video re-decode needed:** Stored-flow dedup identity (`stored_ang_vel / delta_frames` after removing active-bracketed capture dips) validated against direct unique-frame optical-flow re-decode on `expert_1654766145` (`r_x = 0.999975`, `r_y = 0.999471`, `MAE_x = 0.030 deg/s`).

### 3.2 Model Settings, Parameters, Timings & Frozen Validation Thresholds
- **Architecture:** `SmallGRUAutoencoder` — 1-layer unidirectional GRU encoder (`h=16`) → Linear (`16 -> 8`) → 1-layer unidirectional GRU decoder (`h=16`, conditioned only on latent `z` + fixed sinusoidal schedule, no skip connections, no teacher forcing) → Linear (`16 -> 3`) reconstructing `[vx, vy, mag]`. MSE reconstruction error = window anomaly score.
- **Optimizer & Defaults:** `AdamW(lr=0.001)`, `batch_size=64`, `max_epochs=30`, `patience=5`, channel scaling fit on clean train only.
- **Threshold Rule:** `np.quantile(val_scores, q, method='higher')`; flag iff `score > tau`. Low-resolution threshold flagged when `n_val < 500`.

| Domain (Primary 2s, 30 Hz, no-mask, seed=42) | Params | Epochs | Best Val Loss | `n_train` / `n_val` | `tau_1%` (Val FPR) | `tau_5%` (Val FPR) | Low-Res Flag | Fit Time | Peak GPU |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `csgo_competitive` | 2,971 | 30/30 | 0.7763 | 3,682 / 2,577 | 5.1660 (0.97%) | 2.8732 (4.97%) | No | 6.96 s | 43.37 MB |
| `valorant` | 2,971 | 30/30 | 0.6409 | 680 / 177 | 3.5766 (0.56%) | 1.9060 (4.52%) | **Yes** (`n_val=177`) | 1.24 s | 37.53 MB |
| `teapearce` | 2,971 | 30/30 | 0.7275 | 1,826 / 425 | 2.8160 (0.94%) | 2.1790 (4.94%) | **Yes** (`n_val=425`) | 3.40 s | 43.43 MB |

*(Total GPU runtime for all 20 checkpoints + probes + evaluations + contact sheets: `83.88 s`, peak GPU memory `<= 62.91 MB`.)*

### 3.3 Cadence & Source-Identity Probes (Pre-Test Gate, `seed=42`)
| Config | Domain | `pulldown_present` Input AUROC | `pulldown_present` Emb AUROC | `dup_frac_bucket` Emb AUROC | `source_identity` Emb BalAcc | Emb Status |
|---|---|---:|---:|---:|---:|---|
| **Primary (2s, 30 Hz, no-mask)** | `csgo_competitive` | 0.6088 (PASS) | **0.5702 (PASS)** | **0.5181 (PASS)** | 0.3687 (PASS, chance 0.333) | **PASS** |
| **Primary (2s, 30 Hz, no-mask)** | `valorant` | 0.6719 (**FAIL**) | **0.5760 (PASS)** | **0.5385 (PASS)** | UNCERTAIN (1 rig) | **PASS** |
| **Primary (2s, 30 Hz, no-mask)** | `teapearce` | 0.5497 (PASS) | **0.5608 (PASS)** | **0.5570 (PASS)** | UNCERTAIN (1 rig) | **PASS** |
| **With-Mask (2s, 30 Hz)** | `csgo_competitive` | 0.6086 (PASS) | 0.5719 (PASS) | 0.5207 (PASS) | 0.3718 (PASS) | **PASS** |
| **With-Mask (2s, 30 Hz)** | `valorant` | 0.6818 (**FAIL**) | 0.5844 (PASS) | 0.5441 (PASS) | UNCERTAIN (1 rig) | **PASS** |
| **With-Mask (2s, 30 Hz)** | `teapearce` | 0.5585 (PASS) | 0.5473 (PASS) | 0.5510 (PASS) | UNCERTAIN (1 rig) | **PASS** |
| **16 Hz (2s, no-mask)** | `csgo_competitive` | 0.6002 (PASS) | 0.5688 (PASS) | 0.5221 (PASS) | 0.3670 (PASS) | **PASS** |
| **16 Hz (2s, no-mask)** | `valorant` | 0.6236 (PASS) | 0.6018 (PASS) | 0.5532 (PASS) | UNCERTAIN (1 rig) | **PASS** |
| **16 Hz (2s, no-mask)** | `teapearce` | 0.5283 (PASS) | 0.5484 (PASS) | 0.5562 (PASS) | UNCERTAIN (1 rig) | **PASS** |

### 3.4 Primary Clean Test Evaluation (3 Seeds: `42, 43, 44`) & Week 6 Comparison
| Domain | Test Denom (Win / Clips) | GRU 3-Seed Win FPR @1% Mean [Range] | GRU s42 Win @1% (95% CI) | GRU 3-Seed Win FPR @5% Mean [Range] | GRU s42 Clip FPR @5% (95% CI) | Week 6 IF (20-feat) Win @1% / @5% | Week 6 EE (20-feat) Win @1% / @5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| `csgo_competitive` | 1,037 / 46 | **2.44%** [2.31, 2.51] | 2.51% [1.41, 3.90] | **8.33%** [7.91, 8.78] | 15.22% [6.52, 26.09] | 2.12% / 8.39% | 2.03% / 8.10% |
| `valorant` | 823 / 51 | **2.63%** [2.19, 3.04] | 3.04% [1.34, 5.15] | **18.51%** [18.10, 19.20] | 17.65% [7.84, 27.45] | 1.94% / 13.73% | 2.67% / 14.34% |
| `teapearce` | 485 / 8 | **0.00%** [0.00, 0.00] | 0.00% [0.00, 0.76]\* | **1.03%** [1.03, 1.03] | 0.00% [0.00, 36.94]\* | 0.41% / 1.86% | 0.62% / 1.86% |

*\*Exact binomial 95% CI used whenever flagged count is `0` or `n`; all other CIs are clip-level bootstrap (2,000 resamples).*

### 3.5 CS:GO Leave-One-Match-Out (LOMO) Folds (`seed=42`)
| Fold | Test Windows / Clips | GRU Win FPR @1% (95% CI) | GRU Win FPR @5% (95% CI) | GRU Clip FPR @5% (95% CI) | Week 6 IF (20-feat) @1% / @5% |
|---|---:|---:|---:|---:|---:|
| `lomo_fold1` | 1,037 / 46 | 2.51% [1.41, 3.90] | 8.78% [6.00, 12.23] | 15.22% [6.52, 26.09] | 2.12% / 8.39% |
| `lomo_fold2` | 2,577 / 84 | 0.78% [0.38, 1.20] | 4.89% [3.80, 5.97] | 2.38% [0.00, 5.95] | 1.13% / 4.66% |
| `lomo_fold3` | 3,675 / 156 | 0.49% [0.23, 0.79] | 2.50% [1.81, 3.22] | 0.64% [0.00, 1.92] | 0.16% / 2.26% |
| **Mean [Range]** | **7,289 / 286** | **1.26% [0.49, 2.51]** | **5.39% [2.50, 8.78]** | **6.08% [0.64, 15.22]** | **1.14% / 5.10%** |

### 3.6 One-Factor Comparisons (`seed=42`, Clean Test Window FPR)
| Variant | `csgo_competitive` @1% / @5% | `valorant` @1% / @5% | `teapearce` @1% / @5% |
|---|---:|---:|---:|
| **Primary (`2s, 30 Hz, no-mask`)** | 2.51% / 8.78% (`n=1037`) | 3.04% / 18.23% (`n=823`) | 0.00% / 1.03% (`n=485`) |
| **`4s, 30 Hz, no-mask`** | 3.35% / 9.06% (`n=508`) | 6.89% / 15.82% (`n=392`) | 0.00% / 0.00% (`n=239`) |
| **`2s, 30 Hz, with-mask`** | 2.31% / 8.49% (`n=1037`) | 2.43% / 19.44% (`n=823`) | 0.00% / 1.24% (`n=485`) |
| **`2s, 16 Hz, no-mask`** | 1.93% / 8.29% (`n=1037`) | 4.50% / 19.68% (`n=823`) | 0.00% / 1.03% (`n=485`) |

### 3.7 Corrected-Input `csgo_expert` Diagnostic (Not Used for Selection)
- **Effective unique-frame rate:** median `18.12 Hz`, range `16.56–19.57 Hz` (`16-in-32` half-rate telecine; Week 6 numbers are invalid as a skill benchmark).
- **`SmallGRUAutoencoder` (`30 Hz, seed=42`, trained on `csgo_competitive`):** **`0.00%` (`0/330` windows, exact 95% CI `[0.00%, 1.11%]`)** at both 1% and 5% thresholds; **`0.00%` (`0/13` clips, exact 95% CI `[0.00%, 24.71%]`)**.
- **`SmallGRUAutoencoder` (`16 Hz, seed=42`, trained on `csgo_competitive`):** **`0.00%` (`0/330` windows)** at both 1% and 5% thresholds; **`0.00%` (`0/13` clips)**.
- **Week 6 non-pickle blocker:** Frozen Week 6 IF/EE/OCSVM models and scalers are `.joblib` (pickle-backed) under `data/derived/models/week6/` and were NOT loaded under the strict no-pickle guardrail; `csgo_expert_dedup_windows_2s.parquet` (`330` rows) is saved for any future non-pickle tabular refit if requested.

### 3.8 Top-3 Clean Test Outlier Inspection (`seed=42`)
- **CS:GO (`reports/week7/inspection/top3_clean_test_csgo_competitive_small_gru_seed42.png`):** High-speed legitimate flicks (`peak 261–362 deg/s`, `mean 80–131 deg/s`, `moving_mask 98–100%`, `capture_dup <= 0.46%`).
- **Valorant (`reports/week7/inspection/top3_clean_test_valorant_small_gru_seed42.png`):** Fast flicks in `val_clip_2_1768096231873` (`peak 443–474 deg/s`, `capture_dup 0.12%`).
- **TeaPearce (`reports/week7/inspection/top3_clean_test_teapearce_small_gru_seed42.png`):** None exceeded `tau_1%` (`max MSE = 2.47 < 2.82`); top windows are normal `120–139 deg/s` turns (`capture_dup 1.0–1.3%`).

---

## 4. Discrepancy Log

| ID | Issue | Status | Evidence Path |
|---|---|---|---|
| D1 | 8-week plan listed 4 architectures @ 60 Hz + cheat transfer vs. prompt's single `SmallGRUAutoencoder` @ 30 Hz clean-only. | **RESOLVED** (followed prompt) | `docs/Nocturnum_8_Week_Project_Plan.md` |
| D2 | `valorant` input-level `pulldown_present` probe scored `0.6719` (`30 Hz` no-mask) and `0.6818` (`30 Hz` with-mask), above `0.65` FAIL threshold, while its GRU embedding PASSED (`0.5760` / `0.5844`) and `16 Hz` input PASSED (`0.6236`). | **OPEN** (embedding passed; monitor in Part 4) | `reports/week7/week7_gru_results.json` |
| D3 | Frozen Week 6 `.joblib` models cannot be loaded under the no-pickle guardrail to score `csgo_expert_dedup_windows_2s.parquet`. | **OPEN** (blocked by guardrail; pre-computed JSONs used for clean test/LOMO) | `reports/week7/week7_gru_results.json` |

---

## 5. `FAIL` / `UNCERTAIN` Findings & What They Blocked

- **`FAIL` (Input-only, non-blocking):** `valorant` input-level `pulldown_present` linear probe (`0.6719` no-mask, `0.6818` with-mask). Because the `SmallGRUAutoencoder` **embedding** probe PASSED (`0.5760` / `0.5844`, well below `0.65`), clean test evaluation was NOT blocked.
- **`UNCERTAIN`:** `valorant` and `teapearce` `source_identity` probes (single player/capture rig, no independent source groups); `valorant` (`n_val=177`) and `teapearce` (`n_val=425`) validation thresholds flagged `low_resolution_threshold_flag=True`.
- **Blocked:** **Part 4 (cheat evaluation)** remains strictly **BLOCKED** by Gate (a) (`NOT MET`).

---

## 6. Decisions Needed

1. **Decision 1 — Satisfying Gate (a) for Part 4:**
   - **Question:** How should we satisfy Gate (a) (`csgo: 1/4` -> need `3` more independent clean creators; `valorant: 2/5` -> need `3` more independent clean creators)?
   - **Options:** (A) Add clips from 3 more independent clean creators per game to `data/clean_clips/` and `clean_clip_provenance.csv` (recommended); (B) Lower `N` via CLI flag in `validate_cheat_provenance.py` (weakens multi-source external validity).
   - **Recommendation:** **Option A**.
   - **Exact reply to proceed:** `Decision 1 A` (after adding the remaining clean clips).
2. **Decision 2 — `SmallGRUAutoencoder` Primary Config for Part 4:**
   - **Question:** Freeze `2s, 30 Hz, no-mask` (`SmallGRUAutoencoder`, `2,971` params) as the Week 7 candidate alongside Week 6 Isolation Forest for Part 4?
   - **Options:** (A) Freeze `2s, 30 Hz, no-mask` (recommended — simplest, lowest Valorant @1% FPR vs 4s/16Hz, passed all embedding probes); (B) Use `2s, 16 Hz, no-mask` (lower input pulldown AUROC on Valorant, slightly higher Valorant @1% FPR).
   - **Recommendation:** **Option A**.
   - **Exact reply to proceed:** `Decision 2 A`.

---

## 7. Full Test Output

- **Verbatim log:** `reports/week7/pytest_week7_output.txt`
- **Totals:** **`182 passed, 0 failed`** (includes `6` new Week 7 tests in `tests/test_week7_part00_03.py` and all `176` existing repository tests).

---

## 8. Gate Status & Part 4 Readiness

- **Validator re-run in Part 3?** **No** (deferred in Part 3 to avoid reading `cheat_clip_provenance.csv` during clean-only modeling; status below is the last known result from Part 0).
- **Gate (a):** **`NOT MET`** — `csgo: 1/4` valid independent clean groups (`AJ | CS2`; `raw_source_videos=2`, one still missing creator); `valorant: 2/5` valid independent clean groups (`ChaoticCoffee`, `dessirous`; `raw_source_videos=2`).
- **Gate (b):** **`MET`** — `21/21` cheat clips and `28/28` clean clips have valid `creator_channel` values.
- **Part 4 Status:** **STOPPED / NOT RUN.** `scripts/eval_week7_part4_cheat_prepared.py` is ready and verified fail-closed.
