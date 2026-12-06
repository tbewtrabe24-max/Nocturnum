# Week 6 Gate — Step 4 Report: Full-Clip Duplicate Fix (`*_v2`), Capture-Duplicate vs Near-Static Taxonomy, Main Clean Flow Audit, `_v2` Noise-Floor Tests, Window-Gate Bitrate Sensitivity & Part 4 Helper

**Date:** 2026-12-02  
**Scope:** Non-destructive `*_v2` duplicate-handling fix across 41 clips, capture-duplicate vs near-static separation, 539-clip main clean stored-flow audit, `_v2` static noise-floor hypothesis testing, re-encode window-gate bitrate sensitivity, Step 1 report errata, and pure Part 4 per-group 35-window helper (`0` model scoring, `0` training).

---

## 1. Summary

1. **Full-clip duplicate fix (`*_v2`):** Replaced the 500-frame prefix trigger with a full-clip canonical `dup_frac_full_canonical > 0.10` trigger and reprocessed all `41` clips (`21` cheat + `20` exploratory clean) into new `*_v2` parquets (`133` CS:GO / `141` Valorant `2s` cheat windows; `64` / `106` `4s`; `156` / `97` exploratory clean `2s`); `cheat_csgo_07`, `cheat_csgo_09`, and `cheat_valorant_04` turned out to be `>96%` genuine near-static holds rather than 30-in-60 telecine, so kept v1 `2s` windows had only modest shifts (`0.5%–7%`), while un-collapsing `cheat_valorant_09` (`6.65%`) removed `-6.2%` `jerk_p95` inflation.
2. **Capture duplicates vs near-static & 539-clip main clean audit:** Disjoint cadence separation shows only `6/41` clips have `>5%` true capture duplicates (`cheat_csgo_05, 06, 08, 10, 11` 30-in-60 telecine; `cheat_valorant_10` 48-in-60); auditing stored flow across `539` main clean clips uncovered **13/13 `csgo_expert` clips (`38.8%–48.3%`, 16-in-32 half-rate telecine)**, **285/355 `csgo_competitive` clips (`2.0%–5.6%`, `16`-frame `30->32fps` resample pulldown)**, **17/126 `valorant` clips (`4` clips `>10%`, max `40.0%`)**, and **13/45 `teapearce` clips (`2.1%–3.9%`)**.
3. **`_v2` noise-floor & window-gate bitrate sensitivity:** On `_v2` frames, the CS:GO noise-floor gap shrinks slightly (`d: +1.199 -> +0.976`) while Valorant stays flat (`+1.063 -> +1.060`), driven primarily by dead-zone zero-flow frames `< 1e-5` (`r = -0.8743`; excluding `< 1e-5` eliminates the CS:GO gap to `d = -0.056` and shrinks Valorant to `d = +0.790`); the pipeline enforces the plan's **`0.50`** moving-frame gate (Step 3's `0.30` was a prose typo), which trims borderline slow-aim windows (`50%–63%` moving, `16–17 deg/s`) under downscaling + lower bitrate (`r = +0.6113` for CS:GO `moving_fraction` drop).
4. **Step 1 report corrected & Part 4 helper tested (`176 passed`):** Fixed [gate_and_ingestion_report.md](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_and_ingestion_report.md) Table 3.6 to `133 / 61` (CS:GO) and `142 / 106` (Valorant) and implemented pure `cap_windows_per_source_group` in [group_sampling.py](file:///C:/AI%20Projects/Nocturnum/src/nocturnum/group_sampling.py) (`seed=42`, cap `35` per group, zero scoring).
5. **Gate status (`NOT MET`) & strict disclaimer:** Your manual CSV edits brought **Gate (b) to `MET`** (`21/21` cheat, `20/20` clean), while **Gate (a) remains `NOT MET`** (`1/5` Valorant; `1/4` true CS:GO — validator reads `2/4` only due to an `AL | CS2` vs `AJ | CS2` typo on `clean_ext_csgo_01`); **nothing in this report is evidence of detection.**

---

## 2. Files Created / Modified & Protected File Verification

### Created / Modified Files (Full Absolute Paths)

| Action | Full Absolute Path | Purpose |
| :--- | :--- | :--- |
| **Created** | [C:/AI Projects/Nocturnum/src/nocturnum/group_sampling.py](file:///C:/AI%20Projects/Nocturnum/src/nocturnum/group_sampling.py) | Pure Part 4 helper `cap_windows_per_source_group` (deterministic seeded per-group 35-window subset + counts/shares summary; zero scoring). |
| **Created** | [C:/AI Projects/Nocturnum/scripts/run_week6_gate_step4_v2_and_audits.py](file:///C:/AI%20Projects/Nocturnum/scripts/run_week6_gate_step4_v2_and_audits.py) | Executes Tasks 1–5 and 7 read-only on original clips/CSVs, writing only new `*_v2` files and `gate_step4_diagnostics.json`. |
| **Created** | [C:/AI Projects/Nocturnum/tests/test_week6_gate_step4.py](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_gate_step4.py) | Unit and integration tests for `cap_windows_per_source_group`, `*_v2` parquets, disjoint duplicate taxonomy, 539-clip audit, and Step 1 errata. |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/windows_cheat/windows_2s_cheat_v2.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_2s_cheat_v2.parquet) | New `v2` `2.0s` cheat windows (`274` rows: `133` CS:GO, `141` Valorant) with full-clip `>10%` trigger and provenance `source_group`. |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/windows_cheat/windows_4s_cheat_v2.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_4s_cheat_v2.parquet) | New `v2` `4.0s` cheat windows (`170` rows: `64` CS:GO, `106` Valorant). |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/windows_cheat/cs2_exploratory/windows_2s_cs2_v2.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_cheat/cs2_exploratory/windows_2s_cs2_v2.parquet) | New `v2` `2.0s` CS2 exploratory windows (`9` rows, `cheat_csgo_04`). |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/windows_cheat/cs2_exploratory/windows_4s_cs2_v2.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_cheat/cs2_exploratory/windows_4s_cs2_v2.parquet) | New `v2` `4.0s` CS2 exploratory windows (`4` rows, `cheat_csgo_04`). |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/features/cheat_v2/](file:///C:/AI%20Projects/Nocturnum/data/derived/features/cheat_v2) | `21` new `*_features_v2.parquet` frame-feature files (`csgo/`, `valorant/`, `cs2_exploratory/`). |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/windows_clean_controls/windows_2s_exploratory_clean_external_v2.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/windows_2s_exploratory_clean_external_v2.parquet) | New `v2` `2.0s` exploratory clean windows (`253` rows: `156` CS:GO, `97` Valorant). |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/windows_clean_controls/windows_4s_exploratory_clean_external_v2.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/windows_4s_exploratory_clean_external_v2.parquet) | New `v2` `4.0s` exploratory clean windows (`123` rows: `76` CS:GO, `47` Valorant). |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/windows_clean_controls/exploratory_frame_features_v2/](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/exploratory_frame_features_v2) | `20` new `*_exploratory_features_v2.parquet` frame-feature files (`csgo/`, `valorant/`). |
| **Created** | [C:/AI Projects/Nocturnum/reports/week6/gate_step4_diagnostics.json](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_step4_diagnostics.json) | Complete machine-readable Step 4 diagnostics (all 41 clips, all 539 main clean clips, noise-floor tests, bitrate sensitivity, hash checks). |
| **Modified** | [C:/AI Projects/Nocturnum/reports/week6/gate_and_ingestion_report.md](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_and_ingestion_report.md) | Corrected Table 3.6 provisional per-game cheat window counts (`133 / 61` CS:GO, `142 / 106` Valorant) and added explicit errata note. |
| **Created** | [C:/AI Projects/Nocturnum/reports/week6/gate_step4_report.md](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_step4_report.md) | This Week 6 Gate Step 4 report. |

### Protected Files Verified Untouched (`pre_sha256 == post_sha256` in `gate_step4_diagnostics.json`)
All 12 guarded artifacts remained byte-identical across the Step 4 run: `configs/week6_frozen.yaml`, `data/derived/models/week6/models_manifest.json`, `windows_{2s,4s}.parquet`, `windows_{2s,4s}_cheat.parquet`, `cs2_exploratory/windows_{2s,4s}_cs2.parquet`, `windows_{2s,4s}_exploratory_clean_external.parquet`, `data/cheat_clips/cheat_clip_provenance.csv`, and `data/clean_clips/clean_clip_provenance.csv`. Zero models were loaded or scored.

---

## 3. Results & Old-vs-New Tables (Tasks 1–7)

### Task 1: Duplicate Handling Fix (`*_v2`) & Old-vs-New Corruption Assessment

- **Rule Implemented (`full-clip canonical > 0.10`, NOT unconditional always-on `< 0.50`):**
  - *Justification:* Unconditional always-on `< 0.50` collapse silently merges genuine motionless angle-holding / buy-phase frames on clean `60 fps` clips (e.g., on `clean_ext_csgo_01`, always-on collapses `48` genuine buy-phase frames even though its capture-duplicate rate is only `0.16%`; on `cheat_valorant_09`, always-on collapses `55` frames despite only `0.28%` capture duplicates, inflating `clip_log_jerk_over_vel_mean` from `6.644` to `6.910` [`+4.0%`] and `clip_jerk_p95` from `44.80` to `47.77` [`+6.6%`]). Switching the trigger from the 500-frame prefix to the full-clip canonical `dup_frac_full_canonical > 0.10` removes all prefix sampling bias while preserving non-stuttering clips. *(See Task 2 & Decision 1 for an even cleaner `capture_duplicate_frac > 0.05` option.)*
- **All `5` Clips Whose Collapse State Changed (`v1 -> v2`, across all `41` clips; `0/20` exploratory clean clips changed):**

| Clip ID (`Game`) | Full-Clip `dup_full` / True `cap_dup` | `v1 -> v2` Collapse | Frames (`v1 -> v2`) | `2s` / `4s` Windows (`v1 -> v2`) | `2s` `norm_mag_mean` (`v1 -> v2`) | `2s` `clip_acc_mean` (`v1 -> v2`) | `2s` `clip_jerk_mean` (`v1 -> v2`) | `2s` `clip_jerk_p95` (`v1 -> v2`) | `2s` `log_jerk_over_vel` (`v1 -> v2`) | `2s` `reversal_rate` (`v1 -> v2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cheat_csgo_07`** (`csgo`) | `28.88%` / `0.66%` | `False -> True` | `914 -> 714` | `4->4` / `2->3` | `0.00197 -> 0.00198` | `0.05266 -> 0.05242` | `2.453 -> 2.468` | `8.064 -> 8.066` | `6.782 -> 6.776` | `0.000 -> 0.000` |
| **`cheat_csgo_09`** (`csgo`) | `27.93%` / `1.05%` | `False -> True` | `1525 -> 1157` | `9->9` / `3->5` | `0.00211 -> 0.00219` | `0.05693 -> 0.05824` | `2.898 -> 2.972` | `12.746 -> 13.272` | `6.737 -> 6.727` | `0.219 -> 0.219` |
| **`cheat_valorant_04`** (`val`) | `15.47%` / `0.44%` | `False -> True` | `4287 -> 3853` | `14->13` / `5->6` | `0.00444 -> 0.00475` | `0.17321 -> 0.18162` | `8.078 -> 8.529` | `29.566 -> 31.573` | `6.763 -> 6.750` | `0.705 -> 0.770` |
| **`cheat_valorant_09`** (`val`) | `6.65%` / `0.28%` | **`True -> False`** | `1013 -> 1068` | `7->7` / `3->2` | `0.00279 -> 0.00268` | `0.16760 -> 0.16215` | `8.839 -> 8.543` | `47.772 -> 44.800` | `6.910 -> 6.644` | `0.755 -> 0.711` |
| **`cheat_csgo_04`** (`cs2`) | `10.48%` / `0.77%` | `False -> True` | `1431 -> 1317` | `9->9` / `4->4` | `0.00357 -> 0.00377` | `0.05490 -> 0.05362` | `1.521 -> 1.532` | `6.062 -> 6.135` | `5.596 -> 5.587` | `0.222 -> 0.238` |

- **How corrupted were the old `v1` windows?**
  - **Kept `2s` windows on `cheat_csgo_07`, `cheat_csgo_09`, and `cheat_valorant_04` were NOT severely corrupted by telecine acceleration/jerk spikes** (mean window shifts are only `0.5%–7.0%`, with `log_jerk_over_vel` changing `<0.2%`). Why? Task 2 proves that their `15.5%–28.9%` sub-`0.5` frames are **not alternating 30-in-60 capture duplicates** (`cap_dup <= 1.05%`)—they are long contiguous static freeze runs (`84–234` frames) that the `>=50% moving` window gate had *already excluded* from `2s` windows! Collapsing them only changed frame-level averages (`zero_flow_frac` dropped `41.3% -> 28.4%` on `cheat_csgo_07`, `33.6% -> 12.3%` on `cheat_csgo_09`, `21.8% -> 13.5%` on `cheat_valorant_04`) and added `1–2` borderline `4s` windows.
  - **`cheat_valorant_09` (`6.65%`, `True -> False`):** Was *over-collapsed* in v1 due to a `31`-frame static pause inside its first `500` frames; un-collapsing in v2 reduced artificial `dt`-step inflation (`clip_jerk_p95`: `47.77 -> 44.80` [`-6.2%`], `clip_log_jerk_over_vel`: `6.910 -> 6.644` [`-3.8%`]).

---

### Task 2: Separation of Capture Duplicates vs Near-Static Genuinely Different Frames (All 41 Clips)

- **Disjoint Threshold Definitions** (computed on canonical-width grayscale pairs `ad = |I_t - I_{t-1}|`, `mad = mean(ad)`):
  1. **Capture Duplicate (`capture_duplicate`):** Every pair with `mad < 0.50` that is EITHER:
     - *Exact / near-bit-identical:* `mad < 0.05` AND `max(ad) <= 15`, OR
     - *Bracketed stutter / telecine dip:* Part of a `1–2` frame `mad < 0.50` dip immediately surrounded on **both** sides by active camera motion (`mad_prev >= 1.0` AND `mad_next >= 1.0`).
     - *30-in-60 Telecine Cadence Flag:* `>= 20` capture duplicates, `capture_duplicate_frac >= 0.25`, and `>= 50%` of inter-duplicate gaps equal to `2` frames.
  2. **Near-Static Genuine (`near_static_genuine`):** All remaining `mad < 0.50` pairs (contiguous runs `run_len >= 3` with `mad >= 0.05`, or gradual decelerations `< 1.0`) where subtle HUD/idle animations or slow micro-aim continue evolving.
- **Concrete Examples:**
  - *True 30-in-60 telecine (`cheat_csgo_05`, `t=0.10s`):* `mads = [2.302, 0.283, 28.038, 1.207, 1.540]` — isolated `0.283` dip between active pans (`2.30` and `28.04`), repeating every `2` frames (`94.9%` gap-2 share).
  - *True 48-in-60 pulldown (`cheat_valorant_10`, `t=0.03s`):* `mads = [1.252, 0.074, 1.066, 0.921, 0.824]` — isolated `0.074` duplicate every `~4` frames (`14.91%` capture duplicates, only `0.54%` near-static).
  - *Genuine near-static freeze (`cheat_csgo_07`, `t=0.02s`, `run_len=92`):* `mads = [0.292, 0.224, 0.224, 0.193, 0.201]` (`max_px_diff = 27–34`) — sustained motionless angle-hold (`28.23%` near-static vs `0.66%` capture dup).
  - *Genuine buy-phase hold (`clean_ext_csgo_01`, `t=2.25s`, `run_len=32`):* `mads = [0.610, 0.342, 0.355, 0.283, 0.276, 0.172]` (`max_px_diff = 130–233`) — buy-time HUD/teammate motion with stationary camera (`4.13%` near-static vs `0.16%` capture dup).
  - *Genuine near-static (`clean_ext_valorant_07`, `t=0.58s`, `run_len=39`):* `mads = [0.837, 0.310, 0.212, 0.707, 0.634, 0.493]` (`14.10%` near-static, **`0.00%` capture duplicates**).

| Clip ID (`Population`) | Full `<0.5` | **Capture Dup** | **Near-Static Genuine** | Dom. Gap (`gap2%`) | 30-in-60? | Max Run | Clip ID (`Population`) | Full `<0.5` | **Capture Dup** | **Near-Static Genuine** | Dom. Gap | Max Run |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `cheat_csgo_01` (`ch_cs`) | `5.84%` | `3.09%` | `2.75%` | `2` (`96.3%`) | No | `61` | `clean_ext_csgo_01` (`cl_cs`) | `4.29%` | `0.16%` | `4.13%` | `None` | `32` |
| `cheat_csgo_02` (`ch_cs`) | `7.56%` | `2.43%` | `5.13%` | `2` (`96.3%`) | No | `61` | `clean_ext_csgo_02` (`cl_cs`) | `3.54%` | `0.00%` | `3.54%` | `None` | `29` |
| `cheat_csgo_03` (`ch_cs`) | `6.84%` | `0.76%` | `6.08%` | `1` (`5.3%`) | No | `109` | `clean_ext_csgo_03` (`cl_cs`) | `2.68%` | `1.01%` | `1.67%` | `1` | `38` |
| `cheat_csgo_04` (`cs2`) | `10.48%` | `0.77%` | `9.71%` | `1` (`0.0%`) | No | `31` | `clean_ext_csgo_04` (`cl_cs`) | `2.85%` | `0.59%` | `2.26%` | `1` | `12` |
| **`cheat_csgo_05`** (`ch_cs`) | `50.86%` | **`39.98%`** | `10.88%` | `2` (`94.9%`) | **Yes** | `37` | `clean_ext_csgo_05..08` (`cl_cs`) | `0.00%` | `0.00%` | `0.00%` | `None` | `0` |
| **`cheat_csgo_06`** (`ch_cs`) | `60.46%` | **`44.10%`** | `16.36%` | `2` (`83.5%`) | **Yes** | `96` | `clean_ext_csgo_09` (`cl_cs`) | `4.37%` | `2.06%` | `2.31%` | `1` | `41` |
| `cheat_csgo_07` (`ch_cs`) | `28.88%` | `0.66%` | **`28.23%`** | `1` (`20.0%`) | No | `92` | `clean_ext_csgo_10` (`cl_cs`) | `0.20%` | `0.00%` | `0.20%` | `None` | `2` |
| **`cheat_csgo_08`** (`ch_cs`) | `65.18%` | **`46.79%`** | `18.39%` | `2` (`58.9%`) | **Yes** | `9` | `clean_ext_valorant_01` (`cl_va`) | `3.83%` | `0.29%` | `3.53%` | `None` | `15` |
| `cheat_csgo_09` (`ch_cs`) | `27.93%` | `1.05%` | **`26.89%`** | `2` (`13.3%`) | No | `234` | `clean_ext_valorant_02` (`cl_va`) | `1.98%` | `0.00%` | `1.98%` | `None` | `13` |
| **`cheat_csgo_10`** (`ch_cs`) | `73.52%` | **`29.65%`** | `43.87%` | `2` (`83.7%`) | **Yes** | `61` | `clean_ext_valorant_03, 06` (`cl_va`) | `0.00%` | `0.00%` | `0.00%` | `None` | `0` |
| **`cheat_csgo_11`** (`ch_cs`) | `65.28%` | **`46.46%`** | `18.82%` | `2` (`58.3%`) | **Yes** | `9` | `clean_ext_valorant_04` (`cl_va`) | `0.10%` | `0.10%` | `0.00%` | `None` | `1` |
| `cheat_valorant_01` (`ch_va`) | `10.74%` | `1.11%` | `9.63%` | `104` (`0.0%`) | No | `48` | `clean_ext_valorant_05` (`cl_va`) | `7.09%` | `0.83%` | `6.26%` | `1` | `45` |
| `cheat_valorant_02, 03` (`ch_va`) | `1.12% / 2.57%` | `0.32% / 0.21%` | `0.80% / 2.37%` | `None` | No | `5 / 13` | `clean_ext_valorant_07` (`cl_va`) | `14.10%` | **`0.00%`** | **`14.10%`** | `None` | `39` |
| `cheat_valorant_04` (`ch_va`) | `15.47%` | `0.44%` | **`15.02%`** | `446` (`0.0%`) | No | `42` | `clean_ext_valorant_08` (`cl_va`) | `7.81%` | `0.45%` | `7.35%` | `3` | `56` |
| `cheat_valorant_05..07` (`ch_va`) | `0.71%–3.96%` | `0.17%–0.92%` | `0.00%–3.04%` | `1–3` | No | `2–55` | `clean_ext_valorant_09` (`cl_va`) | `1.67%` | `1.67%` | `0.00%` | `3` | `2` |
| `cheat_valorant_08, 09` (`ch_va`) | `8.17% / 6.65%` | `3.22% / 0.28%` | `4.94% / 6.37%` | `3 / None` | No | `38 / 31` | `clean_ext_valorant_10` (`cl_va`) | `7.85%` | `0.00%` | `7.85%` | `None` | `16` |
| **`cheat_valorant_10`** (`ch_va`) | `15.45%` | **`14.91%`** | `0.54%` | `4` (`0.0%`) | No | `3` | | | | | | |

---

### Task 3: Main Clean Dataset Stored-Flow Duplicate Audit (`539` Clips, Zero Re-Decoding)

Audited all `539` stored per-frame parquets in `data/derived/features/full_with_detector/` using the active-bracketed near-zero flow dip signature (`1–2` frames with `norm_mag < 5e-5` immediately surrounded on both sides by `norm_mag >= V_FLOOR_NORM = 0.0005`) plus modal inter-dip spacing:

| Main Clean Domain | Total Clips | Clips `> 2%` | Clips `> 5%` | Clips `> 10%` | Median / P95 / Max `likely_cap_dup` | Dominant Cadence Pattern (Among `> 2%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`csgo_competitive`** (`32 fps`) | `355` | **`285`** (`80.3%`) | `7` | **`0`** | `3.33%` / `4.68%` / `5.56%` | **`282/285` `16`-frame pulldown (`30 -> 32 fps` `1/16` duplicate)**; `3` irregular |
| **`csgo_expert`** (`32 fps`) | `13` | **`13`** (`100.0%`) | **`13`** | **`13`** | **`43.38%`** / `47.76%` / **`48.26%`** | **`13/13` `2`-frame half-rate telecine (`16-in-32 fps`)** |
| **`valorant`** (`60 fps`) | `126` | **`17`** (`13.5%`) | `8` | **`4`** | `0.50%` / `5.64%` / **`40.00%`** | `6` `2`-frame telecine, `4` periodic every `6` frames (`50-in-60`), `7` irregular |
| **`teapearce`** (`16 fps`) | `45` | **`13`** (`28.9%`) | `0` | **`0`** | `1.70%` / `3.08%` / `3.90%` | `13/13` irregular single-frame drops |

- **All `13` `csgo_expert` clips `> 2%` (100% 16-in-32 half-rate telecine — major confound explaining prior `csgo_expert` domain shift!):** `expert_1654838343` (`48.26%`), `expert_1654838173` (`47.42%`), `expert_1654837999` (`46.85%`), `expert_1654767759` (`44.92%`), `expert_1654837692` (`44.80%`), `expert_1654837342` (`44.72%`), `expert_1654766543` (`43.38%`), `expert_1654837873` (`43.00%`), `expert_1654767635` (`42.73%`), `expert_1654766858` (`41.97%`), `expert_1654767487` (`41.84%`), `expert_1654767338` (`40.36%`), `expert_1654766145` (`38.84%`).
- **All `17` `valorant` clips `> 2%` (all `17` contributed kept `2s` windows):** `clip_11_1767757048401` (`40.00%`, gap `2`), `clip_8_1767756841798` (`34.68%`, gap `2`), `clip_1_1767992540675` (`14.53%`), `clip_10_1767991985938` (`10.15%`, gap `6`), `clip_6_1767756736896` (`7.94%`, gap `2`), `clip_1_1768000819555` (`5.87%`), `clip_1_1767843194129` (`5.78%`), `clip_3_1767991285918` (`5.23%`, gap `6`), `clip_1_1767991086461` (`3.02%`, gap `6`), `clip_9_1767845153384` (`2.82%`, gap `2`), `clip_5_1767991539493` (`2.78%`), `clip_7_1767991739958` (`2.50%`, gap `2`), `clip_41_1768095222998` (`2.40%`, gap `2`), `clip_7_1767843865462` (`2.23%`), `clip_3_1767992774431` (`2.19%`, gap `6`), `clip_14_1768093245622` (`2.18%`), `clip_2_1767991155927` (`2.01%`).
- **All `13` `teapearce` clips `> 2%` (`2.1%–3.9%`, irregular):** `expert_41` (`3.9%`), `15` (`3.3%`), `1` (`3.1%`), `33` (`3.0%`), `37` (`2.9%`), `11` (`2.8%`), `10` (`2.7%`), `28` (`2.3%`), `2` (`2.3%`), `8` (`2.3%`), `31` (`2.2%`), `12` (`2.1%`), `13` (`2.1%`).
- **`csgo_competitive` (`285/355` clips `> 2%`, max `5.56%`, `0` above `10%`):** Top 5 clips are `g151-c-20220408101229287323360_de_dust2_round20_ct_tick_178049_182880_player_76561198325928293` (`5.56%`), `...0402212855..._round18_ct_...370068025` (`5.21%`), `...round3_t_...355750091` (`5.18%`), `...round7_t_...862743777` (`5.16%`), `...round1_t_...146323670` (`5.14%`); full 285-clip list is saved in [gate_step4_diagnostics.json](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_step4_diagnostics.json).

---

### Task 4: Static Noise-Floor Investigation on `_v2` Collapsed Frames & Hypothesis Tests

| Game | Metric | `v1` Clean vs Cheat Median (`d` / `Cliff's delta`) | **`v2` Clean vs Cheat Median (`d` / `Cliff's delta`)** | **Non-Zero Static Only (`>= 1e-5`) Median (`d` / `delta`)** |
| :--- | :--- | :---: | :---: | :---: |
| **CS:GO** | `static_noise_floor_median` | `0.000123` vs `0.000008` (`+1.199` / `+0.62`) | **`0.000123` vs `0.000009` (`+0.976` / `+0.48`)** | **`0.000166` vs `0.000170` (`-0.056` / `+0.04`) — GAP VANISHES** |
| **CS:GO** | `static_noise_floor_mean` | `0.000159` vs `0.000081` (`+1.223` / `+0.62`) | **`0.000159` vs `0.000085` (`+1.026` / `+0.50`)** | — |
| **Valorant** | `static_noise_floor_median` | `0.000156` vs `0.000079` (`+1.063` / `+0.54`) | **`0.000156` vs `0.000082` (`+1.060` / `+0.54`)** | **`0.000208` vs `0.000173` (`+0.790` / `+0.42`) — SHRINKS** |
| **Valorant** | `static_noise_floor_mean` | `0.000192` vs `0.000137` (`+1.121` / `+0.60`) | **`0.000192` vs `0.000131` (`+1.119` / `+0.60`)** | — |

- **Empirical Hypothesis Tests (Tested Across All `40` CS:GO + Valorant Clips):**
  1. **H1 — Dead-zone zero-flow fraction (`norm_mag < 1e-5` inside `static_period`) [STRONGLY SUPPORTED]:** Correlates at **`Pearson r = -0.8743`, `Spearman rho = -0.8574`** with `v2` `static_noise_floor_median`. Cheat clips have `3.1x` more dead-zone zero-flow static frames in CS:GO (`44.3%` vs `14.3%`) and `2.0x` more in Valorant (`30.8%` vs `15.7%`). Removing `< 1e-5` frames completely eliminates the CS:GO gap (`d = -0.056`) and reduces Valorant from `d = +1.060` to `+0.790`.
  2. **H2 — Quiet-frame pixel jitter (`0.05 <= mad < 2.0`) [MODERATELY SUPPORTED]:** `Pearson r = +0.3724`, `Spearman rho = +0.3131` (`CS:GO`: `1.460` clean vs `0.338` cheat; `Valorant`: `1.072` clean vs `0.805` cheat). Explains the residual Valorant non-zero gap (`0.000208` vs `0.000173`): local/high-bitrate capture retains fine sensor/rendering micro-grain that YouTube re-encoding + low-bitrate H.264 skip-blocks smooth away.
  3. **H3 — ROI `low_texture` fraction (`Laplacian var < 30`) [WEAKLY SUPPORTED]:** `Pearson r = -0.3331`, `Spearman rho = -0.2771` (`CS:GO`: `6.2%` vs `10.2%`; `Valorant`: `16.0%` vs `17.0%`).

---

### Task 5: Window-Gate Sensitivity to Bitrate (`20` Re-Encoded Clean Clips)

- **Pipeline Threshold Verified:** Both `scripts/process_cheat_clips_full.py:L469` (`fails_gate = bool(moving_frac < 0.50)`) and `scripts/assemble_window_dataset.py:L261` (`has_low_motion = bool(moving_frac < 0.50)`) enforce the plan's **`0.50`** moving-frame threshold. The `0.30` mentioned in Step 3 report prose was a narrative typo.

| Game (`Re-Encode Spec`) | `2s` Orig -> Re-Enc (`Lost / Gained`) | `4s` Orig -> Re-Enc (`Lost / Gained`) | Lost `2s` `orig moving_frac` (`Min–Max`, Mean -> Re-Enc) | Lost `2s` `orig_ang_speed` (vs Retained) | Cause of Drop (`static_frac` / `low_tex` Increase) | Bitrate vs `2s` Loss Rate (`r` / `rho`) | Bitrate vs `moving_frac` Delta (`r` / `rho`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CS:GO (`848x478`, `1.6–5.8 Mbps`)** | `156 -> 129` (`-27 / +0`) | `76 -> 64` (`-12 / +0`) | `[0.500, 0.633]`, `0.543 -> 0.440` | `17.0 deg/s` (vs `~34 deg/s`) | `+0.070` static / **`+0.128` low-tex** | `-0.0004` / `-0.0851` | **`+0.6113` / `+0.5273`** |
| **Valorant (`1080p`, `3.2–6.2 Mbps`)** | `97 -> 91` (`-7 / +1`) | `47 -> 45` (`-2 / +0`) | `[0.500, 0.600]`, `0.542 -> 0.468` | `16.0 deg/s` (vs `~15 deg/s`) | `+0.036` static / `+0.037` low-tex | `-0.2523` / `-0.1038` | `+0.1779` / `-0.1030` |

- **Per-Clip `2s` (`4s`) Windows Lost (`actual_bitrate_kbps`):**
  - *CS:GO:* `03` (`1599k`: `15->10`, `-5` / `7->5`), `09` (`2068k`: `24->21`, `-3` / `12->11`), `06` (`2538k`: `20->17`, `-3` / `10->8`), `05` (`3043k`: `12->11`, `-1` / `7->7`), `07` (`3509k`: `12->11`, `-1` / `8->5`), `01` (`3999k`: `4->4`, `0` / `4->3`), `02` (`4411k`: `14->10`, `-4` / `6->5`), `04` (`4863k`: `17->13`, `-4` / `7->6`), `10` (`5356k`: `21->20`, `-1` / `11->11`), `08` (`5844k`: `17->12`, `-5` / `4->3`).
  - *Valorant:* `09` (`3240k`: `4->3`, `-1` / `2->1`), `10` (`3576k`: `5->5`, `0` / `1->1`), `03` (`3908k`: `13->11`, `-2` / `8->8`), `08` (`4242k`: `9->10`, `+1` / `4->4`), `01` (`4594k`: `10->10`, `0` / `6->5`), `05` (`4892k`: `9->9`, `0` / `4->4`), `04` (`5309k`: `11->10`, `-1` / `5->5`), `07` (`5611k`: `6->6`, `0` / `3->3`), `02` (`5980k`: `19->17`, `-2` / `9->9`), `06` (`6207k`: `11->10`, `-1` / `5->5`).
- **Does the `0.50` gate create bitrate-dependent bias?** Yes, **moderately in combination with downscaling**: while CS:GO clip-level loss rate across `1.6–5.8 Mbps` is flat (`r = -0.0004`, because `848x478` downscale blur raises `low_texture_frac` `+12.8%` across all bitrates), the continuous `moving_fraction` drop correlates strongly with bitrate (`r = +0.6113`, low-half `-0.0559` vs high-half `-0.0401`), and every dropped window is a low-speed borderline window (`0.50–0.63` moving, `16–17 deg/s`). In Valorant (`1080p` bitrate-only), loss is small (`7.2%` at `2s`, `4.3%` at `4s`) with mild negative correlation (`r = -0.2523`). Thus heavy compression/downscaling introduces a **mild selection bias favoring faster-moving windows**.

---

### Task 6: Step 1 Report Correction

Updated [gate_and_ingestion_report.md](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_and_ingestion_report.md) Table 3.6:
- CS:GO Cheat (excl. CS2): corrected `160 / 97` -> **`133 / 61`** (`2s / 4s`).
- Valorant Cheat: corrected `115 / 70` -> **`142 / 106`** (`2s / 4s`).
- Added explicit **Gate Step 4 Errata Note** explaining the original transcription swap (`133 + 142 = 275`; `61 + 106 = 167`).

---

### Task 7: Part 4 Pure Helper (`cap_windows_per_source_group`, No Scoring)

Implemented pure function `cap_windows_per_source_group(windows_df, group_col="source_group", cap_per_group=35, seed=42)` in [group_sampling.py](file:///C:/AI%20Projects/Nocturnum/src/nocturnum/group_sampling.py) (order-invariant stratified even-bin sampling per group, never mutates inputs, zero model imports). Dry-run window counts on `_v2` tables (counts only — no model loaded or scored):

| `_v2` Window Table | Raw Total -> Capped Total | Per-Group `raw -> capped` Breakdown (`cap = 35`, `seed = 42`) |
| :--- | :---: | :--- |
| `cheat_csgo_2s_v2` | `133 -> 73` | `Gaming Flavorz` `95->35`, `Varizio` `14->14`, `unknown_cs2tracker_01` `13->13`, `unknown_cs2tracker_02` `11->11` |
| `cheat_csgo_4s_v2` | `64 -> 52` | `Gaming Flavorz` `47->35`, `Varizio` `6->6`, `unknown_cs2tracker_01` `6->6`, `unknown_cs2tracker_02` `5->5` |
| `cheat_valorant_2s_v2` | `141 -> 141` | `Díganme mi LIC 💎` `35`, `afuwin` `35`, `frozenwatermelon` `26`, `duiorawcheese` `23`, `VOIDWIN` `13`, `Nurat` `7`, `SysInfo Software` `2` |
| `cheat_valorant_4s_v2` | `106 -> 106` | `Díganme mi LIC 💎` `35`, `afuwin` `35`, `frozenwatermelon` `15`, `duiorawcheese` `13`, `VOIDWIN` `6`, `Nurat` `2` |
| `clean_ext_csgo_2s_v2` | `156 -> 39` | `AJ | CS2` `152->35`, `AL | CS2` `4->4` *(see Discrepancy D7: `AL | CS2` typo inflates `1` video to `2` groups!)* |
| `clean_ext_valorant_2s_v2` | `97 -> 35` | `ChaoticCoffee` `97->35` |

---

## 4. Discrepancy Log

| ID | Description | Status | Resolution / Evidence |
| :--- | :--- | :---: | :--- |
| **D1** | Step 1 report Table 3.6 listed `160/97` (CS:GO) and `115/70` (Valorant) instead of `133/61` and `142/106` | **`RESOLVED`** | Corrected in [gate_and_ingestion_report.md](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_and_ingestion_report.md) with explicit errata note; verified by unit test `test_step1_report_window_counts_corrected`. |
| **D2** | Step 3 report prose stated `moving_fraction >= 0.30` for the re-encode window gate | **`RESOLVED`** | Verified in code (`process_cheat_clips_full.py:L469`, `assemble_window_dataset.py:L261`): actual threshold is **`0.50`** everywhere, matching the plan. |
| **D3** | `cheat_csgo_01` & `cheat_csgo_02` had platform name `cs2tracker` in `creator_channel` | **`RESOLVED`** | User updated both to `unknown_cs2tracker_01` and `unknown_cs2tracker_02`; Gate (b) cheat rows now `21/21` valid. |
| **D4** | Legacy 500-frame prefix missed `cheat_csgo_07`, `cheat_csgo_09`, `cheat_valorant_04`, `cheat_csgo_04` and over-collapsed `cheat_valorant_09` | **`RESOLVED`** | Reprocessed all `41` clips into `*_v2` using full-clip canonical `>0.10`; also separated true capture duplicates from genuine near-static holds. |
| **D5** | `cheat_valorant_03` still carries `label_evidence = "Reddit post claims player is cheating; no proof"` despite YouTube URL `aHDlq3wjCX8` (`frozenwatermelon`) | **`OPEN`** | Awaiting user verification (Decision 2). |
| **D6** | `csgo_expert` (`13/13` clips, `38.8%–48.3%` 16-in-32 telecine) and `4` main `valorant` clips (`10.2%–40.0%`) were NOT duplicate-collapsed in Week 4 | **`OPEN`** | Uncovered by Task 3 stored-flow audit; main clean parquets left untouched per guardrails. Directly explains much of the Week 6 `csgo_expert` domain shift! |
| **D7** | **`clean_ext_csgo_01` has `creator_channel = "AL | CS2"` while `clean_ext_csgo_02..10` have `"AJ | CS2"`** (all `10` share `source_video = csgo_overpass_snapyt` and `source_url = qPJJoc9xkzI`) | **`OPEN`** | Apparent single-letter typo (`AL` vs `AJ`) causes `validate_cheat_provenance.py` to count `2/4` CS:GO clean groups when only **`1`** independent CS:GO video exists. Left untouched per guardrail (user edits CSVs). |

---

## 5. `FAIL` / `UNCERTAIN` Items

- **`FAIL` — Gate Sub-Condition (a) (`Independent Clean Groups >= N`):** Valorant is **`1 / 5`** (`ChaoticCoffee`); CS:GO is **`1 / 4` true independent videos** (`AJ | CS2` — validator currently prints `2 / 4` solely due to the `AL | CS2` typo on `clean_ext_csgo_01`).
- **`FAIL` (Main Clean Dataset Finding) — `13/13` `csgo_expert` clips (`38.8%–48.3%`) & `4/126` `valorant` clips (`10.2%–40.0%`) contain uncollapsed half-rate/periodic capture duplicates** in the frozen Week 4 feature parquets.
- **`UNCERTAIN` — `cheat_valorant_03` label provenance:** Still marked `"Reddit post claims player is cheating; no proof"` in `cheat_clip_provenance.csv`.
- **`UNCERTAIN` — `dup_frac_full_canonical > 0.10` collapses genuine near-static holds** on `cheat_csgo_07`, `cheat_csgo_09`, `cheat_valorant_04`, `cheat_valorant_01`, and `clean_ext_valorant_07` (each has `<= 1.11%` true capture duplicates vs `9.6%–28.2%` genuine static holds).

---

## 6. Decisions Needed

### Decision 1: Keep Full-Clip `dup_frac_full_canonical > 0.10` (`_v2`) or Gate Deduplication on True `capture_duplicate_frac > 0.05`?
- **Question:** Now that Task 2 separated true capture duplicates from genuine near-static holds, should Part 4 use the `_v2` parquets (`dup_frac_full_canonical > 0.10`), or a `capture_duplicate_frac > 0.05` rule that collapses *only* genuine stuttering/telecine clips (`cheat_csgo_05, 06, 08, 10, 11` and `cheat_valorant_10`)?
- **Options:**
  - **Option A (Recommended):** Use `_v2` (`dup_frac_full_canonical > 0.10`) for Part 4 consistency with Week 5's documented threshold, **and** report the `capture_duplicate_frac` separation table as a diagnostic (since `2s` windows on `cheat_csgo_07`, `cheat_csgo_09`, and `cheat_valorant_04` shifted `<7%`).
  - **Option B:** Switch to `capture_duplicate_frac > 0.05` (`*_v3`) so genuine motionless angle-holds are never collapsed.
- **Consequence:** Option A avoids another full reprocessing pass and keeps the Week 5/6 pipeline rule simple; Option B is cleaner physically but requires regenerating `5` clips.

### Decision 2: Fix `AL | CS2` Typo in `clean_clip_provenance.csv` and Add Remaining Clean Sources (`3` CS:GO, `4` Valorant)
- **Question:** Will you fix `clean_ext_csgo_01` (`AL | CS2` -> `AJ | CS2`) in `data/clean_clips/clean_clip_provenance.csv` and add `3` more independent CS:GO clean creators (`4` total) + `4` more independent Valorant clean creators (`5` total) to clear Gate (a), plus confirm `cheat_valorant_03`?
- **Options:**
  - **Option A (Recommended):** Fix `AL | CS2 -> AJ | CS2`, confirm/update `cheat_valorant_03`, and add `3` CS:GO + `4` Valorant independent clean sources (ideally `60 fps` YouTube gameplay at `2–6 Mbps` matching cheat upload bitrates).
  - **Option B:** Lower Gate (a) `N` via CLI flags (`--min-clean-csgo`, `--min-clean-valorant`).
- **Consequence:** Option A satisfies Gate (a) honestly (`4/4` CS:GO, `5/5` Valorant) with true multi-creator diversity; Option B weakens external false-positive diversity.

### Decision 3: Disposition of `csgo_expert` (`13/13` 16-in-32 Telecine) & `4` Valorant Main-Clean Duplicate Clips
- **Question:** Should the frozen Week 4 main clean parquets and Week 6 models remain untouched for Part 4 (recording Task 3 as a formal limitation/confound explaining `csgo_expert` FPR), or should `csgo_expert` be flagged for a separate deduplicated diagnostic after Part 4?
- **Options:**
  - **Option A (Recommended):** Keep frozen Week 4 parquets and Week 6 models strictly untouched for Part 4 (preserving freeze integrity), and document `csgo_expert`'s `38.8%–48.3%` 16-in-32 telecine as a primary explanation for its Week 6 FPR shift.
  - **Option B:** Unfreeze Week 4/Week 6 and re-extract + retrain all models after deduplicating `csgo_expert` and the `4` Valorant clips.
- **Consequence:** Option A preserves the frozen Week 6 benchmark while providing a mechanistic explanation for `csgo_expert`; Option B invalidates all prior Week 6 numbers and requires full retraining.

---

## 7. Full Test Output

Executed `.\venv\Scripts\pytest.exe -q`:
```text
........................................................................ [ 40%]
........................................................................ [ 81%]
................................                                         [100%]
176 passed in 59.45s
```
- **Total:** **`176 passed, 0 failed, 0 skipped`** (includes `4` new tests in [test_week6_gate_step4.py](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_gate_step4.py) covering `cap_windows_per_source_group`, `*_v2` parquets, disjoint duplicate taxonomy, 539-clip audit, and Step 1 errata).

---

## 8. Gate Status per Sub-Condition

| Sub-Condition | Rule | Current Measurement | Status |
| :--- | :--- | :--- | :---: |
| **Gate (a) — CS:GO Clean Groups** | `>= 4` valid independent clean groups (`same-creator` pairs informational) | Validator reads **`2 / 4`** (`AJ | CS2`, `AL | CS2` on `raw_source_videos = 1`; **true independent sources = `1 / 4`** after typo correction); `0` same-creator pairs | **`NOT MET`** |
| **Gate (a) — Valorant Clean Groups** | `>= 5` valid independent clean groups (`same-creator` pairs informational) | **`1 / 5`** (`ChaoticCoffee`, `raw_source_videos = 1`); `0` same-creator pairs | **`NOT MET`** |
| **Gate (b) — Cheat Row Creators** | Valid non-platform `creator_channel` (or `unknown_*`) on all `21` rows | **`21 / 21`** valid (`0` invalid) | **`MET`** |
| **Gate (b) — Clean Row Creators** | Valid non-platform `creator_channel` (or `unknown_*`) on all `20` rows | **`20 / 20`** valid (`0` invalid; `AL | CS2` typo flagged in D7) | **`MET`** |
| **Overall Week 6 Gate** | Gate (a) `MET` **AND** Gate (b) `MET` | Gate (a) **`NOT MET`**, Gate (b) **`MET`** | **`NOT MET`** |

**Explicit Statement:** Nothing in this report is evidence of detection. Zero Week 6 models were loaded or scored, zero models were trained, and zero cheat-vs-clean detection metrics (`AUROC`, `FPR`, `accuracy`) were computed. Stopping here as instructed.
