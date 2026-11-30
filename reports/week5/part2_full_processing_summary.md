# Week 5, Part 2: Full Provisional Processing & Window Assembly Report

**Date:** 2026-12-01  
**Status:** Completed & Validated (Provisional — Zero Model Training)  
**Test Suite:** 153 / 153 passing (`pytest`)

---

## 1. Executive Summary

Week 5 Step 3 full provisional processing has been executed across all 21 cheat video clips (11 CS:GO, 10 Valorant). All steps strictly adhered to the established guardrails:
- **Read-only Originals:** Raw cheat videos in `data/cheat_clips/` were accessed read-only; no files were modified, moved, or re-encoded in place.
- **Clean Dataset Isolation:** Clean windows (`data/derived/windows/windows_2s.parquet` with 12,042 rows and `windows_4s.parquet` with 5,774 rows) and clean feature parquets remain 100% unaltered.
- **Zero Model Training:** No classifiers, baselines, or statistical evaluations were trained. Every output window is explicitly tagged `label = "cheat"` and `is_provisional = True`.
- **CS2 Exploratory Isolation:** `cheat_csgo_04` was strictly quarantined into `data/derived/windows_cheat/cs2_exploratory/` and excluded from all CS:GO cheat window sets.
- **Window Balancing:** All clips were capped at a maximum of 35 windows per clip, sampled evenly across the clip duration with `seed = 42`.
- **Overlay Safety Gating:** All 8 clips exhibiting visible ESP or cheat setup menus were gated to kinematics-only features; target-relative features were excluded.

---

## 2. Dataset Inventory & Processing Summary

Across all 21 clips, **57,478 raw frames** were processed through canonical resizing, deduplication collapse, domain-specific ROI masking, optical flow extraction, and YOLO detector inference.

### 2.1 Window Dataset Summary Table

| Clip ID | Game | Local Filename | Canonical Width | Scale Factor | Dedup Collapsed? | Kinematics Only? | Source Group | Raw Frames | 2s Windows (Pre-Cap) | 2s Windows (Post-Cap) | 4s Windows (Post-Cap) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `cheat_csgo_01` | csgo | `plt-cl-ev-27f899cddaa8_720.mp4` | 800 px | 0.6250 | No | No | `cheat_csgo_01` | 1,781 | 13 | **13** | 6 |
| `cheat_csgo_02` | csgo | `plt-cl-ev-bfefd19a8b5a_720.mp4` | 800 px | 0.6250 | No | No | `cheat_csgo_02` | 2,262 | 11 | **11** | 5 |
| `cheat_csgo_03` | csgo | `Probably-The-Worst-SnapYT.App.mp4` | 800 px | 0.4167 | No | Yes (Menu) | `cheat_csgo_03` | 22,494 | 14 | **14** | 6 |
| `cheat_csgo_05` | csgo | `flush1.mp4` | 800 px | 0.9434 | Yes (30-in-60) | No | `unverified_flush_cheat_csgo_05` | 650 | 7 | **7** | 2 |
| `cheat_csgo_06` | csgo | `flush2.mp4` | 800 px | 0.9434 | Yes (30-in-60) | No | `unverified_flush_cheat_csgo_06` | 632 | 17 | **17** | 9 |
| `cheat_csgo_07` | csgo | `flush3.mp4` | 800 px | 0.9434 | No | No | `unverified_flush_cheat_csgo_07` | 914 | 4 | **4** | 2 |
| `cheat_csgo_08` | csgo | `flush4.mp4` | 800 px | 0.9434 | Yes (30-in-60) | No | `cluster_flush_4_7` | 720 | 28 | **28** | 14 |
| `cheat_csgo_09` | csgo | `flush5.mp4` | 800 px | 0.9434 | No | No | `unverified_flush_cheat_csgo_09` | 1,525 | 9 | **9** | 3 |
| `cheat_csgo_10` | csgo | `flush6.mp4` | 800 px | 0.9434 | Yes (30-in-60) | No | `unverified_flush_cheat_csgo_10` | 316 | 3 | **3** | 1 |
| `cheat_csgo_11` | csgo | `flush7.mp4` | 800 px | 0.9434 | Yes (30-in-60) | No | `cluster_flush_4_7` | 709 | 27 | **27** | 13 |
| **CS:GO Subtotal** | | | | | | | | **32,003** | **133** | **133** | **61** |
| `cheat_valorant_01` | valorant | `Best-free-valorant-SnapYT.App.mp4` | 960 px | 0.5000 | Yes (11.8% dup) | Yes (Menu) | `cheat_valorant_01` | 1,634 | 16 | **16** | 8 |
| `cheat_valorant_02` | valorant | `Free-Valorant-Undetected-SnapYT.App.mp4` | 960 px | 0.5000 | No | Yes (Menu) | `cheat_valorant_02` | 1,250 | 13 | **13** | 8 |
| `cheat_valorant_03` | valorant | `POV-You-use-SnapYT.App.mp4` | 960 px | 0.5000 | No | No | `cheat_valorant_03` | 971 | 10 | **10** | 7 |
| `cheat_valorant_04` | valorant | `RAGE-CHEATING-in-SnapYT.App.mp4` | 960 px | 0.5000 | No | Yes (ESP) | `cheat_valorant_04` | 4,287 | 14 | **14** | 5 |
| `cheat_valorant_05` | valorant | `SysInfo-Private-SnapYT.App.mp4` | 960 px | 0.5000 | No | Yes (ESP+Menu) | `cheat_valorant_05` | 6,518 | 2 | **2** | 0 |
| `cheat_valorant_06` | valorant | `TERRORIZING-VALORANT-LOBBYS-SnapYT.App.mp4` | 960 px | 0.5000 | No | Yes (ESP) | `cheat_valorant_06` | 4,660 | 76 | **35** (capped) | **35** (capped) |
| `cheat_valorant_07` | valorant | `Valorant-Cheat-SnapYT.App.mp4` | 960 px | 0.5000 | No | No | `cheat_valorant_07` | 8,132 | 0 | **0** (montage) | **0** (montage) |
| `cheat_valorant_08` | valorant | `VALORANT-Cheats-Showcase-SnapYT.App.mp4` | 960 px | 0.5000 | No | Yes (ESP+Menu) | `cheat_valorant_08` | 6,047 | 99 | **35** (capped) | **35** (capped) |
| `cheat_valorant_09` | valorant | `Valorant-Cheats-SnapYT.App.mp4` | 960 px | 0.5000 | Yes (16.7% dup) | No | `cheat_valorant_09` | 1,013 | 7 | **7** | 3 |
| `cheat_valorant_10` | valorant | `Valorant-Rage-Cheat-SnapYT.App.mp4` | 960 px | 0.5000 | Yes (19.8% dup) | Yes (ESP) | `cheat_valorant_10` | 790 | 10 | **10** | 5 |
| **Valorant Subtotal** | | | | | | | | **25,302** | **247** | **142** | **106** |
| **Main Dataset Total** | | | | | | | | **57,305** | **380** | **275** | **167** |
| `cheat_csgo_04` *(CS2)* | cs2 | `redvid_io...mp4` | 800 px | 0.6250 | No | No | `cheat_csgo_04` | 1,431 | 9 | **9** | 4 |

---

## 3. Key Pipeline Implementations & Methodologies

### 3.1 Domain-Specific ROIs (Option B Adopted)
Following the empirical sensitivity test, **Option B (Domain-Specific ROIs)** was implemented:
- **Clean CS:GO (4:3 baseline):** Preserves `(0.20, 0.75, 0.20, 0.80)`.
- **Cheat CS:GO (16:9 widescreen):** Slices `(0.20, 0.70, 0.22, 0.78)` (Option A preset). This cleanly excludes the expanded 16:9 viewmodel recoil sway in the bottom $30\%$ of the screen, the larger 16:9 radar radius on the left ($22\%$), and killfeed text on the right ($78\%$).
- **Valorant:** Slices `(0.25, 0.72, 0.25, 0.75)`.

### 3.2 Canonical Width Resizing
All frames were resized to their game's canonical width prior to optical flow computation using area interpolation (`cv2.INTER_AREA`):
- **CS:GO & CS2:** Canonical width $W_{\text{canon}} = 800\text{ px}$.
- **Valorant:** Canonical width $W_{\text{canon}} = 960\text{ px}$.
- Zero clips fell below the $640\text{ px}$ source threshold (minimum source width was $848\text{ px}$). The scale factor is logged for every window (`scale_factor`).

### 3.3 Frame Deduplication & True Elapsed Time ($dt$)
Eight clips with $> 10\%$ duplicate consecutive frame pairs were processed with deduplication collapse:
- **Telecine 30-in-60 fps clips:** `cheat_csgo_05` ($48.7\%$), `06` ($53.5\%$), `08` ($59.9\%$), `10` ($60.3\%$), `11` ($60.1\%$).
- **Irregular capture dropped-frame clips:** `cheat_valorant_01` ($11.8\%$), `09` ($16.7\%$), `10` ($19.8\%$).
- Flow was computed strictly between successive **unique** frames.
- True elapsed time $dt = \Delta \text{frame\_index} / \text{fps}_{\text{container}}$ was applied for every velocity, acceleration, and jerk step, ensuring that physical angular velocities ($\text{deg/s}$) and derivative ratios remain physically accurate without artificial zero-velocity dip artifacts.

### 3.4 Overlay & Menu Safety Gating
Contact-sheet review identified 8 clips with intrusive visual overlays:
- **Valorant ESP / Snaplines (5 clips):** `cheat_valorant_04`, `05`, `06`, `08`, `10`.
- **Cheat Menus / GUI (4 clips):** `cheat_valorant_01`, `02`, `05`, `08` and `cheat_csgo_03`.
- **Enforced Policy:** These clips were processed for **kinematic flow features only**. YOLO detector inference was disabled. In all output windows for these clips, `target_presence_share = 0.0`, and all target-relative distance and angular metrics are populated as `NaN`. This completely prevents bounding-box snapping to cheat GUI windows or ESP bounding lines.

### 3.5 Quality Gate & Spectator Montage Exclusion
The spectator / montage rule ($\ge 5$ scene cuts within $10\text{ s}$ extends exclusion to the end of the clip) cleanly identified montage editing:
- `cheat_valorant_07`: Contains rapid intro montage cuts within the first $0.5\text{ s}$. The rule correctly flagged 8,127 of 8,132 frames ($99.9\%$) as spectator/montage segments, yielding **0 accepted windows**.
- `cheat_valorant_05`: Triggered montage cluster onset at $t = 7\text{ s}$, safely excluding the remaining 6,099 frames and yielding only 2 early 2s windows.

### 3.6 Window Capping Policy
To prevent long showcase clips from dominating the cheat class distribution:
- Clips were capped at **35 windows** per duration ($2\text{ s}$ and $4\text{ s}$).
- Capped clips (`cheat_valorant_06` and `cheat_valorant_08`) were sampled evenly across the clip duration using fixed `seed = 42`.
- Total uncapped 2s windows dropped from 380 to **275 windows** (133 CS:GO, 142 Valorant).

### 3.7 Source Grouping Audit
- `cheat_csgo_08` (`flush4`) and `cheat_csgo_11` (`flush7`) share identical visual dHash signatures ($d = 0$) and identical 30-in-60 telecine cadences; both are assigned to `source_group = "cluster_flush_4_7"`.
- Remaining flush clips are designated `unverified_flush_<clip_id>`.

---

## 4. Feature Space & Leakage Verification

### 4.1 Model Input Features
The assembled cheat window datasets contain all 29 Tier-1 features specified in `src/nocturnum/features.py`:
1. **24 Tier-1 Kinematic Features:** Dimensionless ratios (`clip_log_jerk_over_vel_mean/std`, `clip_peak_over_med`, `clip_max_over_med`), within-clip standardized z-scores (`clip_zscore_vel`, `clip_zscore_dx`, `clip_zscore_dy`), raw normalized magnitudes (`norm_mag_mean/std/p95`), angular speeds (`nominal_ang_speed_mean/median/p95`), and reversal rates (`reversal_rate_per_sec`).
2. **5 Missingness-Aware Target Features:** `target_presence_share`, `target_dist_mean_present`, `target_dist_p95_present`, `target_ang_speed_present`, and `nominal_target_ang_deg_mean`.

### 4.2 Forbidden Domain Columns
As enforced by unit tests, none of the forbidden domain columns (`teammate_ambiguity`, `fps`, `resolution_group`, `flow_estimator`, `head_source_*_frac`) appear in `MODEL_INPUT_FEATURES`.

---

## 5. Outstanding Human Annotations (Zero Invented Provenance)

Per strict instruction, no provenance was guessed. In [`data/cheat_clips/cheat_clip_provenance.csv`](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv), the following 12 columns remain empty and await user annotation:
1. `source_platform`
2. `source_url`
3. `creator_channel`
4. `upload_date`
5. `claimed_cheat_type`
6. `cheat_strength`
7. `label_evidence`
8. `menu_or_overlay_visible`
9. `esp_visible`
10. `map_or_mode`
11. `permission_or_terms_note`
12. `notes`

---

## 6. Artifact & File References

- **Cheat Window Datasets:**
  - 2s Windows: [`data/derived/windows_cheat/windows_2s_cheat.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_2s_cheat.parquet) (275 rows)
  - 4s Windows: [`data/derived/windows_cheat/windows_4s_cheat.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_4s_cheat.parquet) (167 rows)
- **CS2 Exploratory Windows:**
  - 2s CS2: [`data/derived/windows_cheat/cs2_exploratory/windows_2s_cs2.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_cheat/cs2_exploratory/windows_2s_cs2.parquet) (9 rows)
  - 4s CS2: [`data/derived/windows_cheat/cs2_exploratory/windows_4s_cs2.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_cheat/cs2_exploratory/windows_4s_cs2.parquet) (4 rows)
- **Detailed Processing Log:**
  - [`reports/week5/cheat_dataset_processing_summary.json`](file:///c:/AI%20Projects/Nocturnum/reports/week5/cheat_dataset_processing_summary.json)
- **Unit Tests:**
  - [`tests/test_week5_processing.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week5_processing.py) (8 new unit tests, 100% passing)
  - [`tests/test_week5_provenance.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week5_provenance.py) (6 unit tests, 100% passing)
