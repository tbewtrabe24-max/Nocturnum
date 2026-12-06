# Week 6 Gate — Step 3 Report: Revised Independent-Group Gate, Reconciled Nuisance Metrics, Source-Group Window Shares & Matched Re-Encode Control

**Date:** 2026-12-02  
**Scope:** Provenance gate rule update, dynamic hash guards, metric reconciliation across 41 clips, revised nuisance diagnostics, source-group window share audit, and matched `ffmpeg` 2-pass re-encode control.

---

## 1. Summary

1. **Gate rule updated & verified (`NOT MET`):** Gate (a) now checks independent valid clean groups per game against configurable `N` (`0/4` CS:GO, `0/5` Valorant; `0` same-creator pairs reported separately as informational), and Gate (b) checks valid creators on all rows (`19/21` cheat valid — `cheat_csgo_01` & `cheat_csgo_02` fail due to platform name `cs2tracker`; `0/20` clean valid — empty `creator_channel`).
2. **Dynamic pre/post-run hash tests (`172 passed`):** Replaced static CSV SHA-256 hash pins with dynamic pre-run vs post-run hash assertions around script/validator CSV operations, ensuring future manual user edits (which brought `claimed_cheat_type` and `label_evidence` to `21/21` during this session) never break `pytest`.
3. **Duplicate & noise-floor metrics reconciled across all 41 clips:** Reconciled legacy 500-frame prefix `dup_frac_lt_0_5`, canonical full-clip consecutive duplicate fraction (`dup_frac_full_canonical`, chosen canonical), and actual anchor-held ingestion collapse (`collapse_frac_ingested`, chosen canonical collapse metric), explaining both Step 2 discrepancies (`10.42% vs 4.37%` in CS:GO; `15.23% vs 14.10%` and `2 vs 1` clip `>10%` in Valorant) and reporting static noise floor as **both median and mean**.
4. **Source-group concentration flagged (`> 40%`):** In CS:GO cheat windows, `Gaming Flavorz` (`cheat_csgo_05–11`) accounts for **`71.43%`** (`95/133` at `2s`) and **`72.13%`** (`44/61` at `4s`); Valorant cheat windows have `0` groups `> 40%` (top two tied at `24.65%` at `2s`, `33.02%` at `4s`), while both exploratory external clean sets sit at `100.0%` single-group share (`1` raw video each).
5. **Matched `ffmpeg` re-encode control (`data/derived/reencode_control/`):** Two-pass `libx264` re-encoding removed bitrate separation (Valorant `|d|: 3.705 -> 0.455`, disjoint `True -> False`; CS:GO `|d|: 3.103 -> 0.548`), leaving CS:GO 30-in-60 duplicate separation (`|delta| = 1.00`, disjoint), static noise-floor differences (`|d| = 0.96–1.13`), and CS:GO `fps` source tag (`59.94 vs 60.00`), while inducing small systematic downward optical-flow magnitude shifts (`-2.7%` to `-5.6%`, `r = 0.97–1.00`); **nothing in this report is evidence of detection** (zero Week 6 model scoring, zero training, zero cheat-vs-clean detection metrics).

---

## 2. Files Created / Modified & Protected File Verification

### Created / Modified Files (Full Absolute Paths)

| Action | Full Absolute Path | Purpose |
| :--- | :--- | :--- |
| **Modified** | [C:/AI Projects/Nocturnum/scripts/validate_cheat_provenance.py](file:///C:/AI%20Projects/Nocturnum/scripts/validate_cheat_provenance.py) | Updated Gate (a) to configurable `N` independent valid clean groups (`Valorant=5`, `CS:GO=4`, same-creator pairs informational only) and Gate (b) to reject platform names (`cs2tracker`, `youtube`, `reddit`, etc.). |
| **Modified** | [C:/AI Projects/Nocturnum/tests/test_week6_gate_check.py](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_gate_check.py) | Replaced static human-fill count assertions with dynamic pre/post-run CSV hash immutability checks and new Gate (a)/(b) assertions. |
| **Modified** | [C:/AI Projects/Nocturnum/tests/test_week6_gate_step2.py](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_gate_step2.py) | Removed static SHA-256 hash pin on `cheat_clip_provenance.csv`; replaced with dynamic pre/post-run hash comparison around validator execution. |
| **Created** | [C:/AI Projects/Nocturnum/tests/test_week6_gate_step3.py](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_gate_step3.py) | Unit and integration tests covering revised Gate (a)/(b) rules, dynamic hash guards, reconciled 41-clip metrics, revised nuisance diagnostic, `>40%` group flags, and re-encode control outputs. |
| **Created** | [C:/AI Projects/Nocturnum/scripts/run_week6_gate_step3_reconcile_and_groups.py](file:///C:/AI%20Projects/Nocturnum/scripts/run_week6_gate_step3_reconcile_and_groups.py) | Read-only diagnostic script computing Tasks 1, 3, 4, and 5 across all 41 clips and existing window parquets with runtime pre/post hash guards. |
| **Created** | [C:/AI Projects/Nocturnum/scripts/run_week6_gate_step3_reencode_control.py](file:///C:/AI%20Projects/Nocturnum/scripts/run_week6_gate_step3_reencode_control.py) | Matched 2-pass `ffmpeg` (`libx264` High, `yuv420p`) re-encode + Week 5 exploratory pipeline + revised nuisance & paired kinematic effect-size script. |
| **Created** | [C:/AI Projects/Nocturnum/reports/week6/gate_step3_reconcile_and_groups.json](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_step3_reconcile_and_groups.json) | Complete machine-readable JSON output for Tasks 1, 3, 4, and 5 across all 41 clips. |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/reencode_control/reencode_control_results.json](file:///C:/AI%20Projects/Nocturnum/data/derived/reencode_control/reencode_control_results.json) | Complete manifest, revised nuisance comparison, and paired within-clip kinematic effect sizes for the 20 re-encoded clean clips. |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/reencode_control/windows_2s_reencode_control_exploratory.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/reencode_control/windows_2s_reencode_control_exploratory.parquet) | Exploratory `2.0s` windows (`220` rows: `129` CS:GO, `91` Valorant) from the 20 re-encoded clean clips. |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/reencode_control/windows_4s_reencode_control_exploratory.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/reencode_control/windows_4s_reencode_control_exploratory.parquet) | Exploratory `4.0s` windows (`109` rows: `64` CS:GO, `45` Valorant) from the 20 re-encoded clean clips. |
| **Created** | [C:/AI Projects/Nocturnum/data/derived/reencode_control/videos/](file:///C:/AI%20Projects/Nocturnum/data/derived/reencode_control/videos) | `20` matched 2-pass `libx264` MP4 files (`10` CS:GO `848x478` @ `1.6–5.9 Mbps`, `10` Valorant `1920x1080` @ `3.1–6.3 Mbps`) + per-clip frame feature parquets under `data/derived/reencode_control/frame_features/`. |
| **Created** | [C:/AI Projects/Nocturnum/reports/week6/gate_step3_report.md](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_step3_report.md) | This Week 6 Gate Step 3 report. |

### Protected Files Verified Untouched by Scripts

| Protected File | Pre-Op == Post-Op SHA-256 Verified | Notes |
| :--- | :---: | :--- |
| [C:/AI Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv](file:///C:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) | `PASS` (read-only) | Edited exclusively by user by hand (Decision 1 A); `claimed_cheat_type` and `label_evidence` now `21/21`. |
| [C:/AI Projects/Nocturnum/data/clean_clips/clean_clip_provenance.csv](file:///C:/AI%20Projects/Nocturnum/data/clean_clips/clean_clip_provenance.csv) | `PASS` (`4d655c52...`) | Unchanged (`20` exploratory rows). |
| [C:/AI Projects/Nocturnum/configs/week6_frozen.yaml](file:///C:/AI%20Projects/Nocturnum/configs/week6_frozen.yaml) | `PASS` (`bc9f87e6...`) | Untouched. |
| [C:/AI Projects/Nocturnum/data/derived/models/week6/models_manifest.json](file:///C:/AI%20Projects/Nocturnum/data/derived/models/week6/models_manifest.json) | `PASS` (`4b3993e5...`) | Untouched; zero model files opened or scored. |
| [C:/AI Projects/Nocturnum/data/derived/windows/windows_2s.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows/windows_2s.parquet) & [windows_4s.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows/windows_4s.parquet) | `PASS` (`ff56c500...` / `899dd932...`) | Untouched (`12,042` / `5,774` rows). |
| [C:/AI Projects/Nocturnum/data/derived/windows_cheat/windows_2s_cheat.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_2s_cheat.parquet) & [windows_4s_cheat.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_4s_cheat.parquet) | `PASS` (`0775e32b...` / `ee35d8e7...`) | Untouched (`275` / `167` rows). |
| [C:/AI Projects/Nocturnum/data/derived/windows_clean_controls/windows_2s_exploratory_clean_external.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/windows_2s_exploratory_clean_external.parquet) & [windows_4s_exploratory_clean_external.parquet](file:///C:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/windows_4s_exploratory_clean_external.parquet) | `PASS` (`77fcbfb4...` / `ec864ec7...`) | Untouched (`253` / `123` rows). |

---

## 3. Results (Tasks 1–6)

### Task 1: Updated Provenance Validator & Gate Sub-Condition Status

[validate_cheat_provenance.py](file:///C:/AI%20Projects/Nocturnum/scripts/validate_cheat_provenance.py) was updated to remove the obsolete `"at least 2 clean_same_source groups"` rule and enforce Decision 2:
- **Gate (a):** Per game, at least `N` independent clean source groups (`DEFAULT_MIN_CLEAN_GROUPS = {"valorant": 5, "csgo": 4}`, overridable via `--min-clean-valorant` and `--min-clean-csgo`), where a clean group counts only if its rows carry a valid `creator_channel` (or explicit `unknown_<source>`). Same-creator clean/cheat pairs are counted and printed separately as informational only.
- **Gate (b):** Every cheat row (`21` in [cheat_clip_provenance.csv](file:///C:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv)) and clean row (`20` in companion [clean_clip_provenance.csv](file:///C:/AI%20Projects/Nocturnum/data/clean_clips/clean_clip_provenance.csv)) must have a valid `creator_channel`. Empty strings, bare `unknown`/`n/a`/`tbd`, URLs, and platform names (`cs2tracker`, `cs2tracker.gg`, `youtube`, `reddit`, `twitch`, `tiktok`, ` medal`, `snapyt`, etc.) are rejected; explicit `unknown_<identifier>` (e.g., `unknown_cs2tracker_01`) is accepted.

**Current Validator Output (`.\venv\Scripts\python.exe scripts\validate_cheat_provenance.py`):**
- **Sub-Condition (a) [Independent Clean Groups vs `N`]: `NOT MET`**
  - `csgo`: **`0 / 4`** valid independent clean groups (`raw_source_videos = 1` [`csgo_overpass_snapyt`], `same-creator pairs = 0` informational) -> **`NOT MET`**
  - `valorant`: **`0 / 5`** valid independent clean groups (`raw_source_videos = 1` [`valorant_clean_single_recording`], `same-creator pairs = 0` informational) -> **`NOT MET`**
- **Sub-Condition (b) [Valid Creator on Every Row]: `NOT MET`**
  - **Cheat rows valid (`cheat_clip_provenance.csv`):** **`19 / 21`**
    - Invalid cheat clip IDs (`2`): **`cheat_csgo_01`**, **`cheat_csgo_02`** (`creator_channel = 'cs2tracker'` — platform name, not an individual creator or explicit `unknown_*` tag).
  - **Clean rows valid (`clean_clip_provenance.csv`):** **`0 / 20`**
    - Invalid clean clip IDs (`20`): `clean_ext_csgo_01`–`10` and `clean_ext_valorant_01`–`10` (`creator_channel = ''` — empty).
- **Updated Human-Fill Progress in `cheat_clip_provenance.csv`:** User hand-edits brought `source_platform` (`21/21`), `source_url` (`21/21`), `creator_channel` (`21/21` non-empty, `19/21` valid), `claimed_cheat_type` (`21/21`), and `label_evidence` (`21/21`) to 100% populated; remaining empty optional/annotation columns: `upload_date`, `cheat_strength`, `menu_or_overlay_visible`, `esp_visible`, `map_or_mode`, `permission_or_terms_note`, `notes` (`0/21`).

---

### Task 2: Dynamic Pre-Run / Post-Run CSV Hash Verification in Tests

- Removed the static SHA-256 hash constant (`EXPECTED_CHEAT_CSV_SHA256`) from [test_week6_gate_step2.py](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_gate_step2.py) and static human-fill count pins from [test_week6_gate_check.py](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_gate_check.py).
- Both test files and the new [test_week6_gate_step3.py](file:///C:/AI%20Projects/Nocturnum/tests/test_week6_gate_step3.py) now compute `pre_sha = sha256(csv)` immediately before invoking validator/pipeline functions and assert `post_sha == pre_sha` immediately after, plus verify in `runtime_hash_verification` of both Step 3 JSON manifests that `pre_csv_op_sha256 == post_csv_op_sha256` and all frozen parquets/configs remained byte-identical (`unchanged_during_run == True`).
- Confirmed live: the user edited `label_evidence` in [cheat_clip_provenance.csv](file:///C:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) from `10/21` to `21/21` during Step 3 execution, and `pytest -q` passed `172/172` tests with zero breakage.

---

### Task 3: Reconciliation of Duplicate & Static Noise-Floor Metrics (All 41 Clips)

#### Metric Definitions & Canonical Choices Going Forward

1. **Legacy 500-Frame Prefix Duplicate Fraction (`dup_frac_lt_0_5_prefix500` — RETIRED):**
   - Fraction of consecutive canonical-width (`800px` CS:GO, `960px` Valorant, `cv2.INTER_AREA` grayscale) frame pairs `(t-1, t)` with `mean(|I_t - I_{t-1}|) < 0.5` computed over **only the first `500` decoded frames (`499` pairs, `~8.3s`)** of a clip. Used as the trigger heuristic inside Week 5 `check_duplicate_cadence(max_frames=500)`.
2. **Full-Clip Consecutive Duplicate Fraction (`dup_frac_full_canonical` — CHOSEN CANONICAL DUPLICATE METRIC):**
   - Exact same threshold (`mean(|I_t - I_{t-1}|) < 0.5` on canonical-width grayscale frames), evaluated across **all `N_raw - 1` consecutive pairs of the entire clip**. Eliminates buy-phase / intro-freeze sampling bias.
3. **Ingestion Duplicate Collapse Fraction (`collapse_frac_ingested` — CHOSEN CANONICAL COLLAPSE METRIC):**
   - Actual fraction of raw pairs skipped during `extract_clip_features_dedup`: `(N_raw - 1 - N_extracted_pairs) / (N_raw - 1)` when deduplication is active (`dup_frac > 0.10`), else `0.0`. Because deduplication compares `I_t` against the **last retained anchor frame `I_anchor`** rather than `I_{t-1}`, slow sub-`0.5` drift accumulates above `0.5` every few frames, so `hypothetical_anchor_collapse_frac <= dup_frac_full_canonical` on every clip with drift.
4. **Full-Clip Static Noise Floor (`static_noise_floor_median` AND `static_noise_floor_mean` — BOTH REPORTED CANONICALLY):**
   - Evaluated over all extracted valid non-cut, non-spectator frame pairs in `static_period` (`norm_mag < V_FLOOR_NORM`), reporting **both** the within-clip median and within-clip mean of `norm_mag` (`flow_mag_px / canonical_width`).

#### Exact Resolution of the Step 2 Discrepancies

- **Discrepancy A — CS:GO Clean Max `10.42%` vs `4.37%` (`1` clip `>10%` vs `0` clips `>10%`):**
  - Caused by **`clean_ext_csgo_01`** (`1,259` frames, `1,258` pairs). During its opening buy-time freeze (`frames 0–499`), **`52 / 499 = 10.42%`** (`0.1042`) of pairs have `mean |diff| < 0.5`. Across the remaining `759` active gameplay pairs (`frames 500–1258`), only **`2`** pairs are `< 0.5`, yielding a full-clip `dup_frac_full_canonical = 54 / 1258 = 4.29%` (`0.0429`). Meanwhile **`clean_ext_csgo_09`** has `0 / 499 = 0.00%` in its first 500 frames (`dup_frac_lt_0_5 = 0.0000`) but `89 / 2036 = 4.37%` (`0.0437`) across the full clip—making `4.37%` the true full-clip maximum across the 10 CS:GO clean clips (`0` clips `> 10%`), whereas `10.42%` was the 500-frame prefix maximum (`clean_ext_csgo_01`). (Note also that Step 2 had used raw `1280x720` pixels for `check_duplicate_cadence`, which gave `10.42%` prefix on `clean_ext_csgo_01`, matching canonical `800x450` at `52/499 = 10.42%`.)
- **Discrepancy B — Valorant Clean Max `15.23%` vs `14.10%` and `2` clips vs `1` clip `> 10%`:**
  - **`clean_ext_valorant_07`** (`540` frames, `539` total pairs) has all **`76`** duplicate pairs inside its first `499` pairs and `0` in its final `40` pairs: `76 / 499 = 15.23%` (`dup_frac_lt_0_5_prefix500`) vs `76 / 539 = 14.10%` (`dup_frac_full_canonical`), and anchor-held collapse skipped `66 / 539 = 12.24%` (`collapse_frac_ingested`).
  - **`clean_ext_valorant_05`** (`720` frames, `719` total pairs) has all **`51`** duplicate pairs inside its first `499` pairs and `0` in its remaining `220` pairs: `51 / 499 = 10.22%` (`> 10%` on the 500-frame prefix) vs `51 / 719 = 7.09%` (`< 10%` across the full clip). Thus **2 clips** exceeded `10%` under the 500-frame prefix (`clean_ext_valorant_05` at `10.22%`, `clean_ext_valorant_07` at `15.23%`), whereas **only 1 clip** (`clean_ext_valorant_07` at `14.10%`) exceeds `10%` across the full clip.
- **Additional Prefix-500 Misfires Uncovered on Cheat Clips:**
  - `cheat_csgo_07` (`11.82%` prefix vs `28.88%` full) and `cheat_csgo_09` (`0.40%` prefix vs `27.93%` full) were NOT collapsed in Week 5 (`collapse_frac_ingested = 0.0`) because `cheat_csgo_09` had active motion in its first `8.3s` and `cheat_csgo_07` had raw-resolution prefix `9.42% < 10%` in Week 5; similarly `cheat_valorant_04` had `2.40%` prefix vs `15.47%` full (`collapse_frac_ingested = 0.0`), while `cheat_valorant_09` had `13.83%` prefix vs `6.65%` full (`collapse_frac_ingested = 5.15%`). Adopting `dup_frac_full_canonical` eliminates all prefix-window artifacts.

#### Population Summary Across All 41 Clips (from [gate_step3_reconcile_and_groups.json](file:///C:/AI%20Projects/Nocturnum/reports/week6/gate_step3_reconcile_and_groups.json))

| Population (`n` clips) | Legacy Prefix-500 `dup_frac_lt_0_5` Mean / Max (`>10%` count) | **Canonical Full-Clip `dup_frac_full_canonical`** Mean / Max (`>10%` count) | **Canonical Ingestion `collapse_frac_ingested`** Mean / Max (collapsed clips) | **Static Noise Floor Median** (Clip Median / Clip Mean) | **Static Noise Floor Mean** (Clip Median / Clip Mean) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CS:GO Exploratory Clean (`10`)** | `1.04%` / `10.42%` (`1`) | **`1.79%` / `4.37%` (`0`)** | **`0.00%` / `0.00%` (`0`)** | **`0.000123` / `0.000136`** | **`0.000159` / `0.000168`** |
| **CS:GO Cheat excl. CS2 (`10`)** | `33.37%` / `69.94%` (`6`) | **`39.23%` / `73.52%` (`7`)** | **`29.29%` / `65.43%` (`5`)** | **`0.000008` / `0.000050`** | **`0.000081` / `0.000107`** |
| **CS2 Exploratory (`1`: `cheat_csgo_04`)** | `14.83%` / `14.83%` (`1`) | **`10.48%` / `10.48%` (`1`)** | **`0.00%` / `0.00%` (`0`)** | **`0.000015` / `0.000015`** | **`0.000127` / `0.000127`** |
| **Valorant Exploratory Clean (`10`)** | `5.23%` / `15.23%` (`2`) | **`4.44%` / `14.10%` (`1`)** | **`1.22%` / `12.24%` (`1`)** | **`0.000156` / `0.000152`** | **`0.000192` / `0.000185`** |
| **Valorant Cheat (`10`)** | `7.84%` / `32.46%` (`4`) | **`6.66%` / `15.47%` (`3`)** | **`2.95%` / `15.24%` (`3`)** | **`0.000079` / `0.000086`** | **`0.000137` / `0.000137`** |

---

### Task 4: Revised Nuisance Diagnostic (Original Exploratory Clean vs Cheat)

Per instructions, **all `p`-values and `"20/20 clips separated"` headlines are removed** because the exploratory clean side in both games has only **`1` independent source group** (`single_group_side_present = True`). Effect sizes (`Cohen's d`, `Cliff's delta`), clip min–max ranges, and `ranges_disjoint` flags are retained, and `fps` (`59.94` vs `60.00`) is explicitly classified as a **`source_tag`** (container metadata stamp; kinematics divide by frame `dt`), NOT a physical confound mechanism.

| Game (Independent Groups: Clean vs Cheat) | Property | Role | Clean Median `[Min, Max]` | Cheat Median `[Min, Max]` | Ranges Disjoint? | `Cohen's d` | `Cliff's delta` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CS:GO (`1` vs `3` groups)** | `bitrate_kbps` | `confound_mechanism` | `7706.7 [5486.2, 9322.4]` | `1603.2 [1576.7, 5865.2]` | `False` | `+3.103` | `+0.96` |
| **CS:GO (`1` vs `3` groups)** | `resolution_width_px` | `confound_mechanism` | `1280.0 [1280.0, 1280.0]` | `848.0 [848.0, 1920.0]` | `False` | `+0.944` | `+0.60` |
| **CS:GO (`1` vs `3` groups)** | `dup_frac_full_canonical` | `confound_mechanism` | `0.0144 [0.0000, 0.0437]` | `0.3987 [0.0584, 0.7352]` | **`True`** | `-1.963` | **`-1.00`** |
| **CS:GO (`1` vs `3` groups)** | `static_noise_floor_median` | `confound_mechanism` | `0.000123 [0.000072, 0.000223]` | `0.000008 [0.000000, 0.000245]` | `False` | `+1.199` | `+0.62` |
| **CS:GO (`1` vs `3` groups)** | `static_noise_floor_mean` | `confound_mechanism` | `0.000159 [0.000122, 0.000225]` | `0.000081 [0.000059, 0.000238]` | `False` | `+1.223` | `+0.62` |
| **CS:GO (`1` vs `3` groups)** | `fps` | **`source_tag`** | `59.94 [59.94, 59.94]` | `60.00 [60.00, 60.00]` | **`True`** | `undef (SD=0)` | `-1.00` |
| **Valorant (`1` vs `8` groups)** | `bitrate_kbps` | `confound_mechanism` | `9656.9 [7302.8, 11188.4]` | `5143.7 [3124.1, 6250.9]` | **`True`** | `+3.705` | **`+1.00`** |
| **Valorant (`1` vs `8` groups)** | `resolution_width_px` | `confound_mechanism` | `1920.0 [1920.0, 1920.0]` | `1920.0 [1280.0, 1920.0]` | `False` | `+0.447` | `+0.10` |
| **Valorant (`1` vs `8` groups)** | `dup_frac_full_canonical` | `confound_mechanism` | `0.0291 [0.0000, 0.1410]` | `0.0531 [0.0071, 0.1547]` | `False` | `-0.427` | `-0.30` |
| **Valorant (`1` vs `8` groups)** | `static_noise_floor_median` | `confound_mechanism` | `0.000156 [0.000071, 0.000237]` | `0.000079 [0.000000, 0.000172]` | `False` | `+1.063` | `+0.54` |
| **Valorant (`1` vs `8` groups)** | `static_noise_floor_mean` | `confound_mechanism` | `0.000192 [0.000144, 0.000225]` | `0.000137 [0.000039, 0.000200]` | `False` | `+1.121` | `+0.60` |
| **Valorant (`1` vs `8` groups)** | `fps` | **`source_tag`** | `60.00 [60.00, 60.00]` | `60.00 [59.44, 60.00]` | `False` | `+0.447` | `+0.10` |

---

### Task 5: Windows per `source_group` (`2s` & `4s`) and `> 40%` Concentration Flags

#### A. Cheat & Exploratory External Clean Windows per `source_group`

| Dataset / Game | `source_group` | Clips (`%` of Game) | `2s` Windows (`%` of Game) | `4s` Windows (`%` of Game) | Flag `> 40%` Windows? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **CS:GO Cheat (`10` clips, `133` `2s` / `61` `4s`)** | **`Gaming Flavorz`** (`cheat_csgo_05–11`) | `7` (`70.00%`) | **`95` (`71.43%`)** | **`44` (`72.13%`)** | **`FLAGGED (>40%)`** |
| CS:GO Cheat | `cs2tracker` (`cheat_csgo_01–02`, invalid platform tag) | `2` (`20.00%`) | `24` (`18.05%`) | `11` (`18.03%`) | No |
| CS:GO Cheat | `Varizio` (`cheat_csgo_03`) | `1` (`10.00%`) | `14` (`10.53%`) | `6` (`9.84%`) | No |
| **CS2 Exploratory (`1` clip, `9` `2s` / `4` `4s`)** | **`SanjiVins0`** (`cheat_csgo_04`, separate CS2 dir) | `1` (`100.00%`) | **`9` (`100.00%`)** | **`4` (`100.00%`)** | **`FLAGGED (>40%)`** |
| **Valorant Cheat (`10` clips, `142` `2s` / `106` `4s`)** | `Díganme mi LIC 💎` (`cheat_valorant_08`) | `1` (`10.00%`) | `35` (`24.65%`) | `35` (`33.02%`) | No |
| Valorant Cheat | `afuwin` (`cheat_valorant_06`) | `1` (`10.00%`) | `35` (`24.65%`) | `35` (`33.02%`) | No |
| Valorant Cheat | `frozenwatermelon` (`cheat_valorant_01, 03`) | `2` (`20.00%`) | `26` (`18.31%`) | `15` (`14.15%`) | No |
| Valorant Cheat | `duiorawcheese` (`cheat_valorant_02, 10`) | `2` (`20.00%`) | `23` (`16.20%`) | `13` (`12.26%`) | No |
| Valorant Cheat | `VOIDWIN` (`cheat_valorant_04`) | `1` (`10.00%`) | `14` (`9.86%`) | `5` (`4.72%`) | No |
| Valorant Cheat | `Nurat` (`cheat_valorant_09`) | `1` (`10.00%`) | `7` (`4.93%`) | `3` (`2.83%`) | No |
| Valorant Cheat | `SysInfo Software` (`cheat_valorant_05`) | `1` (`10.00%`) | `2` (`1.41%`) | `0` (`0.00%`) | No |
| Valorant Cheat | `摄影师骥彬在京都` (`cheat_valorant_07`) | `1` (`10.00%`) | `0` (`0.00%`) | `0` (`0.00%`) | No |
| **CS:GO Exploratory Clean (`10` clips)** | **`csgo_overpass_snapyt`** (`clean_ext_csgo_01–10`) | `10` (`100.00%`) | **`156` (`100.00%`)** | **`76` (`100.00%`)** | **`FLAGGED (>40%)`** |
| **Valorant Exploratory Clean (`10` clips)** | **`valorant_clean_single_recording`** (`01–10`) | `10` (`100.00%`) | **`97` (`100.00%`)** | **`47` (`100.00%`)** | **`FLAGGED (>40%)`** |

*Why `Gaming Flavorz` dominates CS:GO cheat windows (`71.4%` at `2s`, `72.1%` at `4s`):* The Week 5 `35`-window cap was enforced **per clip**, not **per `source_group`**. Because `flush1`–`flush7` were split into 7 short clip files from one YouTube compilation (`3ivg948oXGw`), each stayed below `35` windows individually (`8` to `19` windows per clip), summing to `95` windows across the group.

#### B. Main Clean Dataset (`windows_2s.parquet` / `windows_4s.parquet`, Grouped by `match_id`)

- **`csgo_competitive` (`4` matches, `7,296` `2s` / `3,540` `4s`):** Match `g151-c-20220408101229287323360_de_dust2` has `156/287` clips (`54.36%`), **`3,675/7,296` `2s` windows (`50.37%`)**, and **`1,768/3,540` `4s` windows (`49.94%`)** -> **`FLAGGED (>40%)`**; remaining 3 matches have `35.32%`, `14.21%`, and `0.10%` (`2s`).
- **`valorant` (`1,680` `2s` / `797` `4s`) & `teapearce` (`2,736` `2s` / `1,349` `4s`):** Carry single domain-level `match_id` tags (`valorant_capture` `100%`, `teapearce_drill` `100%` -> **`FLAGGED (>40%)`** on `match_id`; split by capture session/file in Week 6).
- **`csgo_expert` (`13` demos, `330` `2s` / `88` `4s`):** **`0` groups `> 40%`** (largest demo `expert_1654838343` is `20.30%` at `2s` and `26.14%` at `4s`).

---

### Task 6: Matched `ffmpeg` Re-Encode Control (`data/derived/reencode_control/`)

- **`ffmpeg` check:** Not on Windows system `PATH`, **but already installed inside `.\venv`** via `imageio_ffmpeg` (`ffmpeg-win-x86_64-v9.0.2.exe`, `libx264` High profile, `yuv420p`); zero packages installed.
- **Re-encode design (`seed=42` stratified target bitrates, 2-pass `libx264` High `yuv420p`, audio stripped):**
  - **CS:GO (`10` clips):** Downscaled from `1280x720` to **`848x478`** (`-vf scale=848:478:flags=area`), `59.94 fps` preserved, encoded across **`1,600–5,860 kbps`** (actual achieved: **`1,599.1–5,844.1 kbps`**, mean `3,723.1 kbps`). Produced **`129` `2s` windows** (vs `156` original; `27` low-motion windows dropped just below `moving_fraction >= 0.30` after quantization smoothing) and **`64` `4s` windows** (vs `76` original).
  - **Valorant (`10` clips):** Kept at **`1920x1080`**, `60.00 fps` preserved, encoded across **`3,125–6,250 kbps`** (actual achieved: **`3,240.0–6,207.4 kbps`**, mean `4,756.0 kbps`). Produced **`91` `2s` windows** (vs `97` original; `90` exact timestamp matches) and **`45` `4s` windows** (vs `47` original).

#### A. Nuisance Diagnostic After Matched Re-Encoding (Re-Encoded Clean vs Cheat)

| Game | Nuisance Property | Original `Cohen's d` / `Cliff's delta` (Disjoint?) | **Re-Encoded `Cohen's d` / `Cliff's delta` (Disjoint?)** | Outcome |
| :--- | :--- | :---: | :---: | :--- |
| **Valorant** | `bitrate_kbps` | `+3.705` / `+1.00` (`True`) | **`-0.455` / `-0.28` (`False`)** | **DISAPPEARED** (ranges fully overlap: `3240–6207` vs `3124–6251 kbps`) |
| **Valorant** | `resolution_width_px` | `+0.447` / `+0.10` (`False`) | **`+0.447` / `+0.10` (`False`)** | Unchanged (already `1920px` on `10/10` clean vs `9/10` cheat) |
| **Valorant** | `dup_frac_full_canonical` | `-0.427` / `-0.30` (`False`) | **`-0.409` / `-0.26` (`False`)** | Unchanged (`4.51%` vs `6.66%` mean, overlapping) |
| **Valorant** | `static_noise_floor_median` | `+1.063` / `+0.54` (`False`) | **`+1.005` / `+0.52` (`False`)** | **REMAINS** (`0.000158` vs `0.000079` median; scene/HUD texture, not bitrate) |
| **Valorant** | `static_noise_floor_mean` | `+1.121` / `+0.60` (`False`) | **`+1.125` / `+0.52` (`False`)** | **REMAINS** (`0.000189` vs `0.000137` median) |
| **CS:GO** | `bitrate_kbps` | `+3.103` / `+0.96` (`False`) | **`+0.548` / `+0.40` (`False`)** | **DISAPPEARED** (`1599–5844` vs `1577–5865 kbps`; residual `d=0.55` only because 7 `flush` clips cluster at `1.6 Mbps`) |
| **CS:GO** | `resolution_width_px` | `+0.944` / `+0.60` (`False`) | **`-0.767` / `-0.30` (`False`)** | **MATCHED TO MODAL CHEAT `848x478`** (`10/10` re-enc `848` vs `7/10` cheat `848`, `2` at `1280`, `1` at `1920`) |
| **CS:GO** | `dup_frac_full_canonical` | `-1.963` / `-1.00` (`True`) | **`-1.961` / `-1.00` (`True`)** | **REMAINS DISJOINT** (`0.0–4.47%` vs `5.84–73.52%`: 30-in-60 capture cadence in `flush` clips is a capture artifact, not bitrate/resolution) |
| **CS:GO** | `static_noise_floor_median` | `+1.199` / `+0.62` (`False`) | **`+0.964` / `+0.60` (`False`)** | **SLIGHTLY REDUCED (`1.20 -> 0.96`), REMAINS** (`0.000108` vs `0.000008` median; exact-duplicate frames in cheat clips produce exact `0.0` static flow) |
| **CS:GO** | `static_noise_floor_mean` | `+1.223` / `+0.62` (`False`) | **`+1.021` / `+0.60` (`False`)** | **SLIGHTLY REDUCED (`1.22 -> 1.02`), REMAINS** |
| **CS:GO** | `fps` (`source_tag`) | `undef` / `-1.00` (`True`) | **`undef` / `-1.00` (`True`)** | **REMAINS (`source_tag` only:** `59.94` NTSC vs `60.00` integer container header) |

#### B. Within-Clip Kinematic & Target Feature Sensitivity (Original Clean vs Own Re-Encoded Version — Effect Sizes Only, NOT Detection)

Comparing identical timestamps (`129` matched `2s` windows across `10` CS:GO clips; `90` matched `2s` windows across `10` Valorant clips) and `10`-clip means quantifies pure compression/downscale perturbation:
- **High rank-order preservation across all 15 core kinematic features:** Window-level `Pearson r` is **`0.9410–0.9990`** in CS:GO (`848x478` downscale + `1.6–5.9 Mbps`) and **`0.8139–0.9995`** (`13/15` features `r > 0.978`) in Valorant (`1080p` `3.1–6.3 Mbps`).
- **Small systematic downward damping of flow velocity/acceleration:** H.264 block quantization (plus `848x478` downscale in CS:GO) slightly attenuates high-frequency texture gradients, shifting `norm_mag_mean`, `nominal_ang_speed_mean`, and `clip_acc_mean` **downward consistently across windows**:
  - Because the shift has almost zero variance in sign across windows, **paired `Cohen's d_z`** (`mean(diff) / sd(diff)`) is large in consistency (`d_z = -1.09` for CS:GO `norm_mag_mean`, `-1.06` for `clip_acc_mean`; `d_z = -1.13` for Valorant `norm_mag_mean`, `-0.69` for `clip_acc_mean`), **even though the magnitude of the shift relative to natural clean population spread (`shift_in_orig_sd = mean_diff / sd_orig`) is very small:** **`-0.05` to `-0.17 SD`** in CS:GO (`median |rel diff| = 1.0%–7.4%`) and **`-0.02` to `-0.14 SD`** in Valorant (`median |rel diff| = 0.9%–5.3%`).
- **Clip-level `z`-score directional means (`clip_zscore_dx_mean`, `clip_zscore_dy_mean`, already excluded from the primary 20-feature set) and sparse YOLOv8 target features (`target_ang_speed_present`, `nominal_target_ang_deg_mean`, `target_dist_p95_present`) are the most compression-sensitive:** Downscaling CS:GO to `848x478` shifts `nominal_target_ang_deg_mean` by `-0.34 SD` (`d_z = -0.65`, `median |rel diff| = 27.8%`) and `target_ang_speed_present` by `+0.36 SD` (`r = 0.32`, `median |rel diff| = 42.7%`) due to bounding-box jitter on distant `478p` player silhouettes; in Valorant (`1080p` bitrate reduction only), `target_presence_share` drops slightly (`0.0157 -> 0.0113`, `d_z = -0.39`) and `target_ang_speed_present` shifts `-0.51 SD` across the `14` target-present window pairs (`r = 0.58`).

| Feature (Selected Representative Subset, Matched `2s` Windows) | CS:GO `848x478` (`n=129`): `d_z` | CS:GO Shift (`orig SD`) | CS:GO Med `|Rel%|` / `r` | Valorant `1080p` (`n=90`): `d_z` | Valorant Shift (`orig SD`) | Valorant Med `|Rel%|` / `r` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `clip_log_jerk_over_vel_mean` | `-0.296` | `-0.074 SD` | `1.00%` / `0.970` | `+0.214` | `+0.064 SD` | `0.94%` / `0.955` |
| `clip_acc_mean` | `-1.058` | `-0.094 SD` | `4.60%` / `0.996` | `-0.686` | `-0.049 SD` | `1.98%` / `0.998` |
| `clip_jerk_mean` | `-0.880` | `-0.085 SD` | `4.76%` / `0.996` | `-0.247` | `-0.022 SD` | `2.53%` / `0.996` |
| `clip_max_over_med` | `-0.100` | `-0.014 SD` | `3.24%` / `0.992` | `+0.406` | `+0.047 SD` | `2.37%` / `0.997` |
| `norm_mag_mean` | `-1.089` | `-0.117 SD` | `5.59%` / `0.995` | `-1.132` | `-0.086 SD` | `2.79%` / `0.997` |
| `nominal_ang_speed_median` | `-0.755` | `-0.166 SD` | `7.43%` / `0.979` | `-0.921` | `-0.141 SD` | `4.34%` / `0.989` |
| `reversal_rate_per_sec` | `-0.220` | `-0.044 SD` | `0.00%` / `0.981` | `-0.234` | `-0.132 SD` | `0.00%` / `0.837` |
| `target_presence_share` | `-0.137` | `-0.046 SD` | `7.76%` / `0.943` | `-0.395` | `-0.105 SD` | `0.00%` / `0.972` |
| `target_ang_speed_present` (`n=80` / `14`) | `+0.140` | `+0.356 SD` | `42.69%` / `0.319` | `-0.577` | `-0.507 SD` | `11.82%` / `0.582` |
| `nominal_target_ang_deg_mean` (`n=80` / `14`) | `-0.652` | `-0.343 SD` | `27.75%` / `0.852` | `-0.138` | `-0.048 SD` | `9.93%` / `0.953` |

*Reminder: These are paired clean-vs-reencoded-clean pipeline perturbation effect sizes only; nothing here is evidence of cheat detection.*

---

## 4. Discrepancy Log

| ID | Description | Status | Resolution / Finding |
| :--- | :--- | :---: | :--- |
| **D1** | CS:GO clean duplicate max `10.42%` (`1` clip `>10%`) vs `4.37%` (`0` clips `>10%`) in Step 2 | **`RESOLVED`** | `10.42%` (`52/499`) was the legacy 500-frame prefix on `clean_ext_csgo_01` (buy-phase freeze); across the full clip `clean_ext_csgo_01` is `4.29%` (`54/1258`) and the true full-clip max across CS:GO clean is `4.37%` (`89/2036` on `clean_ext_csgo_09`). Canonical metric fixed to `dup_frac_full_canonical`. |
| **D2** | Valorant clean duplicate max `15.23%` (`2` clips `>10%`) vs `14.10%` (`1` clip `>10%`) in Step 2 | **`RESOLVED`** | `clean_ext_valorant_07` (`539` pairs) has all `76` duplicate pairs in its first `499` pairs (`76/499 = 15.23%` prefix vs `76/539 = 14.10%` full, `12.24%` anchor-collapsed), and `clean_ext_valorant_05` (`719` pairs) has all `51` duplicate pairs in its first `499` pairs (`51/499 = 10.22%` prefix vs `51/719 = 7.09%` full). |
| **D3** | Static SHA-256 test pin on human-edited `cheat_clip_provenance.csv` | **`RESOLVED`** | Replaced with dynamic pre-op == post-op SHA-256 verification in `test_week6_gate_check.py`, `test_week6_gate_step2.py`, and `test_week6_gate_step3.py`. Verified live when user hand-filled `label_evidence` to `21/21`. |
| **D4** | Platform name `cs2tracker` in `creator_channel` on `cheat_csgo_01` & `cheat_csgo_02` | **`OPEN`** | Correctly flagged `INVALID` under Gate (b) (`19/21` cheat rows valid). Requires user edit in `cheat_clip_provenance.csv` to explicit `unknown_cs2tracker_01` / `unknown_cs2tracker_02` (or actual suspect IDs if known). |
| **D5** | Unverified Reddit "no proof" `label_evidence` on **two** cheat rows (`cheat_csgo_04` AND `cheat_valorant_03`) | **`OPEN`** | User's newly completed `label_evidence` annotations record `"Reddit post claims player is cheating; no proof"` on both `cheat_csgo_04` (already isolated in `cs2_exploratory`) AND **`cheat_valorant_03`** (`POV-You-use-SnapYT.App.mp4`, YouTube URL `aHDlq3wjCX8`, `frozenwatermelon`, currently in `windows_{2s,4s}_cheat.parquet` with `12` `2s` and `7` `4s` windows). Needs user verification/exclusion decision before Part 4. |
| **D6** | `cheat_csgo_07`, `cheat_csgo_09`, and `cheat_valorant_04` have full-clip `dup_frac_full_canonical > 10%` (`28.9%`, `27.9%`, `15.5%`) but were NOT collapsed (`0.0%`) in Week 5 | **`OPEN`** | Week 5 `extract_clip_features_dedup` gated deduplication on the 500-frame prefix (`check_duplicate_cadence(max_frames=500)`), missing clips whose duplicates occurred after `8.3s`.Existing parquets are untouched per guardrails; decide whether to switch ingestion trigger to `dup_frac_full_canonical > 0.10` before Part 4. |

---

## 5. `FAIL` / `UNCERTAIN` Items

- **`FAIL` — Gate Sub-Condition (a) (`Independent Clean Groups >= N`):** CS:GO has `0 / 4` valid independent clean groups (`1` unattributed single-video exploratory group `csgo_overpass_snapyt`); Valorant has `0 / 5` valid independent clean groups (`1` unattributed single-recording exploratory group `valorant_clean_single_recording`).
- **`FAIL` — Gate Sub-Condition (b) (`Valid Creator on Every Row`):** `cheat_csgo_01` and `cheat_csgo_02` use platform name `cs2tracker` (`19/21` cheat valid); all `20` exploratory clean rows have empty `creator_channel` (`0/20` clean valid).
- **`FAIL` (Concentration Warning) — CS:GO Cheat `source_group` Share `> 40%`:** `Gaming Flavorz` (`cheat_csgo_05–11`) comprises **`71.43%`** (`95/133`) of CS:GO `2s` cheat windows and **`72.13%`** (`44/61`) of `4s` cheat windows because the `35`-window cap was applied per clip rather than per `source_group`.
- **`UNCERTAIN` — `cheat_valorant_03` Label Evidence (`"Reddit post claims player is cheating; no proof"`):** Unlike `cheat_csgo_04` (already isolated in `cs2_exploratory`), `cheat_valorant_03` is currently inside `windows_{2s,4s}_cheat.parquet` (`12` `2s` windows, `7` `4s` windows). Confirm whether that `label_evidence` string was a copy-paste artifact (its URL is YouTube `POV-You-use-SnapYT.App.mp4` by `frozenwatermelon`) or genuinely lacks proof and should be excluded from primary cheat evaluation.
- **`UNCERTAIN` — Static Noise Floor Residual Separation (`|d| ~ 0.96–1.13`) After Bitrate/Resolution Matching:** Matched 2-pass `ffmpeg` re-encoding eliminated bitrate separation (`|d|: 3.71 -> 0.46` Valorant; `3.10 -> 0.55` CS:GO) but barely moved static noise floor (`+1.06 -> +1.01` Valorant; `+1.20 -> +0.96` CS:GO), showing static noise floor is driven primarily by exact-zero duplicate frames and source HUD/capture pipeline characteristics rather than H.264 bitrate alone.

---

## 6. Decisions Needed

### Decision 1: Per-`source_group` Window Cap vs Per-Clip Window Cap for Part 4 Evaluation
- **Question:** How should we handle `Gaming Flavorz` (`cheat_csgo_05–11`) holding `71.43%` (`95/133`) of CS:GO `2s` cheat windows?
- **Options:**
  - **Option A (Recommended):** Report **both** group-equalized metrics (macro-average across `source_group`, or cap each `source_group` at `<= 35` windows total) **and** pooled window metrics, with `source_group` macro-average as primary so one compilation video cannot dominate CS:GO results.
  - **Option B:** Add `2–3` additional independent CS:GO cheat creators so `Gaming Flavorz` drops below `40%` naturally, plus cap per `source_group` at `35` windows.
  - **Option C:** Keep the existing per-clip `35`-window cap unchanged.
- **Consequence:** Option C leaves `>71%` of CS:GO cheat windows tied to a single `848x478` 30-in-60 compilation (`Gaming Flavorz`), confounding CS:GO evaluation with one creator's capture pipeline. Option A/B bounds single-source dominance cleanly.

### Decision 2: Resolution of `cheat_csgo_01`, `cheat_csgo_02` (`cs2tracker`), and `cheat_valorant_03` (`"no proof"`)
- **Question:** How will you update `cheat_csgo_01–02` in `cheat_clip_provenance.csv` to satisfy Gate (b), and should `cheat_valorant_03` stay in primary Valorant cheat windows?
- **Options:**
  - **Option A (Recommended):** You edit `creator_channel` on `cheat_csgo_01` and `cheat_csgo_02` to `unknown_cs2tracker_01` and `unknown_cs2tracker_02` (distinct Overwatch suspects, or `unknown_cs2tracker` if treated as one source), and inspect `cheat_valorant_03` (`aHDlq3wjCX8`): if it is a copy-paste typo in `label_evidence`, update `label_evidence`; if genuinely unverified, mark it for exclusion alongside `cheat_csgo_04`.
  - **Option B:** Drop `cheat_csgo_01`, `cheat_csgo_02`, and `cheat_valorant_03` from primary evaluation.
- **Consequence:** Option A resolves Gate (b) on the cheat CSV (`21/21` valid) and prevents unverified accusations from contaminating Valorant primary cheat windows without losing valid Overwatch clips.

### Decision 3: Sourcing `N >= 4` (CS:GO) and `N >= 5` (Valorant) Independent Clean Groups to Pass Gate (a) & (b)
- **Question:** How do you want to populate independent external clean control clips to clear Gate (a) (`4` CS:GO, `5` Valorant) and Gate (b)?
- **Options:**
  - **Option A (Recommended):** Collect `1–2` short gameplay clips each from at least `4` distinct known CS:GO creators and `5` distinct known Valorant creators (`60 fps`, `720p/1080p` YouTube/stream uploads matching cheat upload bitrates `2–6 Mbps`), record their `creator_channel` and `source_url` in `data/clean_clips/clean_clip_provenance.csv` (and assign `unknown_clean_csgo_overpass` / `unknown_clean_valorant_01` to the existing 2 single-recording groups so they count as `1` group each rather than `0`), leaving `3` more CS:GO sources and `4` more Valorant sources to add.
  - **Option B:** Lower `N` via CLI flags (`--min-clean-csgo`, `--min-clean-valorant`).
- **Consequence:** Option A satisfies Gate (a) (`4/4` CS:GO, `5/5` Valorant) and Gate (b) (`100%` valid creators) with genuine multi-creator variance, whereas Option B weakens external false-positive control diversity.

---

## 7. Test Results

Executed full test suite (`.\venv\Scripts\pytest.exe -q`):
- **Result:** **`172 passed in 11.55s`** (`0` failures, `0` errors).
- **New/Updated Coverage:**
  - `tests/test_week6_gate_step3.py` (`9` tests): Gate (a) configurable `N` (`Valorant=5`, `CS:GO=4`) without requiring `clean_same_source`, Gate (b) platform-name rejection (`cs2tracker`, `youtube`) vs explicit `unknown_*` acceptance, synthetic `MET` verification when `N` valid groups are supplied, dynamic pre/post-op CSV hash immutability, 41-clip duplicate/noise-floor reconciliation, revised nuisance schema (`0` `p`-values, `fps == source_tag`), `>40%` group flags, and matched re-encode control outputs & zero-detection-metric guardrails.
  - `tests/test_week6_gate_check.py` & `tests/test_week6_gate_step2.py`: Updated to dynamic pre/post-run CSV hash guards.

---

## 8. Gate Status per Sub-Condition

| Sub-Condition | Rule | Current Measurement | Status |
| :--- | :--- | :--- | :---: |
| **Gate (a) — CS:GO Clean Groups** | `>= 4` valid independent clean groups (`same-creator` pairs informational) | **`0 / 4`** valid clean groups (`1` unattributed raw video; `0` same-creator pairs) | **`NOT MET`** |
| **Gate (a) — Valorant Clean Groups** | `>= 5` valid independent clean groups (`same-creator` pairs informational) | **`0 / 5`** valid clean groups (`1` unattributed raw video; `0` same-creator pairs) | **`NOT MET`** |
| **Gate (b) — Cheat Row Creators** | Valid non-platform `creator_channel` (or `unknown_*`) on all `21` rows | **`19 / 21`** valid (`INVALID`: `cheat_csgo_01`, `cheat_csgo_02` -> `'cs2tracker'`) | **`NOT MET`** |
| **Gate (b) — Clean Row Creators** | Valid non-platform `creator_channel` (or `unknown_*`) on all `20` rows | **`0 / 20`** valid (`INVALID`: `clean_ext_csgo_01–10`, `clean_ext_valorant_01–10` -> `''`) | **`NOT MET`** |
| **Overall Week 6 Gate** | Gate (a) `MET` **AND** Gate (b) `MET` | Gate (a) `NOT MET`, Gate (b) `NOT MET` | **`NOT MET`** |

**Explicit Statement:** Nothing in this report is evidence of cheat detection. No Week 6 model was loaded or scored, no model was trained, and no cheat-vs-clean detection metric (`AUROC`, `FPR`, `accuracy`) was computed. Stopping here as instructed.
