# Week 6 Gate, Step 2: Decisions Recorded & Exploratory Clean Ingestion Report

## 1. Summary
Recorded Step 2 governance decisions: manual `creator_channel` curation (Decision 1A), single shared `source_group` (`Gaming Flavorz`) across `cheat_csgo_05`–`11` (Decision 3A), and requiring multiple independent clean sources per game for real Part 4 evaluation while restricting `data/clean_clips/` to an exploratory pipeline check (Decision 2C).
Backed up human-edited `cheat_clip_provenance.csv` without modifying a single byte, created `data/clean_clips/clean_clip_provenance.csv` (`20` `clean_external` rows), generated the derived `cheat_source_groups_derived.csv` table, and extended `validate_cheat_provenance.py` with unit tests.
Processed all `20` candidate clean clips through the exact Week 5 cheat pipeline (`seed=42`, cap `35`/clip), writing `253` 2-second (`156` CS:GO, `97` Valorant) and `123` 4-second (`76` CS:GO, `47` Valorant) exploratory windows exclusively under `data/derived/windows_clean_controls/`.
Nuisance separability diagnostics (confound size only; zero model training or detection metrics) show complete `20/20` single-feature confound separation in both games (`fps` in CS:GO, `bitrate_kbps` in Valorant), and with only `1` clean source per game, group-aware CV is impossible on the clean side.
**Exploratory results are a pipeline check only and are NOT evidence of detection**; no window was scored by any Week 6 model, all `169/169` unit tests pass, and **Gate Conditions (a) and (b) remain NOT MET**.

---

## 2. Files Created and Modified (With Full Paths)

### 2.1 Files Created or Updated in Step 2

| File | Full Path | Action | Purpose |
|---|---|---|---|
| [`cheat_clip_provenance.backup_20261201_111955.csv`](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.backup_20261201_111955.csv) | `C:\AI Projects\Nocturnum\data\cheat_clips\cheat_clip_provenance.backup_20261201_111955.csv` | Created | Timestamped bit-identical backup of human-edited `cheat_clip_provenance.csv` (earlier backup `cheat_clip_provenance.backup_20261201_105039.csv` also preserved) |
| [`clean_clip_provenance.csv`](file:///c:/AI%20Projects/Nocturnum/data/clean_clips/clean_clip_provenance.csv) | `C:\AI Projects\Nocturnum\data\clean_clips\clean_clip_provenance.csv` | Created | Separate 20-row provenance table (`label=clean_external`, `review_status=clean_candidate_unverified`) for `data/clean_clips/` |
| [`cheat_source_groups_derived.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/cheat_source_groups_derived.csv) | `C:\AI Projects\Nocturnum\data\derived\windows_clean_controls\cheat_source_groups_derived.csv` | Created | Derived 21-row cheat `source_group` and `group_basis` table (`cheat_csgo_05`–`11` unified under `Gaming Flavorz`) |
| [`windows_2s_exploratory_clean_external.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/windows_2s_exploratory_clean_external.parquet) | `C:\AI Projects\Nocturnum\data\derived\windows_clean_controls\windows_2s_exploratory_clean_external.parquet` | Created | Exploratory 2.0s windows (`253` rows: `156` CS:GO, `97` Valorant; unmerged, unscored) |
| [`windows_4s_exploratory_clean_external.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/windows_4s_exploratory_clean_external.parquet) | `C:\AI Projects\Nocturnum\data\derived\windows_clean_controls\windows_4s_exploratory_clean_external.parquet` | Created | Exploratory 4.0s windows (`123` rows: `76` CS:GO, `47` Valorant; unmerged, unscored) |
| [`exploratory_frame_features/`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/exploratory_frame_features) | `C:\AI Projects\Nocturnum\data\derived\windows_clean_controls\exploratory_frame_features\{csgo,valorant}\*.parquet` | Created | Per-clip exploratory frame-level feature parquets (`20` files) inside `windows_clean_controls/` |
| [`exploratory_clean_ingestion_summary.json`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/exploratory_clean_ingestion_summary.json) | `C:\AI Projects\Nocturnum\data\derived\windows_clean_controls\exploratory_clean_ingestion_summary.json` | Created | Per-clip frame, duplicate-collapse, quality-gate, and window summary for exploratory ingestion |
| [`validate_cheat_provenance.py`](file:///c:/AI%20Projects/Nocturnum/scripts/validate_cheat_provenance.py) | `C:\AI Projects\Nocturnum\scripts\validate_cheat_provenance.py` | Modified | Extended validator to accept `clean_external`, validate `clean_clip_provenance.csv`, and require valid `creator_channel` / `unknown_*` + `>=2` `clean_same_source` groups before gate `MET` |
| [`prepare_week6_gate_step2_provenance_and_audits.py`](file:///c:/AI%20Projects/Nocturnum/scripts/prepare_week6_gate_step2_provenance_and_audits.py) | `C:\AI Projects\Nocturnum\scripts\prepare_week6_gate_step2_provenance_and_audits.py` | Created | Backup, `clean_clip_provenance.csv` builder, derived `source_group` table, nuisance separability diagnostic, and label-evidence audit |
| [`ingest_exploratory_clean_controls.py`](file:///c:/AI%20Projects/Nocturnum/scripts/ingest_exploratory_clean_controls.py) | `C:\AI Projects\Nocturnum\scripts\ingest_exploratory_clean_controls.py` | Created | Exact Week 5 pipeline runner for exploratory `clean_external` clips |
| [`gate_step2_diagnostics.json`](file:///c:/AI%20Projects/Nocturnum/reports/week6/gate_step2_diagnostics.json) | `C:\AI Projects\Nocturnum\reports\week6\gate_step2_diagnostics.json` | Created | Structured JSON outputs of validator checks, source groups, nuisance confound stats, and label-evidence audit |
| [`test_week6_gate_step2.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week6_gate_step2.py) | `C:\AI Projects\Nocturnum\tests\test_week6_gate_step2.py` | Created | Unit tests for `clean_external`, `creator_channel` / `unknown_*` gate rules, `flush` grouping, exploratory windows, and zero-detection-metric guard |
| [`test_week6_gate_check.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week6_gate_check.py) | `C:\AI Projects\Nocturnum\tests\test_week6_gate_check.py` | Modified | Updated expected SHA-256 lock (`4c50b55f...`) for the user's `11:05:16` manual edit to `cheat_clip_provenance.csv` |
| [`gate_step2_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/week6/gate_step2_report.md) | `C:\AI Projects\Nocturnum\reports\week6\gate_step2_report.md` | Created | This Week 6 Gate Step 2 report |

### 2.2 Protected Files Verified Untouched (`0` Bytes Changed)

| Protected File | Full Path | Verified Status & Row Count | SHA-256 |
|---|---|---|---|
| [`cheat_clip_provenance.csv`](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) | `C:\AI Projects\Nocturnum\data\cheat_clips\cheat_clip_provenance.csv` | Untouched (`21` rows) | `4c50b55fb1aab07720031b4bff339ada6a3ff97f73ab46f165803905b2f74ef5` |
| [`week6_frozen.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/week6_frozen.yaml) | `C:\AI Projects\Nocturnum\configs\week6_frozen.yaml` | Untouched | `bc9f87e6bccafcd47cff72cf99849a9e0fbb226fdb2e4f2a3b0f29aa4d65dcf8` |
| [`models_manifest.json`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week6/models_manifest.json) | `C:\AI Projects\Nocturnum\data\derived\models\week6\models_manifest.json` | Untouched (`44` models, unscored) | `4b3993e52e978abfe00514490280c1e8d973432d9b088c03f09b0ba8a0b0b65f` |
| [`windows_2s.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows/windows_2s.parquet) | `C:\AI Projects\Nocturnum\data\derived\windows\windows_2s.parquet` | Untouched (`12,042` rows) | `ff56c5006d469a7dbc2d960ec7c89526c2df6b1ef471e6f5c5f8e654dde3be96` |
| [`windows_4s.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows/windows_4s.parquet) | `C:\AI Projects\Nocturnum\data\derived\windows\windows_4s.parquet` | Untouched (`5,774` rows) | `899dd93288bb0afe83bb94c27638b21108ae196d1b294c84752c61e992795586` |
| [`windows_2s_cheat.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_2s_cheat.parquet) | `C:\AI Projects\Nocturnum\data\derived\windows_cheat\windows_2s_cheat.parquet` | Untouched (`275` rows) | `0775e32bb631940669e1c6cec80e36a0a1228fad613ab7bc63f5ab3d99b39352` |
| [`windows_4s_cheat.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_4s_cheat.parquet) | `C:\AI Projects\Nocturnum\data\derived\windows_cheat\windows_4s_cheat.parquet` | Untouched (`167` rows) | `ee35d8e70eaae53a5328beba86d6ba81104b7c71c6f0a860230b6bfb8eb78001` |

---

## 3. Results

> **Important Methodological Notice:** All exploratory outputs generated in Step 2 are for **pipeline and schema verification only** and are **NOT evidence of cheat detection**. Zero windows were scored with any Week 6 model, zero models were trained, and zero cheat-vs-clean detection metrics (`AUROC`, `FPR`, `accuracy`) were computed.

### 3.1 Task 1 — Separate Clean Provenance (`data/clean_clips/clean_clip_provenance.csv`)

Created [`clean_clip_provenance.csv`](file:///c:/AI%20Projects/Nocturnum/data/clean_clips/clean_clip_provenance.csv) (`20` rows across `13` columns: `clip_id, game, label, source_video, source_url, creator_channel, resolution, fps, bitrate_kbps, duration_s, local_filename, review_status, notes`):

| Game | Clip IDs | Rows | `label` | `source_video` | `source_url` / `creator_channel` | Resolution & FPS | Bitrate Range (kbps) | Duration Total (s) | `review_status` |
|---|---|---:|---|---|---|---|---|---:|---|
| **CS:GO** | `clean_ext_csgo_01`..`10` | 10 | `clean_external` | `csgo_overpass_snapyt` | Empty (`0/10` — never invented) | `1280x720` @ `59.94` | `5,486.2–9,322.4` | `272.97` | `clean_candidate_unverified` |
| **Valorant** | `clean_ext_valorant_01`..`10` | 10 | `clean_external` | `valorant_clean_single_recording` | Empty (`0/10` — never invented) | `1920x1080` @ `60.0` | `7,302.8–11,188.4` | `157.00` | `clean_candidate_unverified` |

### 3.2 Task 2 — Derived Cheat Source-Group Table (`cheat_source_groups_derived.csv`)

Applied `source_group = creator_channel if filled else source_url else clip_id` with `group_basis` (`creator`, `url_proxy`, or `clip`) in [`cheat_source_groups_derived.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_clean_controls/cheat_source_groups_derived.csv) without editing `cheat_clip_provenance.csv`:

| Effective Domain | `source_group` | `group_basis` | Clip IDs (`count`) | Notes / Caveats |
|---|---|---|---|---|
| **CS:GO** | `Gaming Flavorz` | `creator` | `cheat_csgo_05`..`cheat_csgo_11` (`7`, `flush1`..`7`) | **Decision 3A satisfied:** all 7 `flush` clips share `1` group |
| **CS:GO** | `Varizio` | `creator` | `cheat_csgo_03` (`1`) | Single YouTube source |
| **CS:GO** | `cs2tracker` | `creator` | `cheat_csgo_01`, `cheat_csgo_02` (`2`) | Caveat: generic Overwatch platform name repeated in `creator_channel` (not an individual player or `unknown_cs2tracker`) |
| **CS2 Exploratory** | `SanjiVins0` | `creator` | `cheat_csgo_04` (`1`) | Quarantined CS2 Reddit clip |
| **Valorant** | `frozenwatermelon` | `creator` | `cheat_valorant_01`, `cheat_valorant_03` (`2`) | Two distinct YouTube URLs united under same creator |
| **Valorant** | `duiorawcheese` | `creator` | `cheat_valorant_02`, `cheat_valorant_10` (`2`) | Two distinct YouTube URLs united under same creator |
| **Valorant** | `VOIDWIN` | `creator` | `cheat_valorant_04` (`1`) | Single creator |
| **Valorant** | `SysInfo Software` | `creator` | `cheat_valorant_05` (`1`) | Single creator |
| **Valorant** | `afuwin` | `creator` | `cheat_valorant_06` (`1`) | Single creator |
| **Valorant** | `摄影师骥彬在京都` | `creator` | `cheat_valorant_07` (`1`) | Spectator montage (`0` windows retained in Week 5) |
| **Valorant** | `Díganme mi LIC 💎` | `creator` | `cheat_valorant_08` (`1`) | Single creator |
| **Valorant** | `Nurat` | `creator` | `cheat_valorant_09` (`1`) | Single creator |

*Summary of Independent Cheat Groups:* **`3` CS:GO groups** (`10` clips), **`1` quarantined CS2 group** (`1` clip), and **`8` Valorant creator groups** (`10` clips; `7` groups with `>0` windows).

### 3.3 Task 3 — Exploratory Clean-Clip Ingestion (`data/derived/windows_clean_controls/`)

All `20` candidate clean clips were processed with the exact Week 5 cheat pipeline (`800` px CS:GO / `960` px Valorant `cv2.INTER_AREA` resize, domain 16:9 ROIs, per-domain Farnebäck flow, `>10%` full-clip duplicate collapse with true `dt`, quality & spectator cut-cluster gates, stride-2 YOLOv8 inference with forward-fill, `2s`/`1s` and `4s`/`2s` windows with `>=50%` moving frames, cap `35` windows/clip at `seed=42`). **Exploratory outputs are not merged into any train/val/test split and are not evidence of detection.**

| Game | Clips | Independent `source_group`s | Clips With `>10%` Dup Collapse | Extracted Frame Pairs | Spectator Frames | Exploratory `2s` Windows (Max/Clip) | Exploratory `4s` Windows (Max/Clip) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **CS:GO** (`csgo_overpass_snapyt`) | 10 | **1** | `0 / 10` (max `4.37%`) | 16,352 | 0 | **156** (`24`) | **76** (`12`) |
| **Valorant** (`valorant_clean_single_recording`) | 10 | **1** | `1 / 10` (`clean_ext_valorant_07`, `14.10%`) | 9,344 | 0 | **97** (`19`) | **47** (`9`) |
| **Total Exploratory Clean** | **20** | **2 (`1` per game)** | **`1 / 20`** | **25,696** | **0** | **253** (`<= 35`) | **123** (`<= 35`) |

### 3.4 Task 4 — Nuisance Separability Diagnostic (Confound Size Only — Not Detection)

**Methodology & Group-CV Constraint:** This diagnostic examines **only** container and encoding nuisance properties (`bitrate_kbps`, `resolution`, `dup_frac_lt_0_5`, `static_noise_floor_median`, `fps`) across candidate-clean vs cheat clips (`10` vs `10` per game, excluding CS2 `cheat_csgo_04`). Zero ML models were trained and zero detection metrics (`AUROC`, `FPR`, `accuracy`) were computed; effect sizes are purely distributional (`Cohen's d`, non-parametric `Cliff's delta` in `[-1, +1]`, two-sided Mann-Whitney `p`, disjoint-interval flag, and descriptive single-cutpoint clip split count).
- **CS:GO Group Counts:** **`1` independent clean group** (`csgo_overpass_snapyt`, `10` clips) vs **`3` cheat groups** (`Gaming Flavorz`, `Varizio`, `cs2tracker`, `10` clips).
- **Valorant Group Counts:** **`1` independent clean group** (`valorant_clean_single_recording`, `10` clips) vs **`8` cheat groups** (`10` clips).
- **Group-Aware CV Impossibility:** **With only `1` independent clean source group per game (`N_clean_groups = 1`), group-aware cross-validation (Leave-One-Group-Out / GroupKFold) is impossible on the clean side**, because holding out the single clean group leaves `0` clean clips in either the reference or held-out partition.

| Game | Nuisance Feature | Candidate Clean Mean `[Min, Max]` | Cheat Mean `[Min, Max]` | Ranges Disjoint? | Cohen's `d` | Cliff's `delta` | Mann-Whitney `p` | Single-Cutpoint Split (`Clean vs Cheat`) |
|---|---|---|---|---|---:|---:|---:|---|
| **CS:GO** | `fps` | `59.94` `[59.94, 59.94]` | `60.00` `[60.00, 60.00]` | **Yes** | `-inf` | **`-1.000`** | `0.000016` | **`20 / 20` (`100%` separated at `59.97`)** |
| **CS:GO** | `bitrate_kbps` | `7,725.2` `[5,486.2, 9,322.4]` | `2,794.0` `[1,576.7, 5,865.2]` | No | `+3.103` | **`+0.960`** | `0.000330` | **`19 / 20` (`6,151.1` kbps)** |
| **CS:GO** | `dup_frac_lt_0_5` | `0.0104` `[0.0000, 0.1042]` | `0.3337` `[0.0040, 0.6994]` | No | `-1.509` | **`-0.920`** | `0.000309` | **`19 / 20` (`0.0020`)** |
| **CS:GO** | `resolution_width_px` | `1,280.0` `[1280, 1280]` | `1,041.6` `[848, 1920]` | No | `+0.944` | `+0.600` | `0.009673` | `17 / 20` (`1,064` px) |
| **CS:GO** | `resolution_megapixels` | `0.9216` `[0.9216, 0.9216]` | `0.6754` `[0.4053, 2.0736]` | No | `+0.649` | `+0.600` | `0.009673` | `17 / 20` (`0.6635` MP) |
| **CS:GO** | `static_noise_floor_median` | `0.000175` `[0.000008, 0.000286]` | `0.000132` `[0.000000, 0.000325]` | No | `+0.381` | `+0.190` | `0.495968` | `13 / 20` (`0.000019`) |
| **Valorant** | `bitrate_kbps` | `9,622.5` `[7,302.8, 11,188.4]` | `5,190.6` `[3,124.1, 6,250.9]` | **Yes** | **`+3.705`** | **`+1.000`** | `0.000183` | **`20 / 20` (`100%` separated at `6,776.9` kbps)** |
| **Valorant** | `static_noise_floor_median` | `0.000121` `[0.000005, 0.000262]` | `0.000098` `[0.000000, 0.000264]` | No | `+0.250` | `+0.160` | `0.570025` | `13 / 20` (`0.000003`) |
| **Valorant** | `dup_frac_lt_0_5` | `0.0523` `[0.0000, 0.1523]` | `0.0784` `[0.0000, 0.3246]` | No | `-0.321` | `-0.120` | `0.676204` | `13 / 20` (`0.1092`) |
| **Valorant** | `resolution_width_px` | `1,920.0` `[1920, 1920]` | `1,856.0` `[1280, 1920]` | No | `+0.447` | `+0.100` | `0.368120` | `11 / 20` (`1,600` px) |
| **Valorant** | `fps` | `60.00` `[60.00, 60.00]` | `59.944` `[59.44, 60.00]` | No | `+0.447` | `+0.100` | `0.368120` | `11 / 20` (`59.72` fps) |

*Confound Interpretation:* Because all `10` candidate-clean clips per game come from a single video encode, a single nuisance property completely separates `20/20` candidate-clean vs cheat clips in CS:GO (`fps`: `59.94` vs `60.00`, plus `19/20` on `bitrate_kbps` and `dup_frac`) and `20/20` in Valorant (`bitrate_kbps`: disjoint `[7,303, 11,188]` vs `[3,124, 6,251]` kbps). Any naive comparison on these candidate-clean sets would be severely confounded by source video encoding.

### 3.5 Task 5 — Label-Evidence Audit (Read-Only)

- **Clips With No Stated `label_evidence` in `cheat_clip_provenance.csv` (`21 / 21` empty):**
  - **CS:GO (`11/11`):** `cheat_csgo_01`, `cheat_csgo_02`, `cheat_csgo_03`, `cheat_csgo_04`, `cheat_csgo_05`, `cheat_csgo_06`, `cheat_csgo_07`, `cheat_csgo_08`, `cheat_csgo_09`, `cheat_csgo_10`, `cheat_csgo_11`.
  - **Valorant (`10/10`):** `cheat_valorant_01`, `cheat_valorant_02`, `cheat_valorant_03`, `cheat_valorant_04`, `cheat_valorant_05`, `cheat_valorant_06`, `cheat_valorant_07`, `cheat_valorant_08`, `cheat_valorant_09`, `cheat_valorant_10`.
- **Clips Explicitly Flagged as `WEAK_EVIDENCE` (`3` clips):**

| Clip ID | Game / Domain | Platform & Creator Field | `source_url` | `claimed_cheat_type` | Weak-Evidence Basis |
|---|---|---|---|---|---|
| **`cheat_csgo_01`** | `csgo` | `cs2tracker` / `cs2tracker` | https://cs2tracker.gg/overwatch | `AimBot` | Generic Overwatch landing page (no case-specific verdict permalink), platform name repeated as `creator_channel`, `label_evidence` empty, no visible cheat UI |
| **`cheat_csgo_02`** | `csgo` | `cs2tracker` / `cs2tracker` | https://cs2tracker.gg/overwatch | `AimBot` | Generic Overwatch landing page (no case-specific verdict permalink), platform name repeated as `creator_channel`, `label_evidence` empty, no visible cheat UI |
| **`cheat_csgo_04`** | `csgo` (`cs2_exploratory`) | `Reddit` / `SanjiVins0` | https://www.reddit.com/r/VACsucks/comments/1rf7jo2/im_really_fed_up_with_this_situation_now_the_only/ | *(empty)* | Third-party Reddit accusation/complaint post, empty `claimed_cheat_type`, empty `label_evidence`, no cheat overlay/admission, confirmed CS2 (Source 2) HUD |

### 3.6 Task 6 — Validator Update (`scripts/validate_cheat_provenance.py`)

Extended [`validate_cheat_provenance.py`](file:///c:/AI%20Projects/Nocturnum/scripts/validate_cheat_provenance.py) with:
1. `ALLOWED_LABELS = {"cheat", "clean_same_source", "clean_external"}` and dual-schema validation (`REQUIRED_COLUMNS` for standard 22-column CSVs and `CLEAN_EXTERNAL_REQUIRED_COLUMNS` for 13-column `clean_clip_provenance.csv`).
2. `is_valid_gate_creator_value(creator_val, source_platform)` and `evaluate_gate_from_rows(...)` (+ `--require-gate-met` CLI flag), requiring every row to carry either a real creator handle (not bare `unknown` and not repeating a generic `source_platform` name like `cs2tracker`) or an explicit `unknown_*` token (`^unknown_[a-z0-9_]+$`) for Gate Condition (b), and requiring `>= 2` independent `clean_same_source` creator groups per game plus same-source pairing (`clean_external` never satisfies Condition a) before `gate_status` can be `MET`.

---

## 4. Discrepancy Log

| ID | Discrepancy Description | Resolution / Current Evidence | Status |
|---|---|---|---|
| **D1** | `flush1`–`flush7` (`cheat_csgo_05`–`11`) previously had split provisional source groups despite sharing `watch?v=3ivg948oXGw`. | Unified into `1` shared `source_group` (`Gaming Flavorz`, `group_basis = creator`) in `cheat_source_groups_derived.csv` per Decision 3A. | **RESOLVED** |
| **D2** | User manually filled `creator_channel` (`21/21` non-empty strings) in `cheat_clip_provenance.csv` at `2026-12-01T11:05:16` just before re-submitting Step 2 (which states `creator_channel` will be filled by hand and instructs keeping Gate Conditions (a) and (b) `NOT MET`). | Backed up `cheat_clip_provenance.csv` (`4c50b55f...`) and left it untouched; used the `21` creator values in the derived table (`8` Valorant groups, `3` CS:GO groups). Gate Condition (b) remains **NOT MET** both per user instruction and because `cheat_csgo_01..02` repeat generic platform name `cs2tracker` (instead of an explicit `unknown_cs2tracker` token) and `clean_clip_provenance.csv` has `0/20` `creator_channel` filled. | **OPEN** |
| **D3** | `data/clean_clips/` contains `10` clips per game sliced from only `1` unverified video per game (`0` files in `data/cheat_clips/<game>/clean`). | Isolated in `clean_clip_provenance.csv` (`clean_external`) and `data/derived/windows_clean_controls/*exploratory*` per Decision 2C; real Part 4 awaits `>=2` independent verified clean sources per game. | **OPEN** |
| **D4** | `label_evidence` is `0/21` empty across `cheat_clip_provenance.csv`, and `cheat_csgo_01`, `cheat_csgo_02`, and `cheat_csgo_04` rely on weak/generic accusation sources. | Documented read-only in `gate_step2_diagnostics.json` without editing `cheat_clip_provenance.csv`. | **OPEN** |

---

## 5. `FAIL` and `UNCERTAIN` Items

- **`FAIL` — Gate Condition (a) (`NOT MET`):** `0` `clean_same_source` clips exist; `clean_external` has only `1` unverified source video per game, making clean-side group-aware CV impossible.
- **`FAIL` — Gate Condition (b) (`NOT MET`):** `clean_clip_provenance.csv` has `0/20` `creator_channel` filled, and `cheat_csgo_01` / `cheat_csgo_02` repeat generic platform name `cs2tracker` rather than an individual creator or explicit `unknown_cs2tracker` identifier.
- **`FAIL` — Nuisance Confound Separation on Exploratory Clean Clips:** `20/20` clips in Valorant separate on `bitrate_kbps` alone (`Cliff's delta = +1.00`, disjoint ranges) and `20/20` clips in CS:GO separate on container `fps` alone (`59.94` vs `60.00`, plus `19/20` on `bitrate_kbps` and `dup_frac`). Exploratory windows cannot be used as unconfounded detection controls.
- **`FAIL` — Weak Label Evidence (`cheat_csgo_01`, `cheat_csgo_02`, `cheat_csgo_04`):** Generic Overwatch tracker URL (`01`, `02`) and third-party CS2 Reddit accusation (`04`, already quarantined).
- **`UNCERTAIN` — Unfilled Human Evidence & Overlay Columns (`cheat_clip_provenance.csv`):** `label_evidence` (`0/21`), `cheat_strength` (`0/21`), `menu_or_overlay_visible` (`0/21`), and `esp_visible` (`0/21`) remain blank in the CSV, and all `20` `clean_external` clips carry `review_status = clean_candidate_unverified`.

---

## 6. Decisions Needed From the User

1. **Decision 1: Disposition of Weak-Evidence Clips (`cheat_csgo_01`, `cheat_csgo_02`, `cheat_csgo_04`) and `cs2tracker` Creator Token**
   - **Question:** For real Week 6 Part 4 evaluation, should `cheat_csgo_01` and `cheat_csgo_02` be updated to `creator_channel = unknown_cs2tracker` and kept only as a secondary sensitivity subset (or excluded unless case-specific Overwatch conviction evidence is added), while keeping `cheat_csgo_04` permanently excluded in `cs2_exploratory`?
   - **Options:**
     - **Option A:** Keep `cheat_csgo_04` permanently excluded (`cs2_exploratory`); update `cheat_csgo_01..02` in `cheat_clip_provenance.csv` to `unknown_cs2tracker` and report Part 4 CS:GO results both **with and without** weak-evidence clips (`cheat_csgo_01..02`, and unverified compilation clips if `label_evidence` remains unconfirmed).
     - **Option B:** Exclude `cheat_csgo_01` and `cheat_csgo_02` from primary CS:GO cheat evaluation outright unless a specific conviction/self-admission URL is found.
   - **Recommendation:** **Option A** (set `unknown_cs2tracker`, fill `label_evidence` across all 21 rows, keep `cheat_csgo_04` excluded, and stratify Part 4 reporting into high-evidence self-admitted/menu-visible clips vs weak/accused clips).
   - **Consequence:** Satisfies the validator's `unknown_*` rule for anonymous Overwatch clips while preventing weak labels from biasing headline cheat-detection claims.

2. **Decision 2: Acquiring Multi-Source Clean Controls to Satisfy Gate Condition (a) (Decision 2C)**
   - **Question:** How many independent verified clean sources per game (and bitrate/encoding targets) will you add before unlocking real Week 6 Part 4 evaluation?
   - **Options:**
     - **Option A:** Collect `>= 3` independent clean gameplay creators/videos per game (`16:9`, `60` fps YouTube re-encodes spanning `2,500–6,500` kbps to overlap cheat bitrates, prioritizing same-creator clean videos where cheat creators also post clean gameplay) and register them with `creator_channel` filled.
     - **Option B:** Collect `2` independent clean sources per game (minimum needed for clean-side group-aware CV) without matching lower YouTube bitrates.
   - **Recommendation:** **Option A** (`>= 3` independent clean YouTube sources per game overlapping the `2,500–6,500` kbps cheat bitrate range, plus any available `clean_same_source` creator pairs).
   - **Consequence:** Eliminates the `20/20` single-video bitrate/FPS confound and enables valid group-aware cross-validation and bootstrap confidence intervals on the clean control side.

---

## 7. Test Results

1. **Full Repository Pytest Suite (`.\venv\Scripts\pytest.exe -q`):**
   ```text
   ........................................................................ [ 42%]
   ........................................................................ [ 85%]
   .........................                                                [100%]
   169 passed in 15.32s
   ```
   - `169 passed`, `0 failed`, `0 skipped` (includes `tests/test_week6_gate_step2.py`, `tests/test_week6_gate_check.py`, `tests/test_week5_provenance.py`, and `tests/test_week6_models.py`).
2. **Provenance Validator CLI Checks:**
   - `scripts/validate_cheat_provenance.py` on `data/cheat_clips/cheat_clip_provenance.csv`: `PASS` (`21` rows, `Gate Status: NOT MET [Condition a: NOT MET, Condition b: NOT MET]`).
   - `scripts/validate_cheat_provenance.py --csv data/clean_clips/clean_clip_provenance.csv --root data/clean_clips`: `PASS` (`20` rows, `clean_external`, `Gate Status: NOT MET [Condition a: NOT MET, Condition b: NOT MET]`).

---

## 8. Gate Status

- **Gate Condition (a) — Multiple independent / same-source verified clean controls per game:** **NOT MET** (`0` `clean_same_source` clips; `data/clean_clips/` has only `1` unverified `clean_external` source video per game).
- **Gate Condition (b) — Valid `creator_channel` (or explicit `unknown_*`) across provenance tables:** **NOT MET** (`clean_clip_provenance.csv` has `0/20` `creator_channel` filled; `cheat_csgo_01` and `cheat_csgo_02` repeat generic platform name `cs2tracker` rather than an individual creator or `unknown_cs2tracker`).
- **Overall Week 6 Gate Status:** **NOT MET** — Exploratory ingestion outputs under `data/derived/windows_clean_controls/` are pipeline checks only, are **not evidence of detection**, and remain strictly isolated from all Week 6 models and main dataset splits.
