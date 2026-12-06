# Week 6 Gate Check + Week 5b Same-Source Clean Ingestion Report

## 1. Summary
Direct filesystem and CSV verification disagrees with both premises: neither `data/cheat_clips/csgo/clean` nor `data/cheat_clips/valorant/clean` exists (`0` clips), and `creator_channel` in `data/cheat_clips/cheat_clip_provenance.csv` is `0/21` filled (`100%` empty).
Although `source_platform` (`21/21`), `source_url` (`21/21`), and `claimed_cheat_type` (`20/21`) were populated since the initial Week 5 backup, `0` rows have `label = clean_same_source` and `0/21` cheat clips have a clean clip from the same creator.
Separate candidate clean clips exist under `data/clean_clips/csgo` (`10` clips sliced from `1` video) and `data/clean_clips/valorant` (`10` sequential slices from `1` ~4-minute video), which lack creator metadata and cannot pair `3+` CS:GO cheat sources or `10` distinct Valorant YouTube URLs.
Per the explicit guardrails (*"Stop and report if anything disagrees"* and *"Never invent provenance"*), Part 2 creator-grouped ingestion (`source_group = creator`) is halted, while a read-only container and optical-flow nuisance QC audit was completed on all `41` clips.
Gate Condition (a) is **NOT MET** and Gate Condition (b) is **NOT MET**; all protected configs, Week 6 models, provenance CSV, and window parquets remain `100%` untouched (`165/165` unit tests passing).

---

## 2. Files Created and Modified

### 2.1 New Files Created in This Check

| File Path | Action | Purpose |
|---|---|---|
| [`scripts/verify_week6_gate_and_clean_qc.py`](file:///c:/AI%20Projects/Nocturnum/scripts/verify_week6_gate_and_clean_qc.py) | Created | Read-only gate verification, provenance audit, and container/static-noise QC probe across all 41 clips |
| [`reports/week6/gate_and_ingestion_audit.json`](file:///c:/AI%20Projects/Nocturnum/reports/week6/gate_and_ingestion_audit.json) | Created | Machine-readable audit of folder counts, CSV columns, read-only nuisance metrics, and protected file SHA-256 hashes |
| [`tests/test_week6_gate_check.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week6_gate_check.py) | Created | Unit tests enforcing provenance validation, gate status accuracy, and zero modification of protected artifacts |
| [`reports/week6/gate_and_ingestion_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/week6/gate_and_ingestion_report.md) | Created | This gate verification and read-only confound pre-audit report |

### 2.2 Existing / Protected Files Modified: None (`0` Modified)

| Protected Artifact | Status | Size (Bytes) | Verified SHA-256 |
|---|---|---:|---|
| [`configs/week6_frozen.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/week6_frozen.yaml) | Untouched | 6,722 | `bc9f87e6bccafcd47cff72cf99849a9e0fbb226fdb2e4f2a3b0f29aa4d65dcf8` |
| [`data/derived/models/week6/models_manifest.json`](file:///c:/AI%20Projects/Nocturnum/data/derived/models/week6/models_manifest.json) | Untouched | 79,936 | `4b3993e52e978abfe00514490280c1e8d973432d9b088c03f09b0ba8a0b0b65f` |
| [`data/derived/windows/windows_2s.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows/windows_2s.parquet) | Untouched (`12,042` rows) | 1,616,304 | `ff56c5006d469a7dbc2d960ec7c89526c2df6b1ef471e6f5c5f8e654dde3be96` |
| [`data/derived/windows/windows_4s.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows/windows_4s.parquet) | Untouched (`5,774` rows) | 914,195 | `899dd93288bb0afe83bb94c27638b21108ae196d1b294c84752c61e992795586` |
| [`data/derived/windows_cheat/windows_2s_cheat.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_2s_cheat.parquet) | Untouched (`275` rows) | 88,197 | `0775e32bb631940669e1c6cec80e36a0a1228fad613ab7bc63f5ab3d99b39352` |
| [`data/derived/windows_cheat/windows_4s_cheat.parquet`](file:///c:/AI%20Projects/Nocturnum/data/derived/windows_cheat/windows_4s_cheat.parquet) | Untouched (`167` rows) | 65,877 | `ee35d8e70eaae53a5328beba86d6ba81104b7c71c6f0a860230b6bfb8eb78001` |
| [`data/cheat_clips/cheat_clip_provenance.csv`](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) | Untouched (`21` rows) | 3,885 | `4ee018227a2d2669682a92c2a0ee4e02cc088dd01c5b93ed7f23bb8c23eaefc1` |

---

## 3. Verification Tables (Part 1 Gate Audit & Read-Only Candidate Clean QC)

### 3.1 Physical Clip Counts Per Game Across All Clip Directories

| Game | Expected Same-Source Clean Path (`data/cheat_clips/<game>/clean`) | Cheat Clip Path (`data/cheat_clips/<game>`) | Separate Candidate Clean Path (`data/clean_clips/<game>`) | Notes on Candidate Clean Origin |
|---|---|---|---|---|
| **CS:GO** | **Does not exist (`0` MP4s)** | Exists (`11` MP4s: `10` CS:GO + `1` CS2 exploratory `cheat_csgo_04`; `0` subdirs) | Exists (`10` MP4s + [`clip_manifest.csv`](file:///c:/AI%20Projects/Nocturnum/data/clean_clips/csgo/clip_manifest.csv)) | All `10` clips sliced (`00:08` to `15:55`) from `1` single video (`CSGO-Overpass-SnapYT.App.mp4`, `source_group = csgo_overpass_snapyt`, `review_status = clean_candidate_unverified`) |
| **Valorant** | **Does not exist (`0` MP4s)** | Exists (`10` MP4s; `0` subdirs) | Exists (`10` MP4s; no manifest CSV) | `clip_01_00-42_to_00-59.mp4` .. `clip_10_03-43_to_03-53.mp4` — `10` sequential slices (`00:42` to `03:53`) from `1` single ~4-minute recording |
| **Total** | **`0` MP4s** | **`21` MP4s** | **`20` MP4s** | `0` clips registered as `clean_same_source` in `cheat_clip_provenance.csv` |

### 3.2 `creator_channel` Filled / Missing and `label` Values (`cheat_clip_provenance.csv`)

File inspected: [`data/cheat_clips/cheat_clip_provenance.csv`](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) (last modified `2026-12-01T02:35:18`, `21` data rows).

| Game | Total CSV Rows | `label = cheat` | `label = clean_same_source` | `creator_channel` Filled | `creator_channel` Missing | Missing `clip_id` List |
|---|---:|---:|---:|---:|---:|---|
| **CS:GO** | 11 | 11 | 0 | **0** | **11** | `cheat_csgo_01`, `cheat_csgo_02`, `cheat_csgo_03`, `cheat_csgo_04`, `cheat_csgo_05`, `cheat_csgo_06`, `cheat_csgo_07`, `cheat_csgo_08`, `cheat_csgo_09`, `cheat_csgo_10`, `cheat_csgo_11` |
| **Valorant** | 10 | 10 | 0 | **0** | **10** | `cheat_valorant_01`, `cheat_valorant_02`, `cheat_valorant_03`, `cheat_valorant_04`, `cheat_valorant_05`, `cheat_valorant_06`, `cheat_valorant_07`, `cheat_valorant_08`, `cheat_valorant_09`, `cheat_valorant_10` |
| **Total** | **21** | **21** | **0** | **0** | **21** | **All 21 rows missing `creator_channel`** |

### 3.3 `creator_channel × label` Table and Distinct `source_url` Grouping

**Creator × Label Contingency Table:**

| `creator_channel` Value | CS:GO `cheat` | CS:GO `clean_same_source` | Valorant `cheat` | Valorant `clean_same_source` | Cheat Clips With >=1 Same-Creator Clean Clip |
|---|---:|---:|---:|---:|---:|
| `<MISSING>` (empty string) | 11 | 0 | 10 | 0 | **0 / 21 (0.0%)** |

**Distinct `source_url` Groups Populated in `cheat_clip_provenance.csv` (`14` distinct URLs across `21` rows):**

| Game | `source_platform` | `source_url` | Clip IDs (`count`) | Same-Creator Clean Clips Available? |
|---|---|---|---|---|
| CS:GO | `cs2tracker` | https://cs2tracker.gg/overwatch | `cheat_csgo_01`, `cheat_csgo_02` (`2`) | No (`creator_channel` empty; public Overwatch tracker) |
| CS:GO | `Youtube` | https://www.youtube.com/watch?v=ynXU4KaAYPs | `cheat_csgo_03` (`1`) | No (`creator_channel` empty) |
| CS:GO (CS2) | `Reddit` | https://www.reddit.com/r/VACsucks/comments/1rf7jo2/im_really_fed_up_with_this_situation_now_the_only/ | `cheat_csgo_04` (`1`, quarantined CS2) | No (`creator_channel` empty) |
| CS:GO | `Youtube` | https://www.youtube.com/watch?v=3ivg948oXGw | `cheat_csgo_05`..`cheat_csgo_11` (`7`, `flush1`..`flush7`) | No (`creator_channel` empty; all 7 share one compilation URL) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=Usxlq9JZ0pc | `cheat_valorant_01` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=mY2CfaGeUxU | `cheat_valorant_02` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=aHDlq3wjCX8 | `cheat_valorant_03` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=uq-0dfIaYnE | `cheat_valorant_04` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=SKWdSQhVSxE | `cheat_valorant_05` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=SGJanGxxF8w | `cheat_valorant_06` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=L5yAWYM3Jf0 | `cheat_valorant_07` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=x2rRr7v9Dzc | `cheat_valorant_08` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=vPXifqgQqn0 | `cheat_valorant_09` (`1`) | No (`creator_channel` empty) |
| Valorant | `Youtube` | https://www.youtube.com/watch?v=LQaC5TjN9KQ | `cheat_valorant_10` (`1`) | No (`creator_channel` empty) |

*Structural Implication:* Even if `data/clean_clips/csgo` (`1` source video) and `data/clean_clips/valorant` (`1` source video) were moved under `data/cheat_clips/<game>/clean`, `1` video per game can match at most `1` creator per game—leaving at least `2` CS:GO cheat sources and at least `9` of `10` Valorant cheat video URLs without same-creator clean controls.

### 3.4 Human-Annotation Column Fill Audit (`cheat_clip_provenance.csv` vs Week 5 Backup)

| Human Column | Initial Backup (`2026-11-30`) | CS:GO Filled (`/11`) | Valorant Filled (`/10`) | Current Total (`/21`) | Status / Missing Clip IDs |
|---|---:|---:|---:|---:|---|
| `source_platform` | `0/14` | `11/11` | `10/10` | **`21/21`** | **Filled (`100%`)** — updated since Week 5 backup |
| `source_url` | `0/14` | `11/11` | `10/10` | **`21/21`** | **Filled (`100%`)** — updated since Week 5 backup |
| `claimed_cheat_type` | `0/14` | `10/11` | `10/10` | **`20/21`** | **Partially filled (`95.2%`)** — missing `cheat_csgo_04` only |
| `creator_channel` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** (`cheat_csgo_01..11`, `cheat_valorant_01..10`) |
| `upload_date` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** (all 21 rows) |
| `cheat_strength` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** (all 21 rows) |
| `label_evidence` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** (all 21 rows) |
| `menu_or_overlay_visible` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** in CSV (visual audit flags exist in `process_cheat_clips_full.py`) |
| `esp_visible` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** in CSV (visual audit flags exist in `process_cheat_clips_full.py`) |
| `map_or_mode` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** (all 21 rows) |
| `permission_or_terms_note` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** (all 21 rows) |
| `notes` | `0/14` | `0/11` | `0/10` | **`0/21`** | **100% Empty** (all 21 rows) |

### 3.5 Provenance Validator Execution (`scripts/validate_cheat_provenance.py`)

Running `.\venv\Scripts\python.exe scripts\validate_cheat_provenance.py` returned exit code `0`:
- **Schema & Physical File Check:** `PROVENANCE CSV VALIDATION: PASS` (`21` rows; `{'valorant': 10, 'csgo': 11}`; `by_label = {'cheat': 21}`).
- **Validator Warnings Emitted:**
  - `[NOTE] Columns awaiting user annotation (100% empty): ['creator_channel', 'upload_date', 'cheat_strength', 'label_evidence', 'menu_or_overlay_visible', 'esp_visible', 'map_or_mode', 'permission_or_terms_note', 'notes']`
  - `[NOTE] Columns partially filled: ['claimed_cheat_type']`

### 3.6 Read-Only Nuisance & Confound Pre-Audit (`data/clean_clips/` vs `data/cheat_clips/`)

Because Gate Conditions (a) and (b) are `NOT MET`, Part 2 creator-grouped ingestion (`source_group = creator_channel`) was halted per guardrail. However, to inform user decisions on whether `data/clean_clips/` can serve as platform-matched external controls, all `20` candidate clean clips and `21` cheat clips were probed read-only using the exact Week 5 canonical widths (`800` px CS:GO, `960` px Valorant), ROIs, duplicate detector (`mean |diff| < 0.5` up to 500 frames), and Farnebäck optical-flow static noise floor (`norm_mag < V_FLOOR_NORM`):

| Population | Clips | Resolutions (Aspect) | FPS (CFR) | Bitrate Mean [Min–Max] (kbps) | Dup-Frame Frac Mean (Max; >10% Clips) | Static Noise Floor Median (`W`-norm) | Duration Mean / Total (s) | 2s / 4s Windows | Menu / ESP Flagged Clips |
|---|---:|---|---|---:|---|---:|---|---:|---:|
| **CS:GO Candidate Clean** (`data/clean_clips/csgo`) | 10 | `1280x720` (`1.778`) | `59.94` (`True`) | `7,725.2` [`5,486.2–9,322.4`] | `1.04%` (`10.42%`; `1/10`) | `0.000221` | `27.30` / `272.97` | Not ingested (gate stop) | `0` menu / `0` ESP (unverified) |
| **CS:GO Cheat (excl. CS2)** (`data/cheat_clips/csgo`) | 10 | `848x478` (`7`), `1280x720` (`2`), `1920x1080` (`1`) (`1.774–1.778`) | `60.0` (`True`) | `2,794.0` [`1,576.7–5,865.2`] | `33.37%` (`69.94%`; `6/10`) | `0.000120` | `60.48` / `604.80` | **`133` / `61`** *(provisional; corrected in Gate Step 4 from `160` / `97`)* | `1` menu/ESP (`cheat_csgo_03`) |
| **CS2 Exploratory Cheat** (`cheat_csgo_04`) | 1 | `1280x720` (`1.778`) | `30.0` (`True`) | `2,266.3` [`2,266.3–2,266.3`] | `14.83%` (`14.83%`; `1/1`) | `0.000011` | `47.73` / `47.73` | `9` / `4` (quarantined) | `0` |
| **Valorant Candidate Clean** (`data/clean_clips/valorant`) | 10 | `1920x1080` (`1.778`) | `60.0` (`True`) | `9,622.5` [`7,302.8–11,188.4`] | `5.23%` (`15.23%`; `2/10`) | `0.000131` | `15.70` / `157.00` | Not ingested (gate stop) | `0` menu / `0` ESP (unverified) |
| **Valorant Cheat** (`data/cheat_clips/valorant`) | 10 | `1920x1080` (`9`), `1280x720` (`1`) (`1.778`) | `59.44–60.0` (`True`) | `5,190.6` [`3,124.1–6,250.9`] | `7.84%` (`32.46%`; `4/10`) | `0.000069` | `59.48` / `594.82` | **`142` / `106`** *(provisional; corrected in Gate Step 4 from `115` / `70`)* | `7` kinematics-only (`4` menu, `5` ESP) |

> **Gate Step 4 Errata Note (`2026-12-02`):** In Table 3.6 above, the provisional per-game cheat window counts originally appeared as `160 / 97` (CS:GO) and `115 / 70` (Valorant) — summing to the right totals (`275` `2s`, `167` `4s`) — due to a transcription typo (`+27`/`-27` on `2s` and `+36`/`-36` on `4s`). Direct parquet verification on `windows_2s_cheat.parquet` and `windows_4s_cheat.parquet` confirms the exact Week 5 per-game counts are **`133` `2s` / `61` `4s` for CS:GO** and **`142` `2s` / `106` `4s` for Valorant** (`133 + 142 = 275`; `61 + 106 = 167`).

**Nuisance Balance Findings:**
1. **Improvements over Week 4 Main Clean Dataset:** Both candidate clean sets match the `16:9` aspect ratio (`1.778`) and ~`60` fps container framerate of the cheat clips, and Valorant candidate clean reduces the static-frame noise floor gap against Valorant cheat from `23x` (Week 4 Sunain local OBS `0.000374` vs `0.000016`) down to **`1.90x`** (`0.000131` vs `0.000069`).
2. **Remaining Confounds Flagged:**
   - **Creator pairing:** **0 balanced creator pairs exist** (`creator_channel` is `0/21` empty, and `data/clean_clips/` contains only `1` source recording per game).
   - **Bitrate separation:** Valorant candidate clean bitrates (`7,302.8–11,188.4` kbps) are **completely non-overlapping** with Valorant cheat bitrates (`3,124.1–6,250.9` kbps); CS:GO candidate clean mean bitrate (`7,725.2` kbps) is **`2.76x` higher** than CS:GO cheat (`2,794.0` kbps).
   - **Resolution & Telecine (CS:GO):** `7/10` CS:GO cheat clips (`flush1`..`flush7`) are `848x478` with heavy 30-in-60 duplicate runs (`33.37%` mean duplicate fraction across CS:GO cheat vs `1.04%` in CS:GO candidate clean, all `1280x720`).
   - **Kinematic feature means:** Deferred until a clean control ingestion mode (`source_group` rule) is authorized by the user.

---

## 4. Discrepancy Log

| ID | Discrepancy Description | Evidence | Status |
|---|---|---|---|
| **D1** | User prompt states same-source clean clips were added under `data\cheat_clips\csgo\clean` and `data\cheat_clips\valorant\clean`; neither directory exists on disk (`0` files), while `20` candidate clean clips added earlier sit in `data\clean_clips\csgo` (`10`) and `data\clean_clips\valorant` (`10`) with `0` `clean_same_source` rows in `cheat_clip_provenance.csv`. | `os.walk('data/cheat_clips')` & [`gate_and_ingestion_audit.json`](file:///c:/AI%20Projects/Nocturnum/reports/week6/gate_and_ingestion_audit.json) | **OPEN** |
| **D2** | User prompt states `creator_channel` is filled in `data/cheat_clips/cheat_clip_provenance.csv`; on disk (mtime `2026-12-01T02:35:18`, SHA-256 `4ee01822...`), `creator_channel` is `0/21` filled (`100%` empty), likely due to an unsaved spreadsheet buffer or confusion with `source_platform` / `source_url`. | [`cheat_clip_provenance.csv`](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) lines 2–22 | **OPEN** |
| **D3** | Previous Week 6 summary stated provenance human fields and same-source clips had no updates without noting that `source_platform` (`21/21`), `source_url` (`21/21`), and `claimed_cheat_type` (`20/21`) *were* populated after the `2026-11-30` backup, and that `20` candidate clean clips exist under `data/clean_clips/`. | Diff of [`cheat_clip_provenance.backup_20261130_201841.csv`](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.backup_20261130_201841.csv) vs [`cheat_clip_provenance.csv`](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) | **RESOLVED** |
| **D4** | Multi-source cheat URLs (`3` non-CS2 CS:GO URLs + `10` distinct Valorant YouTube URLs) vs single-recording candidate clean clips (`1` CS:GO Overpass video + `1` Valorant video in `data/clean_clips/`) prevent 1-to-1 same-creator pairing across all cheat clips. | Table 3.1 & Table 3.3 | **OPEN** |

---

## 5. `FAIL` and `UNCERTAIN` Items

- **`FAIL` — Gate Condition (a) (`same-source clean clips per creator`):** `data/cheat_clips/csgo/clean` and `data/cheat_clips/valorant/clean` do not exist (`0` files); `0` rows in `cheat_clip_provenance.csv` have `label = clean_same_source`; `0 / 21` cheat clips have a verified same-creator clean clip.
- **`FAIL` — Gate Condition (b) (`creator_channel` populated):** `creator_channel` is `0 / 21` filled in `data/cheat_clips/cheat_clip_provenance.csv`.
- **`FAIL` — Bitrate & Telecine Confound Balance (`data/clean_clips/` vs `data/cheat_clips/`):** Valorant candidate clean bitrates (`7,303–11,188` kbps) do not overlap Valorant cheat bitrates (`3,124–6,251` kbps); CS:GO candidate clean differs in bitrate (`7,725` vs `2,794` kbps), resolution (`1280x720` vs `7/10` at `848x478`), and pre-collapse duplicate fraction (`1.04%` vs `33.37%`).
- **`UNCERTAIN` — Provenance & Clean Status of `data/clean_clips/`:** [`data/clean_clips/csgo/clip_manifest.csv`](file:///c:/AI%20Projects/Nocturnum/data/clean_clips/csgo/clip_manifest.csv) tags all `10` CS:GO clips as `clean_candidate_unverified` with no URL or creator channel; `data/clean_clips/valorant/` has no manifest CSV, URL, or creator channel.
- **`UNCERTAIN` — Empty Overlay Columns in CSV (`menu_or_overlay_visible`, `esp_visible`):** Both columns remain `0 / 21` in `cheat_clip_provenance.csv` even though Week 5 processing gated `8` clips to kinematics-only using visual contact-sheet audits in `scripts/process_cheat_clips_full.py`.

---

## 6. Decisions Needed From the User

1. **Decision 1: Populating `creator_channel` (and Checking Unsaved Editor Changes) in `cheat_clip_provenance.csv`**
   - **Question:** Did you fill `creator_channel` in an external editor/spreadsheet that has not yet been saved to `data/cheat_clips/cheat_clip_provenance.csv`, or should `source_url` / channel handles now be entered and saved into `creator_channel`?
   - **Options:**
     - **Option A:** Save/update `creator_channel` (plus `label_evidence`, `cheat_strength`, `menu_or_overlay_visible`, `esp_visible`) for all `21` rows in `data/cheat_clips/cheat_clip_provenance.csv`.
     - **Option B:** Group cheat clips strictly by distinct `source_url` (`4` CS:GO/CS2 URLs, `10` Valorant URLs) as a proxy `source_group` and waive `creator_channel` where channel identity is unavailable (e.g., `cs2tracker` anonymous Overwatch demos).
   - **Recommendation:** **Option A** for the `18` YouTube and `1` Reddit clips (save actual channel/uploader names in `creator_channel`), combined with `cs2tracker_overwatch` for `cheat_csgo_01..02`.
   - **Consequence:** Satisfies Gate Condition (b) without inventing provenance and enables deterministic creator-grouped evaluation (`source_group = creator_channel`).

2. **Decision 2: Handling Same-Source Clean Clips vs the 20 Candidate Clips in `data/clean_clips/`**
   - **Question:** How should we proceed given that `data/cheat_clips/<game>/clean` is empty while `data/clean_clips/{csgo,valorant}` holds `10` single-video clips per game?
   - **Options:**
     - **Option A (Strict Gate — Same-Creator Controls):** Add clean clips from the actual cheat creators under `data/cheat_clips/csgo/clean` and `data/cheat_clips/valorant/clean`, append `clean_same_source` rows with matching `creator_channel` to `cheat_clip_provenance.csv`, and re-run Part 2/Part 3.
     - **Option B (Relaxed Gate — Platform-Matched 16:9 YouTube Clean Controls):** Keep `data/clean_clips/{csgo,valorant}` where they are (never moving originals), record their `source_url` and `creator_channel`, ingest them with the exact Week 5 cheat pipeline into `data/derived/windows_clean_controls/windows_{2s,4s}_youtube_clean.parquet`, and formally relabel Week 6 Part 4 evaluation as **unpaired platform-matched (16:9 60fps) clean-control evaluation** rather than same-creator evaluation.
     - **Option C (Hybrid Subset):** Pair only those cheat creators for whom legitimate clean gameplay exists on the same channel under `data/cheat_clips/<game>/clean`, and use `data/clean_clips/` as unpaired 16:9 60fps secondary clean benchmarks.
   - **Recommendation:** **Option C** if any cheat creator also uploads clean gameplay (or **Option B** if cheat-showcase channels post zero legitimate gameplay, making strict same-creator clean controls impossible for rage/showcase channels).
   - **Consequence:** Option A/C preserves within-creator confound control where feasible; Option B unblocks ingestion immediately using existing files on disk (`data/clean_clips/`) while transparently reporting cross-creator and bitrate confounds as an explicit limitation.

3. **Decision 3: `flush1`..`flush7` (`cheat_csgo_05`..`11`) Source Grouping**
   - **Question:** Now that `cheat_clip_provenance.csv` shows `cheat_csgo_05`..`cheat_csgo_11` all come from a single YouTube video (`https://www.youtube.com/watch?v=3ivg948oXGw`), should all `7` clips share one `source_group`?
   - **Options:**
     - **Option A:** Assign all `7` clips (`cheat_csgo_05`..`11`) to a single `source_group` matching that video/creator once `creator_channel` is filled, and examine whether the `35`-window cap applies per clip or per source video.
     - **Option B:** Keep per-clip `source_group` (`cluster_flush_4_7` + individual `unverified_flush_*`) as in Week 5 provisional processing.
   - **Recommendation:** **Option A** (group all `7` clips under one `source_group` for grouped evaluation/bootstrap CIs, while keeping per-clip `35`-window cap).
   - **Consequence:** Prevents `7` excerpts from one YouTube compilation from being treated as `6` independent sources during confidence-interval and clip-level aggregation.

---

## 7. Test Results

Executed full repository test suite via `.\venv\Scripts\pytest.exe -q`:
```text
........................................................................ [ 43%]
........................................................................ [ 87%]
.....................                                                    [100%]
165 passed in 36.51s
```
- **Total Tests:** `165 passed`, `0 failed`, `0 skipped` (includes `tests/test_week6_gate_check.py` and `tests/test_week6_models.py`).
- **Provenance Validator CLI (`scripts/validate_cheat_provenance.py`):** `PASS` (`exit code 0`).
- **Guardrail Verification:** Zero model scoring, zero training, zero pickle loading, zero edits to `cheat_clip_provenance.csv`, `configs/week6_frozen.yaml`, Week 6 models, or any existing clean/cheat window parquet.

---

## 8. Gate Status

- **Gate Condition (a) — Same-source clean clips added under `data/cheat_clips/<game>/clean` and paired per creator:** **NOT MET** (`0` files in `data/cheat_clips/csgo/clean` and `data/cheat_clips/valorant/clean`; `0` `clean_same_source` rows in CSV; `0/21` cheat clips paired with a same-creator clean clip).
- **Gate Condition (b) — `creator_channel` filled in `data/cheat_clips/cheat_clip_provenance.csv`:** **NOT MET** (`0/21` rows filled; `100%` empty on disk).
- **Overall Gate Status:** **NOT MET — EXECUTION STOPPED AT GATE CHECK PER GUARDRAIL.**
