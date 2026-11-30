# Part 2 Report — Label Loaders and Alignment Audit

**Date:** 2026-10-13  
**Part:** 2 (Label loaders and alignment audit)  
**Status:** Completed  
**Seed note:** Deterministic file reading and metrics computation; no random operations.

---

## What was done

### 1. Label Loaders and Validation
- Created `src/nocturnum/labels.py`:
  - `load_csgo_labels(path)`: Loads TAB-delimited CS:GO label files, validates the 16 standard columns (`clockTime`, `tick`, `w`, `a`, `s`, `d`, `mouse_x`, `mouse_y`, `is_fire`, `is_scope`, `is_jump`, `is_crouch`, `is_walking`, `is_reload`, `is_e`, `switch`), and enforces integer types.
  - `load_valorant_actions(path)`: Loads comma-delimited Valorant action files, fixes the header typo (`MOSUE_DX` → `MOUSE_DX`), validates the 16 columns, and validates `FRAME` contiguity.
  - `parse_csgo_filename_ticks(path)`: Extracts `(start_tick, end_tick)` using regex `tick_(\d+)_(\d+)`.

### 2. Comprehensive Alignment Audit Script
- Created `scripts/audit_labels.py`:
  - Audits all 494 manifest entries against their label files.
  - Evaluates row counts, frame counts, row/frame ratios, constant columns, key presses, tick intervals, tick overlap, idle mouse modes, and mouse spike statistics.
  - Saved full audit table to `data/derived/labels_audit.csv` (494 rows).
- Created `tests/test_part02_labels.py` with 5 unit and integration tests (all 41 tests across the repository pass).

---

## Alignment: What is Known and What is Not

### 1. CS:GO Expert (`csgo_expert`)
- **What is known:**
  - 13 out of 13 clips have matching label CSV files (`expert_*.csv`).
  - Label rows range from 495 to 1,770; video frames range from 1,373 to 3,923.
  - All `clockTime` values are 0 across all 13 files.
  - All `tick` values are 0 across all 13 files.
  - Idle (modal) mouse coordinates are strictly constant at `mouse_x = 22`, `mouse_y = 28`.
  - For the sample clips:
    - `expert_1654766145`: 660 label rows vs 1,703 video frames (frame/row ratio = 2.5803).
    - `expert_1654766543`: 1,230 label rows vs 2,843 video frames (frame/row ratio = 2.3114).
- **What is NOT known (UNRESOLVED):**
  - The frame-to-row ratio varies across clips (from 2.21 to 2.77) and is not an integer.
  - Because `tick` and `clockTime` are 0, there is no timestamp or tick index to align frames to label rows.
  - **Status:** Alignment is strictly **UNRESOLVED**. Per project rules, we do not guess or interpolate; labels will be displayed as unverified in Part 6.

### 2. CS:GO Competitive (`csgo_competitive`)
- **What is known:**
  - 334 out of 355 clips are paired to a label file via the 3-way pairing union (70 meta.csv, 38 exact stem, 226 normalized name). 21 clips remain unlabeled.
  - Every labeled clip has strictly increasing ticks with an exact step of **8 ticks** (16 Hz at 128 tick server rate, exactly 2 video frames per label row at 32 fps).
  - Idle (modal) mouse coordinates are strictly `mouse_x = 22`, `mouse_y = 16` across all 334 labeled clips.
  - Sample clip `g151-c-20220402212855368210429_de_dust2_round3_t_tick_1159_8951_player_76561198146323670.csv`:
    - Contains exactly 784 rows.
    - Content ticks run 2,687 → 8,951 in steps of 8.
    - CSV filename ticks are 1,159 → 8,951.
    - Corresponding video filename ticks are 22,132 → 30,366 (no overlap with the CSV filename ticks).
- **What is NOT known (UNRESOLVED):**
  - Although the 16 Hz sampling rate (step 8) matches 32 fps video (2 video frames per tick step), the tick offset between the video recording start and the label recording start is unknown and differs per demo.
  - **Status:** Alignment is **UNVERIFIED**. Cross-correlation over lag windows will be computed in Part 6, and per user decision, calibration is deferred to Week 4.

### 3. Valorant (`valorant`)
- **What is known:**
  - 126 out of 126 clips have matching `_actions.csv` files.
  - Every clip has exactly `nb_label_rows == nb_video_frames` (100% 1-to-1 correspondence).
  - `FRAME` column is strictly contiguous from 1 to N without gaps.
  - `MOUSE_DX` is strictly equal to `diff(MOUSE_X)` (with row 0 equal to initial position) across all 126 clips.
  - Sample clip (`clip_1_1767597112187`): 1,320 rows = 1,320 frames.
  - **Cursor Re-centering Artifacts:**
    - Across all 126 clips, a mean of **49.14%** of frames exhibit severe spikes (`|MOUSE_DX| > 0.3` or `|MOUSE_DY| > 0.3`).
    - **70.63%** of these spikes immediately reverse sign on the very next frame.
    - Only 31.83% of frames exhibit real subtle aiming movement (`|d|` in `(0, 0.05)`).
- **What is NOT known (UNRESOLVED):**
  - Whether raw `MOUSE_DX` / `MOUSE_DY` can serve as ground-truth angular velocity, given that ~50% of frames are corrupted by cursor re-centering jumps. Diagnostic filtering (dropping `|d| > 0.3`) will be evaluated in Part 6.

---

## Files Created or Changed

| File | Status | Description |
|---|---|---|
| `src/nocturnum/labels.py` | Created | Loaders for CS:GO and Valorant labels, schema validators, tick parser |
| `scripts/audit_labels.py` | Created | Comprehensive label and alignment audit script |
| `data/derived/labels_audit.csv` | Created | Audit results across all 494 clips |
| `tests/test_part02_labels.py` | Created | 5 pytest test cases verifying loaders and audit findings |
| `docs/PROGRESS.md` | Updated | Updated with Part 2 status |
| `reports/part02_report.md` | Created | Part 2 report |
| `reports/part02_checklist.md` | Created | Part 2 verification checklist |

---

## Reproduce Commands

```powershell
# 1. Run label audit script
.\venv\Scripts\python.exe scripts/audit_labels.py

# 2. Run all unit tests
.\venv\Scripts\python.exe -m pytest -q
```
