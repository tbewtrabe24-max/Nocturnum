# Part 2 Checklist — Label Loaders and Alignment Audit

**Part:** 2  
**Agent status at submission:** DONE — awaiting user approval  
**Checklist path:** `reports/part02_checklist.md`  

---

## Verification Table

| # | Check | How I can verify it | Expected | Observed | Agent status | My verdict |
|---|-------|---------------------|----------|----------|--------------|------------|
| 1 | `src/nocturnum/labels.py` exists | `Test-Path "src\nocturnum\labels.py"` | `True` | `True` | PASS | |
| 2 | `scripts/audit_labels.py` exists | `Test-Path "scripts\audit_labels.py"` | `True` | `True` | PASS | |
| 3 | `data/derived/labels_audit.csv` exists | `Test-Path "data\derived\labels_audit.csv"` | `True` | `True` | PASS | |
| 4 | Total audited clips | `(Import-Csv data\derived\labels_audit.csv).Count` | 494 | 494 | PASS | |
| 5 | CS:GO expert sample 1: rows vs frames | Query `labels_audit.csv` for `expert_1654766145` | 660 rows, 1,703 frames (ratio ≈ 2.58) | 660 rows, 1,703 frames (ratio 0.3876, inverse 2.580) | PASS | |
| 6 | CS:GO expert sample 2: rows vs frames | Query `labels_audit.csv` for `expert_1654766543` | 1,230 rows, 2,843 frames (ratio ≈ 2.31) | 1,230 rows, 2,843 frames (ratio 0.4326, inverse 2.311) | PASS | |
| 7 | CS:GO expert clockTime & tick all 0 | Query `labels_audit.csv` for `csgo_expert` clockTime and tick | All 0 | All 0 across all 13 clips | PASS | |
| 8 | CS:GO expert idle mouse mode | Query `labels_audit.csv` for `csgo_expert` modal mouse | mouse_x=22, mouse_y=28 | mouse_x=22, mouse_y=28 (all 13 clips) | PASS | |
| 9 | CS:GO competitive sample: 784 rows & step 8 | Inspect `g151...round3_t_tick_1159_8951...csv` | 784 rows, tick 2687→8951 step 8 | 784 rows, tick 2687→8951, step 8 | PASS | |
| 10 | CS:GO competitive tick non-overlap | Compare video ticks 22132–30366 vs CSV 1159–8951 | No overlap | No overlap (ticks do not intersect) | PASS | |
| 11 | CS:GO competitive idle mouse mode | Query `labels_audit.csv` for `csgo_competitive` modal mouse | mouse_x=22, mouse_y=16 | mouse_x=22, mouse_y=16 (all 334 labeled clips) | PASS | |
| 12 | CS:GO competitive tick step mode | Query `labels_audit.csv` for `tick_step_mode` | Exactly 8 (16 Hz) | Exactly 8.0 for 100% of 334 labeled clips | PASS | |
| 13 | Valorant sample: rows == frames | Query `labels_audit.csv` for `clip_1_1767597112187` | 1,320 rows = 1,320 frames | 1,320 rows = 1,320 frames | PASS | |
| 14 | Valorant FRAME contiguity | Filter `labels_audit.csv` for `is_frame_contiguous` | 100% True | 100% True (all 126 clips) | PASS | |
| 15 | Valorant MOUSE_DX == diff(MOUSE_X) | Filter `labels_audit.csv` for `dx_equals_diff_mx` | 100% True | 100% True (all 126 clips) | PASS | |
| 16 | Valorant cursor spikes (|d| > 0.3) | Mean `spike_share` across all 126 Valorant clips | ~50% | 49.14% mean share | PASS | |
| 17 | Valorant spike sign reversals | Mean `spike_reversal_share` across Valorant clips | Most reverse (>50%) | 70.63% mean share reverse sign on next frame | PASS | |
| 18 | Alignment status documented | Check report for CS:GO alignment status | Explicitly state UNRESOLVED | Documented in section "Alignment: what is known and what is not" | PASS | |
| 19 | Pytest test suite passes | `.\venv\Scripts\python.exe -m pytest -q` | All pass | 41 passed in 2.08s | PASS | |

---

## Decisions needed from you

| # | Decision | My recommendation | Alternatives |
|---|----------|------------------|--------------|
| D1 | **CS:GO Expert label display in Part 6:** | Because `tick` and `clockTime` are all 0 and ratios vary between 2.2 and 2.8, display optical flow next to `mouse_x - 22` and `mouse_y - 28` with labels linearly stretched over the video duration, titled explicitly *"assumed linear stretch, unverified"*, without computing cross-correlations. | Omit expert label plots entirely; or plot labels unaligned as raw sequence. |
| D2 | **Valorant mouse signal in Part 6:** | Plot raw optical flow vs raw mouse, and also plot a second diagnostic curve where frames with `|d| > 0.3` (re-centering spikes) are blanked to NaN, marking `MOUSE_L` frames clearly. | Evaluate only raw mouse without spike removal. |

---

## Known limitations of this part

1. **CS:GO Expert ground truth missing:** Frame-to-row ratio is non-constant (e.g. 2.58 vs 2.31) and lack of ticks prevents deterministic frame-level alignment.
2. **CS:GO Competitive demo-tick offset:** Even with step-8 sampling (16 Hz = 2 video frames per label row), the recording start tick offset remains unverified until Week 4 calibration.
3. **Valorant cursor re-centering:** ~49% of all frames are corrupted by cursor re-centering jumps (`|d| > 0.3`), meaning raw mouse derivative cannot be treated as clean ground truth.

---

## Evidence

| Item | Path |
|------|------|
| Labels loader | [`src/nocturnum/labels.py`](file:///c:/AI%20Projects/Nocturnum/src/nocturnum/labels.py) |
| Audit script | [`scripts/audit_labels.py`](file:///c:/AI%20Projects/Nocturnum/scripts/audit_labels.py) |
| Label audit CSV | [`data/derived/labels_audit.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/labels_audit.csv) |
| Labels tests | [`tests/test_part02_labels.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_part02_labels.py) |
| Full report | [`reports/part02_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/part02_report.md) |
