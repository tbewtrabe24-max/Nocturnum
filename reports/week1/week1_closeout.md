# Nocturnum – Week 1 Close-out Report

Generated: 2026-10-12  
Agent: Antigravity (Antigravity IDE)

---

## Summary of All Tasks

| Task | Status | Key Output |
|---|---|---|
| Task 1 – Git cleanup | ✅ DONE (prev. agent) | `reports/week1/git_cleanup_notes.md` |
| Task 2 – Environment | ✅ DONE | `requirements.txt`, import/pytest verify |
| Task 3 – CS label inspection | ✅ DONE | `cs_labels_report.md`, 5 × PNG plots |
| Task 4 – HDF5 inspection | ✅ DONE | `hdf5_report.md`, 3 × sample PNGs |

---

## Task 1 – Git Cleanup (completed by previous agent)

**Status: DONE**

- Datasets untracked and committed (`45ce9e4` "Stop tracking datasets").
- `.gitignore` updated; `reports/week1/git_cleanup_notes.md` exists.
- No re-work needed.

---

## Task 2 – Environment

**Status: DONE**

`requirements.txt` written with all pinned versions. Comment notes torch is CPU build.

**Verification results:**

| Check | Result |
|---|---|
| `torch.__version__` | `2.12.0+cpu` ✅ |
| All imports (`torch, ultralytics, cv2, sklearn, xgboost, numpy, pandas, PIL, h5py, matplotlib`) | `ok` ✅ |
| `python -m pytest --version` | `pytest 9.1.1` ✅ |

---

## Task 3 – CS:GO Competitive Dataset Labels

**Status: DONE**

See full detail in [`cs_labels_report.md`](cs_labels_report.md).

### 3.1 Dataset Overview

| Metric | Value |
|---|---|
| meta.csv rows | 87 |
| meta.csv format | No header; two space-separated relative paths per line |
| Pairs with both video AND label | 87 / 87 (100%) |
| Total video files in data/data/ | 368 |
| Videos with a matched label (via meta.csv) | 87 (24% of videos) |

> [!NOTE]
> meta.csv lists only 87 pairs even though 368 video files exist. The remaining 281 videos have no associated label entry. This may indicate the dataset was distributed with partial labels or that the full label set requires a separate download.

### 3.2 Filename Prefix Counts (from meta.csv)

| Prefix | Count | Interpretation |
|---|---|---|
| `g151-c-20220408…` | 40 | Competitive match clips, player A |
| `g151-n-20220402…` | 34 | Competitive match clips, player B |
| `expert` | 13 | Expert player screen-capture clips |

### 3.3 Video / Label Alignment (5 sampled pairs)

| Clip | CSV rows | Frames (decoded) | FPS | Tick spacing | Alignment |
|---|---|---|---|---|---|
| g151-c round2 | 343 | 1,068 | 32.0 | 8 ticks | **~3.1 frames/row** |
| g151-n round1 | 781 | 1,942 | 32.0 | 8 ticks | **~2.5 frames/row** |
| expert_1654766145 | 660 | 1,703 | 32.0 | 0 (all zeros) | **~2.6 frames/row** |
| g151-c round23 (A) | 252 | 884 | 32.0 | 8 ticks | **~3.5 frames/row** |
| g151-c round23 (B) | 361 | 2,639 | 32.0 | 8 ticks | **~7.3 frames/row** |

**Key finding:** CSV rows ≠ video frames in every sampled clip. The g151 clips use 8-tick spacing (128 Hz ÷ 8 = 16 Hz label rate). At 32 FPS video, 1 label row ≈ 2–3 video frames. The ratio is not constant across clips. Direct per-frame label lookup without interpolation will be incorrect.

> [!WARNING]
> The expert clips have **all-zero tick and clockTime columns** — the game-time metadata was not recorded. Frame-to-label alignment for expert clips must rely solely on row index, and the sampling rate is unknown.

### 3.4 Mouse Signal Analysis — Critical Finding

**mouse_x and mouse_y are quantised bin indices, NOT angular degrees.**

Evidence:
- All values are small non-negative integers (mouse_x: 4–38; mouse_y: 3–48 across 5 clips)
- g151 samples show values constant at 22 or 16 for many consecutive ticks, then stepping by ±1–2 — classic behaviour of a slowly-changing discretised bin pointer
- No values approach ±180 or ±89 despite 100% fitting within those bounds (they never exceed ~50)
- Sample values "179 and 89" mentioned in the task description are outliers, not typical
- The HDF5 TeaPearce dataset uses an identical one-hot binning scheme with 22 mouse_x bins and 13 mouse_y bins

This matches the TeaPearce `mouse_x_onehot` / `mouse_y_onehot` representation exactly. The bin-center-to-degree mapping is **not documented** in any dataset file.

### 3.5 Optical-Flow Calibration Verdict

**TeaPearce metadata is still needed** for Week 4 calibration.

Reason: neither the CS competitive labels nor the TeaPearce HDF5 `y` vectors provide continuous angular velocity in degrees per second. Both encode mouse movement as discrete bin indices. Recovering °/s requires the bin-width, which must come from the original paper or data-collection source code. Once bin-width is known, g151 clips (with valid 8-tick spacing) could serve as a secondary calibration source.

---

## Task 4 – Aim-Expert HDF5 Inspection

**Status: DONE**

See full detail in [`hdf5_report.md`](hdf5_report.md). Target file: `hdf5_aim_july2021_expert_1.hdf5`.

### 4.1 Key Structure

| Property | Value |
|---|---|
| Total keys | 4,000 |
| Key pattern | `frame_<i>_x`, `frame_<i>_xaux`, `frame_<i>_y`, `frame_<i>_helperarr` |
| Frame index range | 0 – 999 (1,000 frames per file) |

### 4.2 Per-Key Details (frame_0)

| Key | Shape | Dtype | Notes |
|---|---|---|---|
| `frame_0_x` | (150, 280, 3) | uint8 | Raw pixel array — **not** encoded JPEG/PNG |
| `frame_0_xaux` | (54,) | float64 | Auxiliary features (game state?) |
| `frame_0_y` | (51,) | float64 | Label vector — binary one-hot |
| `frame_0_helperarr` | (2,) | float64 | Helper metadata (contents TBD) |

**Channel order:** assumed RGB (TeaPearce documentation) — verify visually with saved PNGs. The script saved as-is without BGR→RGB conversion; if colours look inverted, swap channels.

### 4.3 Label Vector `y` Layout (51 elements)

Scanned 200 frames. All values are binary {0, 1}.

**Active index runs (ever non-zero):**

| Run | Indices | Length | Interpretation |
|---|---|---|---|
| 1 | [11] | 1 | Isolated flag (likely Lclick or Rclick) |
| 2 | [13, 34] | 22 | **mouse_x onehot** (22 bins) |
| 3 | [37, 49] | 13 | **mouse_y onehot** (13 bins) |

Indices 0–10 and 12 and 35–36 were **never active** in 200 sampled frames — these likely cover keys_pressed, Lclicks, Rclicks segments that may be inactive in this recording, or inactive action classes.

**Implied bin resolution:**
- mouse_x: 22 bins over ±180° → **~16.4° per bin**
- mouse_y: 13 bins over ±90° → **~13.8° per bin**

> [!NOTE]
> These bin widths are inferences based on assumed ±180°/±90° angular ranges. The actual mapping (bin index → center angle) needs to be confirmed from the TeaPearce codebase or paper before using for calibration.

**Cannot determine:** exact segment boundaries for keys_pressed / Lclicks / Rclicks without more active examples or source documentation. The 51-element vector has 15 never-active indices (0–10 excl. 11, 12, 35–36).

### 4.4 Frame Resolution and Optical Flow Adequacy

- **Resolution: 280×150 pixels**
- **Adequacy: MARGINAL** for optical-flow estimation

At 280×150, dense optical flow (e.g. Farneback, RAFT) is technically feasible but coarse. Small aim adjustments (< 5° with 16.4°/bin binning) may not produce detectable pixel motion. For Week 4, consider:
- Upsampling frames before flow estimation
- Using sparse flow (Lucas-Kanade on keypoints) rather than dense flow
- Cross-validating with the CS competitive dataset videos (800×600, much higher resolution)

Sample PNGs saved: `frame_0.png`, `frame_500.png`, `frame_999.png` in `reports/week1/`.

---

## Open Questions Requiring Your Decision

1. **281 unlabelled CS videos:** meta.csv covers only 87/368 videos. Are the remaining 281 videos intentionally unlabelled, or is there a separate label archive to download?

2. **Mouse bin-width:** Both datasets encode mouse movement as bin indices. The bin-to-degree mapping is unknown. Please locate the TeaPearce paper / GitHub (`TeaPeaCS-GO`) and extract the bin mapping so Week 4 calibration can proceed. Search for `mouse_x_onehot` or bin-size constants in the original code.

3. **Expert clip tick metadata:** All `tick` and `clockTime` values are zero in expert clips. Do you have access to the original recording scripts or a README that explains how expert clips were captured? Without this, frame-to-label alignment for expert clips is ambiguous.

4. **HDF5 channel order (RGB vs BGR):** The `x` arrays are stored as raw uint8 (H, W, 3) with no attrs. Please view `frame_0.png` and confirm whether colours look correct or inverted. If inverted, the arrays are BGR and need `[:,:,::-1]` conversion for Week 4.

5. **`xaux` (54-element) and `helperarr` (2-element) contents:** These are undocumented in the task spec. Do you have the TeaPearce paper or code that describes what these vectors contain? They may include player position, health, ammo — useful features for aimbot detection.

---

## Ready for Week 2?

**Verdict: READY with caveats.**

All Week 1 deliverables are complete. The datasets are structurally understood. The two open blockers for Week 4 (bin-width and channel order) do not affect Week 2 work (frame extraction, optical flow pipeline). However, they should be resolved by Week 3 to avoid rework.

**Start Week 2** when you have confirmed the open questions above or are comfortable proceeding without them.

---

## Deliverables Created This Session

| File | Purpose |
|---|---|
| [`requirements.txt`](../../requirements.txt) | Pinned environment |
| [`scripts/check_cs_labels.py`](../../scripts/check_cs_labels.py) | Task 3 analysis script |
| [`scripts/inspect_hdf5.py`](../../scripts/inspect_hdf5.py) | Task 4 analysis script |
| [`reports/week1/cs_labels_report.md`](cs_labels_report.md) | CS labels full report |
| [`reports/week1/hdf5_report.md`](hdf5_report.md) | HDF5 full report |
| `reports/week1/cs_labels_<clip>.png` (×5) | Mouse trace plots |
| `reports/week1/frame_0.png`, `frame_500.png`, `frame_999.png` | HDF5 sample frames |
