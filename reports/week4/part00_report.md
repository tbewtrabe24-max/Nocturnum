# Week 4 Part 0 Report — Readiness, Extraction Audit, Open Calibration Issues, and Part-by-Part Plan

**Date:** 2026-11-24  
**Part:** Week 4 Part 0 (Readiness, Extraction Audit, Calibration Issues, and Architecture)  
**Status:** Completed — Ready for User Review (No Heavy Compute Executed)  

---

## 1. Status of Week 2 Extraction & Optical-Flow Outputs Across Datasets

An exhaustive filesystem and artifact audit was conducted to confirm the exact state of Week 2 outputs across all three project datasets:

| Dataset | Scope & Subsets | Inventory & Metadata Status | Optical Flow Status | Notes / Next Step |
|---|---|---|---|---|
| **CS:GO Competitive** (`csgo_competitive_dataset`) | 355 clips (334 paired with labels via 3-way union, 21 unlabeled) | Complete in `data/derived/manifest.csv` and `data/derived/labels_audit.csv`. | Evaluated on 5 sample clips in Week 1 Task 3 (`reports/week1/cs_labels_*.png`). **Full-dataset dense optical flow arrays were deferred to Week 4.** | Week 4 will compute batched optical flow on demand during feature extraction. |
| **Sunain Gameplay** (`Valorant_data`) | 126 clips (94 clips `1920x1080`, 32 clips `1920x1200`) | Complete in `manifest.csv` and `labels_audit.csv`. Evaluated D3 (50 clips) and D3b (40 clips) detection sets. | **Not yet extracted across full dataset.** | Week 4 will compute batched optical flow with resolution-specific ROI presets. |
| **TeaPearce Aim-Expert** (`dataset_aim_expert`) | 45 HDF5 files (`hdf5_aim_july2021_expert_1.hdf5` to `45.hdf5`), 45,000 frames total | Verified in `reports/week1/hdf5_report.md`. Shape: `(150, 280, 3)` pixels, `(51,)` action vectors. | **Not yet computed across the 45,000 frames.** | Week 4 will extract optical flow from pixel arrays to calibrate discrete action bins. |

> **Context:** When Week 2 concluded at Part 2 (label loaders and alignment audit), the project prioritised Week 3 (Object Detection) so that champion detector checkpoints would be available before extracting target-relative motion features in Week 4. Consequently, full optical flow extraction outputs were not pre-cached on disk and will be extracted cleanly in Week 4 Part 2.

---

## 2. Video Container & Frame Rate Verification (CFR vs. VFR)

As established in Limitation 1 of Week 2 Part 1, the `ffprobe` CLI executable is not present on the environment PATH. To rigorously assess whether any video streams suffer from Variable Frame Rate (VFR) jitter, a dual-layer container analysis was performed:

### 2.1 VideoCapture Presentation Timestamp (PTS) Deltas
Across all 494 video clips in `data/derived/manifest.csv`, presentation timestamp intervals were extracted across decoded frames:
- **`csgo_expert` (13 clips):** `pts_delta_min_s == pts_delta_max_s == 0.031250 s` ($\Delta t = 1/32.0$ s, exact 32.000 fps).
- **`csgo_competitive` (355 clips):** `pts_delta_min_s == pts_delta_max_s == 0.031250 s` ($\Delta t = 1/32.0$ s, exact 32.000 fps).
- **`valorant` (126 clips):** `pts_delta_min_s == pts_delta_max_s == 0.016667 s` ($\Delta t = 1/60.0$ s, exact 60.000 fps).
- Zero frame drops or decoded count discrepancies were detected across all 494 clips (`nb_frames_metadata == nb_frames_decoded` for 100%).

### 2.2 Deep Binary Parsing of MP4 Container `stts` Atoms
To confirm whether the MP4 containers themselves are encoded with Variable Frame Rate (VFR) packet tables, a direct binary parser was run across the ISO base media box hierarchy (`moov/trak/mdia/minf/stbl/stts` — Time-to-Sample atom):
- In MPEG-4/H.264 MP4 containers, variable frame rates require multiple entries in the `stts` table (`entry_count > 1`).
- **CS:GO MP4 containers:** Inspection confirmed `entry_count == 1` with a constant sample delta (e.g., `[(1703, 512)]` at timescale 16,384, yielding $16384 / 512 = 32.0$ fps).
- **Valorant MP4 containers:** Inspection confirmed `entry_count == 1` with a constant sample delta (e.g., `[(960, 256)]` at timescale 15,360, yielding $15360 / 256 = 60.0$ fps).
- **Conclusion:** Both CS:GO and Valorant recordings use **Constant Frame Rate (CFR)**. There is zero packet-level VFR drift in the underlying MP4 media tracks.

---

## 3. Detailed Catalog of Open Calibration Issues

Four foundational calibration challenges must be systematically addressed during Week 4 feature engineering:

### Issue 1: Decoding CS:GO Competitive Label Mouse Bins into Counts / Continuous Deltas
- **The Observation:** In `csgo_competitive_dataset/labels/` and `csgo_expert`, the `mouse_x` and `mouse_y` columns do not record raw angular degrees or continuous mouse counts. They contain small non-negative integers in the audited value range of `4–48`, with strictly constant audited idle modes at `(mouse_x = 22, mouse_y = 16)` across all 334 competitive clips and `(mouse_x = 22, mouse_y = 28)` across all 13 expert clips.
- **The Domain Gap:** As audited in Week 1 Task 3 and Week 2 Part 2, these values represent discrete quantized bucket indices. The exact bin-to-counts mapping is unknown and is NOT Pearce's 23-bin list.
- **Calibration Requirement:** Week 4 cannot treat these as linear degrees or continuous pixels. We must determine the dequantization mapping from bin indices to per-tick mouse count deltas on the smoke subset before using them for motion calibration.

### Issue 2: 16 Hz Label vs. 32 Hz Video Temporal Alignment Offset
- **The Observation:** Competitive CSV labels increment strictly every 8 server ticks (at a 128 tick-rate server, $128 / 8 = 16$ Hz). The corresponding MP4 gameplay video is encoded at 32.0 FPS (exactly 2 video frames per label row).
- **The Domain Gap:** Although the frequency ratio is an exact integer ($2.0$), the starting video frame (frame 0) does not necessarily correspond to tick index 0 of the label file. There is an unknown integer frame shift (phase offset) between the video start and the tick range indicated in the filename (e.g., `tick_1159_8951`).
- **Calibration Requirement:** We must establish a cross-correlation alignment procedure (comparing high-acceleration optical flow motion spikes against firing events `is_fire == 1` or discrete mouse bin step changes) to solve for the clip-specific integer frame offset.

### Issue 3: Valorant Desktop Cursor Re-Centering & Boundary Spikes
- **The Observation:** In `Valorant_data`, player actions are logged as raw desktop cursor positions (`MOUSE_X`, `MOUSE_Y`). When the game engine traps the cursor at the desktop edge, it forcefully snaps the cursor back toward screen centre.
- **The Domain Gap:** As audited in Week 2 Part 2 (`reports/part02_report.md`), this produces extreme non-physical single-frame derivative spikes (a 49.14% spike rate and 70.63% direction reversal rate in raw coordinates).
- **Calibration Requirement:** Week 4 feature engineering must analyze cursor re-centering behavior (evaluating histogram modes near screen centre and testing whether `value - centre` on non-spike frames recovers physical per-frame motion) alongside optical flow kinematics.

### Issue 4: TeaPearce Bin-to-Degree Conversion via Sensitivity
- **The Observation:** In `dataset_aim_expert` HDF5 files, the 51-dimensional label vector `y` breaks down exactly into: $51 = 11 \text{ keys} + 2 \text{ clicks} + 23 \text{ X bins} + 15 \text{ Y bins}$. The bins encode per-step mouse-count deltas.
- **The Domain Gap:** The count-to-degree conversion is a fitted quantity, with $0.022^\circ/\text{count}$ at an assumed Source engine sensitivity of 2.54 only a starting heuristic.
- **Calibration Requirement:** To calibrate optical flow against TeaPearce expert aim dynamics, separate $x$ and $y$ gains must be fitted between optical flow and HDF5 action bin count deltas across the $150\times280$ frames (without assuming a nominal FOV).

---

## 4. Reordered Week 4 Part-by-Part Plan with Verification Checks

Week 4 is structured into sequential modular parts with explicit empirical verification gates:

```mermaid
flowchart TD
    P0["Part 0: Readiness, Calibration Audit & Plan (Current)"] --> P1["Part 1: Head-Estimate Error Profile (Tune on train/val, report on test/D3b)"]
    P1 --> P2["Part 2: TeaPearce Calibration (Flow vs HDF5 Actions, Aligned by Construction)"]
    P2 --> P3["Part 3: Valorant Recentring & CS:GO Competitive Decode (Smoke Subset)"]
    P3 --> P4["Part 4: Half-Res vs Full-Res Validation & Full Flow Extraction"]
    P4 --> P5["Part 5: Detection Features, Table Assembly, & One-Class Scaffolding"]
```

> [!IMPORTANT]
> **Supervised Classifier Benchmark Blocker:**  
> No cheat-labelled clips exist in the current manifest (all 494 clips are human/expert/competitive gameplay). Therefore, supervised classifier benchmarks (ablation sets A through D) are **blocked** until the user supplies cheat clips. Prior to receiving cheat clips, Week 4 will deliver calibrated feature extraction pipelines, physical distributions, feature tables, and one-class / novelty-detection scaffolding only.

### Part 1: Verification & Error Profiling of the Top-20% Head Centroid Estimate
- **Core Task:** Tune the head estimation fraction (baseline 20% / top-20% vertical top-slice) **only on train/val heads**:
  - CS:GO train (`csgo_train.txt`) and val (`csgo_val.txt`)
  - Valorant train (`valorant_train.txt`) and val (`valorant_val.txt`)
- **Reporting on Unseen Test Splits (No Tuning):** Once optimal fraction is established on train/val, evaluate once on:
  - CS:GO test split (63 ground-truth heads across 53 images)
  - Valorant D3b combat test set (27 ground-truth heads across 40 images)
- **Outputs:** Compute error distributions (mean, median, 90th percentile) in pixels and converted to angular degrees per resolution group.
- **Checks:** Confirm `head_source` tagging (`detected`, `estimated`, `none`) assigns correctly and unit tests pass.

### Part 2: TeaPearce Calibration (Flow vs. HDF5 Actions)
- **Core Task:** Calibrate optical flow against TeaPearce expert aim dynamics across 5 HDF5 files (`hdf5_aim_july2021_expert_1.hdf5` to `5.hdf5`, 1000 frames each).
  - Aligned by construction (each video frame has a simultaneous 51-element action vector).
  - Decode the 23 X bins and 15 Y bins ($51 = 11 \text{ keys} + 2 \text{ clicks} + 23 + 15$). Bins are per-step mouse-count deltas.
  - Compute Farneback optical flow on consecutive $150\times280$ frames.
  - Fit separate $x$ and $y$ gains between optical flow and action bin count deltas (do not use nominal FOV for $150\times280$).
- **Checks:** Verify correlation and linearity between flow and bin counts.

### Part 3: Valorant Cursor Re-Centering & CS:GO Competitive Smoke Calibration
- **Core Task:**
  1. *Valorant Cursor Analysis:* Analyze `MOUSE_X` and `MOUSE_Y` histograms on smoke subset (20 clips including `MOUSE_L` combat). Check histogram mode near screen centre; test whether `value - centre` on non-spike frames recovers physical per-frame motion.
  2. *CS:GO Competitive Decode & Offset:* On 20 competitive clips, determine the bin-to-counts dequantization mapping and cross-correlate optical flow spikes with firing (`is_fire == 1`) and mouse bin transitions to solve for the integer frame alignment offset.
- **Checks:** Verify alignment offsets are deterministic and reproducible.

### Part 4: Half-Res vs. Full-Res Validation & Full Optical Flow Extraction
- **Core Task:**
  1. Compare half-resolution vs full-resolution optical flow across 5 clips per game (CS:GO and Valorant), quantifying angular velocity correlation and bias.
  2. Once verified, execute full optical flow extraction across the approved dataset corpus.

### Part 5: Detection Features, Table Assembly, & One-Class Scaffolding
- **Core Task:**
  - Run champion detectors (`csgo/weights/best.pt` at 640; `valorant_1280/weights/best.pt` at 1280).
  - Tag every row with `head_source`, compute pixel offsets, convert to physical degrees via focal length ($f = \frac{W/2}{\tan(\text{FOV}_h/2)}$). Keep `resolution_group` column.
  - Assemble unified feature tables with clip-level splits. Deliver physical feature distributions and one-class anomaly detection scaffolding.

---

## 5. Confirmed Decisions & Parameters

1. **Nominal Horizontal Field of View ($\text{FOV}_h$) Constants (Unverified Starting Values):**
   - CS:GO (`800x600`, 4:3): Nominal horizontal FOV = **$90.0^\circ$** ($f \approx 400.0$ px).
   - Valorant (`1920x1080`, 16:9): Nominal horizontal FOV = **$103.0^\circ$** ($f \approx 763.5$ px, corresponding to ~**$70.5^\circ$** vertical FOV).
   - Valorant (`1920x1200`, 16:10): Nominal horizontal FOV = **$103.0^\circ$** ($f \approx 763.5$ px, corresponding to ~**$76.3^\circ$** vertical FOV if horizontal FOV is fixed; noted as unverified).
   - Gains are fitted per resolution group. For TeaPearce ($150\times280$), separate $x$ and $y$ gains are fitted directly without nominal FOVs.
2. **Optical Flow Half-Resolution Downsampling:**
   - Approved contingent on Part 4 correlation and bias validation across 5 clips per game.
3. **Smoke Test Subset:**
   - Approved: 20 CS:GO competitive clips, 20 Valorant clips (with `MOUSE_L` activity), 5 TeaPearce HDF5 files.
