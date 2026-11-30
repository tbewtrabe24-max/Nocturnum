# Week 4 Part 0 Checklist — Readiness, Extraction Audit, Calibration Issues, and Plan

**Date:** 2026-11-24  
**Part:** Week 4 Part 0 (Readiness, Extraction Audit, Calibration Issues, and Plan)  
**Status:** In Progress / Completed for Part 0 Review  

---

## 1. Prerequisites & Week 2/3 Artifact Audit
- [x] Confirmed existence of Week 2 inventory manifest (`data/derived/manifest.csv`, 494 clips).
- [x] Confirmed existence of Week 2 label audit (`data/derived/labels_audit.csv`, 494 rows).
- [x] Confirmed status of optical-flow extraction across all 3 raw datasets:
  - [x] CS:GO competitive (`csgo_competitive_dataset`): 355 clips (334 paired, 21 unlabeled); representative optical flow evaluated on sample clips in Week 1 Task 3; full optical-flow arrays deferred to Week 4 feature pipeline.
  - [x] Sunain (`Valorant_data`): 126 clips (94 1080p, 32 1200p); optical flow not yet batched.
  - [x] TeaPearce aim-expert (`dataset_aim_expert`): 45 HDF5 files (45,000 frames total); raw pixel frames and (51,) action vectors verified; optical flow not yet computed.
- [x] Confirmed champion YOLO detector checkpoints exist and are intact:
  - [x] CS:GO baseline: `data/derived/models/week3/csgo/weights/best.pt` (0.922 mAP@0.5).
  - [x] Valorant 1280: `data/derived/models/week3/valorant_1280/weights/best.pt` (0.911 combat mAP@0.5).

---

## 2. Video Container & Frame Rate Verification (CFR vs. VFR)
- [x] Verified `ffprobe` CLI status on environment PATH (absent per Limitation 1).
- [x] Inspected container presentation timestamps across all 494 video clips in `manifest.csv`:
  - CS:GO (both subsets): `pts_delta_min_s == pts_delta_max_s == 0.031250 s` (uniform 32.0 fps).
  - Valorant: `pts_delta_min_s == pts_delta_max_s == 0.016667 s` (uniform 60.0 fps).
- [x] Conducted deep binary atom parsing of the MP4 container `moov/trak/mdia/minf/stbl/stts` (Time-to-Sample atom) across raw video samples:
  - Confirmed `entry_count == 1` across all inspected CS:GO and Valorant MP4 containers.
  - Verified pure Constant Frame Rate (CFR) with zero variable frame rate (VFR) drift.

---

## 3. Open Calibration Issues Catalogued
- [x] **Issue 1:** Decoding competitive-label mouse bins into continuous counts (discrete indices 4–48, modal at 179/360 and 89/180).
- [x] **Issue 2:** The 16 Hz label (8-tick) vs 32 Hz video alignment offset (unknown start-tick phase shift).
- [x] **Issue 3:** Valorant cursor re-centering & boundary clipping (49.14% spike rate, 70.63% reversal rate; requires diagnostic $|d| > 0.3$ filtering).
- [x] **Issue 4:** TeaPearce 22-bin (X) and 13-bin (Y) one-hot conversion to physical angular degrees via sensitivity calibration.

---

## 4. Week 4 Architecture & Part-by-Part Plan
- [x] Enforced mandatory Part 1 task: Measure top-20% head estimate pixel error against ground-truth head centres (CS:GO test split, D3b) before any feature use.
- [x] Enforced physical angular degrees conversion: $\theta = \arctan(\Delta / f)$ using horizontal FOV and width per resolution group.
- [x] Structured 8-part execution roadmap with explicit validation gates and tests.
- [x] Catalogued decisions needed from the user prior to Part 1 and Part 2 execution.
