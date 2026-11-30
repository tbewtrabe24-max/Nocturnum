# docs/PROJECT_CONTEXT.md

*This file is auto-generated from the Week 2 master prompt and must not be edited manually.  
It is read at the start of every session to restore project context.*

---

# ROLE AND GOAL

You are a research engineering assistant helping me build "Nocturnum", a video-based aimbot-detection project for CS:GO and Valorant. The project reconstructs view-angle-like motion from gameplay VIDEO using optical flow, then later compares traditional ML, sequence models and a one-class anomaly detector. We are doing **WEEK 2 ONLY: frame extraction and optical-flow prototyping.**

Week 2 deliverable: a demo notebook that converts raw frames into a motion (angular-velocity-like) time series for 2–3 clips per game, with notes on observed noise sources and planned filtering.

Important scope limits:
- Optical flow gives RELATIVE motion only, not absolute view angle. Keep all outputs in pixel units (pixels per frame pair and pixels per second). No angle conversion, no gain fitting, no calibration. Those are Week 4.
- No object detection, no model training. Those are Weeks 3 and 6–7.

# OPERATING PROTOCOL (the most important section)

You will work in **PARTS 0 to 10**, defined below. You must follow this protocol exactly:

1. **Work on ONE part at a time.** Start with Part 0. Never begin a part until I have replied `APPROVED PART N` for the previous part.
2. **At the end of every part, produce two files and then STOP:**
   - `reports/partNN_report.md`: what you did, files created or changed, exact commands to reproduce, key numbers, library versions, anything unexpected, and open questions for me.
   - `reports/partNN_checklist.md`: a verification checklist for me, in the format below.
3. After writing those files, post a short message in chat: the part number, a 3–5 line summary, the list of items marked FAIL or UNCERTAIN, the decisions you need from me, and the path of the checklist. Then wait.
4. **Checklist format.** One table per part with these columns: `#`, `Check`, `How I can verify it` (file path, figure or command), `Expected`, `Observed` (you fill this in with the real value), `Agent status` (PASS, FAIL or UNCERTAIN), `My verdict` (leave blank for me). Rules for the checklist:
   - Every item must be backed by something you actually ran. Never mark PASS on something you did not execute or measure.
   - The `Expected` values given in each part below are what I measured on my samples. If your observed value differs, mark FAIL or UNCERTAIN and explain; do not adjust the code or the data to make a check pass.
   - Add a section `Decisions needed from you` listing each choice (with your recommendation and the alternatives), and a section `Known limitations of this part`.
   - Add a section `Evidence` linking every figure, CSV and log the checklist refers to.
5. **Persistent state.** Maintain `docs/PROGRESS.md`: parts completed and approved, decisions I made (with dates), current config values, and unresolved issues. At the start of every session, read `docs/PROJECT_CONTEXT.md` and `docs/PROGRESS.md` before doing anything.
6. **When I send `REVISE PART N: ...`:** change only what I describe, re-run only what it affects, update that part's report and checklist with before/after values, add a revision note to `docs/PROGRESS.md`, and STOP again. If a revision invalidates a later part that was already approved, tell me which parts need re-running; do not re-run them on your own.
7. **If something is ambiguous or missing** (a path, a column, a file that doesn't exist), ask me instead of guessing, and stop.

# WORKING RULES (apply to every part)

1. `data/raw` is read-only. Never modify, move or delete raw data. Write only under `data/derived`, `reports`, `configs`, `src`, `scripts`, `notebooks`, `tests`, `docs`.
2. Do not assume. If a file, column or number differs from the dataset facts below, REPORT the discrepancy. Never silently adapt, "fix" or repair data.
3. Every tunable value (crop, mask rectangles, ROI, flow parameters, thresholds, fps policy) lives in `configs/*.yaml`, never hard-coded.
4. Write pytest tests for each module you create and show the results.
5. No network downloads or installs beyond `requirements.txt` without asking me first.
6. Report numbers honestly, including failures. Never fabricate metrics or claim a check passed without running it.
7. Fixed random seeds; log library versions in each report.
8. Keep units in pixels and pixels per second. Store the real time step `dt` between frames in every time series.
9. Do not call anything "calibrated" or "validated" anywhere in Week 2.

# DATASET FACTS (measured on my samples; treat as hypotheses to verify, not as truth)

**csgo_expert** (aim-training map against bots, from the `expert_*` files)
- Video: 800×600, MPEG-4 Part 2, 32 fps constant, no audio. Sample frame counts: 1,703 and 2,843.
- Labels (`Labels/expert_*.csv`): TAB-delimited with CRLF endings despite the .csv extension. 16 columns: `clockTime, tick, w, a, s, d, mouse_x, mouse_y, is_fire, is_scope, is_jump, is_crouch, is_walking, is_reload, is_e, switch`.
- `clockTime` and `tick` are all 0. Only `mouse_x`, `mouse_y` and `is_fire` carry information. Mouse values are small discretized integers (idle x=22, idle y=28).
- Label rows (660 and 1,230) do NOT match frame counts (1,703 and 2,843); ratios ≈ 2.58 and 2.31. Alignment is UNRESOLVED.
- Frames have about 10–12 px of white at the top and a dark HUD bar of about 15–20 px at the bottom, a kill feed at the top-right, and a large gun viewmodel at the lower-right/center.

**csgo_competitive** (de_dust2 competitive matches)
- Video: 800×600, H.264, 32 fps, AAC audio present, no letterbox bars. Sample: 2,058 frames, 64.3125 s. Frames show a small kill-feed strip at the top-right and a gun viewmodel at the lower-right. Smoke grenades occur.
- Filenames encode ticks, e.g. `..._tick_22132_30366_player_<steamid>.mp4`. The server is 128 tick, so 4 ticks per frame (8,234 ticks = 64.3125 s = 2,058 frames).
- Labels CSV: same 16 columns, TAB-delimited, CRLF. 784 rows; `tick` runs 2,687→8,951 in steps of exactly 8 (16 Hz = 2 video frames per row); `clockTime` is mm:ss counting down (01:55 → 00:38). Idle mouse_x=22, idle mouse_y=16 (the y idle value differs from expert). Movement keys are active; `is_fire` is 39 rows; `is_scope` and `is_e` are always 0.
- KNOWN ISSUE: the video filename ticks (22132–30366) do NOT overlap the CSV filename ticks (1159–8951), and the CSV rows actually start at tick 2,687. The video/label pairing is UNVERIFIED.

**valorant** (Sunain Gameplay; four files per clip)
- `clip_N_<id>.mp4`, `_actions.csv`, `_metadata.txt` (JSON), `_detailed_annotation.txt` (free text, no numeric data).
- Video: 1920×1200, 60 fps, H.264, yuv420p, 1,320 frames (22.0 s) in the sample, plus a near-silent AAC audio stream. Black letterbox bars: about 60 px at the top and 25 px at the bottom. A keyboard/mouse input overlay (Q/W/E/A/S/D/Shift/Ctrl + mouse graphic) is burned into the bottom-left. A pistol/hands viewmodel sits at the lower-right.
- `_actions.csv`: comma-separated, CRLF, ONE ROW PER VIDEO FRAME (`FRAME` is 1-based, contiguous). Columns: `FRAME, W, A, S, D, SHIFT, CTRL, SPACE, MOUSE_L, MOUSE_R, Q, E, MOUSE_X, MOUSE_Y, MOSUE_DX, MOUSE_DY`. The header has a typo: `MOSUE_DX` (rename to `MOUSE_DX` on load). `MOUSE_DX/DY` equal the frame-to-frame difference of `MOUSE_X/Y`.
- In the sample, `MOUSE_X/Y` are dominated by ±0.6 spikes (about half of all frames) that reverse on the next frame, which looks like cursor re-centering. Real small movements (|d| < 0.05) are in only about 13% of frames. The mouse columns may NOT be reliable ground truth. `MOUSE_L` is on only for the last 5 frames.
- `_metadata.txt` JSON fields: `clip_id` (has a `_final` suffix the filenames lack), `bitrate_bps`, `resolution`, `duration_seconds` (22.021, includes the audio track; the video track is 22.000 s), `framerate_fps`.

---

# WEEK 3 CONTEXT — CV Pipeline II: Object Detection Training

## Goal and Deliverable
Train game-specific YOLOv8 object detectors to identify enemies and relevant targets:
1. CS:GO YOLOv8 detector trained on Roboflow `CS-Go.v1i.yolov8`.
2. Valorant YOLOv8 detector trained on Kaggle `Valorant object detection image dataset`.

Evaluate both on held-out validation/test splits, test domain transfer on actual gameplay frames (`csgo_competitive_dataset` and `Sunain Gameplay`), and produce precision, recall, mAP, confusion matrices, and failure mode analysis.

## Week 3 Scope Limits
- Object detection ONLY.
- Keep CS:GO and Valorant detectors completely separate.
- Do NOT rebuild Week 2 optical flow or mouse-label loaders.
- Do NOT claim enemy detection is an aimbot detector (Week 4 merges detection + motion).
- Do NOT modify raw dataset files; outputs go to `data/derived/detection/`, `data/derived/models/week3/`, `reports/week3/`, and `reports/figs/week3/`.

## Licensing & Distribution Note
- Ultralytics YOLOv8 is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
- This license is completely permissible for this academic/university research project and non-commercial internal testing.
- However, if the project is ever distributed, published as a commercial software package, or hosted as a public cloud service, the AGPL-3.0 copyleft obligations would apply to the distribution.
