# Part 1 Report — Video Inventory (Updated with Decisions D1 & D2)

**Date:** 2026-10-13  
**Part:** 1 (Video inventory)  
**Status:** Completed (revised per user decisions)  
**Seed note:** Deterministic file scanning and probing; no random operations.

---

## What was done

### 1. Video Probe Module & Script
- Updated `src/nocturnum/probe.py`:
  - `probe_single_video()`: extracts width, height, resolution group (`resolution_group`, e.g. `800x600`, `1920x1080`, `1920x1200`), fps, fractional fps string, metadata frame count, decoded frame count, duration, codec fourcc, pixel format (`yuv420p`), audio presence, presentation timestamp (PTS) deltas, resolved label path (`label_path`), and label pairing method (`label_pairing_method`).
  - Sets `label_path = "unlabeled"` and `label_pairing_method = "unlabeled"` for clips without resolved labels.
- Updated `scripts/probe_videos.py`:
  - Implements the multi-method pairing union for CS:GO competitive clips per Decision D2:
    - **(a) `meta.csv` pairs:** 70 clips
    - **(b) exact stem matches:** 38 clips (after accounting for `meta.csv` precedence)
    - **(c) normalized-name matches:** 226 clips (unique matches on match prefix, round id, side, player id)
    - **Total labeled competitive clips:** **334 / 355 (94.1%)**
    - **Unlabeled competitive clips:** **21 / 355 (5.9%)** marked as `"unlabeled"` (retained as valid for clean baseline)
  - Regenerated `data/derived/manifest.csv` (494 rows).
- Updated `tests/test_part01_probe.py`: verifies presence of `resolution_group` and `label_pairing_method`, and all 36 repository tests pass.

---

## Key Numbers & Inventory Summary

| Subset | Clip count | Resolution groups | FPS | Codec | Audio | Decoded frames (min / max) | Labeled clips | PTS delta (s) |
|---|---|---|---|---|---|---|---|---|
| **csgo_expert** | 13 | `800x600`: 13 | 32.0 | FMP4 (MPEG-4 Part 2) | No (0/13) | 1,373 / 3,923 | 13 / 13 (100%) | 0.03125 (uniform via POS_MSEC) |
| **csgo_competitive** | 355 | `800x600`: 355 | 32.0 | h264 (H.264) | Yes (355/355) | 14 / 4,234 | 334 / 355 (94.1%) | 0.03125 (uniform via POS_MSEC) |
| **valorant** | 126 | `1920x1080`: 94<br>`1920x1200`: 32 | 60.0 | h264 (H.264) | Yes (126/126) | 450 / 2,670 | 126 / 126 (100%) | 0.016667 (uniform via POS_MSEC) |
| **Total** | **494** | — | — | — | — | — | **473 / 494 (95.7%)** | — |

### Breakdown of CS:GO Competitive Pairing Union
- **Method (a) `meta.csv`:** 70 clips
- **Method (b) Exact stem:** 38 clips
- **Method (c) Normalized name:** 226 clips
- **Unlabeled:** 21 clips (marked `"unlabeled"`)

---

## Verifications & Discrepancies vs DATASET FACTS

1. **Metadata vs Decoded Frame Count:**
   - `nb_frames_metadata == nb_frames_decoded` for **all 494 clips (100%)**. Zero discrepancies found.
2. **Frame Spacing / Timestamp Deltas:**
   - Frame spacing is uniform via OpenCV `CAP_PROP_POS_MSEC` across sampled frames for all 494 clips:
     - CS:GO (both expert and competitive): 0.03125 s (32.0 fps).
     - Valorant: 0.016667 s (60.0 fps).
   - *Limitation 1 note:* `ffprobe` CLI is not installed on PATH; packet-level timestamp variation remains unverified.
3. **Sample Clips from Master Prompt Verified:**
   - `csgo_expert`: clip `expert_1654766145` has exactly 1,703 frames; `expert_1654766543` has exactly 2,843 frames.
   - `csgo_competitive`: 2 clips contain exactly 2,058 frames (duration 64.3125 s).
   - `valorant`: 2 clips contain exactly 1,320 frames (duration 22.000 s).
4. **Differences from DATASET FACTS:**
   - **Valorant resolution:** Observed mixed resolutions: 94 clips are `1920×1080` (16:9) and 32 clips are `1920×1200` (16:10). Handled via Decision D1 (fractional ROI/mask presets, resolution group tracking, visual verification).
   - **Competitive CS:GO labels:** With the 3-way pairing union, 334 out of 355 clips (94.1%) are paired. Tick alignment remains unverified per Limitation 2 (deferred to Week 4).

---

## Decisions Recorded

1. **D1 (Valorant 1920x1080 vs 1920x1200):** Approved with change. Define each preset's ROI and mask boxes as fractions of the frame. Do not force-scale clips. Overlay ROI and masks on one frame from each group for visual confirmation before batch processing. Include `resolution_group` in all output files.
2. **D2 (Competitive CS:GO labels):** Approved with change. Keep all competitive clips in motion extraction (Parts 4–5). Formed pairing union of (a) meta.csv, (b) exact stem, and (c) normalized name on prefix/round. 334 clips paired; 21 clips marked `"unlabeled"` in manifest.
3. **Limitation 1 (Timestamps):** ffprobe unavailable on PATH; packet timestamp verification noted as unverified.
4. **Limitation 2 (Tick pairing):** Competitive tick alignment treated as unverified, deferred to Week 4 calibration.

---

## Reproduce Commands

```powershell
# 1. Run video probe script to generate manifest
.\venv\Scripts\python.exe scripts/probe_videos.py

# 2. Run all unit tests
.\venv\Scripts\python.exe -m pytest -q
```
