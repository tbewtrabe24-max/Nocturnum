# Week 5: Cheat-Clip Provenance, Domain-Mismatch Audit, and Processing Plan

> [!IMPORTANT]
> **Provisional Evaluation Notice:** All downstream models and metrics evaluated against the current cheat clips are strictly **provisional**. Severe domain mismatches (resolution, aspect ratio, framerate, and compression) exist between clean baseline clips and web-scraped cheat clips. Without same-source clean gameplay clips from the same creators and capture settings, classifiers risk learning encoding artifacts rather than true aimbot kinematics.

---

## 1. Readiness Audit (Part 0)

Before inspecting the cheat clips, all repository invariants, safety guards, and test suites were verified:

- **Git Status:** `data/cheat_clips/` is explicitly git-ignored in [.gitignore](file:///c:/AI%20Projects/Nocturnum/.gitignore) and committed ([commit 783cb38](file:///c:/AI%20Projects/Nocturnum/.git)). No raw cheat video binaries can be accidentally staged or pushed.
- **Unit Test Suite:** All **145 / 145 unit tests passed** in 5.90s, including newly added provenance validation tests in [test_week5_provenance.py](file:///c:/AI%20Projects/Nocturnum/tests/test_week5_provenance.py).
- **Model Checkpoints:** Champion detector weights are verified intact:
  - CS:GO: `data/derived/models/week3/csgo/weights/best.pt` (6.50 MB)
  - Valorant: `data/derived/models/week3/valorant_1280/weights/best.pt` (6.57 MB)
- **Standing Rules Enforced:**
  - Cheat videos in `data/cheat_clips/` are treated as **read-only originals** (never edited, re-encoded, moved, or deleted).
  - **Zero provenance invented**: fields not directly derivable from video containers remain blank for user annotation.
  - Zero model training executed.

---

## 2. Cheat Clip Inventory & Provenance (Part 1)

The provenance file was generated at [data/cheat_clips/cheat_clip_provenance.csv](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv). A comprehensive validator was created at [scripts/validate_cheat_provenance.py](file:///c:/AI%20Projects/Nocturnum/scripts/validate_cheat_provenance.py).

### Summary Counts
- **Total Cheat Clips:** 14
- **CS:GO:** 4 clips (490.07 s total, ~14,702 frames)
- **Valorant:** 10 clips (594.82 s total, ~35,671 frames)
- **Decode Failures:** 0 (all 14 decoded cleanly via OpenCV `cv2.VideoCapture`)
- **Duplicates / Near-Duplicates:** 0 (verified by MD5, frame counts, and perceptual dHash)

### Clip Inventory Table

| Clip ID | Game | Resolution | FPS | Frames | Duration | File Size | Contact Sheet |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `cheat_csgo_01` | CS:GO | 1280x720 | 60.0 | 1,782 | 29.70 s | 20.77 MB | [cheat_csgo_01.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_01.jpg) |
| `cheat_csgo_02` | CS:GO | 1280x720 | 60.0 | 2,263 | 37.72 s | 26.01 MB | [cheat_csgo_02.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_02.jpg) |
| `cheat_csgo_03` | CS:GO | 1920x1080 | 60.0 | 22,495 | 374.92 s | 227.57 MB | [cheat_csgo_03.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_03.jpg) |
| `cheat_csgo_04` | CS:GO | 1280x720 | 30.0 | 1,432 | 47.73 s | 12.90 MB | [cheat_csgo_04.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_04.jpg) |
| `cheat_valorant_01` | Valorant | 1920x1080 | 59.44 | 1,798 | 30.25 s | 17.80 MB | [cheat_valorant_01.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_01.jpg) |
| `cheat_valorant_02` | Valorant | 1920x1080 | 60.0 | 1,251 | 20.85 s | 15.27 MB | [cheat_valorant_02.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_02.jpg) |
| `cheat_valorant_03` | Valorant | 1920x1080 | 60.0 | 972 | 16.20 s | 12.07 MB | [cheat_valorant_03.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_03.jpg) |
| `cheat_valorant_04` | Valorant | 1920x1080 | 60.0 | 4,288 | 71.47 s | 41.77 MB | [cheat_valorant_04.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_04.jpg) |
| `cheat_valorant_05` | Valorant | 1920x1080 | 60.0 | 6,519 | 108.65 s | 64.95 MB | [cheat_valorant_05.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_05.jpg) |
| `cheat_valorant_06` | Valorant | 1920x1080 | 60.0 | 4,661 | 77.68 s | 54.76 MB | [cheat_valorant_06.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_06.jpg) |
| `cheat_valorant_07` | Valorant | 1920x1080 | 60.0 | 8,133 | 135.55 s | 84.99 MB | [cheat_valorant_07.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_07.jpg) |
| `cheat_valorant_08` | Valorant | 1920x1080 | 60.0 | 6,048 | 100.80 s | 64.10 MB | [cheat_valorant_08.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_08.jpg) |
| `cheat_valorant_09` | Valorant | 1920x1080 | 60.0 | 1,069 | 17.82 s | 10.68 MB | [cheat_valorant_09.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_09.jpg) |
| `cheat_valorant_10` | Valorant | 1280x720 | 60.0 | 933 | 15.55 s | 5.79 MB | [cheat_valorant_10.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_10.jpg) |

---

## 3. Human Annotation Status

Per policy, no metadata was guessed. The 12 human-only columns in [cheat_clip_provenance.csv](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) are currently empty (0/14) and ready for user review:

1. `claimed_cheat_type` (e.g. `silent_aim`, `smooth_aimbot`, `fov_aimbot`, `triggerbot`, `rage_aim`)
2. `cheat_strength` (e.g. `blatant`, `subtle`, `rage`, `legit_closet`)
3. `label_evidence` (e.g. `streamer_confession`, `snap_lock_frames`, `menu_active`, `third_party_ban`)
4. `menu_or_overlay_visible` (`True` / `False` — can be assessed via contact sheets)
5. `esp_visible` (`True` / `False` — bounding boxes, 2D radar, snaplines, chams)
6. `source_platform` (e.g. `youtube`, `reddit`, `tiktok`, `discord`)
7. `source_url` (original web link)
8. `creator_channel` (creator or uploader name)
9. `upload_date` (original upload timestamp)
10. `map_or_mode` (e.g. `ascent_unrated`, `dust2_deathmatch`, `haven_ranked`)
11. `permission_or_terms_note` (fair use research note)
12. `notes` (qualitative observations, e.g. spectator POV, montages, cuts)

Contact sheets with 6 evenly spaced frames per clip are generated under [reports/week5/contact_sheets/](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/) to enable rapid inspection.

---

## 4. Domain-Mismatch & Confounder Audit

A comprehensive side-by-side audit of video parameters was performed and archived at [reports/week5/domain_mismatch_audit.json](file:///c:/AI%20Projects/Nocturnum/reports/week5/domain_mismatch_audit.json).

### Side-by-Side Comparison: CS:GO

| Dimension | Clean Baseline (Competitive & Expert) | Scraped Cheat Clips | Confound Risk |
| :--- | :--- | :--- | :--- |
| **Clips Count** | 368 clips (355 comp + 13 expert) | 4 clips | Extreme sample size asymmetry |
| **Total Frames** | 646,971 frames (~20,218 s) | 27,972 frames (490.07 s) | Cheat data is 2.4% the volume of clean data |
| **Resolution** | **800x600** exclusively (100%) | **1280x720** (3 clips), **1920x1080** (1 clip) | **CRITICAL:** 100% separable by raw pixel dimensions |
| **Aspect Ratio** | **4:3** (1.333) | **16:9** (1.778) | **CRITICAL:** 100% separable by frame aspect ratio |
| **Framerate (FPS)** | **32.0 fps** fixed (GOTV engine demos) | **60.0 fps** (3 clips), **30.0 fps** (1 clip) | **CRITICAL:** $dt$ difference alters raw frame derivatives by $1.875\times$ |
| **Field of View** | $90.0^\circ$ horizontal FOV (native 4:3) | $106.26^\circ$ horizontal FOV (16:9 Hor+ expansion) | **HIGH:** Geometric focal length $f_x$ differs if not adjusted |
| **Player Base** | 27 distinct players across 5 competitive matches | Unknown anonymous YouTube/Reddit uploaders | Confound between cheat styles and player idiosyncrasies |

### Side-by-Side Comparison: Valorant

| Dimension | Clean Baseline (Action Combat) | Scraped Cheat Clips | Confound Risk |
| :--- | :--- | :--- | :--- |
| **Clips Count** | 126 clips | 10 clips | Moderate sample size asymmetry |
| **Total Frames** | 143,306 frames (~2,388 s) | 35,671 frames (594.82 s) | Cheat data is ~25% volume of clean data |
| **Resolution** | 1920x1080 (94 clips), 1920x1200 (32 clips) | 1920x1080 (9 clips), 1280x720 (1 clip) | Slight resolution mismatch (720p presence) |
| **Aspect Ratio** | 16:9 (74.6%) and 16:10 (25.4%) | 16:9 exclusively (100%) | Minor aspect ratio distribution shift |
| **Framerate (FPS)** | 60.0 fps fixed | 59.44 fps (1 clip), 60.0 fps (9 clips) | Minimal framerate mismatch |
| **Player Base** | **1 single player (Sunain)** across 8 sessions | Multiple anonymous YouTube cheat creators | **CRITICAL:** High risk that model learns Sunain's unique mouse behavior |
| **Overlays & HUD** | Standard game HUD, no watermarks | ESP boxes, snaplines, FOV circles, cheat menus | **CRITICAL:** Flow tracking stationary watermarks or cheat UI |

---

## 5. Fractional ROI Presets & Verification

Because optical flow must track background camera motion and target kinematics without being contaminated by stationary HUDs, minimaps, killfeeds, or weapon viewmodels, fractional ROI masks were designed for the new 16:9 aspect ratios.

```
       0.0 ------------------- X_WIDTH ------------------- 1.0
  0.0  +----------------------------------------------------+
       |  [MINIMAP / RADAR]          [ROUND TIMER / SCORE]  |
  0.20 |  ------------------------------------------------  | <-- y1
       |  |                                              |  |
       |  |              ANALYSIS ROI BOX                |  |
       |  |         (Background Flow & Aim Motion)       |  |
       |  |                                              |  |
  0.70 |  ------------------------------------------------  | <-- y2
       |  [HEALTH / AMMO]            [WEAPON VIEWMODEL]     |
  1.0  +----------------------------------------------------+
          ^                                              ^
          x1 (0.22 - 0.25)                               x2 (0.75 - 0.78)
```

### ROI Presets

1. **CS:GO 4:3 Clean Baseline:**
   - Preset: `(0.20, 0.75, 0.20, 0.80)`
   - Coverage: 33.0% of frame
   - Verification image: [clean_baseline_csgo_roi.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/clean_baseline_csgo_roi.jpg)
2. **CS:GO 16:9 Cheat Clips (720p & 1080p):**
   - Preset: `(0.20, 0.70, 0.22, 0.78)`
   - Coverage: 28.0% of frame
   - Excludes: Top timer/score (0–0.20), bottom viewmodel & ammo/health (0.70–1.0), left radar (0–0.22), right killfeed (0.78–1.0).
   - Verification images:
     - [cheat_csgo_01_roi_mask.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/cheat_csgo_01_roi_mask.jpg) (720p)
     - [cheat_csgo_02_roi_mask.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/cheat_csgo_02_roi_mask.jpg) (720p)
     - [cheat_csgo_03_roi_mask.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/cheat_csgo_03_roi_mask.jpg) (1080p)
     - [cheat_csgo_04_roi_mask.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/cheat_csgo_04_roi_mask.jpg) (720p)
3. **Valorant Clean Baseline:**
   - Preset: `(0.25, 0.75, 0.25, 0.75)`
   - Coverage: 25.0% of frame
   - Verification image: [clean_baseline_valorant_roi.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/clean_baseline_valorant_roi.jpg)
4. **Valorant 16:9 Cheat Clips (1080p & 720p):**
   - Preset: `(0.25, 0.72, 0.25, 0.75)`
   - Coverage: 23.5% of frame
   - Excludes: Top minimap & ability bar (0–0.25), bottom weapon viewmodel & recoil sway (0.72–1.0), side killfeeds & channel logos (0–0.25, 0.75–1.0).
   - Verification images:
     - [cheat_valorant_01_roi_mask.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/cheat_valorant_01_roi_mask.jpg) through [cheat_valorant_10_roi_mask.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/cheat_valorant_10_roi_mask.jpg)

All 16 visual verification masks are available under [reports/week5/roi_masks/](file:///c:/AI%20Projects/Nocturnum/reports/week5/roi_masks/).

---

## 6. Proposed Processing Plan (For Review)

When approved, the cheat clips will be processed through the exact same feature extraction and windowing pipeline established in Weeks 3 and 4:

1. **Optical Flow Extraction:**
   - Flow estimator: Farnebäck with per-domain tuned hyperparameters:
     - CS:GO: `winsize=25, levels=5, poly_n=7, poly_sigma=1.5`
     - Valorant: `scale=0.5, winsize=31, levels=5, poly_n=5, poly_sigma=1.1`
   - Flow computed on full (or half-res) frame and ROI mask applied to flow field afterwards (never cropped first).
   - Normalized displacement: all flow components normalized by frame width $W$ ($dx/W, dy/W, mag/W$).
   - Rate invariance: all kinematics scaled by native clip framerate ($dt = 1/fps$).
   - Aspect-ratio aware nominal angular speed:
     - CS:GO 4:3 ($HFOV = 90^\circ$): $f_x = 400.0$ px on 800x600.
     - CS:GO 16:9 ($HFOV \approx 106.26^\circ$): $f_x = (W / 2) / \tan(53.13^\circ)$.
     - Valorant 16:9 ($HFOV = 103.0^\circ$): $f_x = (W_{proc} / 2) / \tan(51.5^\circ)$.
2. **Quality Flags:**
   - `low_texture`: Laplacian variance on ROI $< 30.0$.
   - `scene_cut`: Mean brightness step $> 25.0$ or raw median displacement $> 0.25 \cdot W$.
   - `static_period`: Normalized velocity magnitude $< 0.0005$.
3. **YOLO Target Detection:**
   - Run champion detectors at **stride 2** across all frames, forward-filling between detections:
     - CS:GO: `best.pt` (CS:GO model) at 640 input resolution.
     - Valorant: `best.pt` (Valorant model) at 1280 input resolution.
   - Tag CS:GO target features with `teammate_ambiguity=True`.
4. **Window Assembly & Gating:**
   - Generate 2.0 s and 4.0 s sliding windows with 50% overlap.
   - Exclude windows where moving frames $< 50\%$ or where scene cut clusters indicate spectator/montage transitions.
   - Restrict model inputs strictly to the 29 canonical features in [features.py](file:///c:/AI%20Projects/Nocturnum/src/nocturnum/features.py) (24 kinematic + 5 target-relative).

---

## 7. Open Decisions & User Input Needed

Before executing feature extraction on the cheat clips, the following decisions and annotations are required:

1. **Contact Sheet Review:** The user can inspect the 14 contact sheets in [reports/week5/contact_sheets/](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/) and fill in the overlay columns (`menu_or_overlay_visible`, `esp_visible`) in [cheat_clip_provenance.csv](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv).
2. **Approval of 16:9 ROI Presets:** Confirm whether the proposed fractional presets `(0.20, 0.70, 0.22, 0.78)` for CS:GO and `(0.25, 0.72, 0.25, 0.75)` for Valorant are accepted.
3. **Same-Source Clean Clips Plan:** Confirm the collection timeline for same-source clean clips from the same creators to resolve the domain confounds.
