# Week 5, Part 1b & Part 2: Cheat-Clip Ingestion and Pre-Processing Audit

> [!IMPORTANT]
> **Provisional Evaluation Notice:** All downstream processing and metrics evaluated on cheat clips are strictly **provisional**. No same-source clean clips exist yet, creator attribution is pending user input, and critical domain confounds (resolution, aspect ratio, frame duplication, and compression) exist between clean and cheat populations.

> [!WARNING]
> **STOP CONDITION TRIGGERED (ROI Equivalence):** Per user directive (*"If the CS:GO clean ROI differs, report it and stop on that point; do not choose silently"*), Step 3 (feature extraction and window generation) is paused. The clean CS:GO ROI `(0.20, 0.75, 0.20, 0.80)` on 4:3 differs both numerically and geometrically from the proposed 16:9 ROI `(0.20, 0.70, 0.22, 0.78)`. A decision is required before proceeding.

---

## 1. Executive Summary & Ingestion Audit (Part 1b)

### Backup Verification
Before modifying the provenance table, a safe timestamped snapshot was generated:
- **Backup File:** [data/cheat_clips/cheat_clip_provenance.backup_20261130_201841.csv](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.backup_20261130_201841.csv)
- Existing rows and columns were preserved verbatim.

### New Clip Ingestion
Scanning `data/cheat_clips/csgo/` revealed 7 new CS:GO clips (`flush1.mp4` through `flush7.mp4`). No new clips were added to `valorant/`.
- **Total Ingested Clips:** 21 (11 CS:GO, 10 Valorant).
- **Updated Provenance Table:** [data/cheat_clips/cheat_clip_provenance.csv](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv).
- **Validation Status:** `PASS` via [scripts/validate_cheat_provenance.py](file:///c:/AI%20Projects/Nocturnum/scripts/validate_cheat_provenance.py).
- **Unit Tests:** 145 / 145 passing in [tests/test_week5_provenance.py](file:///c:/AI%20Projects/Nocturnum/tests/test_week5_provenance.py).

### Human-Only Column Annotation Status
Zero provenance was invented. All 12 human-only columns remain **0/21 (100% empty)** awaiting user annotation:
`source_platform`, `source_url`, `creator_channel`, `upload_date`, `claimed_cheat_type`, `cheat_strength`, `label_evidence`, `menu_or_overlay_visible`, `esp_visible`, `map_or_mode`, `permission_or_terms_note`, `notes`.

### Full 21-Clip Inventory Table

| Clip ID | Game | Local Filename | Resolution | FPS | Frames | Duration | Possible CS2? | Contact Sheet |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `cheat_csgo_01` | CS:GO | `plt-cl-ev-27f899cddaa8_720.mp4` | 1280x720 | 60.0 | 1,782 | 29.70 s | No | [cheat_csgo_01.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_01.jpg) |
| `cheat_csgo_02` | CS:GO | `plt-cl-ev-bfefd19a8b5a_720.mp4` | 1280x720 | 60.0 | 2,263 | 37.72 s | No | [cheat_csgo_02.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_02.jpg) |
| `cheat_csgo_03` | CS:GO | `Probably-The-Worst-SnapYT.App.mp4` | 1920x1080 | 60.0 | 22,495 | 374.92 s | No | [cheat_csgo_03.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_03.jpg) |
| `cheat_csgo_04` | CS:GO | `redvid_io_i_m_really_fed_up_...mp4` | 1280x720 | 30.0 | 1,432 | 47.73 s | **Yes (CS2)** | [cheat_csgo_04.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_04.jpg) |
| `cheat_csgo_05` | CS:GO | `flush1.mp4` | 848x478 | 60.0 | 1,279 | 21.32 s | No | [cheat_csgo_05.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_05.jpg) |
| `cheat_csgo_06` | CS:GO | `flush2.mp4` | 848x478 | 60.0 | 1,450 | 24.17 s | No | [cheat_csgo_06.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_06.jpg) |
| `cheat_csgo_07` | CS:GO | `flush3.mp4` | 848x478 | 60.0 | 915 | 15.25 s | No | [cheat_csgo_07.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_07.jpg) |
| `cheat_csgo_08` | CS:GO | `flush4.mp4` | 848x478 | 60.0 | 1,839 | 30.65 s | No | [cheat_csgo_08.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_08.jpg) |
| `cheat_csgo_09` | CS:GO | `flush5.mp4` | 848x478 | 60.0 | 1,526 | 25.43 s | No | [cheat_csgo_09.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_09.jpg) |
| `cheat_csgo_10` | CS:GO | `flush6.mp4` | 848x478 | 60.0 | 915 | 15.25 s | No | [cheat_csgo_10.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_10.jpg) |
| `cheat_csgo_11` | CS:GO | `flush7.mp4` | 848x478 | 60.0 | 1,824 | 30.40 s | No | [cheat_csgo_11.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_csgo_11.jpg) |
| `cheat_valorant_01` | Valorant | `Best-free-valorant-SnapYT.App.mp4` | 1920x1080 | 59.44 | 1,798 | 30.25 s | N/A | [cheat_valorant_01.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_01.jpg) |
| `cheat_valorant_02` | Valorant | `Free-Valorant-Undetected-SnapYT.App.mp4` | 1920x1080 | 60.0 | 1,251 | 20.85 s | N/A | [cheat_valorant_02.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_02.jpg) |
| `cheat_valorant_03` | Valorant | `POV-You-use-SnapYT.App.mp4` | 1920x1080 | 60.0 | 972 | 16.20 s | N/A | [cheat_valorant_03.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_03.jpg) |
| `cheat_valorant_04` | Valorant | `RAGE-CHEATING-in-SnapYT.App.mp4` | 1920x1080 | 60.0 | 4,288 | 71.47 s | N/A | [cheat_valorant_04.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_04.jpg) |
| `cheat_valorant_05` | Valorant | `SysInfo-Private-SnapYT.App.mp4` | 1920x1080 | 60.0 | 6,519 | 108.65 s | N/A | [cheat_valorant_05.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_05.jpg) |
| `cheat_valorant_06` | Valorant | `TERRORIZING-VALORANT-LOBBYS-SnapYT.App.mp4` | 1920x1080 | 60.0 | 4,661 | 77.68 s | N/A | [cheat_valorant_06.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_06.jpg) |
| `cheat_valorant_07` | Valorant | `Valorant-Cheat-SnapYT.App.mp4` | 1920x1080 | 60.0 | 8,133 | 135.55 s | N/A | [cheat_valorant_07.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_07.jpg) |
| `cheat_valorant_08` | Valorant | `VALORANT-Cheats-Showcase-SnapYT.App.mp4` | 1920x1080 | 60.0 | 6,048 | 100.80 s | N/A | [cheat_valorant_08.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_08.jpg) |
| `cheat_valorant_09` | Valorant | `Valorant-Cheats-SnapYT.App.mp4` | 1920x1080 | 60.0 | 1,069 | 17.82 s | N/A | [cheat_valorant_09.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_09.jpg) |
| `cheat_valorant_10` | Valorant | `Valorant-Rage-Cheat-SnapYT.App.mp4` | 1280x720 | 60.0 | 933 | 15.55 s | N/A | [cheat_valorant_10.jpg](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/cheat_valorant_10.jpg) |

### Decode and Duplicate Audit Findings
- **Decode Failures:** 0 / 21 clips.
- **Exact File Duplicates (MD5):** 0 / 21 clips.
- **Perceptual Near-Duplicates:**
  - `cheat_csgo_08` (`flush4.mp4`) and `cheat_csgo_11` (`flush7.mp4`) share identical perceptual mid-frame dHash ($d=0$), with identical scene structure and mean pixel difference of 14.0–30.8. They represent consecutive rounds from the same pro demo match.
  - `flush3.mp4` and `flush6.mp4` both have 915 frames (15.25s) but show substantial pixel differences ($>60$), confirming distinct combat engagements.

---

## 2. Pre-Processing Checks & Empirical Findings (Part 2)

All checks were executed via [scripts/run_week5_preprocessing_checks.py](file:///c:/AI%20Projects/Nocturnum/scripts/run_week5_preprocessing_checks.py) and logged to [reports/week5/preprocessing_checks_audit.json](file:///c:/AI%20Projects/Nocturnum/reports/week5/preprocessing_checks_audit.json).

### 1. Corrected Pinhole Camera Geometry & Focal Lengths
The earlier mention of $373.3$ px was erroneous and has been corrected.
- **CS:GO 16:9 Hor+ Geometry:** In Source engine, 16:9 expands horizontal FOV while preserving vertical FOV ($73.74^\circ$).
  $$\tan(HFOV / 2) = \frac{16}{9} \tan(36.87^\circ) = \frac{16}{9} \times 0.75 = \frac{4}{3}$$
  $$f_x = \frac{W / 2}{\tan(HFOV / 2)} = \frac{W / 2}{4/3} = 0.375 \times W$$
  - At $W = 1280$: $f_x = f_y = \mathbf{480.0}$ **px** (unverified assumed Hor+).
  - At $W = 1920$: $f_x = f_y = \mathbf{720.0}$ **px** (unverified assumed Hor+).
  - At $W = 848$ (`flush1`..`flush7`): $f_x = f_y = \mathbf{318.0}$ **px** (unverified assumed Hor+).
- **Valorant 16:9 Native Geometry:** Native $HFOV = 103.0^\circ$ ($\tan(51.5^\circ) = 1.25717$).
  At half-res processing ($\text{scale}=0.5$):
  - At $W = 1920 \to W_{proc} = 960$: $f_x = f_y = \mathbf{381.81}$ **px**.
  - At $W = 1280 \to W_{proc} = 640$: $f_x = f_y = \mathbf{254.54}$ **px**.

### 2. MP4 Container Timestamps & Telecine / Frame Duplication
Bit-level inspection of MP4 `mdhd` and `stts` atoms revealed:
1. **Container Constant Frame Rate (CFR):** All 21 cheat files have CFR container encoding ($1$ `stts` entry).
   - `cheat_valorant_01` (`Best-free-valorant`): container timescale is $29,719$ with sample delta $500$, yielding exactly $\mathbf{59.438}$ **fps** CFR.
2. **Hidden 30 fps in 60 fps Encoding (Telecine Pattern):**
   Sequential frame differentiation uncovered that five CS:GO cheat clips are **30 fps content encoded into 60 fps containers** with duplicated frames:
   - `cheat_csgo_05` (`flush1.mp4`): **49.12%** duplicate frames (alternating identical pairs).
   - `cheat_csgo_06` (`flush2.mp4`): **62.41%** duplicate frames.
   - `cheat_csgo_08` (`flush4.mp4`): **61.90%** duplicate frames.
   - `cheat_csgo_10` (`flush6.mp4`): **70.18%** duplicate frames.
   - `cheat_csgo_11` (`flush7.mp4`): **62.41%** duplicate frames.
   *Impact:* In these clips, every other frame has zero motion ($dx=0, dy=0$), artificially doubling jerk and halving effective velocity unless handled.

### 3. Optical Flow Noise Floor on Static Frames
Farnebäck optical flow magnitude on stationary frames was evaluated across all clips:
- **Clean CS:GO Baseline:** Median noise magnitude $= 0.000000$ ($100\%$ below $V_{FLOOR\_NORM}$).
- **Clean Valorant Baseline:** Median noise magnitude $= 0.000374$ ($65.0\%$ below $V_{FLOOR\_NORM}$).
- **Cheat CS:GO Aggregate:** Median noise magnitude $= \mathbf{0.000001}$ ($99.2\%$ below $V_{FLOOR\_NORM}$).
- **Cheat Valorant Aggregate:** Median noise magnitude $= \mathbf{0.000016}$ ($97.8\%$ below $V_{FLOOR\_NORM}$).
- *Conclusion:* Physical camera sensor noise on static frames in cheat clips is well below our established threshold $V_{FLOOR\_NORM} = 0.0005$, confirming that the noise gate is robust across all cheat clips.

### 4. ROI Equivalence Audit & STOP CONDITION
A comparison between clean baseline ROI fractions and proposed cheat ROI fractions was conducted:

| Domain | Clean Baseline ROI | Proposed Cheat ROI | Equal? | Coverage Clean | Coverage Cheat |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **CS:GO** | `(0.20, 0.75, 0.20, 0.80)` on 4:3 | `(0.20, 0.70, 0.22, 0.78)` on 16:9 | **NO (DIFFER)** | 33.0% | 28.0% |
| **Valorant** | `(0.25, 0.75, 0.25, 0.75)` on 16:9/16:10 | `(0.25, 0.72, 0.25, 0.75)` on 16:9 | **NO (DIFFER)** | 25.0% | 23.5% |

#### Why the CS:GO Clean and Proposed Cheat ROIs Differ:
1. **Aspect Ratio Shift (4:3 vs 16:9):** Clean CS:GO is 800x600 (4:3), where the radar, timer, and HUD are closely clustered. Cheat CS:GO is 16:9 (720p, 1080p, 478p).
2. **Viewmodel Recoil Clearance ($y_2 = 0.70$ vs $0.75$):** In 16:9 CS:GO, weapon viewmodels (especially rifles and AWPs during recoil sway) extend higher into the lower third of the screen. Setting $y_2 = 0.70$ prevents weapon motion from leaking into background camera flow.
3. **Radar Clearance ($x_1 = 0.22$ vs $0.20$):** In 16:9 CS:GO, the radar circle extends to $22\%$ of screen width ($281$ px on 720p). Using the clean $0.20$ fraction would allow radar edges to bleed into the optical flow field.
4. **Killfeed Clearance ($x_2 = 0.78$ vs $0.80$):** In 16:9, weapon kill icons extend to $x \approx 0.78 \cdot W$.
5. **Hard Stop Invocation:** Because the clean CS:GO ROI differs, Step 3 is paused per prompt instruction.

### 5. CS2 vs CS:GO Visual Identification
Visual inspection of contact sheets identified:
- `cheat_csgo_04` (`redvid_io...`): **`possible_cs2 = True`**. This Reddit clip from late 2023 displays Counter-Strike 2 sub-tick card-style scoreboards, Source 2 volumetric smoke particles, and modern lighting.
- All other 10 CS:GO clips (`cheat_csgo_01`, `02`, `03`, and `05`..`11`): **`possible_cs2 = False`** (confirmed classic CS:GO).
- *Policy:* `cheat_csgo_04` is kept out of the CS:GO group in summary tables pending user decision.

### 6. Overlays, ESP, and Menus
Inspection of contact sheets revealed:
- **Valorant ESP / Snaplines:** 6 clips (`cheat_valorant_04`, `05`, `06`, `08`, `10`) show prominent 2D/3D ESP boxes, health bars, and snaplines drawn over enemies.
- **Cheat Menus:** 4 Valorant clips (`cheat_valorant_01`, `02`, `05`, `08`) and 1 CS:GO clip (`cheat_csgo_03`) display active ImGui cheat setup windows.
- *Policy:* For any clip where `esp_visible = True` or `menu_or_overlay_visible = True` is marked by the user, **only kinematic flow features will be produced; target-relative features will be excluded** to prevent detector bounding boxes from snapping to ESP drawn lines.

### 7. Window Imbalance & Proposed Window Cap
Duration asymmetry is severe: `cheat_csgo_03` is $374.92$ s long ($22,495$ frames), while all other CS:GO clips average $\sim 28$ s.

#### Windows Before and After Cap (2.0s Windows, 50% Overlap)

| Domain | Total Windows (Uncapped) | Dominant Clip | Uncapped Share | Total Windows (Cap = 35) | Capped Share |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **CS:GO (Excl. CS2)** | 590 | `cheat_csgo_03` (373 win) | **63.2%** | 240 | **14.6%** |
| **CS:GO (All 11)** | 636 | `cheat_csgo_03` (373 win) | **58.7%** | 275 | **12.7%** |
| **Valorant (All 10)** | 581 | `cheat_valorant_07` (134 win) | **23.1%** | 295 | **11.9%** |

- **Recommended Policy:** A per-clip cap of **35 windows** ($\sim 36$ seconds of active combat) prevents any individual montage from dominating the training distribution, balancing the dataset while preserving diversity.

---

## 3. Decisions Needed from User Before Step 3

To proceed with provisional feature extraction (Step 3), the following decisions are requested:

1. **CS:GO ROI Selection:**
   - **Option A (Recommended):** Use proposed 16:9 fractional preset `(0.20, 0.70, 0.22, 0.78)` to cleanly avoid radar, viewmodel, and killfeed on 16:9 clips.
   - **Option B:** Strictly enforce clean 4:3 fractions `(0.20, 0.75, 0.20, 0.80)` despite minor viewmodel/radar bleed.
2. **`cheat_csgo_04` Classification:**
   - Confirm whether to exclude `cheat_csgo_04` as CS2, or retain it as an exploratory out-of-domain sample.
3. **Window Cap Approval:**
   - Approve the proposed **35-window cap** per clip.
4. **User Annotations in Provenance CSV:**
   - Please review the contact sheets in [reports/week5/contact_sheets/](file:///c:/AI%20Projects/Nocturnum/reports/week5/contact_sheets/) and fill in `menu_or_overlay_visible` and `esp_visible` in [cheat_clip_provenance.csv](file:///c:/AI%20Projects/Nocturnum/data/cheat_clips/cheat_clip_provenance.csv) for any clips requiring target-relative feature exclusion.
