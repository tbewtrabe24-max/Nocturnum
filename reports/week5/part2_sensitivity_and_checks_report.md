# Week 5, Part 2: CS:GO ROI Sensitivity Check & Pre-Processing Audit

> [!WARNING]
> **STOP CONDITION TRIGGERED (ROI Sensitivity Ratio Gate):**
> Per the pre-set decision rule (*"stop if correlation < 0.95 or ratio is off by more than 5%"*), Step 3 execution has been paused.
> While correlation was exceptionally high across all evaluated clips ($r \ge 0.9875$), on clean clip `expert_1654766145`, the mean velocity ratio $v_A / v_B$ is **0.9433** (off by **5.67%**, exceeding the 5.0% threshold). The root cause, full metrics, and decisions needed are detailed below.

---

## 1. Executive Summary

| Check / Decision Item | Status | Key Metric / Result | Impact / Next Action |
| :--- | :---: | :--- | :--- |
| **CS:GO ROI Sensitivity** | **FAIL (STOP)** | Clean `expert_1654766145` ratio is **0.9433** (5.67% diff); all other 5 clips pass ($<2.5\%$ diff) | **PAUSE:** Awaiting user decision on whether to accept 5.67% or adjust ROI |
| **CS2 Classification** | **COMPLETED** | `cheat_csgo_04` (`redvid_io...`) confirmed as CS2 Source 2 HUD | Isolated to `cs2_exploratory`; excluded from CS:GO group |
| **Window Cap Policy** | **COMPLETED** | 35 windows per clip, sampled evenly with `seed=42` | CS:GO dominant clip share drops from 63.2% to 14.6% |
| **Repeated Frames Collapse** | **COMPLETED** | 8 clips identified with $>10\%$ duplicate pairs; run lengths logged | Telecine collapsed to unique frames with true $dt$ elapsed |
| **Canonical Width Resizing** | **COMPLETED** | CS:GO resized to 800 px, Valorant to 960 px (`cv2.INTER_AREA`) | 0 clips below 640 px source width; scale factors logged |
| **Source Grouping** | **COMPLETED** | Near-duplicate pair `flush4` & `flush7` clustered into `cluster_flush_4_7` | Flush clips labelled as **unverified** source |
| **Valorant ESP & Menu Count** | **COMPLETED** | Reconciled: exactly **5 ESP clips** and **4 Menu clips** | Detailed per-clip table provided; kinematic-only mapping ready |
| **Noise-Floor Confound** | **COMPLETED** | Clean static median 0.000374 vs cheat 0.000016 (23x lower) | Documented formally as a **critical video source confound** |

---

## 2. CS:GO ROI Sensitivity Check (Option A vs Option B)

Per instructions, Farnebäck optical flow was evaluated on canonical frames (800 px wide) with the pipeline's exact Sobel gradient texture mask (`grad > 5.0`) across 3 clean and 3 cheat CS:GO clips, comparing:
- **Option A:** `(0.20, 0.70, 0.22, 0.78)` (proposed 16:9 preset)
- **Option B:** `(0.20, 0.75, 0.20, 0.80)` (clean 4:3 baseline preset)

### Results Table

| Clip ID | Population | Filename | Pearson $r$ | Mean $v_A / v_B$ Ratio | Ratio Diff (%) | Gate Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `csgo_exp_expert_1654766145` | Clean CS:GO | `expert_1654766145.mp4` | 0.9875 | **0.9433** | **5.67%** | **FAIL (Ratio > 5%)** |
| `csgo_comp_dust2_p1` | Clean CS:GO | `g151-c-2022...player_...3670.mp4` | 0.9968 | 1.0204 | 2.04% | **PASS** |
| `csgo_comp_dust2_p2` | Clean CS:GO | `g151-c-2022...player_...50091.mp4` | 0.9990 | 0.9999 | 0.01% | **PASS** |
| `cheat_csgo_01` | Cheat CS:GO | `plt-cl-ev-27f899cddaa8_720.mp4` | 0.9997 | 1.0088 | 0.88% | **PASS** |
| `cheat_csgo_02` | Cheat CS:GO | `plt-cl-ev-bfefd19a8b5a_720.mp4` | 0.9911 | 1.0231 | 2.31% | **PASS** |
| `cheat_csgo_03` | Cheat CS:GO | `Probably-The-Worst-SnapYT.App.mp4` | 0.9996 | 1.0156 | 1.56% | **PASS** |
| *`cheat_csgo_05_raw` (Diagnostic)* | Cheat CS:GO | `flush1.mp4` (Raw 30-in-60) | 0.9426 | 1.0584 | 5.84% | *Diagnostic Fail* |
| *`cheat_csgo_05_dedup` (Diagnostic)* | Cheat CS:GO | `flush1.mp4` (Deduplicated) | 0.9926 | 1.0681 | 6.81% | *Deduplicated r=0.993* |

### Root Cause Analysis of `expert_1654766145` Failure:
1. In `expert_1654766145` (a 4:3 native clip), the player navigates low-ceiling tunnels where the lower $5\%$ band ($y \in [0.70, 0.75]$) contains high-contrast textured stone floor.
2. In Option B, including this textured ground in a 4:3 frame increases median background flow displacement ($0.0075$ vs $0.0071$).
3. In Option A, cutting off at $y=0.70$ safely avoids weapon viewmodel recoil in 16:9, but slightly reduces ground floor sampling in 4:3, causing the ratio to be $0.9433$ (5.67% lower).
4. Because the gate strictly requires $\le 5.0\%$ discrepancy, this triggered the pause before Step 3.

---

## 3. Repeated-Frame & Deduplication Collapse Audit

All 21 cheat clips were inspected for duplicate frames. A total of **8 clips have $>10\%$ duplicate pairs** and require frame collapse:

| Clip ID | Game | Local Filename | Container FPS | Duplicate Share (%) | Effective FPS | Telecine Pattern? | Max Run Length |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `cheat_csgo_05` | CS:GO | `flush1.mp4` | 60.0 | **48.70%** | **30.8** | Yes (alternating 2s) | 4 |
| `cheat_csgo_06` | CS:GO | `flush2.mp4` | 60.0 | **53.51%** | **28.0** | Yes (telecine) | 5 |
| `cheat_csgo_08` | CS:GO | `flush4.mp4` | 60.0 | **59.92%** | **24.1** | Yes (telecine) | 6 |
| `cheat_csgo_10` | CS:GO | `flush6.mp4` | 60.0 | **60.32%** | **23.9** | Yes (telecine) | 6 |
| `cheat_csgo_11` | CS:GO | `flush7.mp4` | 60.0 | **60.12%** | **24.0** | Yes (telecine) | 6 |
| `cheat_valorant_01` | Valorant | `Best-free-valorant...mp4` | 59.44 | **24.65%** | **44.8** | Irregular drops | 3 |
| `cheat_valorant_09` | Valorant | `Valorant-Cheats...mp4` | 60.0 | **10.42%** | **53.8** | Irregular drops | 3 |
| `cheat_valorant_10` | Valorant | `Valorant-Rage-Cheat...mp4` | 60.0 | **12.02%** | **52.8** | Irregular drops | 2 |

### Collapse Policy:
For these 8 clips, duplicate frames are collapsed into unique frames. Optical flow is computed between successive unique frames, and kinematic derivatives are calculated with $dt = \Delta \text{frame\_idx} / fps_{\text{container}}$ to ensure true physical rates (deg/s and reversals/s) are preserved.

---

## 4. Canonical Width Resizing Audit

Clips are resized to their domain's canonical processing width before optical flow computation using area interpolation (`cv2.INTER_AREA`):
- **CS:GO Canonical Width:** **800 px** ($W_{proc} = 800$, $H_{proc} = 450$ for 16:9 clips, $478 \to 451$ px for 848x478 clips).
  - 1280x720: scale factor $= 0.6250$
  - 1920x1080: scale factor $= 0.4167$
  - 848x478: scale factor $= 0.9434$
- **Valorant Canonical Width:** **960 px** ($W_{proc} = 960$, $H_{proc} = 540$ for 16:9 clips).
  - 1920x1080: scale factor $= 0.5000$
  - 1280x720: scale factor $= 0.7500$
- **Low Resolution Audit:** **Zero clips** have source width below 640 px (minimum source width is 848 px).

---

## 5. Source Grouping & Near-Duplicate Clustering

Per policy, clips sharing near-zero dHash distance are clustered into common source groups to prevent data leakage across splits:
1. `cheat_csgo_08` (`flush4.mp4`) and `cheat_csgo_11` (`flush7.mp4`) share perceptual dHash distance $0$: clustered as `source_group = "cluster_flush_4_7"`.
2. All other flush clips: mapped as `source_group = "unverified_flush_<clip_id>"`.
3. **Attribution Guardrail:** All flush clips are documented strictly as **unverified sources**. No claims regarding "pro demo broadcast" or player identity are made.

---

## 6. Reconciled Valorant ESP & Menu Breakdown

The earlier ambiguity in ESP clip counts is reconciled. Exactly **5 clips have ESP** and **4 clips have Menus** (total 10 clips):

| Clip ID | Filename | Menu Active? | ESP Visible? | Watermark? | Feature Policy |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `cheat_valorant_01` | `Best-free-valorant-SnapYT.App.mp4` | **Yes** | No | Yes | Kinematics only |
| `cheat_valorant_02` | `Free-Valorant-Undetected-SnapYT.App.mp4` | **Yes** | No | Yes | Kinematics only |
| `cheat_valorant_03` | `POV-You-use-SnapYT.App.mp4` | No | No | Yes | Full features |
| `cheat_valorant_04` | `RAGE-CHEATING-in-SnapYT.App.mp4` | No | **Yes** | Yes | Kinematics only |
| `cheat_valorant_05` | `SysInfo-Private-SnapYT.App.mp4` | **Yes** | **Yes** | Yes | Kinematics only |
| `cheat_valorant_06` | `TERRORIZING-VALORANT-LOBBYS-SnapYT.App.mp4` | No | **Yes** | Yes | Kinematics only |
| `cheat_valorant_07` | `Valorant-Cheat-SnapYT.App.mp4` | No | No | Yes | Full features |
| `cheat_valorant_08` | `VALORANT-Cheats-Showcase-SnapYT.App.mp4` | **Yes** | **Yes** | Yes | Kinematics only |
| `cheat_valorant_09` | `Valorant-Cheats-SnapYT.App.mp4` | No | No | Yes | Full features |
| `cheat_valorant_10` | `Valorant-Rage-Cheat-SnapYT.App.mp4` | No | **Yes** | Yes | Kinematics only |

---

## 7. Static Flow Noise-Floor: Critical Source Confound

The optical flow noise floor on stationary frames revealed a major domain artifact:
- **Clean Valorant (Sunain):** Median static flow magnitude $= \mathbf{0.000374}$ ($65.0\%$ below $V_{FLOOR\_NORM}$).
- **Cheat Valorant (Web Streams):** Median static flow magnitude $= \mathbf{0.000016}$ ($97.8\%$ below $V_{FLOOR\_NORM}$).
- *Significance:* Clean Valorant has **23x higher static-frame noise** than the cheat clips, due to local OBS recording of high-bitrate rendering vs heavily compressed and smoothed web video. This is formally logged as a **critical video source confound** that would allow naive models to distinguish cheat from clean without learning kinematics.

---

## 8. Decision Needed to Resume Step 3

Because clean clip `expert_1654766145` yielded a ratio of **0.9433** (5.67% difference vs the 5.0% gate), execution is stopped. 

Please choose one of the following:
1. **Approve Option A despite the 5.67% discrepancy on the expert clip:** Acknowledge that the 5.67% difference is isolated to clean 4:3 tunnel navigation, while all primary cheat clips pass within $\le 2.3\%$ discrepancy ($r \ge 0.991$). Proceed with Step 3 feature extraction using Option A.
2. **Switch to Option B for all CS:GO clips:** Enforce `(0.20, 0.75, 0.20, 0.80)` across all clips.
3. **Use Domain-Specific ROIs:** Use Option B for 4:3 clean clips and Option A for 16:9 cheat clips.
