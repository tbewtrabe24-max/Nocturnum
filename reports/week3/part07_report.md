# Week 3 Part 7 Report — Real Gameplay Inference & Labelling Set Preparation

**Date:** 2026-11-12  
**Part:** Week 3 Part 7 (Unlabelled Gameplay Inference on `csgo_competitive_dataset` & `Sunain Gameplay` + Decisions D2 & D3 Labelling Exports)  
**Status:** Completed — Ready for Review  

---

## 1. Executive Summary

Part 7 executed domain-transfer inference on real, unlabelled gameplay videos from **`csgo_competitive_dataset`** and **`Valorant_data` (`Sunain Gameplay`)** using the finalized Week 3 detectors (`csgo/weights/best.pt` at `imgsz=640`, `valorant_1280/weights/best.pt` at `imgsz=1280`, both at `conf=0.25, iou=0.45`). In parallel, we exported the two unlabelled, deduplicated Roboflow-ready frame sets requested under Decisions **D2** and **D3**.

**Core Highlights:**
- **CS:GO Gameplay Inference (`30` frames across `10` clips):** `39` detections (`21 Target`, `18 Head`) across `24 csgo_competitive` frames (`8` clips) and `6 csgo_expert` frames (`2` Aim Botz clips).
- **Valorant Gameplay Inference (`32` frames total):**
  - *24 Uniform Frames (`4 x 1080p` + `4 x 1200p` clips):* `4 teammate` detections (`0` HUD/overlay false positives).
  - *8 `MOUSE_L` Active Combat Frames (`4 x 1080p` + `4 x 1200p` clips):* `14` detections (`6 enemy`, `6 enemyhead`, `1 crosshair`, `1 teammate`), confirming strong generalization to unseen maps (`Breeze`, `Lotus`, `Sunset`), yellow/red enemy outlines, and `1920x1200` letterboxed aspect ratios.
- **D2 Export (CS:GO Competitive Labelling Set):** `80` unlabelled PNG frames across `80` distinct clips (`seed=42`, `dHash > 2`, max 1 frame/clip) + labelling guide saved under `data/derived/detection/labelling/csgo_competitive_set/`.
- **D3 Export (Valorant Independent Held-Out Test Set):** `50` unlabelled PNG frames across `50` distinct Sunain clips (`25 x 1080p`, `25 x 1200p`, `seed=42`, `dHash > 2`) + labelling guide saved under `data/derived/detection/labelling/valorant_sunain_test_set/`.

---

## 2. Gameplay Inference Summary & Failure Case Analysis

### 2.1 CS:GO (`csgo/weights/best.pt`, `imgsz=640`)

| Subset | Clips | Frames | `Target` Detections | `Head` Detections | Key Visual Observations |
|---|---|---|---|---|---|
| `csgo_competitive` (`800x600`) | 8 | 24 | 13 | 10 | 0 weapon/HUD FPs; teammates detected as `Target` (`csgo_15`); 1 `ERROR`-wall sleeve FP (`Head 0.37`, `csgo_10`) |
| `csgo_expert` (`800x600`, Aim Botz) | 2 | 6 | 8 | 8 | Crisp close/mid bot + head detections (`csgo_27`, even behind AK-47); distant bots against grey wall/smoke missed |
| **Total** | **10** | **30** | **21** | **18** | Detection CSV: [`csgo_gameplay_detections.csv`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/gameplay_inference/csgo/csgo_gameplay_detections.csv) |

**Observed CS:GO Failure Cases:**
1. **Competitive Teammates Detected as `Target` ([`csgo_15`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/gameplay_inference/csgo/csgo_15_csgo_competitive_800x600_f768.jpg)):** Friendly T players running through Long A/Doors trigger `Target` (`0.78`, `0.81`, `0.56`) and double `Head` boxes because Roboflow deathmatch training data lacks a `teammate` class.
2. **Clipped `ERROR`-Wall Demo Artifact ([`csgo_10`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/gameplay_inference/csgo/csgo_10_csgo_competitive_800x600_f241.jpg)):** When demo playback clips into a red `ERROR` map brush, a floating white sleeve/model fragment above the player's left glove triggered an isolated `Head 0.37` false positive without any `Target` box.
3. **Low-Contrast Distant Aim Botz ([`csgo_27`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/gameplay_inference/csgo/csgo_27_csgo_expert_800x600_f2132.jpg)):** Close bots (`0.75`, `0.49`, `0.48`) are cleanly localized, while 5–6 distant bots blended into the grey Aim Botz background and smoke were missed.

### 2.2 Valorant Sunain Gameplay (`valorant_1280/weights/best.pt`, `imgsz=1280`)

| Pass | Clips | Frames | `enemy` | `enemyhead` | `teammate` | `crosshair` | Key Visual Observations |
|---|---|---|---|---|---|---|---|
| Uniform (`0.25/0.50/0.75`) | 8 (4x1080p, 4x1200p) | 24 | 0 | 0 | 4 | 0 | 0 FPs on `QWEASD` key/mouse HUD overlay, minimaps, weapons, or wall X-ray outlines (`valorant_11`, `valorant_17`) |
| `MOUSE_L == 1` Combat | 8 (4x1080p, 4x1200p) | 8 | 6 | 6 | 1 | 1 | Detected yellow & red highlighted enemies + heads (`val_combat_01`, `val_combat_08`); missed peeking enemy behind muzzle flash (`val_combat_05`) |

**Observed Valorant Domain-Transfer Successes & Failure Cases:**
1. **Unseen Maps, Yellow Outlines & `1920x1200` Generalisation ([`val_combat_01`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/gameplay_inference/valorant_combat/val_combat_01_1920x1080_f767.jpg), [`val_combat_08`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/gameplay_inference/valorant_combat/val_combat_08_1920x1200_f569.jpg)):** Despite training on a single Kaggle recording, the `1280` detector cleanly detected enemies and heads on unseen maps (`Breeze`, `Sunset`, `Lotus`), handled yellow enemy highlights (`val_combat_01`: `enemy 0.93`, `enemyhead 0.42`) as well as red (`val_combat_08`), and ignored Sunain's prominent `QWEASD`/mouse HUD overlay and behind-wall teammate X-ray silhouettes (`valorant_17`).
2. **Muzzle Flash & Crate Occlusion Miss ([`val_combat_05`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/gameplay_inference/valorant_combat/val_combat_05_1920x1200_f705.jpg)):** During firing, a bright orange muzzle flash adjacent to a wooden crate partially obscured a peeking enemy (`0` detections on that frame).
3. **Custom Crosshair Style Missed ([`valorant_02`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/gameplay_inference/valorant/valorant_02_valorant_1920x1080_f690.jpg)):** Sunain's white/ring crosshairs differ from the Kaggle training crosshair (`1/8` combat frames detected); benign for Week 4 since screen centre `(W/2, H/2)` defines the aim point directly.

---

## 3. Decisions D2 & D3 — Unlabelled Roboflow-Ready Frame Exports

Exported via [`scripts/export_labelling_sets.py`](file:///c:/AI%20Projects/Nocturnum/scripts/export_labelling_sets.py) with **`seed=42`**, **`dHash <= 2` duplicate filtering**, and **strictly zero model pre-labelling**:

| Set | Purpose | Frames / Unique Clips | Resolution Coverage | Path List (`data/derived/detection/`) | Roboflow-Ready Folder & Guide |
|---|---|---|---|---|---|
| **D2: CS:GO Competitive** | Optional time-boxed Week 4 fine-tune (`Head`, `Target`, `Teammate`) | **80 frames / 80 clips** (max 1/clip) | `800x600` | [`csgo_competitive_labelling_frames.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/csgo_competitive_labelling_frames.txt) | [`csgo_competitive_set/`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/labelling/csgo_competitive_set/) + [`LABELLING_GUIDE.md`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/labelling/csgo_competitive_set/LABELLING_GUIDE.md) |
| **D3: Valorant Sunain Test** | Independent held-out test set ONLY (**never train on**) | **50 frames / 50 clips** (max 1/clip) | **25** `1920x1080` + **25** `1920x1200` | [`valorant_sunain_test_labelling_frames.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_sunain_test_labelling_frames.txt) | [`valorant_sunain_test_set/`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/labelling/valorant_sunain_test_set/) + [`LABELLING_GUIDE.md`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/labelling/valorant_sunain_test_set/LABELLING_GUIDE.md) |

- **D2 Week 4 Plan:** If labelled in time, merge D2 with the existing Roboflow CS:GO training split (`csgo_train.txt`), keeping the original 53-image test split (`csgo_test.txt`) strictly untouched. **Fallback (b):** If not labelled in time, restrict CS:GO target-relative aim features to deathmatch-style footage (`csgo_expert`).
- **D3 Integrity Policy:** Kept strictly as an independent held-out test set across unseen maps and both aspect ratios (`1080p` and `1200p`); never included in any training/val pool.
