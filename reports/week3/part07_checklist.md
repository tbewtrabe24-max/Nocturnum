# Week 3 Part 7 Checklist — Real Gameplay Inference & Labelling Exports

**Date:** 2026-11-12  
**Status:** Complete — Ready for User Review

---

### Deliverables & Rule Verification

- [x] **1. Real Gameplay Inference (`scripts/infer_gameplay.py`)**
  - CS:GO (`csgo/weights/best.pt`, `imgsz=640`): 30 frames (`24` `csgo_competitive` + `6` `csgo_expert` across 10 clips) $\to$ `39` detections (`21 Target`, `18 Head`).
  - Valorant (`valorant_1280/weights/best.pt`, `imgsz=1280`): 24 uniform frames (`1080p` + `1200p`, `4 teammate`) + 8 `MOUSE_L == 1` combat frames (`6 enemy`, `6 enemyhead`, `1 crosshair`, `1 teammate`).
  - Annotated frames and CSVs saved under `reports/figs/week3/gameplay_inference/`.

- [x] **2. D2 CS:GO Competitive Labelling Set Exported (`seed=42`, `dHash > 2`)**
  - Exported **80 unlabelled PNG frames** across **80 distinct clips** (max 1/clip $\le 4$).
  - Path list saved: `data/derived/detection/csgo_competitive_labelling_frames.txt`.
  - Roboflow-ready folder (`images/`, `classes.txt`, `LABELLING_GUIDE.md`) saved under `data/derived/detection/labelling/csgo_competitive_set/`.
  - Zero model pre-labels; Week 4 merge + fallback (b) plan documented.

- [x] **3. D3 Valorant Independent Held-Out Test Set Exported (`seed=42`, `dHash > 2`)**
  - Exported **50 unlabelled PNG frames** across **50 distinct Sunain clips** ($\ge 10$): **25** at `1920x1080` and **25** at `1920x1200`.
  - Path list saved: `data/derived/detection/valorant_sunain_test_labelling_frames.txt`.
  - Roboflow-ready folder (`images/`, `classes.txt`, `LABELLING_GUIDE.md`) saved under `data/derived/detection/labelling/valorant_sunain_test_set/`.
  - Held-out test only: never trained on and zero model pre-labels.

- [x] **4. Standing Rules & Test Suite**
  - No deleting or moving data (`runs/detect/...` left intact and noted). Raw datasets strictly read-only.
  - Unit tests written in `tests/test_week3_part06_07.py` and verified passing.
