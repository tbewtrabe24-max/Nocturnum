# Week 3 Part 1 Checklist — Dataset Inventory, Structural Inspection, and Leakage Audit

**Part:** Week 3 Part 1  
**Agent status at submission:** DONE — awaiting user approval  
**Checklist path:** `reports/week3/part01_checklist.md`  

---

## Verification Table

| # | Check | How I can verify it | Expected | Observed | Agent status | My verdict |
|---|-------|---------------------|----------|----------|--------------|------------|
| 1 | CS:GO dataset inventoried independently | `Test-Path "data/derived/detection/csgo_image_manifest.csv"` | `True`, 479 rows | `True`, 479 rows | PASS | |
| 2 | Valorant dataset inventoried independently | `Test-Path "data/derived/detection/valorant_image_manifest.csv"` | `True`, 620 rows | `True`, 620 rows | PASS | |
| 3 | Required manifest columns present | Inspect headers of both manifest CSVs | All 12 required columns | `image_path, annotation_path, subset, split, width, height, channels, image_readable, annotation_found, annotation_format, class_ids_present, object_count` | PASS | |
| 4 | CS:GO split counts verified | Check split values in CS:GO manifest | 330 train, 92 valid, 57 test | 330 train, 92 valid, 57 test | PASS | |
| 5 | CS:GO source base leakage check | Check stem overlap across CS:GO splits | 0 duplicates | 479 unique bases; 0 leaked across splits | PASS | |
| 6 | Valorant grouped split generated (D1) | Inspect split values in Valorant manifest | 80/10/10 grouped by base frame | 476 train, 70 val, 74 test (Seed 42, 0 frame leakage) | PASS | |
| 7 | Valorant path lists created | Check `data/derived/detection/valorant_*.txt` | 3 files exist | `valorant_train.txt` (476), `valorant_val.txt` (70), `valorant_test.txt` (74) | PASS | |
| 8 | Image readability verified | Check `image_readable` column in manifests | 100% True | 479/479 CS:GO (100%), 620/620 Valorant (100%) | PASS | |
| 9 | Annotation pairing verified | Check `annotation_found` column in manifests | 100% True | 479/479 CS:GO (100%), 620/620 Valorant (100%) | PASS | |
| 10 | Per-class instance and image tables (D2) | Inspect output of inventory script | Detailed table for both games | CS:GO: Head (565 inst / 472 imgs), Target (570 inst / 471 imgs); Valorant: crosshair (404 / 404), enemy (216 / 193), enemyhead (190 / 169), teammate (332 / 235) | PASS | |
| 11 | Crosshair consistency verified | Check crosshair center coordinates | Centered at screen center | Mean center: $(0.4999, 0.4999)$, Std: $0.0037$; variations due to crop/shift augmentations | PASS | |
| 12 | Background/empty frames identified | Count rows with `object_count == 0` | Explicit counts per split | CS:GO: 6 images (1.25%); Valorant: 182 images (29.35% overall; 137 train, 17 val, 28 test) | PASS | |
| 13 | Wrapper YAMLs created & validated (D3) | Validate with `check_det_dataset` | Both validate successfully | `configs/datasets/csgo.yaml` and `configs/datasets/valorant.yaml` pass Ultralytics loader check | PASS | |
| 14 | Downscale box-size audit performed (Limitation 3) | Check size distributions at 640 resize | Reported in report & console | CS:GO Head: 40.4% $< 8$ px; Valorant enemyhead: **77.9% $< 8$ px** (148/190), area $< 64\text{ px}^2$: 74.2% | PASS | |
| 15 | Raw dataset files unmodified | Inspect git status & file hashes | Zero modifications to raw data | Untouched; read-only access strictly observed | PASS | |
| 16 | Part 1 unit tests pass | `.\venv\Scripts\python.exe -m pytest tests/test_week3_part01.py -v` | All pass | 5 passed in 0.70s | PASS | |
| 17 | Full project test suite passes | `.\venv\Scripts\python.exe -m pytest -q` | All pass | 50 passed in 4.88s (0 regressions) | PASS | |

---

## Decisions Status

| # | Decision | User Direction | Execution Status |
|---|----------|----------------|------------------|
| D1 | **Valorant Dataset Splitting Strategy** | APPROVED 80/10/10 with grouping: group by source video frame (`frame_XXXXX`) to prevent near-duplicate/augmentation leakage; record seed (42), split counts, and empty frame counts. CS:GO: use Roboflow splits as given, verify no source leakage. | DONE: Grouped 125 base frames (Seed 42) into 476 train (137 empty), 70 val (17 empty), 74 test (28 empty). Path lists saved in `data/derived/detection/`. CS:GO verified with 0 source leakage across splits. |
| D2 | **Valorant Crosshair Class Handling** | APPROVED: train on all 4 classes, filter crosshair/teammate out in Week 4. Add per-class count table (instances and images), verify crosshair consistency. | DONE: Per-class tables generated. Crosshair verified centered at $(0.4999, 0.4999)$ across 404 images. |
| D3 | **Dataset Configuration Architecture** | APPROVED: create wrapper YAMLs with absolute/explicit paths, exact class names/IDs, point Valorant to split path lists, keep raw data read-only. | DONE: Generated `configs/datasets/csgo.yaml` and `configs/datasets/valorant.yaml`. Both validated via Ultralytics `check_det_dataset`. |

---

## Known limitations of this part

1. **Valorant temporal proximity:** All 125 base frames are sampled at 1-second intervals from a single continuous ~126-second recording. Grouping prevents augmentation leakage, but adjacent frames have similar visual context; validation/test metrics will be somewhat optimistic.
2. **Small object vanishing at 640 resize:** 77.9% of Valorant `enemyhead` boxes shrink to $< 8$ px when letterbox resized to 640x640. We will consider training Valorant at `imgsz = 960` or `1280` (batch 4) in Part 5 to preserve head detection capability.
3. **Valorant background frame proportion:** 29.35% of frames have no annotations, which is preserved to provide realistic negative background training.

---

## Evidence

| Item | Path |
|------|------|
| CS:GO Manifest | [`data/derived/detection/csgo_image_manifest.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/csgo_image_manifest.csv) |
| Valorant Manifest | [`data/derived/detection/valorant_image_manifest.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_image_manifest.csv) |
| Valorant Train Paths | [`data/derived/detection/valorant_train.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_train.txt) |
| Valorant Val Paths | [`data/derived/detection/valorant_val.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_val.txt) |
| Valorant Test Paths | [`data/derived/detection/valorant_test.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_test.txt) |
| CS:GO Wrapper YAML | [`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml) |
| Valorant Wrapper YAML | [`configs/datasets/valorant.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/valorant.yaml) |
| Part 1 Tests | [`tests/test_week3_part01.py`](file:///c:/AI%20Projects/Nocturnum/tests/test_week3_part01.py) |
| Progress Log | [`docs/PROGRESS.md`](file:///c:/AI%20Projects/Nocturnum/docs/PROGRESS.md) |
| Part 1 Report | [`reports/week3/part01_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/week3/part01_report.md) |
