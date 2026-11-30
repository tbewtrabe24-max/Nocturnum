# Week 3 Part 2 Checklist — Annotation Audit, Bounding Box Validity, and Near-Duplicate Removal

**Part:** Week 3 Part 2  
**Agent status at submission:** DONE — awaiting user approval  
**Checklist path:** `reports/week3/part02_checklist.md`  

---

## Verification Table

| # | Check | How I can verify it | Expected | Observed | Agent status | My verdict |
|---|-------|---------------------|----------|----------|--------------|------------|
| 1 | CS:GO cleaned label audit CSV created | `Test-Path "data/derived/detection/csgo_label_audit.csv"` | `True`, 1115 rows | `True`, 1115 rows (1109 boxes + 6 empty images across 468 cleaned images) | PASS | |
| 2 | Valorant cleaned label audit CSV created | `Test-Path "data/derived/detection/valorant_label_audit.csv"` | `True`, 1323 rows | `True`, 1323 rows (1141 boxes + 182 empty images across 619 cleaned images) | PASS | |
| 3 | Zero-area boxes audited | Check `is_zero_area` column | 0 zero-area boxes | 0 in CS:GO, 0 in Valorant | PASS | |
| 4 | Unknown class IDs audited | Check `is_known_class` column | 100% known | 0 unknown classes in CS:GO, 0 in Valorant | PASS | |
| 5 | Coordinate bounds audited (D1) | Check `is_out_of_bounds` column | Documented bounds | CS:GO: 0 OOB; Valorant: 27 boxes have rounding excess $\le 0.0000046$ px (natively clamped by Ultralytics) | PASS | |
| 6 | Boundary touching boxes identified | Check `touches_boundary` column | Explicit counts | CS:GO: 13 boxes (1.17%); Valorant: 70 boxes (6.13%, normal player viewport cutoff) | PASS | |
| 7 | Exact duplicates audited | Run MD5 hash scan across all images | 0 duplicate groups | 0 in CS:GO, 0 in Valorant | PASS | |
| 8 | Valorant time-block split executed (D2) | Inspect split distribution in `valorant_image_manifest.csv` | Chronological time blocks | First 80% train (511), middle 10% val (52), final 10% test (56) | PASS | |
| 9 | Cross-split near-duplicates removed (D2) | Run dHash scan ($\le 2$) across splits | 0 cross-split pairs | **0 cross-split pairs in CS:GO, 0 in Valorant** (7 dropped from CS:GO val, 4 from CS:GO test, 1 from Valorant test; 0 from train) | PASS | |
| 10 | Within-split near-duplicates retained (D2) | Count within-split pairs | Documented counts | CS:GO: 7 pairs in train; Valorant: 43 pairs in train (retained for training volume) | PASS | |
| 11 | Cleaned split path lists generated | Check `data/derived/detection/*_{train,val,test}.txt` | 6 path list files exist | `csgo_train.txt` (330), `csgo_val.txt` (85), `csgo_test.txt` (53), `valorant_train.txt` (511), `valorant_val.txt` (52), `valorant_test.txt` (56) | PASS | |
| 12 | Wrapper YAMLs point to cleaned path lists (D3) | Validate with `check_det_dataset` | Both point to `.txt` files and validate | `configs/datasets/csgo.yaml` and `configs/datasets/valorant.yaml` point to cleaned path lists | PASS | |
| 13 | CS:GO preview images generated | Count `reports/figs/week3/csgo_sample_*.png` | $\ge 10$ files | 10 files with bounding boxes, class labels, and metadata banners | PASS | |
| 14 | Valorant preview images generated | Count `reports/figs/week3/valorant_sample_*.png` | $\ge 10$ files | 10 files with bounding boxes, class labels, and metadata banners | PASS | |
| 15 | Raw dataset files unmodified | Inspect git status | Zero modifications to raw data | Untouched; read-only access strictly observed | PASS | |
| 16 | Part 1 and Part 2 tests pass | `.\venv\Scripts\python.exe -m pytest tests/test_week3_part01.py tests/test_week3_part02.py -v` | All pass | 10 passed in 1.35s | PASS | |
| 17 | Full project test suite passes | `.\venv\Scripts\python.exe -m pytest -q` | All pass | 55 passed in 6.26s (0 regressions) | PASS | |

---

## Decisions Status

| # | Topic | User Direction | Execution Status |
|---|---|---|---|
| **D1** | **Valorant Floating-Point OOB Coordinates** | APPROVED: rounding error, leave raw labels alone, Ultralytics clamps them. | DONE: Recorded max excess ($0.0000046$), raw labels untouched. |
| **D2** | **Cross-Split Near-Duplicate Removal** | APPROVED with change: remove cross-split near-duplicates from val and test only; never remove from train. Valorant: do time-block re-split across 125 sampled frames. State dHash threshold ($\le 2$). | DONE: Valorant time-block split (511 train, 52 val, 56 test after dropping 1 test frame). CS:GO dropped 7 val and 4 test frames (330 train, 85 val, 53 test). Cross-split near-duplicates: strictly ZERO on both datasets. |
| **D3** | **Wrapper YAMLs & Class Preservation** | APPROVED: keep original class IDs and names, point YAMLs to cleaned val and test lists. | DONE: `configs/datasets/csgo.yaml` and `configs/datasets/valorant.yaml` point to cleaned `.txt` lists; validated via Ultralytics. |

---

## Known limitations of this part

1. **Cleaned evaluation split reductions:** Dropping cross-split near-duplicates reduced CS:GO `valid` from 92 to 85 frames (-7) and `test` from 57 to 53 frames (-4). In Valorant, dropping 1 test near-duplicate reduced `test` from 57 to 56 frames (-1). Both evaluation sets are now leak-free.
2. **Within-split near-duplicates retained:** 7 pairs in CS:GO train and 43 pairs in Valorant train are retained per directive to maintain training volume.
3. **Viewport boundary clipping:** 70 Valorant boxes (6.13%) touch screen borders; normal for fast gameplay.

---

## Evidence

| Item | Path |
|------|------|
| CS:GO Cleaned Path Lists | [`data/derived/detection/csgo_train.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/csgo_train.txt), [`csgo_val.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/csgo_val.txt), [`csgo_test.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/csgo_test.txt) |
| Valorant Cleaned Path Lists | [`data/derived/detection/valorant_train.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_train.txt), [`valorant_val.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_val.txt), [`valorant_test.txt`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_test.txt) |
| CS:GO Cleaned Audit CSV | [`data/derived/detection/csgo_label_audit.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/csgo_label_audit.csv) |
| Valorant Cleaned Audit CSV | [`data/derived/detection/valorant_label_audit.csv`](file:///c:/AI%20Projects/Nocturnum/data/derived/detection/valorant_label_audit.csv) |
| CS:GO Wrapper YAML | [`configs/datasets/csgo.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/csgo.yaml) |
| Valorant Wrapper YAML | [`configs/datasets/valorant.yaml`](file:///c:/AI%20Projects/Nocturnum/configs/datasets/valorant.yaml) |
| Preview Gallery (20 figs) | [`reports/figs/week3/`](file:///c:/AI%20Projects/Nocturnum/reports/figs/week3/) |
| Progress Log | [`docs/PROGRESS.md`](file:///c:/AI%20Projects/Nocturnum/docs/PROGRESS.md) |
| Part 2 Report | [`reports/week3/part02_report.md`](file:///c:/AI%20Projects/Nocturnum/reports/week3/part02_report.md) |
