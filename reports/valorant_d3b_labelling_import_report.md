# Roboflow Labelled Set Import & Validation Report

**Validation Verdict:** `PASS`
**Target Directory:** `C:/AI Projects/Nocturnum/data/derived/detection/labelling/d3b_export`
**Reference Classes:** `enemy, enemyhead, teammate`

## Summary Statistics

| Metric | Count / Value | Status |
|---|---|---|
| Images Discovered | 40 | OK |
| Label Files Present | 40 / 40 | OK |
| Empty (Null) Frames | 8 / 40 | INFO (Background) |
| Expected Frame Alignment | 40 expected | OK |
| Total Bounding Boxes | 68 | OK |
| Class ID Validity | 0 unknown | OK |
| Box Bounds [0, 1] Validity | 0 invalid | OK |
| Syntax Errors | 0 | OK |

## Class Distribution

| Class Name | ID | Instance Count |
|---|---|---|
| `enemy` | 0 | 27 |
| `enemyhead` | 1 | 27 |
| `teammate` | 2 | 14 |

---
*Validation executed by `scripts/import_labelled_set.py`. Strictly read-only against raw datasets.*