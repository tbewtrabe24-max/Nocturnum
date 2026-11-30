# Roboflow Labelled Set Import & Validation Report

**Validation Verdict:** `PASS`
**Target Directory:** `C:/AI Projects/Nocturnum/data/derived/detection/labelling/csgo_export`
**Reference Classes:** `Head, Target, Teammate`

## Summary Statistics

| Metric | Count / Value | Status |
|---|---|---|
| Images Discovered | 80 | OK |
| Label Files Present | 80 / 80 | OK |
| Empty (Null) Frames | 54 / 80 | INFO (Background) |
| Expected Frame Alignment | 80 expected | OK |
| Total Bounding Boxes | 40 | OK |
| Class ID Validity | 0 unknown | OK |
| Box Bounds [0, 1] Validity | 0 invalid | OK |
| Syntax Errors | 0 | OK |

## Class Distribution

| Class Name | ID | Instance Count |
|---|---|---|
| `Head` | 0 | 3 |
| `Target` | 1 | 3 |
| `Teammate` | 2 | 34 |

---
*Validation executed by `scripts/import_labelled_set.py`. Strictly read-only against raw datasets.*