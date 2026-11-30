# Roboflow Labelled Set Import & Validation Report

**Validation Verdict:** `PASS`
**Target Directory:** `C:/AI Projects/Nocturnum/data/derived/detection/labelling/valorant_export`
**Reference Classes:** `crosshair, enemy, enemyhead, teammate`

## Summary Statistics

| Metric | Count / Value | Status |
|---|---|---|
| Images Discovered | 50 | OK |
| Label Files Present | 50 / 50 | OK |
| Empty (Null) Frames | 0 / 50 | 0 EMPTY |
| Expected Frame Alignment | 50 expected | OK |
| Total Bounding Boxes | 69 | OK |
| Class ID Validity | 0 unknown | OK |
| Box Bounds [0, 1] Validity | 0 invalid | OK |
| Syntax Errors | 0 | OK |

## Class Distribution

| Class Name | ID | Instance Count |
|---|---|---|
| `crosshair` | 0 | 49 |
| `enemy` | 1 | 3 |
| `enemyhead` | 2 | 3 |
| `teammate` | 3 | 14 |

## Labelling & Protocol Notes
- Crosshair bloom/recoil spray was not labelled (resting reticle only).
- Through-wall teammate outlines were not labelled (physically visible players only).

---
*Validation executed by `scripts/import_labelled_set.py`. Strictly read-only against raw datasets.*