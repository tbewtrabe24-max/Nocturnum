# Week 3 Part 6 Checklist — Formal Evaluation & Class-Wise Comparison

**Date:** 2026-11-12  
**Status:** Complete

---

### Deliverables & Rule Verification

- [x] **1. Compiled Strictly From Existing Single-Run Test Artifacts (Zero Re-Runs)**
  - CS:GO metrics read from `data/derived/models/week3/csgo/part04_conditions_audit.json` (53 images, 126 instances).
  - Valorant 1280 metrics read from `data/derived/models/week3/valorant_1280/test_eval_summary.json` (56 images, 145 instances).
  - Neither held-out test split was re-executed.

- [x] **2. Side-by-Side Comparison & Per-Class Metrics Reported**
  - Overall and per-class Precision, Recall, mAP@0.5, and mAP@0.5:0.95 reported for both detectors.
  - Comparison chart saved at `reports/figs/week3/part06_csgo_vs_valorant_test_comparison.png`.

- [x] **3. Reliability & Feasibility Labels Applied Properly**
  - Valorant head reliability explicitly labelled as **`documented limitation (recall < 0.40)`** (`0.378` test / `0.344` val).
  - Weekly update note included verbatim: *"Valorant detection is a feasibility result, with the held-out test on a single recording."*
  - Stray Ultralytics output folder `runs/detect/data/derived/models/week3/valorant_1280/test_eval/` documented and left untouched per standing rule.
