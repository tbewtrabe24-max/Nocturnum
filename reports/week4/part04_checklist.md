# Week 4 Part 4 Checklist — Controlled Benchmark, Isotropy Audit & Smoke Feature Extraction

**Date:** 2026-11-28  
**Part:** Week 4 Part 4 (Controlled 20-Frame Benchmark, Isotropy Audit, Domain Estimator Selection & Smoke Extraction)  
**Status:** Completed (Smoke Subset Ready for Review; Stopped Before Full Extraction)  

---

## 1. Discrepancy Reconciliations
- [x] **Discrepancy (b) — TeaPearce Correlation ($0.38–0.45$ vs $0.66$):** Identified that earlier code cropped $280\times150$ frames down to $140\times75$ before Farneback, causing octave downsampling to degenerate to $8\times4\text{ px}$ where `winsize=25` exceeded the crop dimensions and lost border motion. Full-frame computation before ROI slicing preserves geometry and achieves $r_{\text{mean}} = 0.6608$ ($r_x = 0.6076, r_y = 0.7140$, isotropy $0.7967$).
- [x] **Discrepancy (c) — Valorant $30\text{ px}$ Shift ($17–23\text{ px}$ vs $60 \to 59.56\text{ px}$):** Identified that frame 100 has weak gradient energy ($32.8$), where `poly_n=7` ($\sigma=1.5$) over-smooths flat wall geometry toward zero ($19.45\text{ px}$), whereas frame 500 has rich combat textures ($51.1$) where `poly_n=7` achieves $29.79\text{ px}$ ($60 \to 59.56\text{ px}$). Confirmed `poly_n=5` tracks flat walls with far less blurring ($29.16\text{ px}$).

---

## 2. Controlled Benchmark across 20 Real Frames per Domain
- [x] Sampled 20 distinct real frames from CS:GO (competitive exact-stem clips), Valorant (combat clips downsampled to half-res $960\times540$), and TeaPearce (expert HDF5 files).
- [x] Tested shifts $\{5, 10, 20, 30, 40, 60\}\text{ px}$ along $\pm X$ and $\pm Y$ axes ($N=480$ evaluations per candidate per domain).
- [x] Evaluated 6 candidate configurations:
  1. Unscaled $w=25$, `poly_n=7, s1.5` ($r = 0.6608$)
  2. Unscaled $w=25$, `poly_n=5, s1.1` ($r = 0.5935$)
  3. Scaled Cand 3 ($w$: 9/25/31), `poly_n=7` ($r = 0.5482$)
  4. Scaled Cand 3 ($w$: 9/25/31), `poly_n=5` ($r = 0.5069$)
  5. Intermediate Cand 5 ($w$: 13/33/41), `poly_n=7` ($r = 0.5868$)
  6. Intermediate Cand 5 ($w$: 13/33/41), `poly_n=5` ($r = 0.5336$)
- [x] Confirmed no single uniform configuration satisfies all pass criteria:
  - TeaPearce requires $w=25, poly_n=7$ to achieve $r \ge 0.58$ over compression noise.
  - Valorant requires $poly_n=5$ ($w=31$) to prevent over-smoothing on flat game geometry.
  - CS:GO achieves $<1.5\%$ error on textured combat under $w=25, poly_n=7$.
- [x] Selected domain-adapted estimators per review guidelines.
- [x] Saved benchmark results in `reports/week4/controlled_flow_benchmark_audit.json`.

---

## 3. Anisotropic Focal Length & Isotropy Audit
- [x] Evaluated TeaPearce held-out linear regime: $g_x = 0.113815\text{ px/count}$, $g_y = 0.102362\text{ px/count}$ (raw gain ratio $g_x / g_y = 1.1154$).
- [x] Confirmed nominal focal lengths ($f_x = 140\text{ px}, f_y = 100\text{ px}$) introduce a $140/100 = 1.40$ aspect ratio distortion, deflating nominal isotropy to $0.7967$.
- [x] Fitted free $f_y / f_x = 0.8966 \implies f_y = 125.52\text{ px}$ for equal CS:GO sensitivity.
- [x] Confirmed square pixel assumption ($f_x = f_y = 140\text{ px}$) yields ratio $1.1154$ (within 11% of isotropic).

---

## 4. Estimator Feature Shift Audit ($p7$ vs $p5$ on Same Clips)
- [x] Extracted identical clip frames under both estimators and evaluated correlation and mean velocity shifts.
- [x] High rank consistency: velocity $r = 0.904–0.972$, log-jerk/vel $r = 0.834–0.955$, reversal rate $r = 0.951–1.000$, 10s rolling max/med $r = 0.973–1.000$.
- [x] Documented velocity magnitude shift: +35–41% in CS:GO, +16–33% in Valorant, +0.5–1.0% in TeaPearce.
- [x] Saved audit in `reports/week4/estimator_poly_n_feature_shift_audit.json`.

---

## 5. Feature Extraction Updates & Smoke Run
- [x] Implemented fixed 10-second rolling window max-over-median (`clip_max_over_med = rolling_max_10s / clip_med_v`).
- [x] Configured per-domain flow parameters in `extract_scalar_flow_features.py`:
  - CS:GO ($800\times600$): $w=25, \text{levels}=5, poly\_n=7, \sigma=1.5$
  - Valorant ($960\times540$ half-res): $w=31, \text{levels}=5, poly\_n=5, \sigma=1.1$
  - TeaPearce ($280\times150$): $w=25, \text{levels}=5, poly\_n=7, \sigma=1.5$
- [x] Re-extracted all 20 CS:GO clips ($36,065$ f), 20 Valorant clips ($21,408$ f), and 5 TeaPearce files ($4,995$ f) into Parquet ($62,468$ frames total).
- [x] Updated feature distribution audit in `reports/week4/smoke_feature_distribution_audit.json`.
- [x] All 113 pytest unit tests pass.
- [x] Stopped extraction for user review before running full dataset.
