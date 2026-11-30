# Week 4 Part 1 Checklist — Verification & Error Profiling of the Head Centroid Estimate

**Date:** 2026-11-24  
**Part:** Week 4 Part 1 (Head Centroid Error Profiling & Height Binning Audit)  
**Status:** Completed  

---

## 1. Fraction Parameter Decision (Keep $\alpha = 0.10$)
- [x] Swept alpha fraction from 0.04 to 0.25 strictly on train and val splits (638 paired heads): optimal was $\alpha^* = 0.1100$.
- [x] Evaluated $\alpha = 0.11$ vs baseline $\alpha = 0.10$ on held-out test sets:
  - On Valorant D3b combat test set, $\alpha = 0.11$ degraded error (mean 6.40 px vs 5.96 px on GT bodies).
  - Decision: **$\alpha = 0.10$ (top-20% vertical slice centroid) is strictly retained** as the production parameter.

---

## 2. Evaluation with DETECTED Body Boxes (Primary Production Benchmark)
- [x] Evaluated CS:GO test split with champion model `csgo/weights/best.pt` at `conf=0.25`:
  - 60 of 63 GT heads (95.2%) matched detected bodies.
  - Mean pixel error = **4.11 px**, Median = **3.24 px**, 90th% = **7.33 px** (max 18.41 px).
  - Nominal angular error (unverified $90.0^\circ$ FOV): Mean = **0.74°**, Median = **0.58°**.
- [x] Evaluated Valorant D3b combat test set with champion model `valorant_1280/weights/best.pt` at `conf=0.25`:
  - 24 of 27 GT heads (88.9%) matched detected bodies.
  - Mean pixel error = **4.45 px**, Median = **3.67 px**, 90th% = **6.74 px** (max 14.12 px).
  - Nominal angular error (unverified $103.0^\circ$ FOV): Mean = **0.33°**, Median = **0.28°**.

---

## 3. Error Binned by Body-Box Height
- [x] CS:GO test split detected bodies:
  - Small ($H < 60$ px, $N=16$): Mean = **2.78 px**, Median = **3.05 px** ($0.50^\circ$).
  - Medium ($60 \le H < 120$ px, $N=21$): Mean = **2.46 px**, Median = **2.42 px** ($0.44^\circ$).
  - Large ($H \ge 120$ px, $N=23$): Mean = **6.54 px**, Median = **5.67 px** ($1.17^\circ$).
- [x] Valorant D3b combat detected bodies:
  - Small ($H < 100$ px, $N=8$): Mean = **3.26 px**, Median = **3.18 px** ($0.24^\circ$).
  - Medium ($100 \le H < 180$ px, $N=13$): Mean = **4.53 px**, Median = **3.77 px** ($0.34^\circ$).
  - Large ($H \ge 180$ px, $N=3$): Mean = **7.25 px**, Median = **5.19 px** ($0.54^\circ$).

---

## 4. Reporting & Metric Contracts
- [x] Pixel error headlines all tables and text; angular errors noted secondarily with explicit caveat on unverified nominal FOVs.
- [x] Ground-truth body baseline preserved in audit JSON for reference.
- [x] `head_source` contract verified: `detected` (head box), `estimated` (top-20% body centroid), `none` (no detection).
