# Week 4 Part 2 Checklist — TeaPearce HDF5 Action Calibration & Optical Flow Resolution Validation (Redo)

**Date:** 2026-11-24  
**Part:** Week 4 Part 2 Redo (TeaPearce Action Calibration with Mouse Counts & Optical Flow Resolution Validation)  
**Status:** Completed  

---

## 1. Temporal Lag Analysis (-2 to +2)
- [x] Evaluated optical flow vs true mouse counts from codebooks at lags $\tau \in [-2, -1, 0, 1, 2]$.
- [x] Confirmed lag $-1$ is optimal:
  - $r_x = 0.5713$, $r_y = 0.6146$ (peaks at lag $-1$).
- [x] Documented physical causal mechanism: visual flow from $t-1$ to $t$ is the physical consequence of action executed at $t-1$.

---

## 2. Train / Held-Out Generalization on HDF5 Files with Mouse Counts
- [x] Fitted Farneback optical flow against discrete mouse count codebooks (`mouse_x_possibles`, `mouse_y_possibles`), NOT bin index offsets.
- [x] Used per-axis focal lengths:
  - $f_x = (280/2)/\tan(45^\circ) = 140.0\text{ px}$.
  - $f_y = (150/2)/\tan(36.87^\circ) = 100.0\text{ px}$.
- [x] Fitted gains on train subset (files 1–5, 4,995 transitions):
  - $g_x = 0.017324\text{ px/count} \to 0.007090^\circ/\text{count}$ ($r_x = 0.5778$).
  - $g_y = 0.024301\text{ px/count} \to 0.013923^\circ/\text{count}$ ($r_y = 0.6261$).
- [x] Evaluated generalization on held-out subset (files 6–10, 4,995 transitions):
  - $r_x = 0.6198$, $g_x = 0.019681\text{ px/count} \to 0.008054^\circ/\text{count}$.
  - $r_y = 0.6826$, $g_y = 0.029949\text{ px/count} \to 0.017159^\circ/\text{count}$.

---

## 3. Physical Degree Conversions & Mismatch Causes
- [x] Compared fitted degrees per count with Source engine nominal $0.05588^\circ/\text{count}$ ($0.022^\circ \times 2.54$).
- [x] Discovered and documented the small-count linear regime ($|c_x| \le 30, |c_y| \le 20$):
  - $0.031769^\circ/\text{count}$ (X) vs $0.035017^\circ/\text{count}$ (Y).
  - Degrees per count agree within $9.3\%$ (ratio $X/Y = 0.9072$).
- [x] Identified root causes of unweighted global slope mismatch ($0.0071^\circ$ vs $0.0139^\circ$):
  - Farneback spatial regularization saturation on violent flick turns ($\pm 100$ to $\pm 1000$ counts), capping flow at $\sim 10–15$ px on $280\times150$ frames.
  - Asymmetric codebook bounds: $X \in [-1000..1000]$ vs $Y \in [-200..200]$, pulling $X$'s least-squares denominator down $25\times$ more aggressively.
  - Concluded mismatch is an optical flow saturation and codebook asymmetry artifact, NOT engine sensitivity asymmetry.

---

## 4. Optical Flow Resolution Decisions
- [x] CS:GO: Half-resolution is REJECTED ($r = 0.8030$ is insufficient). Full resolution ($800\times600$) is locked.
- [x] Valorant: Re-evaluated with central 50% ROI and high-motion frames ($|\omega| \ge 5.0^\circ/\text{s}$). Scale 0.50x achieves $r = 0.9748$ (exceeding $0.90$ threshold). Half-resolution ($960\times540$ / $960\times600$) is APPROVED.
