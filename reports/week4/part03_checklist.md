# Week 4 Part 3 Checklist — Valorant Recentring & CS:GO Competitive Alignment Audit (Redo)

**Date:** 2026-11-24  
**Part:** Week 4 Part 3 Redo (Valorant Cursor Recentring & CS:GO Wide-Window Permutation Alignment)  
**Status:** Completed (1 FAIL, 1 UNCERTAIN documented)  

---

## 1. Valorant Desktop Cursor Recentring Audit (20 Smoke Clips)
- [x] Audited coordinate distributions of `MOUSE_X` and `MOUSE_Y` across 20 clips with combat (`MOUSE_L == 1`):
  - Detected strictly constant median center cluster at $(0.0451, 0.1338)$.
  - Quantified recentring jump spikes ($|d| > 0.3$): **41.26%** of frames in X, **31.54%** in Y.
  - Identified alternating ping-pong between center $(0.045, 0.134)$ and reset boundary $(-0.575, -0.490)$, jumping by $\sim 0.617$.
- [x] Tested motion recovery hypothesis on non-spike frames:
  - Correlation between optical flow camera velocity and non-spike $dX$: **$r = -0.0023$**.
  - Correlation between optical flow and center deviation ($X - \text{center}$): **$r = +0.0665$**.
  - **Verdict: FAIL / INFEASIBLE.** Raw cursor coordinates cannot be used to reconstruct physical mouse kinematics or continuous aim velocity.
- [x] Documented decisions:
  - Discard `MOUSE_X`/`MOUSE_Y` from kinematics.
  - Retain `MOUSE_L` as combat/recoil firing event gate.
  - Scale-invariant features (normalized to frame dimensions) primary for cross-game transfer; absolute degrees marked as nominal.

---

## 2. CS:GO Competitive Bin Decode & Wide-Window Permutation Test (20 Smoke Clips)
- [x] Audited idle modes across 20 exact-stem competitive clips: strictly confirmed at `(mouse_x = 22, mouse_y = 16)`. Range is 4–48; bin-to-count mapping unknown.
- [x] Tested wide-window search up to $\pm 90\text{ s}$ (in 16 Hz rows) between 16 Hz downsampled optical flow magnitude and centered mouse bin activity $|mouse\_x - 22|$.
- [x] Executed permutation test ($N=50$ random shuffles per clip) to establish the empirical null distribution for wide-window peak correlation.
- [x] Audit findings:
  - Mean observed peak correlation: $r_{\text{peak}} = 0.5858$.
  - Mean null noise peak correlation: $r_{\text{null}} = 0.4650$.
  - Mean baseline correlation at offset 0: $r_0 = -0.0178$.
  - Significant clips ($p < 0.01$ and $r \ge 0.35$): **0 of 20 (0%)**.
- [x] Documented decision:
  - Strictly no per-clip offsets chosen at low correlation.
  - All clips marked **`UNVERIFIED`** and **`offset = 0`** applied across all clips.
