# Week 4 Part 3 Report — Valorant Cursor Recentring & CS:GO Competitive Wide-Window Permutation Test (Redo)

**Date:** 2026-11-24  
**Part:** Week 4 Part 3 Redo (Valorant Cursor Recentring & CS:GO Wide-Window Permutation Alignment)  
**Status:** Completed (Findings Documented: 1 FAIL, 1 UNCERTAIN)  
**Artifact:** [`reports/week4/part03_smoke_alignment_audit.json`](file:///c:/AI%20Projects/Nocturnum/reports/week4/part03_smoke_alignment_audit.json)  

---

## 1. Executive Summary

Week 4 Part 3 audits the two challenging real-world game label modalities on the smoke subset (20 Valorant combat clips with `MOUSE_L == 1`, and 20 CS:GO competitive exact-stem clips) using rigorous wide-window statistical verification prior to batch feature extraction:

1. **Valorant Cursor Recentring & Motion Recovery [FAIL / INFEASIBLE]:**
   - *Audit:* Across 20 combat clips ($21,428$ frames), `MOUSE_X` and `MOUSE_Y` cluster around a nominal center mode at **$(0.0451, 0.1338)$**. However, **$41.26\%$** of frames in X and **$31.54\%$** in Y exhibit severe recentring jump spikes ($|d| > 0.3$).
   - *Alternating Clamping:* The recording hook repeatedly alternates between the center cluster $(0.045, 0.134)$ and a boundary reset offset $(-0.575, -0.490)$, jumping by $\Delta \approx 0.617$ every 1–3 frames as Windows/Valorant clamps the OS cursor.
   - *Motion Recovery Hypothesis:* We tested whether removing spikes ($|d| < 0.3$) or taking deviation from center ($X - X_{\text{mode}}$) recovers physical camera velocity. Correlation with optical flow was **$r = -0.0023$** for non-spike $dX$ and **$r = +0.0665$** for center deviation.
   - *Decision:* **FAIL.** Raw desktop cursor coordinates are fundamentally corrupted by OS cursor reset clamping. They cannot be used to reconstruct physical mouse deltas. Continuous aim kinematics must rely **solely on dense optical flow**. `MOUSE_L` is preserved strictly as a binary event gate for combat/recoil firing moments. Scale-invariant features ($dx/W, dy/H$) are primary for cross-game transfer, and absolute degrees are marked as nominal.
2. **CS:GO Competitive 16 Hz Wide-Window Alignment [UNCERTAIN / UNVERIFIED]:**
   - *Idle Modes:* Audited idle mode is strictly constant at **(22, 16)** (`mouse_x = 22`, `mouse_y = 16`) across all 20 clips. Range is 4–48; bin-to-count mapping is unknown non-linear quantization.
   - *Wide-Window Search ($\pm 90\text{ s}$ in 16 Hz rows):* Optical flow magnitude was correlated against centered mouse bin activity $|mouse\_x - 22|$ across shifts up to $\pm 90\text{ s}$ (bounded by clip length).
   - *Permutation Test ($N=50$ per clip):* Searching a wide window over finite-duration clips produces opportunistic cross-correlation peaks from null noise (mean null peak across shuffles is $0.4650$). When evaluating observed peaks against the empirical null distribution:
     - Mean observed peak correlation: $r_{\text{peak}} = 0.5858$.
     - Mean null noise peak correlation: $r_{\text{null}} = 0.4650$.
     - Mean correlation at offset 0: $r_0 = -0.0178$.
     - **Significant clips ($p < 0.01$ and $r \ge 0.35$): 0 of 20 (0%).**
   - *Decision:* **No per-clip offsets chosen at low correlation.** All clips are marked **`UNVERIFIED`**, and **`offset = 0`** is applied across all clips. Discrete bins cannot substitute for continuous optical flow kinematics.

---

## 2. Valorant Desktop Cursor Recentring Analysis

### 2.1 The Two-State Cursor Jump Phenomenon
In modern 3D games on Windows, the cursor is continuously locked to the window center via `SetCursorPos`. If a third-party recording hook polls OS cursor position asynchronously:
- State A (Pre-reset offset): Cursor drifts to $\sim (0.045, 0.134)$.
- State B (Clamped/Reset position): Game resets cursor to virtual origin $\sim (-0.575, -0.490)$.
- Resulting Delta: Alternating pseudo-velocity spikes of $+0.617$ and $-0.617$ on over $40\%$ of all recorded frames.

### 2.2 Smoke Subset Audit (20 Combat Clips, $N=21,428$ frames)

| Metric | Measured Value | Implication |
|---|---|---|
| **Center Mode $(X, Y)$** | $(0.0451, 0.1338)$ | Constant offset relative to screen center $(0.0, 0.0)$ |
| **X Spikes ($|\Delta X| > 0.3$)** | **41.26%** | High corruption rate from cursor resets |
| **Y Spikes ($|\Delta Y| > 0.3$)** | **31.54%** | Frequent vertical resets |
| **Corr(Flow $u$, Non-spike $dX$)** | **-0.0023** | **Zero correlation with physical camera motion** |
| **Corr(Flow $u$, $X - X_{\text{mode}}$)** | **+0.0665** | **Zero correlation with continuous aim trajectory** |

**Conclusion & Pipeline Decisions:**
1. Raw `MOUSE_X` and `MOUSE_Y` coordinates are discarded from kinematic modeling.
2. `MOUSE_L` binary click state is preserved strictly for combat event masking (`MOUSE_L == 1`).
3. Scale-invariant normalized flow features ($\frac{\text{median}(dx)}{W}, \frac{\text{median}(dy)}{H}$) are primary for cross-game consistency; angular degrees are treated as nominal.

---

## 3. CS:GO Competitive Label Decode & Wide-Window Permutation Test

### 3.1 Discrete Bin Idle Modes
Across all 20 audited clips:
- `mouse_x` idle mode is strictly **22**.
- `mouse_y` idle mode is strictly **16**.
- Audited range is strictly **4–48**.
- 16 Hz frequency: consecutive ticks step by exactly 8 ticks ($128 / 8 = 16$ Hz).

### 3.2 Wide-Window Permutation Significance Audit ($\pm 90\text{ s}$)

Cross-correlation between 16 Hz downsampled optical flow magnitude and centered mouse bin activity $|mouse\_x - 22|$:

| Metric | Mean Value Across 20 Clips | Interpretation |
|---|---|---|
| **Observed Peak Correlation ($r_{\text{peak}}$)** | **0.5858** | Highest peak found over wide window |
| **Null Noise Peak Correlation ($r_{\text{null}}$)** | **0.4650** | Expected peak from random permutations over wide window |
| **Correlation at Offset 0 ($r_0$)** | **-0.0178** | Baseline unshifted correlation |
| **Significant Clips ($p < 0.01$)** | **0 of 20 (0%)** | Zero clips reject the null hypothesis |
| **Applied Status** | **UNVERIFIED** | Peak is statistically indistinguishable from wide-window noise |
| **Applied Offset** | **0 rows (0.000 s)** | **Strictly no per-clip offsets chosen at low correlation** |

---

## 4. Status Summary & Key Findings Table

| Task / Item | Status | Key Evidence | Impact on Feature Pipeline |
|---|---|---|---|
| **Part 1: Head Estimate** | **PASS** | $e_{\text{px}} = 4.11$ px CS:GO, $4.45$ px Val D3b with detected bodies. Binned by height. | $\alpha = 0.10$ approved for `head_source = "estimated"`. Lead with pixel error. |
| **Part 2: TeaPearce Calibration** | **PASS** | Small-count regime ($|c| \le 30/20$) agrees within $9.3\%$ ($0.0318^\circ$ vs $0.0350^\circ$). Optimal lag $-1$. | Visual flow at $t$ paired with action at $t-1$. Mismatch explained by Farneback flick saturation. |
| **Part 2: Flow Resolution** | **PASS** | CS:GO full-res ($800\times600$) locked. Valorant half-res achieves $r = 0.9748 \ge 0.90$. | Process CS:GO at 800x600; process Valorant at half-res central ROI. |
| **Part 3: Valorant Cursor** | **FAIL** | $41.3\%$ reset spikes; non-spike flow correlation is $r = -0.0023$. | Discard raw cursor deltas; continuous kinematics from flow only. Keep MOUSE_L. |
| **Part 3: CS:GO Alignment** | **UNCERTAIN** | Wide-window permutation test shows 0 of 20 clips significant over null noise ($p \ge 0.01$). | Mark all clips UNVERIFIED; apply offset = 0 across all clips. |

---

## 5. Part 4 Storage Contract & Implementation Plan

Per approved directives:
1. **Scalar Flow Features Only:** Store per-frame scalar features, **NOT dense flow arrays**:
   - `flow_med_dx`, `flow_med_dy`: Median displacement within ROI.
   - `flow_p25_dx`, `flow_p75_dx`, `flow_p25_dy`, `flow_p75_dy`: Selected percentiles.
   - `flow_mag`: Mean/median vector magnitude.
   - `resolution_group`: Target resolution group (e.g. `800x600`, `1920x1080`, `1920x1200`).
   - `roi_preset`: Central 50% ROI for Valorant, full frame for CS:GO.
   - `lag_convention`: $-1$ (action at $t-1$ generates flow $t-1 \to t$).
2. **Resolution Rules:**
   - CS:GO: Full resolution ($800\times600$) strictly locked.
   - Valorant: Half-resolution ($960\times540$ or $960\times600$) with central ROI approved.
3. **Execution Order:**
   - Execute smoke subset first (20 CS:GO, 20 Valorant, 5 TeaPearce HDF5) to validate feature schema and file outputs.
   - Execute full dataset batch extraction upon smoke approval.
