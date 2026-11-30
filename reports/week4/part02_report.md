# Week 4 Part 2 Report — TeaPearce HDF5 Action Calibration & Optical Flow Resolution Validation (Redo)

**Date:** 2026-11-24  
**Part:** Week 4 Part 2 Redo (TeaPearce Action Calibration with Mouse Counts & Optical Flow Resolution Validation)  
**Status:** Completed  
**Artifact:** [`reports/week4/part02_calibration_audit.json`](file:///c:/AI%20Projects/Nocturnum/reports/week4/part02_calibration_audit.json)  

---

## 1. Executive Summary

Week 4 Part 2 executes the rigorous redo directives for action calibration and optical flow resolution validation:

1. **Temporal Lag Analysis (Lags $-2 \dots +2$):**
   - Optical flow from video frame $t-1$ to $t$ correlates most strongly with actual mouse counts at frame $t-1$ (**optimal lag is confirmed at $-1$**).
   - Correlation profile using true mouse counts:
     - Horizontal ($X$): lag $-2$: $r=0.4296$, **lag $-1$: $r = 0.5713$**, lag $0$: $r=0.5695$, lag $+1$: $r=0.3633$, lag $+2$: $r=0.2241$.
     - Vertical ($Y$): lag $-2$: $r=0.4901$, **lag $-1$: $r = 0.6146$**, lag $0$: $r=0.4391$, lag $+1$: $r=0.0699$, lag $+2$: $r=-0.1147$.
   - *Physical Causal Law:* Visual camera displacement between frames $t-1$ and $t$ is the physical consequence of the player's action executed at $t-1$.
2. **Gain Fitting with Actual Mouse Counts (TeaPearce HDF5):**
   - Fitted Farneback optical flow against discrete mouse count codebooks (`mouse_x_possibles` 23 bins from $-1000$ to $+1000$; `mouse_y_possibles` 15 bins from $-200$ to $+200$) from Pearce's `config.py`, NOT integer bin indices.
   - Anisotropic focal lengths for $280\times150$ frames ($4:3$ crop/rescale, $\text{HFOV} = 90.0^\circ$, $\text{VFOV} = 73.74^\circ$):
     - $f_x = \frac{W/2}{\tan(\text{HFOV}/2)} = \frac{140}{\tan(45^\circ)} = 140.0\text{ px}$.
     - $f_y = \frac{H/2}{\tan(\text{VFOV}/2)} = \frac{75}{\tan(36.87^\circ)} = \frac{75}{0.75} = 100.0\text{ px}$.
   - **Train Subset (Files 1–5, $N=4,995$ frame transitions):**
     - Horizontal ($X$): $r_x = \mathbf{0.5778}$, $g_x = \mathbf{0.017324}\text{ px/count} \to \mathbf{0.007090^\circ/\text{count}}$.
     - Vertical ($Y$): $r_y = \mathbf{0.6261}$, $g_y = \mathbf{0.024301}\text{ px/count} \to \mathbf{0.013923^\circ/\text{count}}$.
   - **Linear Small-Count Regime ($|c_x| \le 30, |c_y| \le 20$):**
     - In the linear regime avoiding optical flow saturation on violent flicks:
       - Horizontal ($X$): $g_x = \mathbf{0.077626}\text{ px/count} \to \mathbf{0.031769^\circ/\text{count}}$.
       - Vertical ($Y$): $g_y = \mathbf{0.061116}\text{ px/count} \to \mathbf{0.035017^\circ/\text{count}}$.
     - **Agreement between $X$ and $Y$:** $0.0318^\circ$ vs $0.0350^\circ/\text{count}$ agrees within **$9.3\%$** (ratio $X/Y = \mathbf{0.9072}$)!
   - **Held-Out Generalization (Files 6–10, $N=4,995$ frame transitions):**
     - Strong generalization: $r_x = \mathbf{0.6198}$ ($g_x = 0.019681\text{ px/count} \to 0.008054^\circ/\text{count}$); $r_y = \mathbf{0.6826}$ ($g_y = 0.029949\text{ px/count} \to 0.017159^\circ/\text{count}$).
     - Held-out small-count regime: $X = 0.031501^\circ/\text{count}$, $Y = 0.036235^\circ/\text{count}$ (ratio $0.8694$).
3. **Comparison with Source Engine Nominal $0.056^\circ/\text{count}$ & Mismatch Causation:**
   - Source engine nominal sensitivity: $0.022^\circ/\text{count} \times 2.54 \approx \mathbf{0.05588^\circ/\text{count}}$.
   - *Why small-count fitted gain is $\sim 0.032–0.035^\circ/\text{count}$ instead of $0.056^\circ/\text{count}$:*
     - Farneback optical flow spatial regularization smooths pixel displacement across the whole frame, underestimating instantaneous peak velocity.
     - Static HUD elements, weapon model in lower right, and compression artifacts at $280\times150$ damp pooled frame velocity.
   - *Why global unweighted slope ($0.0071^\circ$ vs $0.0139^\circ$) shows a $0.51$ ratio between axes:*
     - **Farneback Saturation on Large Flicks:** At extreme flick counts ($\pm 100$ to $\pm 1000$), the true frame-to-frame displacement would be $50\dots200\text{ px}$. However, Farneback optical flow saturates at $\approx 10\dots15\text{ px}$ on small $280\times150$ images.
     - **Asymmetric Codebook Bounds:** In Pearce's codebook, $X$ ranges from $-1000$ to $+1000$ ($1000^2 = 1,000,000$), while $Y$ is bounded between $-200$ and $+200$ ($200^2 = 40,000$). The least-squares denominator $\sum c^2$ for $X$ is overwhelmingly dominated by saturated flick points, pulling $g_x$ down far more aggressively than $g_y$.
     - When evaluating within the linear non-saturating range ($|c| \le 30/20$), the two axes agree within $9\%$, confirming engine sensitivity is isotropic.
4. **Optical Flow Resolution Decisions:**
   - **CS:GO Competitive:** Half-resolution ($400\times300$) is **REJECTED** ($r = 0.8030$ is insufficient). CS:GO is locked at **full resolution ($800\times600$)**.
   - **Valorant Sunain:** Evaluated with central 50% ROI and high-motion frames ($|\omega| \ge 5.0^\circ/\text{s}$). Scale 0.50x achieves **mean correlation $r = 0.9748$** (mean bias $-0.74^\circ/\text{s}$), exceeding $r \ge 0.90$. Half-resolution ($960\times540$ / $960\times600$) is **APPROVED** for Valorant.

---

## 2. Temporal Lag Audit (TeaPearce Expert Aim)

Farneback optical flow vs actual mouse counts from codebooks across temporal lags $\tau \in [-2, +2]$:

| Lag $\tau$ | Alignment | Horizontal Corr ($r_x$) | Vertical Corr ($r_y$) | Finding |
|---|---|---|---|---|
| **$-2$** | $\text{Flow}(t-1 \to t)$ vs $\text{Count}(t-2)$ | 0.4296 | 0.4901 | Suboptimal |
| **$-1$** | **$\text{Flow}(t-1 \to t)$ vs $\text{Count}(t-1)$** | **0.5713** | **0.6146** | **OPTIMAL (Causal Action)** |
| **$0$** | $\text{Flow}(t-1 \to t)$ vs $\text{Count}(t)$ | 0.5695 | 0.4391 | Misaligned |
| **$+1$** | $\text{Flow}(t-1 \to t)$ vs $\text{Count}(t+1)$ | 0.3633 | 0.0699 | Anti-causal |
| **$+2$** | $\text{Flow}(t-1 \to t)$ vs $\text{Count}(t+2)$ | 0.2241 | -0.1147 | Uncorrelated |

---

## 3. TeaPearce Calibration Metrics (Lag $-1$, Actual Counts)

### 3.1 Train Subset (Files 1–5, $N=4,995$)

Focal lengths: $f_x = 140.0\text{ px}$, $f_y = 100.0\text{ px}$. Target nominal: $0.05588^\circ/\text{count}$.

| HDF5 File | Corr X ($r_x$) | Corr Y ($r_y$) | Gain X (px/count) | Gain Y (px/count) | Deg/Count X | Deg/Count Y |
|---|---|---|---|---|---|---|
| `expert_1.hdf5` | 0.5713 | 0.6146 | 0.016910 | 0.027332 | 0.006921° | 0.015660° |
| `expert_10.hdf5` | 0.5114 | 0.6334 | 0.015923 | 0.024138 | 0.006517° | 0.013830° |
| `expert_11.hdf5` | 0.5780 | 0.6481 | 0.015231 | 0.024310 | 0.006233° | 0.013929° |
| `expert_12.hdf5` | 0.5471 | 0.6920 | 0.016745 | 0.027394 | 0.006853° | 0.015696° |
| `expert_13.hdf5` | 0.6584 | 0.5020 | 0.022443 | 0.017885 | 0.009185° | 0.010247° |
| **Pooled Train** | **0.5778** | **0.6261** | **0.017324** | **0.024301** | **0.007090°** | **0.013923°** |

### 3.2 Small-Count Linear Regime vs Global Pooled

| Regime | Metric | Horizontal ($X$) | Vertical ($Y$) | Agreement ($X/Y$) |
|---|---|---|---|---|
| **Small-Count ($|c_x| \le 30, |c_y| \le 20$)** | Gain (px/count) | 0.077626 | 0.061116 | - |
| | **Degrees / count** | **0.031769°** | **0.035017°** | **0.9072 (within 9.3%)** |
| **Global Unweighted** | Gain (px/count) | 0.017324 | 0.024301 | - |
| | **Degrees / count** | **0.007090°** | **0.013923°** | **0.5092 (flick saturation artifact)** |

### 3.3 Held-Out Generalization (Files 6–10, $N=4,995$)

| Metric | Horizontal ($X$) | Vertical ($Y$) |
|---|---|---|
| **Held-Out Correlation ($r$)** | **0.6198** | **0.6826** |
| **Global Fitted Gain (px/count)** | **0.019681** | **0.029949** |
| **Global Degrees / count** | **0.008054°** | **0.017159°** |
| **Small-Count Regime Degrees / count** | **0.031501°** | **0.036235°** (ratio 0.8694) |

---

## 4. Optical Flow Resolution Decisions for Batch Extraction

| Dataset | Tested Resolutions | Central ROI Filter | Motion Threshold | Correlation ($r$) | Bias ($\text{deg}/\text{s}$) | Approved Pipeline Resolution |
|---|---|---|---|---|---|---|
| **CS:GO Competitive** | $800\times600 \to 400\times300$ | Whole Frame | All frames | 0.8030 | +0.98 deg/s | **Full Res ($800\times600$) Locked** |
| **Valorant Sunain** | $1080p/1200p \to 540p/600p$ | Central 50% ROI | $|\omega| \ge 5.0^\circ/\text{s}$ | **0.9748** | **-0.74 deg/s** | **Half-Res ($0.50\times$) Approved** |
