# D3 Independent Held-Out Test Evaluation Report: Valorant 1280 Model

**Model Evaluated:** `data/derived/models/week3/valorant_1280/weights/best.pt` (Single evaluation run; no tuning, no 960 run)  
**Dataset:** D3 Roboflow export (`valorant_export`), 50 frames across 50 distinct clips (`seed=42`, `dHash > 2`)  
**D3 Training Guard:** Verified and active (zero D3 or D3b test frames present in training).  

> [!WARNING]
> **Crosshair Metric Exclusion Rule:** D3 crosshair boxes were drawn about 4x larger than the training convention (mean $61.4 \times 62.3$ px vs $14.8 \times 15.6$ px, normalized $0.0320 \times 0.0546$ vs $0.0077 \times 0.0144$), so D3 crosshair results must not be reported. Headline evaluation is restricted to player classes (`enemy`, `teammate`, `enemyhead`).

---

## 1. Single-Recording vs. D3 Independent Evaluation: Class Breakdown

> **Reconciliation Note:** The single-recording test split figures below are reconciled with official logged artifacts in `data/derived/models/week3/valorant_1280/test_eval_summary.json` and `reports/week3/part06_report.md` (145 total instances: 48 crosshair, 43 enemy, 37 enemyhead, 17 teammate; crosshair mAP@0.5 = 0.633, teammate mAP@0.5 = 0.496).

Rather than headlining an unweighted all-class average (which is skewed by crosshair reticle mismatches), metrics are reported individually by functional class:

| Evaluation Set | Subset | Instances | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Notes / Methodological Status |
|---|---|---|---|---|---|---|---|---|
| **Single-Recording Test** | 56 frames | 43 | `enemy` | 0.760 | 0.791 | **0.774** | 0.406 | Continuous recording baseline |
| | | 17 | `teammate` | 0.497 | 0.471 | **0.496** | 0.339 | Continuous recording baseline |
| | | 37 | `enemyhead` | 0.780 | 0.378 | **0.500** | 0.225 | Documented limitation (<0.40) |
| | | 48 | `crosshair` | 0.742 | 0.539 | **0.633** | 0.313 | Single green crosshair style |
| | | **145** | **Overall (All)** | **0.695** | **0.545** | **0.601** | **0.321** | Single-recording test summary |
|---|---|---|---|---|---|---|---|---|
| **D3 Independent Test** | **All (50 frames)** | 3 | `enemy` | 0.658 | 0.667 | **0.443** | 0.138 | **Insufficient sample (3 inst) for firm conclusions** |
| | | 14 | `teammate` | 0.685 | 0.500 | **0.642** | 0.263 | **Solid transfer across 50 unseen clips** |
| | | 3 | `enemyhead` | 1.000 | 0.000 | **0.042** | 0.004 | **Insufficient sample (3 inst); confirms head bottleneck** |
| | | 49 | `crosshair` | 0.000 | 0.000 | **0.000** | 0.000 | Custom user reticles & 4x label size mismatch |
| | | **69** | **Overall (All)** | **0.586** | **0.292** | **0.282** | **0.101** | All-class average (skewed by crosshair 0.000) |
|---|---|---|---|---|---|---|---|---|
| **D3 Independent Test** | **1080p (25 frames)** | 2 | `enemy` | 0.478 | 0.500 | **0.247** | 0.037 | 1 of 2 enemy bodies recalled |
| | | 10 | `teammate` | 0.780 | 0.500 | **0.672** | 0.265 | 5 of 10 teammates recalled |
| | | 2 | `enemyhead` | 1.000 | 0.000 | **0.099** | 0.010 | 0 of 2 heads recalled |
| | | 24 | `crosshair` | 1.000 | 0.000 | **0.000** | 0.000 | 0 recalled at IoU >= 0.50 |
| | | **38** | **Overall (1080p)** | **0.815** | **0.250** | **0.255** | **0.078** | Native 1080p subset |
|---|---|---|---|---|---|---|---|---|
| **D3 Independent Test** | **1200p (25 frames)** | 1 | `enemy` | 0.940 | 1.000 | **0.995** | 0.597 | 1 of 1 enemy body recalled |
| | | 4 | `teammate` | 0.536 | 0.591 | **0.645** | 0.327 | 2 of 4 teammates recalled |
| | | 1 | `enemyhead` | 1.000 | 0.000 | **0.000** | 0.000 | 0 of 1 head recalled |
| | | 25 | `crosshair` | 0.000 | 0.000 | **0.000** | 0.000 | 0 recalled at IoU >= 0.50 |
| | | **31** | **Overall (1200p)** | **0.619** | **0.398** | **0.410** | **0.231** | Scaled 1200p subset |

---

## 2. Statistical Sample Size Caveats

1. **`enemy` and `enemyhead` (3 instances each):**  
   Because D3 was sampled uniformly across 50 clips without conditioning on combat, hostile enemy players appeared in only 3 of the 50 frames. With $N=3$, recalling 2 bodies yields $R=0.667$, while recalling 1 would yield $R=0.333$. These instance counts are **insufficient for drawing definitive statistical conclusions** on generalisation accuracy.
2. **`teammate` (14 instances):**  
   Friendly player detection transferred effectively to unseen clips, achieving **mAP@0.5 = 0.642** (Precision = 0.685, Recall = 0.500), exceeding the single-recording test benchmark (0.496).

---

## 3. Crosshair Box Size Discrepancy & Diagnostic Analysis

> **Policy Enforcement:** Because D3 crosshair boxes were drawn about 4x larger than the training convention ($61.4 \times 62.3$ px vs $14.8 \times 15.6$ px), D3 crosshair results must not be reported as a valid performance metric.

A dedicated diagnostic was executed without tuning to explain why crosshair mAP@0.5 scored 0.000:

| Property | Training Dataset (Kaggle Single Recording) | D3 Roboflow Export (Sunain Clips) | Ratio / Difference |
|---|---|---|---|
| **Box Width (Normalized)** | mean = `0.00771`, median = `0.00752` | mean = `0.03197`, median = `0.02518` | **4.1x wider in D3** |
| **Box Height (Normalized)** | mean = `0.01442`, median = `0.01437` | mean = `0.05462`, median = `0.04253` | **3.8x taller in D3** |
| **Pixel Dimensions (W x H)** | **~15 x 16 px** (median 14.4 x 15.5 px) | **~61 x 62 px** (median 48.3 x 47.5 px) | Annotator drew 4x looser bounding boxes |

### Empirical Low-IoU Prediction Check:
- At `conf >= 0.10`, the model made only **4 crosshair predictions** across all 50 frames, none of which were near the screen center (mean center offset: 284.9 px).
- **Explanation that fits:**
  1. *Primary Cause (Visual Domain Shift):* Sunain gameplay clips use custom, varied reticles (small white dots or customized crosshairs) differing fundamentally from the standard thick green crosshair in the training recording. The model does not fire at screen center.
  2. *Secondary Factor (Geometric IoU Bound):* Even if the model had predicted a standard 15x16 px crosshair at screen center, the theoretical maximum IoU against a 61x62 px ground-truth box is $\frac{15 \times 16}{61 \times 62} \approx 0.063$. This could never satisfy the standard $\text{IoU} \ge 0.50$ evaluation criterion.
- *Official Rescore Policy:* As instructed, D3 is **not re-scored officially**.

---

## 4. Labelling Protocol Notes
- Crosshair bloom/recoil spray was not labelled (resting reticle only).
- Through-wall teammate outlines were not labelled (physically visible players only).

---
*Single-evaluation protocol strictly maintained. D3 held-out and never trained on.*
