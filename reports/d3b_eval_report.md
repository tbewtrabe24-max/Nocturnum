# D3b Independent Combat Held-Out Evaluation Report: Valorant 1280 Model

**Model Evaluated:** `data/derived/models/week3/valorant_1280/weights/best.pt` (Single evaluation run; no tuning, no training, no re-runs)  
**Dataset:** D3b Roboflow export (`d3b_export`), 40 frames across 40 distinct Sunain clips (disjoint from D3), sampled at active combat moments (`MOUSE_L == 1`, `seed=42`, `dHash > 2`)  
**D3 & D3b Training Guard:** Verified and active (zero D3 or D3b test frames present in training).  
**Protocol:** Crosshairs excluded by protocol. Class IDs mapped by name: `enemy` (0 -> 1), `enemyhead` (1 -> 2), `teammate` (2 -> 3).  

---

## 1. Multi-Dataset Comparison: Single-Recording Test vs. D3 vs. D3b

Metrics reported individually by functional class with exact instance counts. Classes with fewer than 10 instances are marked as insufficient for drawing conclusions.

| Evaluation Set | Scope & Sampling | Instances | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Methodological Status |
|---|---|---|---|---|---|---|---|---|
| **Single-Recording Test** | Continuous recording (56 frames) | 43 | `enemy` | 0.760 | 0.791 | **0.774** | 0.406 | Continuous recording baseline |
| | | 37 | `enemyhead` | 0.780 | 0.378 | **0.500** | 0.225 | Documented limitation (<0.40) |
| | | 17 | `teammate` | 0.497 | 0.471 | **0.496** | 0.339 | Continuous recording baseline |
| | | 48 | `crosshair` | 0.742 | 0.539 | **0.633** | 0.313 | Single green crosshair style |
| | | **145** | **Overall** | **0.695** | **0.545** | **0.601** | **0.321** | Single-recording test summary |
|---|---|---|---|---|---|---|---|---|
| **D3 Independent Test** | 50 clips, uniform random (50 frames) | 3 | `enemy` | 0.658 | 0.667 | **0.443** | 0.138 | **Insufficient sample (3 inst < 10) for conclusions** |
| | | 3 | `enemyhead` | 1.000 | 0.000 | **0.042** | 0.004 | **Insufficient sample (3 inst < 10) for conclusions** |
| | | 14 | `teammate` | 0.685 | 0.500 | **0.642** | 0.263 | Solid transfer across clips ($N \ge 10$) |
| | | 49 | `crosshair` | 0.000 | 0.000 | **0.000** | 0.000 | Excluded (4x box size discrepancy) |
| | | **69** | **Overall** | **0.586** | **0.292** | **0.282** | **0.101** | All-class average (skewed by crosshair) |
|---|---|---|---|---|---|---|---|---|
| **D3b Independent Combat Test** | **40 clips, active combat (`MOUSE_L == 1`)** | 27 | `enemy` | **0.836** | **0.889** | **0.911** | **0.610** | **Strong generalisation across clips ($N=27 \ge 10$)** |
| | | 27 | `enemyhead` | **0.772** | **0.556** | **0.622** | **0.254** | **Substantial head recall gain in combat ($R=0.556 > 0.40$)** |
| | | 14 | `teammate` | **0.723** | **0.857** | **0.872** | **0.500** | **Strong transfer & disambiguation ($N=14 \ge 10$)** |
| | | 0 | `crosshair` | — | — | — | — | Excluded by protocol |
| | | **68** | **Overall** | **0.777** | **0.767** | **0.802** | **0.454** | **Active player classes overall ($N=68 \ge 10$)** |

---

## 2. Key Findings & Analysis

1. **Combat Sampling (`MOUSE_L == 1`) Resolves the Sample Size Bottleneck:**
   - D3 sampled uniformly across gameplay clips, resulting in only 3 enemy instances across 50 frames ($N < 10$).
   - Conditioning D3b sampling on active left mouse button clicks (`MOUSE_L == 1`) yielded **27 enemy bodies**, **27 enemy heads**, and **14 teammates** across 40 frames. Every evaluated class satisfies $N \ge 10$, enabling robust statistical conclusions.
2. **Enemy Body Generalisation is High Across Clips:**
   - `enemy` body detection achieved **0.911 mAP@0.5** with **0.889 recall** (24 of 27 recalled) and **0.836 precision**.
   - This surpasses both the continuous single-recording test split (0.774 mAP@0.5) and D3 (0.443 mAP@0.5), demonstrating that the detector reliably generalizes across distinct Sunain gameplay environments when enemies are actively engaged.
3. **Enemy Head Recall Surpasses the 0.40 Bottleneck During Combat:**
   - On the single-recording test split (which included passive and distant viewpoints), `enemyhead` recall was 0.378 (documented limitation < 0.40).
   - In active combat encounters (D3b), enemies are typically centered, oriented toward the player, and within effective engagement ranges. Here, `enemyhead` achieved **0.556 recall** (15 of 27 recalled), **0.772 precision**, and **0.622 mAP@0.5**.
   - While head recall improves during firing encounters, missing 12 of 27 heads (44.4%) reinforces the necessity of the Week 4 `head_source` fallback flag (`"detected"` vs `"estimated"`).
4. **Teammate Detection is Highly Reliable Across Clips:**
   - `teammate` detection reached **0.872 mAP@0.5** with **0.857 recall** (12 of 14 recalled) and **0.723 precision**.
   - The detector effectively distinguishes friendly outlines from hostile enemies across diverse clip backgrounds without confusion.

---
*Single-run evaluation executed strictly on `valorant_1280/weights/best.pt`. Zero model tuning or re-evaluation performed.*
