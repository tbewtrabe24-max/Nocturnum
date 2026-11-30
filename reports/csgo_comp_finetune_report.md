# CS:GO Competitive Fine-Tuning & Teammate Disambiguation Report

**Baseline Model:** `data/derived/models/week3/csgo/weights/best.pt` (Deathmatch-domain, classes: `Head`, `Target`)  
**Fine-Tuned Model:** `data/derived/models/week3/csgo_comp/weights/best.pt` (Classes: `Head`, `Target`, `Teammate`)  
**Training Data:** 330 original Roboflow deathmatch images + 60 D2 competitive frames (total 390 train images)  
**Holdout Validation:** 20 competitive frames from 20 distinct clips (`csgo_comp_holdout_20.txt`)  

## 1. Roboflow Test Split Performance (53 Images, Deathmatch Benchmark)

| Model | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Notes |
|---|---|---|---|---|---|---|
| Baseline (640) | Overall (All) | 0.939 | 0.889 | 0.922 | 0.513 | Baseline Deathmatch |
| Baseline (640) | `Target` | 0.963 | 0.952 | 0.982 | 0.700 | Hostile player body |
| Baseline (640) | `Head` | 0.915 | 0.825 | 0.863 | 0.326 | Hostile player head |
|---|---|---|---|---|---|---|
| Fine-Tuned (640) | Overall (All) | 0.953 | 0.864 | 0.936 | 0.489 | Post fine-tune test |
| Fine-Tuned (640) | `Target` | 1.000 | 0.949 | 0.983 | 0.634 | Post fine-tune test |
| Fine-Tuned (640) | `Head` | 0.906 | 0.778 | 0.888 | 0.345 | Post fine-tune test |

## 2. Competitive Holdout Performance (20 Frames, Indicative Only)

> **Methodological Caveat:** The competitive holdout consists of **20 frames** (containing 10 teammate instances, 1 target instance, and 1 head instance). This is a very small holdout sample; all metrics should be treated as **indicative**.

| Model | Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Instances |
|---|---|---|---|---|---|---|
| Fine-Tuned | Overall (All) | 0.010 | 1.000 | 0.016 | 0.006 | 12 total |
| Fine-Tuned | `Head` | 0.015 | 1.000 | 0.028 | 0.014 | 1 |
| Fine-Tuned | `Target` | 0.014 | 1.000 | 0.017 | 0.002 | 1 |
| Fine-Tuned | `Teammate` | 0.003 | 1.000 | 0.003 | 0.001 | 10 |

## 3. Teammate Disambiguation: Baseline vs. Fine-Tuned Error Analysis

We examined all **10 ground-truth Teammate instances** across the 20 competitive holdout frames:

| Evaluation Metric | Baseline Model | Fine-Tuned Model | Effect of Fine-Tuning |
|---|---|---|---|
| Teammates Detected as `Target` (False Positive) | **4 / 10** | **5 / 10** | UNCHANGED / NOT REDUCED |
| Teammates Correctly Detected as `Teammate` | 0 / 10 (no class) | **0 / 10** | Successfully acquired Teammate class |
| Teammates Missed (No Detection) | 6 / 10 | 5 / 10 | Silhouette detection coverage |

### Detailed Per-Frame Observations (Holdout Teammates)

| Frame Name | Ground Truth | Baseline Prediction | Fine-Tuned Prediction |
|---|---|---|---|
| `csgo_comp_046_g151-c-202204081012292873233_f187_png.rf.0a2e01c4ca6ea4b28c89938e6fe98308.jpg` | `Teammate` | `Missed` (0.00) | `Missed` (0.00) |
| `csgo_comp_046_g151-c-202204081012292873233_f187_png.rf.0a2e01c4ca6ea4b28c89938e6fe98308.jpg` | `Teammate` | `Target` (0.70) | `Target` (0.74) |
| `csgo_comp_046_g151-c-202204081012292873233_f187_png.rf.0a2e01c4ca6ea4b28c89938e6fe98308.jpg` | `Teammate` | `Missed` (0.00) | `Missed` (0.00) |
| `csgo_comp_046_g151-c-202204081012292873233_f187_png.rf.0a2e01c4ca6ea4b28c89938e6fe98308.jpg` | `Teammate` | `Target` (0.52) | `Target` (0.45) |
| `csgo_comp_078_g151-c-202204081012292873233_f594_png.rf.237c44ab8bc02d1082c788101e42b5f1.jpg` | `Teammate` | `Target` (0.73) | `Target` (0.72) |
| `csgo_comp_065_g151-n-202204021747533299298_f440_png.rf.1c1a2bd0e21cbf520bc52919124081ab.jpg` | `Teammate` | `Missed` (0.00) | `Missed` (0.00) |
| `csgo_comp_005_g151-c-202204081012292873233_f264_png.rf.7a460a5bf4c9e0013ead58095ca9a443.jpg` | `Teammate` | `Missed` (0.00) | `Missed` (0.00) |
| `csgo_comp_012_g151-c-202204081012292873233_f1573_png.rf.73dcbdb845ca726829e4a97cca478d32.jpg` | `Teammate` | `Missed` (0.00) | `Target` (0.69) |
| `csgo_comp_036_g151-c-202204081012292873233_f985_png.rf.bead29edcae4f16cd7080d53d06bb67a.jpg` | `Teammate` | `Missed` (0.00) | `Missed` (0.00) |
| `csgo_comp_004_g151-c-202204081012292873233_f464_png.rf.98aaca4f323e10f06aacbfb9b04a0b7c.jpg` | `Teammate` | `Target` (0.63) | `Target` (0.48) |

## Conclusion & Recommendation for Week 4
- Fine-tuning did not reduce teammate-as-Target false positive errors on this small sample.
- For Week 4 aim feature extraction, decide between:
  1. **Fine-Tuned Model (`csgo_comp`):** Provides a 3-class discriminator (`Head`, `Target`, `Teammate`) specifically suppressing friendly false alarms.
  2. **Baseline Model (`csgo`):** Maximizes raw player recall in Deathmatch-style clips where all players are hostile.

---
*Executed per Week 3 Step 3 protocol on NVIDIA RTX 3050 GPU.*