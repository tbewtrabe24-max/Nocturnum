# Week 4 Full Dataset Feature Extraction QC Report

**Generated:** 2026-11-28T10:13:25.289889  
**Overall Status:** ✅ **PASS**

## 1. Inventory Summary & Storage

| Domain | Clips | Frames | Output Size | Estimator ID | Estimator Status |
|---|---|---|---|---|---|
| **valorant** | 126 | 143,180 | 23.27 MB | `valorant_w31_p5_s1.1` | ✅ Match |
| **teapearce** | 45 | 44,955 | 8.59 MB | `teapearce_w25_p7_s1.5` | ✅ Match |
| **csgo_expert** | 13 | 34,268 | 3.87 MB | `csgo_w25_p7_s1.5` | ✅ Match |
| **csgo_competitive** | 355 | 612,335 | 81.82 MB | `csgo_w25_p7_s1.5` | ✅ Match |
| **TOTAL** | **539** | **834,738** | **117.56 MB (0.115 GB)** | — | — |

## 2. Failures and Skips

- **Failed clips count:** 0
- **Skipped clips count:** 0
- **Verification:** Zero clip failures or decoding crashes across all 539 items.

## 3. Clip Flag Shares (low_texture, scene_cut, static_period)

| Domain | Metric | `low_texture` (%) | `scene_cut` (%) | `static_period` (%) |
|---|---|---|---|---|
| **valorant** | Mean ± Std | 0.69% ± 1.83% | 0.03% ± 0.07% | 36.33% ± 14.52% |
| | Median [Min, Max] | 0.00% [0.0%, 12.6%] | 0.00% [0.0%, 0.5%] | 32.82% [14.5%, 96.0%] |
| **teapearce** | Mean ± Std | 0.04% ± 0.24% | 0.17% ± 0.18% | 8.09% ± 2.17% |
| | Median [Min, Max] | 0.00% [0.0%, 1.6%] | 0.10% [0.0%, 0.8%] | 7.51% [4.0%, 12.5%] |
| **csgo_expert** | Mean ± Std | 0.00% ± 0.00% | 0.00% ± 0.00% | 53.87% ± 1.72% |
| | Median [Min, Max] | 0.00% [0.0%, 0.0%] | 0.00% [0.0%, 0.0%] | 53.80% [51.0%, 57.1%] |
| **csgo_competitive** | Mean ± Std | 2.04% ± 3.13% | 0.42% ± 0.56% | 47.16% ± 10.55% |
| | Median [Min, Max] | 0.78% [0.0%, 27.8%] | 0.29% [0.0%, 7.7%] | 46.42% [22.7%, 92.3%] |

## 4. Flag Outliers (> 3 Standard Deviations from Domain Mean)

Detected **22** clips with flag rates exceeding 3 standard deviations from domain baseline:

| Domain | Clip ID | Flag | Clip Value | Domain Mean ± Std | Z-Score |
|---|---|---|---|---|---|
| **valorant** | `val_clip_44_1768095394771` | `low_texture_pct` | **12.57%** | 0.69% ± 1.83% | **6.5σ** |
| **valorant** | `val_clip_5_1767756632858` | `low_texture_pct` | **10.38%** | 0.69% ± 1.83% | **5.3σ** |
| **valorant** | `val_clip_11_1768093066145` | `scene_cut_pct` | **0.51%** | 0.03% ± 0.07% | **6.6σ** |
| **valorant** | `val_clip_13_1767845513977` | `scene_cut_pct` | **0.30%** | 0.03% ± 0.07% | **3.8σ** |
| **valorant** | `val_clip_33_1768094623447` | `scene_cut_pct` | **0.26%** | 0.03% ± 0.07% | **3.2σ** |
| **valorant** | `val_clip_37_1768094934337` | `static_period_pct` | **89.93%** | 36.33% ± 14.52% | **3.7σ** |
| **valorant** | `val_clip_9_1767991923243` | `static_period_pct` | **95.97%** | 36.33% ± 14.52% | **4.1σ** |
| **teapearce** | `teapearce_hdf5_aim_july2021_expert_19` | `low_texture_pct` | **1.60%** | 0.04% ± 0.24% | **6.6σ** |
| **teapearce** | `teapearce_hdf5_aim_july2021_expert_19` | `scene_cut_pct` | **0.80%** | 0.17% ± 0.18% | **3.5σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220402212855368210429_de_dust2_round21_ct_tick_233350_238390_player_76561198398574836` | `low_texture_pct` | **11.91%** | 2.04% ± 3.13% | **3.2σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220402212855368210429_de_dust2_round4_ct_tick_32569_39638_player_76561198346885297` | `low_texture_pct` | **17.17%** | 2.04% ± 3.13% | **4.8σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220402212855368210429_de_dust2_round7_t_tick_66519_74890_player_76561198370068025` | `low_texture_pct` | **14.81%** | 2.04% ± 3.13% | **4.1σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220408101229287323360_de_dust2_round19_ct_tick_167238_171931_player_76561198862743777` | `low_texture_pct` | **14.69%** | 2.04% ± 3.13% | **4.0σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220408101229287323360_de_dust2_round25_ct_tick_238676_244620_player_76561199229368469` | `low_texture_pct` | **11.52%** | 2.04% ± 3.13% | **3.0σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220408101229287323360_de_dust2_round7_t_tick_54494_62820_player_76561198325928293` | `low_texture_pct` | **16.26%** | 2.04% ± 3.13% | **4.5σ** |
| **csgo_competitive** | `csgo_comp_g151-n-20220402174753329929803_de_dust2_round15_t_tick_105929_111151_player_76561199050197969` | `low_texture_pct` | **27.84%** | 2.04% ± 3.13% | **8.2σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220402212855368210429_de_dust2_round5_ct_tick_39646_45139_player_76561198346885297` | `scene_cut_pct` | **7.69%** | 0.42% ± 0.56% | **13.0σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220408101229287323360_de_dust2_round19_ct_tick_167238_172555_player_76561198325928293` | `scene_cut_pct` | **2.26%** | 0.42% ± 0.56% | **3.3σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220408101229287323360_de_dust2_round23_t_tick_215628_218782_player_76561198271595372` | `scene_cut_pct` | **2.29%** | 0.42% ± 0.56% | **3.3σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220402212855368210429_de_dust2_round14_t_tick_151104_153207_player_76561198398574836` | `static_period_pct` | **84.19%** | 47.16% ± 10.55% | **3.5σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220402212855368210429_de_dust2_round5_ct_tick_39646_45139_player_76561198346885297` | `static_period_pct` | **92.31%** | 47.16% ± 10.55% | **4.3σ** |
| **csgo_competitive** | `csgo_comp_g151-c-20220408101229287323360_de_dust2_round23_t_tick_215628_217870_player_76561198143868310` | `static_period_pct` | **84.08%** | 47.16% ± 10.55% | **3.5σ** |

## 5. Feature Distribution Comparison: Full Population vs. Smoke Subset

### Domain Group: CSGO

- **Sample size:** Full = 368 clips (646,603 frames) vs Smoke = 20 clips (36,065 frames)
- **Zero Flow Fraction:** Full = 23.44% vs Smoke = 22.60%
- **Static Period %:** Full = 46.43% vs Smoke = 48.99%
- **Low Texture %:** Full = 1.95% vs Smoke = 2.63%
- **Scene Cut %:** Full = 0.34% vs Smoke = 0.25%

| Feature | Metric | Smoke Subset | Full Population | Ratio (Full / Smoke) |
|---|---|---|---|---|
| `norm_mag` | Mean | 0.0040 | 0.0043 | 1.08 |
| | Median | 0.0006 | 0.0007 | — |
| | P95 | 0.0202 | 0.0215 | — |
| `norm_med_dx` | Mean | -0.0001 | 0.0000 | -0.17 |
| | Median | 0.0000 | 0.0000 | — |
| | P95 | 0.0076 | 0.0091 | — |
| `norm_med_dy` | Mean | -0.0001 | -0.0001 | 0.42 |
| | Median | 0.0000 | 0.0000 | — |
| | P95 | 0.0029 | 0.0033 | — |
| `nominal_ang_speed_deg_s` | Mean | 14.6296 | 15.7640 | 1.08 |
| | Median | 2.0210 | 2.5590 | — |
| | P95 | 74.1734 | 78.6620 | — |
| `clip_jerk_over_vel` | Mean | 1229.7098 | 1203.5796 | 0.98 |
| | Median | 202.5495 | 199.4469 | — |
| | P95 | 4328.5826 | 4050.9440 | — |
| `clip_log_jerk_over_vel` | Mean | 4.5624 | 4.5933 | 1.01 |
| | Median | 5.3159 | 5.3005 | — |
| | P95 | 8.3732 | 8.3070 | — |
| `clip_peak_over_med` | Mean | 1.1846 | 1.2482 | 1.05 |
| | Median | 0.1728 | 0.2189 | — |
| | P95 | 5.8702 | 6.0761 | — |
| `clip_reversal_rate` | Mean | 0.3288 | 0.2996 | 0.91 |
| | Median | 0.0000 | 0.0000 | — |
| | P95 | 2.0000 | 2.0000 | — |

### Domain Group: VALORANT

- **Sample size:** Full = 126 clips (143,180 frames) vs Smoke = 20 clips (21,408 frames)
- **Zero Flow Fraction:** Full = 4.84% vs Smoke = 2.93%
- **Static Period %:** Full = 35.59% vs Smoke = 37.71%
- **Low Texture %:** Full = 0.68% vs Smoke = 0.74%
- **Scene Cut %:** Full = 0.02% vs Smoke = 0.04%

| Feature | Metric | Smoke Subset | Full Population | Ratio (Full / Smoke) |
|---|---|---|---|---|
| `norm_mag` | Mean | 0.0026 | 0.0027 | 1.04 |
| | Median | 0.0010 | 0.0010 | — |
| | P95 | 0.0112 | 0.0115 | — |
| `norm_med_dx` | Mean | 0.0000 | 0.0001 | — |
| | Median | 0.0000 | 0.0000 | — |
| | P95 | 0.0064 | 0.0073 | — |
| `norm_med_dy` | Mean | -0.0001 | -0.0001 | 1.40 |
| | Median | -0.0000 | -0.0000 | — |
| | P95 | 0.0016 | 0.0014 | — |
| `nominal_ang_speed_deg_s` | Mean | 22.3727 | 23.2462 | 1.04 |
| | Median | 8.2760 | 8.6080 | — |
| | P95 | 96.6702 | 99.4781 | — |
| `clip_jerk_over_vel` | Mean | 2508.5406 | 2046.9024 | 0.82 |
| | Median | 859.9224 | 768.5784 | — |
| | P95 | 8865.6340 | 7149.6043 | — |
| `clip_log_jerk_over_vel` | Mean | 6.2924 | 6.1955 | 0.98 |
| | Median | 6.7580 | 6.6459 | — |
| | P95 | 9.0900 | 8.8750 | — |
| `clip_peak_over_med` | Mean | 1.1695 | 1.2286 | 1.05 |
| | Median | 0.4474 | 0.4846 | — |
| | P95 | 4.9827 | 5.1629 | — |
| `clip_reversal_rate` | Mean | 0.1792 | 0.1835 | 1.02 |
| | Median | 0.0000 | 0.0000 | — |
| | P95 | 1.0000 | 1.0000 | — |

### Domain Group: TEAPEARCE

- **Sample size:** Full = 45 clips (44,955 frames) vs Smoke = 5 clips (4,995 frames)
- **Zero Flow Fraction:** Full = 2.92% vs Smoke = 3.76%
- **Static Period %:** Full = 8.09% vs Smoke = 7.17%
- **Low Texture %:** Full = 0.04% vs Smoke = 0.00%
- **Scene Cut %:** Full = 0.17% vs Smoke = 0.18%

| Feature | Metric | Smoke Subset | Full Population | Ratio (Full / Smoke) |
|---|---|---|---|---|
| `norm_mag` | Mean | 0.0165 | 0.0153 | 0.93 |
| | Median | 0.0114 | 0.0109 | — |
| | P95 | 0.0497 | 0.0458 | — |
| `norm_med_dx` | Mean | -0.0024 | -0.0014 | 0.57 |
| | Median | -0.0000 | 0.0000 | — |
| | P95 | 0.0293 | 0.0273 | — |
| `norm_med_dy` | Mean | -0.0001 | -0.0001 | 1.75 |
| | Median | 0.0000 | 0.0000 | — |
| | P95 | 0.0173 | 0.0171 | — |
| `nominal_ang_speed_deg_s` | Mean | 30.2220 | 28.0722 | 0.93 |
| | Median | 20.8650 | 19.9790 | — |
| | P95 | 90.8126 | 83.7091 | — |
| `clip_jerk_over_vel` | Mean | 566.4758 | 589.2380 | 1.04 |
| | Median | 131.1653 | 131.0077 | — |
| | P95 | 1868.3411 | 2362.8800 | — |
| `clip_log_jerk_over_vel` | Mean | 4.8483 | 4.8596 | 1.00 |
| | Median | 4.8841 | 4.8829 | — |
| | P95 | 7.5334 | 7.7681 | — |
| `clip_peak_over_med` | Mean | 1.3106 | 1.2564 | 0.96 |
| | Median | 0.9074 | 0.9011 | — |
| | P95 | 3.9448 | 3.7096 | — |
| `clip_reversal_rate` | Mean | 0.5660 | 0.5318 | 0.94 |
| | Median | 0.0000 | 0.0000 | — |
| | P95 | 3.0000 | 3.0000 | — |

## 6. Flow Estimator Validation

Confirmed estimator IDs matched exact per-domain approved configurations:
- **valorant**: `['valorant_w31_p5_s1.1']` (Expected `valorant_w31_p5_s1.1`) -> **PASS**
- **teapearce**: `['teapearce_w25_p7_s1.5']` (Expected `teapearce_w25_p7_s1.5`) -> **PASS**
- **csgo_expert**: `['csgo_w25_p7_s1.5']` (Expected `csgo_w25_p7_s1.5`) -> **PASS**
- **csgo_competitive**: `['csgo_w25_p7_s1.5']` (Expected `csgo_w25_p7_s1.5`) -> **PASS**

*End of QC Report.*