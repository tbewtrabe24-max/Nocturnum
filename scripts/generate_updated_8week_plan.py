"""scripts/generate_updated_8week_plan.py
Generates the updated Nocturnum 8-Week Project Plan reflecting actual progress
through Week 5 and the updated roadmap for Weeks 6-8.
Outputs:
1. Nocturnum_8_Week_Project_Plan.html
2. Nocturnum_8_Week_Project_Plan.pdf
3. Nocturnum_8Week_Project_Plan.pdf (matching original filename)
4. docs/Nocturnum_8_Week_Project_Plan.md
5. Nocturnum_8_Week_Project_Plan.md
"""

import os
import pathlib
import shutil
import subprocess

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Nocturnum — 8-Week Project Plan & Execution Roadmap (Updated)</title>
<style>
  @page {
    size: A4 portrait;
    margin: 12mm 14mm 12mm 14mm;
    @bottom-right {
      content: counter(page);
    }
  }

  * {
    box-sizing: border-box;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    color: #1e293b;
    font-size: 8.6pt;
    line-height: 1.38;
    margin: 0;
    padding: 0;
  }

  .doc-page {
    page-break-after: always;
    height: 100%;
  }
  .doc-page:last-child {
    page-break-after: auto;
  }

  /* Cover Header */
  .title-block {
    text-align: center;
    padding: 16px 0 10px 0;
  }
  .title-block h1 {
    font-size: 26pt;
    letter-spacing: 2px;
    margin-bottom: 2px;
    color: #0f172a;
    font-weight: 800;
  }
  .title-block .subtitle {
    font-size: 11pt;
    color: #475569;
    margin-bottom: 10px;
  }
  .title-block .rule {
    width: 120px;
    height: 3px;
    background: #4f46e5;
    margin: 0 auto 12px auto;
  }
  .title-block .doc-title {
    font-size: 14.5pt;
    font-weight: 700;
    color: #1e1b4b;
    margin-bottom: 4px;
  }
  .title-block .updated-badge {
    display: inline-block;
    background: #e0e7ff;
    color: #3730a3;
    font-size: 8pt;
    font-weight: 700;
    padding: 3px 12px;
    border-radius: 9999px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
  }

  /* Executive Highlight Box */
  .exec-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-left: 4px solid #4f46e5;
    border-radius: 6px;
    padding: 10px 14px;
    margin: 12px 0 14px 0;
    font-size: 8.8pt;
    color: #334155;
    line-height: 1.45;
  }

  /* Meta table */
  table.meta-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 6px;
  }
  table.meta-table td {
    padding: 7px 10px;
    border-bottom: 1px solid #e2e8f0;
    font-size: 8.6pt;
  }
  table.meta-table td.label {
    font-weight: 700;
    color: #0f172a;
    width: 25%;
  }
  table.meta-table td.value {
    color: #334155;
  }

  /* Section Header Banner */
  .section-banner {
    background: #1e1b4b;
    color: #ffffff;
    padding: 5px 10px;
    font-size: 10pt;
    font-weight: 700;
    letter-spacing: 0.4px;
    border-radius: 4px;
    margin-top: 8px;
    margin-bottom: 6px;
  }

  /* Week Title Banner */
  .week-banner {
    background: #1e1b4b;
    color: #ffffff;
    padding: 5px 10px;
    font-size: 10pt;
    font-weight: 700;
    letter-spacing: 0.3px;
    border-radius: 4px;
    margin-top: 6px;
    margin-bottom: 5px;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  .week-banner .status-tag {
    font-size: 7.2pt;
    padding: 2px 7px;
    border-radius: 4px;
    font-weight: 700;
    text-transform: uppercase;
  }
  .status-tag.approved { background: #10b981; color: #ffffff; }
  .status-tag.completed { background: #3b82f6; color: #ffffff; }
  .status-tag.provisional { background: #f59e0b; color: #ffffff; }
  .status-tag.planned { background: #64748b; color: #ffffff; }

  /* Callout boxes */
  .box-why {
    background: #fffbeb;
    border: 1px solid #fde68a;
    border-left: 3px solid #d97706;
    border-radius: 4px;
    padding: 5px 8px;
    margin: 4px 0 6px 0;
    font-size: 8.2pt;
    color: #78350f;
  }
  .box-why strong { color: #92400e; }

  .box-deliverable {
    background: #ecfdf5;
    border: 1px solid #a7f3d0;
    border-left: 3px solid #059669;
    border-radius: 4px;
    padding: 5px 8px;
    margin: 4px 0 4px 0;
    font-size: 8.2pt;
    color: #064e3b;
  }
  .box-deliverable strong { color: #047857; }

  .box-risk {
    background: #fff1f2;
    border: 1px solid #fecdd3;
    border-left: 3px solid #e11d48;
    border-radius: 4px;
    padding: 5px 8px;
    margin: 4px 0 4px 0;
    font-size: 8.2pt;
    color: #881337;
  }
  .box-risk strong { color: #be123c; }

  .box-empirical {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-left: 3px solid #16a34a;
    border-radius: 4px;
    padding: 5px 8px;
    margin: 4px 0 4px 0;
    font-size: 8.2pt;
    color: #14532d;
  }
  .box-empirical strong { color: #15803d; }

  /* Generic Table */
  table.data-table {
    width: 100%;
    border-collapse: collapse;
    margin: 4px 0 8px 0;
    font-size: 7.9pt;
  }
  table.data-table th {
    background: #0f172a;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4px 6px;
    border: 1px solid #0f172a;
  }
  table.data-table td {
    padding: 3.5px 6px;
    border: 1px solid #cbd5e1;
    color: #334155;
    vertical-align: top;
  }
  table.data-table tr:nth-child(even) {
    background: #f8fafc;
  }

  /* List styles */
  ul.task-list {
    margin: 3px 0 4px 0;
    padding-left: 15px;
  }
  ul.task-list li {
    margin-bottom: 2px;
    font-size: 8.2pt;
    color: #334155;
  }
  ul.task-list li strong {
    color: #0f172a;
  }

  .subheading {
    font-weight: 700;
    color: #0f172a;
    font-size: 8.6pt;
    margin: 4px 0 1px 0;
  }

  .next-leads {
    font-size: 7.8pt;
    color: #64748b;
    margin-top: 3px;
    font-style: italic;
  }
</style>
</head>
<body>

<!-- PAGE 1: COVER & EXECUTIVE SUMMARY -->
<div class="doc-page">
  <div class="title-block">
    <h1>NOCTURNUM</h1>
    <div class="subtitle">Video-Based Deep Learning & Anomaly Detection System for Aimbot Detection</div>
    <div class="rule"></div>
    <div class="doc-title">8-Week Project Plan & Execution Roadmap</div>
    <div style="margin-top: 6px;"><span class="updated-badge">Updated to Week 5 Execution Baseline &amp; Empirical Findings</span></div>
  </div>

  <div class="exec-box">
    <strong>Project Architecture & Core Hypothesis:</strong><br>
    Nocturnum reconstructs tick-level angular camera velocity and target-relative aiming telemetry directly from video recordings (.mp4/.mkv) of CS:GO and Valorant without client hooks or anti-cheat hooks. The pipeline extracts <strong>29 Tier-1 features</strong> (24 dimensionless kinematic ratios/rates and 5 missingness-aware target dynamics), carefully purging domain shortcuts (FPS, resolution, flow estimator, and teammate ambiguity flags).<br><br>
    The system evaluates three distinct modeling architectures:
    <ol style="margin: 3px 0 0 0; padding-left: 18px;">
      <li><strong>Unsupervised One-Class Anomaly Detection (Primary Differentiator):</strong> Isolation Forest, One-Class SVM, and Deep Autoencoders trained strictly on clean gameplay, measuring false-positive rates (FPR) on expert human aim.</li>
      <li><strong>Supervised Tabular ML:</strong> Random Forest and XGBoost classifiers trained on balanced window datasets with group-aware cross-validation.</li>
      <li><strong>Deep Sequence Models:</strong> LSTM, GRU, 1D-CNN, and Temporal Transformers trained on raw angular trajectory sequences to catch micro-corrections and linear humanized aimlock paths.</li>
    </ol>
  </div>

  <table class="meta-table">
    <tr>
      <td class="label">Use Case</td>
      <td class="value">Automated video-based cheat detection for competitive match platforms, anti-cheat auditing, and esports tournament integrity.</td>
    </tr>
    <tr>
      <td class="label">Core Motivation</td>
      <td class="value">Heuristic and signature anti-cheats (VAC, Vanguard) struggle against private, kernel-level, or 'humanized' smooth aimbots; vision-based behavioral anomaly detection provides independent server/spectator-side verification.</td>
    </tr>
    <tr>
      <td class="label">Target Games & Domains</td>
      <td class="value">CS:GO (Competitive 5v5 & Expert Aim), Valorant (Sunain Gameplay), and TeaPearce Aim-Expert (2D Benchmark). Cross-game generalization evaluated via Leave-One-Game-Out (LOGO).</td>
    </tr>
    <tr>
      <td class="label">Execution Status</td>
      <td class="value"><strong>Weeks 1–5 Fully Executed & Validated.</strong> Clean datasets curated (12,042 2s windows), cheat datasets ingested, collapsed, and capped (275 2s windows). Unit test suite: 153/153 passing. Zero models trained. Weeks 6–8 ready for training.</td>
    </tr>
    <tr>
      <td class="label">Document Purpose</td>
      <td class="value">Authoritative 8-week research milestone, empirical audit, and execution guide for thesis, advisors, and defense.</td>
    </tr>
  </table>
</div>

<!-- PAGE 2: PROJECT PHASE OVERVIEW & DATASETS -->
<div class="doc-page">
  <div class="section-banner">Project Phase Overview & Weekly Status</div>

  <table class="data-table">
    <thead>
      <tr>
        <th style="width: 7%;">Week</th>
        <th style="width: 19%;">Phase</th>
        <th style="width: 14%;">Status</th>
        <th style="width: 60%;">Primary Focus & Actual Scope Executed</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>1</strong></td>
        <td><strong>Foundation</strong></td>
        <td><span class="status-tag approved">Approved</span></td>
        <td>Environment setup (PyTorch CUDA 12.6, RTX 3050 GPU), dataset acquisition, probe verification across 3 domains, literature review, and HDF5 action telemetry inspection.</td>
      </tr>
      <tr>
        <td><strong>2</strong></td>
        <td><strong>CV Pipeline I</strong></td>
        <td><span class="status-tag approved">Approved</span></td>
        <td>Full probe of 539 clean clips (834,738 frames). Telemetry audit: discovered 49.1% recentering spike rate in Valorant mouse deltas; established continuous kinematics from optical flow only; defined game-specific central ROIs (CS:GO 4:3 vs 16:9).</td>
      </tr>
      <tr>
        <td><strong>3</strong></td>
        <td><strong>CV Pipeline II</strong></td>
        <td><span class="status-tag approved">Approved</span></td>
        <td>Trained champion detectors: CS:GO YOLOv8 nano (best.pt, mAP50=89.3%, Target=97.8%) and Valorant 1280 (best.pt, enemy mAP50=84.7%). Addressed CS:GO teammate ambiguity; evaluated D2/D3/D3b independent held-out combat benchmarks; calibrated top-20% head fallback (&alpha;=0.10).</td>
      </tr>
      <tr>
        <td><strong>4</strong></td>
        <td><strong>Reconstruction & Clean Curation</strong></td>
        <td><span class="status-tag approved">Approved</span></td>
        <td>Calibrated optical flow against mouse codebooks (0.032-0.035 deg/count empirical response). Large-displacement saturation benchmark. Extracted all 539 clean files. Spectator segment cluster extension (121 clips, 88 min excluded). Grouped leakage-free splits (CS:GO Plan A, 21 Steam IDs + 3 LOMO folds; Valorant 8 sessions; TeaPearce 45 files). Assembled 12,042 clean 2s windows. Defined 29 model features and excluded 7 domain shortcuts.</td>
      </tr>
      <tr>
        <td><strong>5</strong></td>
        <td><strong>Cheat Ingestion & Pre-Processing</strong></td>
        <td><span class="status-tag completed">Completed (Prov.)</span></td>
        <td>Ingested 21 cheat clips (32,003 CS:GO frames, 25,302 Valorant frames). Provenance CSV created (12 human-only columns unpopulated). Audited CFR atoms; identified 30-in-60 telecine duplication (collapsed 8 clips with true dt). Adopted Option B domain-specific ROIs. Sliced flow, ran YOLO inference, gated 8 overlay/menu clips to kinematics-only. Excluded montage cuts (cheat_valorant_07). Capped windows to max 35 per clip (seed=42). Assembled 275 cheat 2s windows, 167 4s windows, and 9 CS2 exploratory windows. Zero clean data alteration. Zero model training.</td>
      </tr>
      <tr>
        <td><strong>6</strong></td>
        <td><strong>Modeling I: One-Class & Baselines</strong></td>
        <td><span class="status-tag planned">Next Phase</span></td>
        <td>Train Unsupervised One-Class Anomaly Detectors (Isolation Forest, One-Class SVM, Deep Autoencoders) strictly on clean-gameplay splits. Benchmark FPR on expert human aim. Train supervised baselines (Random Forest, XGBoost) on 29 Tier-1 features with group-aware cross-validation.</td>
      </tr>
      <tr>
        <td><strong>7</strong></td>
        <td><strong>Modeling II: Sequence & Transfer</strong></td>
        <td><span class="status-tag planned">Planned</span></td>
        <td>Train Deep Sequence Models (LSTM, GRU, 1D-CNN, Temporal Transformer) on raw angular trajectory time-series. Evaluate sensitivity to micro-corrections and linear aimbot paths. Cross-game generalization testing (CS:GO &harr; Valorant) on domain-invariant kinematics.</td>
      </tr>
      <tr>
        <td><strong>8</strong></td>
        <td><strong>Evaluation, Ablation & Defense</strong></td>
        <td><span class="status-tag planned">Planned</span></td>
        <td>Cross-model evaluation on held-out test sets. Feature ablation (kinematics vs target-relative). Confound sensitivity analysis (resolution scale, telecine artifacts, static noise floors). Full limitations writeup and final capstone thesis presentation.</td>
      </tr>
    </tbody>
  </table>

  <div class="section-banner">Datasets Used in This Project (Final Audited Corpus)</div>

  <table class="data-table">
    <thead>
      <tr>
        <th style="width: 25%;">Dataset</th>
        <th style="width: 22%;">Format & Scope</th>
        <th style="width: 53%;">Role in Pipeline & Actual Usage</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>Roboflow cs-go-1zu75</strong></td>
        <td>Static images (479 imgs, 640x640, YOLOv8)</td>
        <td>Trained champion CS:GO YOLOv8 detector (best.pt) for Head and Target localization. Evaluated on 53 held-out test images.</td>
      </tr>
      <tr>
        <td><strong>Kaggle Valorant (dasunoutis)</strong></td>
        <td>Static images (620 imgs, 1920x1080, YOLOv8)</td>
        <td>Trained champion Valorant 1280 YOLOv8 detector (best.pt) for enemy, enemyhead, and teammate localization.</td>
      </tr>
      <tr>
        <td><strong>csgo_competitive_dataset (Kaggle)</strong></td>
        <td>355 video clips (800x600, 32 fps, 612k frames)</td>
        <td>Clean CS:GO baseline: Farneb&auml;ck flow, 198 train / 97 val / 60 test match-grouped splits (21 unique Steam IDs, zero player leakage) + 3 LOMO folds.</td>
      </tr>
      <tr>
        <td><strong>CS:GO Expert (meta.csv)</strong></td>
        <td>13 video clips (800x600, 32 fps, 21k frames)</td>
        <td>High-skill aim benchmark. Designated evaluation-only benchmark for False Positive Rate auditing.</td>
      </tr>
      <tr>
        <td><strong>Sunain Gameplay (Hugging Face)</strong></td>
        <td>126 video clips (1080p/1200p, 60 fps, 102k frames)</td>
        <td>Clean Valorant baseline: 8-session split (59 train / 14 val / 53 test). Continuous kinematics from optical flow; MOUSE_L combat indicators.</td>
      </tr>
      <tr>
        <td><strong>TeaPearce dataset_aim_expert</strong></td>
        <td>45 HDF5 files (280x150, 16 fps, 98k frames)</td>
        <td>Discrete mouse count codebook calibration source (fx=140, fy=100). Formally classified as separate 2D benchmark domain; 45-file split.</td>
      </tr>
      <tr>
        <td><strong>Scraped Cheat Clips Corpus</strong></td>
        <td>21 video clips (11 CS:GO, 10 Valorant, 57k frames)</td>
        <td>Provisional cheat evaluation set (275 2s windows, 167 4s windows). Pre-processed with dedup collapse, 35-window cap, and overlay gating.</td>
      </tr>
      <tr>
        <td><strong>D2 / D3 / D3b Labelled Sets</strong></td>
        <td>170 combat frames across CS:GO and Valorant</td>
        <td>Strictly held-out combat evaluation test sets for object detector field validation (D3b: 40 MOUSE_L frames at dHash &gt; 2).</td>
      </tr>
    </tbody>
  </table>
</div>

<!-- PAGE 3: WEEKS 1 & 2 -->
<div class="doc-page">
  <div class="week-banner">
    <span>WEEK 1: Foundation, Dataset Acquisition & Verification</span>
    <span class="status-tag approved">Completed & Approved (2026-10-13)</span>
  </div>

  <div class="box-why">
    <strong>Why This Week:</strong> Telemetry is reconstructed from raw video rather than direct hook APIs. Early verification of annotation formats, video decodability, and hardware capability prevents catastrophic downstream pipeline redesigns.
  </div>

  <div class="subheading">Executed Tasks & Methodology</div>
  <ul class="task-list">
    <li><strong>Scope & Architecture Locked:</strong> Confirmed CS:GO, Valorant, and TeaPearce aim-expert as the core cross-game testbed.</li>
    <li><strong>GPU Environment Configured:</strong> Pinned PyTorch CUDA 12.6, Ultralytics YOLOv8, OpenCV, scikit-learn, and XGBoost on an NVIDIA RTX 3050 Laptop GPU (6GB VRAM, AMP enabled, sync=False telemetry disabled).</li>
    <li><strong>Corpus Download & Verification:</strong> Acquired Roboflow CS:GO, Kaggle Valorant, 355 CS:GO competitive clips, 126 Sunain Valorant clips, and 45 TeaPearce HDF5 files. Built manifest.csv across all files.</li>
    <li><strong>Telemetry & Action Vector Inspection:</strong> Inspected Sunain JSON actions (discovered keys, clicks, and mouse deltas). Inspected TeaPearce HDF5 dataset_metadata action codebooks.</li>
    <li><strong>Literature Review:</strong> Reviewed GAN-Aimbots, Pearce & Zhu Counter-Strike Deathmatch, and CSKNOW papers to establish angular jerk and acceleration ratio metrics.</li>
  </ul>

  <div class="box-empirical">
    <strong>Empirical Discovery:</strong> Sunain mouse delta annotations contained non-physical &plusmn;0.6 jumps; TeaPearce action vectors contained discrete 121-bin one-hot indices. These proved direct mouse deltas cannot serve as uncalibrated ground truth without optical flow verification.
  </div>

  <div class="box-deliverable">
    <strong>Deliverable:</strong> Week 1 closeout report, dataset verification manifest, HDF5 telemetry inspector (scripts/inspect_hdf5.py), and foundational unit test suite (test_part00_scaffold.py, test_part01_probe.py).
  </div>

  <div class="next-leads">Next Week Leads Into: Frame extraction, resolution normalization, and optical-flow prototyping.</div>

  <div class="week-banner" style="margin-top: 10px;">
    <span>WEEK 2: CV Pipeline I: Frame Extraction & Optical Flow Prototyping</span>
    <span class="status-tag approved">Completed & Approved (2026-11-03)</span>
  </div>

  <div class="box-why">
    <strong>Why This Week:</strong> Raw video contains pixel matrices, not camera view angles. Optical flow converts pixel displacement into angular velocity, but must be insulated against static HUD elements, radar sweeps, and weapon sway.
  </div>

  <div class="subheading">Executed Tasks & Methodology</div>
  <ul class="task-list">
    <li><strong>Full Video Inventory Probed:</strong> Probed 539 video files (834,738 frames) across 4 domains. Handled variable frame rates (CS:GO 32 fps, Valorant 60 fps, TeaPearce 16 fps).</li>
    <li><strong>Mouse Telemetry Audit (Critical Finding):</strong> Discovered 49.14% spike rate and 70.63% sign reversal in Valorant mouse deltas, identifying hardware cursor re-centering jumps. Decided to compute continuous kinematics strictly from Farneb&auml;ck optical flow.</li>
    <li><strong>Domain-Specific Central ROIs Established:</strong>
      <ul>
        <li>Clean CS:GO (4:3 baseline, 800x600): Preset (0.20, 0.75, 0.20, 0.80) cleanly masks radar (left 20%), killfeed (right 20%), timer (top 20%), and weapon viewmodel (bottom 25%).</li>
        <li>Valorant (16:9 1080p & 16:10 1200p): Preset (0.25, 0.72, 0.25, 0.75) excludes minimap, abilities, and weapon model.</li>
      </ul>
    </li>
    <li><strong>Sobel Texture Filtering:</strong> Incorporated gradient thresholding (&nabla; &gt; 5.0) within ROI to eliminate low-texture sky/wall bias.</li>
  </ul>

  <div class="box-deliverable">
    <strong>Deliverable:</strong> Telemetry audit report, ROI verification masks, diagnostic dual-plotting curves (raw vs cleaned mouse signals), and probe test suite (test_part02_labels.py).
  </div>

  <div class="next-leads">Next Week Leads Into: Object detection training (YOLOv8) to localize enemies and compute target-relative aiming features.</div>
</div>

<!-- PAGE 4: WEEKS 3 & 4 -->
<div class="doc-page">
  <div class="week-banner">
    <span>WEEK 3: CV Pipeline II: Object Detection Training & Validation</span>
    <span class="status-tag approved">Completed & Approved (2026-11-22)</span>
  </div>

  <div class="box-why">
    <strong>Why This Week:</strong> Kinematics alone show camera rotation speed, but cannot reveal whether motion was directed toward an enemy. Distinguishing human aim from aimbots requires knowing target position, distance, and angular alignment.
  </div>

  <div class="subheading">Executed Tasks & Methodology</div>
  <ul class="task-list">
    <li><strong>CS:GO Detector Trained:</strong> YOLOv8 nano trained on 330 clean images (best.pt). Achieved <strong>mAP50 = 89.3%</strong>, Target mAP50 = 97.8%, Head mAP50 = 80.7% on held-out test split. Mean head center error = 1.62 px.</li>
    <li><strong>Valorant Detector Resolution Experiment:</strong> Trained 960px vs 1280px models on RTX 3050. Selected <strong>valorant_1280 (best.pt)</strong> based on validation performance (enemy mAP50 = 84.7% vs 74.4%). Documented head recall (&lt;0.40) as an explicit limitation requiring fallback.</li>
    <li><strong>Top-20% Head Fallback Geometry (&alpha;=0.10):</strong> Profiled head location within Target/enemy boxes. Evaluated on CS:GO test split (mean error 4.11 px / 0.74&deg;) and Valorant D3b (mean 4.45 px / 0.33&deg;); locked fallback with head_source tagging (detected vs estimated vs none).</li>
    <li><strong>Independent Field Evaluations:</strong> Exported and evaluated held-out test sets D2 (80 CS:GO frames), D3 (50 Valorant frames), and D3b (40 MOUSE_L combat frames) with strict held-out training guards.</li>
    <li><strong>CS:GO Teammate Ambiguity Policy:</strong> Deathmatch-trained detector fires on teammates in 5v5 competitive play; tagged all CS:GO competitive target features with teammate_ambiguity = True.</li>
  </ul>

  <div class="box-deliverable">
    <strong>Deliverable:</strong> Champion detector weights (csgo/weights/best.pt, valorant_1280/weights/best.pt), field evaluation reports (reports/d3_eval_report.md), and demo notebook (notebooks/week3_object_detection_demo.ipynb).
  </div>

  <div class="next-leads">Next Week Leads Into: Telemetry calibration, large-displacement flow tuning, and full clean dataset window assembly.</div>

  <div class="week-banner" style="margin-top: 10px;">
    <span>WEEK 4: Telemetry Calibration, Full Extraction & Clean Window Dataset</span>
    <span class="status-tag approved">Completed & Approved (2026-11-30)</span>
  </div>

  <div class="box-why">
    <strong>Why This Week:</strong> Optical flow pixel displacements must be calibrated to physical angular velocities (deg/s). Window datasets must be assembled with zero player/match leakage and strict quality gates before any model training occurs.
  </div>

  <div class="subheading">Executed Tasks & Methodology</div>
  <ul class="task-list">
    <li><strong>Optical Flow Calibration:</strong> Calibrated flow against discrete mouse count codebooks on TeaPearce files using anisotropic focal lengths (fx=140, fy=100); linear regime (|c| &le; 30) agreed within 9.3% (0.0318&deg; vs 0.0350&deg; / count).</li>
    <li><strong>Synthetic Displacement Saturation Benchmark:</strong> Evaluated shifts from 1 to 60 px. Discovered baseline Farneb&auml;ck saturates above 40 px (failing 200&ndash;300 deg/s flicks). Tuned large-displacement parameters (levels=5, winsize=25, poly_n=7, poly_sigma=1.5) achieving &gt;99.8% tracking accuracy. Selected domain estimators: csgo_w25_p7_s1.5 and valorant_w31_p5_s1.1.</li>
    <li><strong>Full Clean Extraction (834,738 frames):</strong> Processed all 539 files with 0 corruptions.</li>
    <li><strong>Spectator Segment Cluster Extension:</strong> Implemented rule (&ge;5 scene cuts in 10s extends to clip end); excluded 121 CS:GO clips (5,294.9s / 88.25 min, 169,436 frames). Verified 100% coverage on all 9 quality-gate-flagged clips.</li>
    <li><strong>Leakage-Free Grouped Splits:</strong> CS:GO Plan A (198 train / 97 val / 60 test, 21 unique Steam IDs, zero player leakage) + 3 LOMO folds; Valorant 8-session split; TeaPearce 45-file split. Declared TeaPearce a separate 2D domain.</li>
    <li><strong>Recomputed Clean Baselines & 29 Model Features:</strong> Recomputed baselines strictly on clean moving frames (z-score std=1.0000). Defined 24 Tier-1 kinematics + 5 missingness-aware target features in src/nocturnum/features.py; strictly excluded 7 domain shortcuts.</li>
    <li><strong>Clean Window Dataset Generated:</strong> windows_2s.parquet (12,042 windows) and windows_4s.parquet (5,774 windows).</li>
  </ul>

  <div class="box-deliverable">
    <strong>Deliverable:</strong> Clean window datasets, demo notebook (notebooks/week4_clean_dataset_demo.ipynb), summary report (reports/week4_summary.md), and unit tests (test_week4_windows.py).
  </div>

  <div class="next-leads">Next Week Leads Into: Ingesting, pre-processing, and generating matching feature windows for the cheat-labeled corpus.</div>
</div>

<!-- PAGE 5: WEEKS 5 & 6 -->
<div class="doc-page">
  <div class="week-banner">
    <span>WEEK 5: Cheat-Clip Ingestion, Pre-Processing Audits & Provisional Windows</span>
    <span class="status-tag completed">Completed (Provisional) (2026-12-01)</span>
  </div>

  <div class="box-why">
    <strong>Why This Week:</strong> Supervised comparison requires cheat examples, but raw scraped cheat videos suffer from extreme distribution shifts: telecine frame repeats, dropped frames, non-standard resolutions, and cheat UI overlays (ESP/menus).
  </div>

  <div class="subheading">Executed Tasks & Methodology</div>
  <ul class="task-list">
    <li><strong>21-Clip Cheat Corpus Ingestion:</strong> Ingested 11 CS:GO clips (32,003 frames) and 10 Valorant clips (25,302 frames). Created provenance CSV (cheat_clip_provenance.csv) with derivable properties; left 12 human-only columns unpopulated (zero invented provenance).</li>
    <li><strong>Container & Frame Rate Audit:</strong> Proved all 21 clips are CFR. Discovered 30-in-60 telecine duplication in 5 CS:GO flush clips (49%&ndash;60% duplicate frames) and dropped-frame repeats in 3 Valorant clips (11%&ndash;20%).</li>
    <li><strong>Duplicate Collapse with True Elapsed dt:</strong> Implemented deduplication collapse across the 8 affected clips. Computed flow strictly between unique frames with dt = &Delta;frame / fps_container, preserving true physical angular speeds.</li>
    <li><strong>Canonical Sizing & Domain-Specific ROIs (Option B Adopted):</strong> Resized to canonical widths (CS:GO 800px, Valorant 960px, INTER_AREA). Sliced clean 4:3 CS:GO with baseline (0.20, 0.75, 0.20, 0.80) and 16:9 cheat CS:GO with Option A (0.20, 0.70, 0.22, 0.78), cleanly clearing 16:9 recoil sway, radar, and killfeed.</li>
    <li><strong>Overlay Safety Gating:</strong> Identified 8 clips with visible ESP or cheat menus (cheat_valorant_01, 02, 04, 05, 06, 08, 10 and cheat_csgo_03); gated strictly to kinematics-only, setting target features to NaN to prevent detector snapping to cheat boxes.</li>
    <li><strong>Montage Exclusion:</strong> Spectator cluster rule cleanly identified montage editing: cheat_valorant_07 had 99.9% frames excluded (0 accepted windows).</li>
    <li><strong>Window Capping (35 Windows/Clip):</strong> Capped long showcase clips (cheat_valorant_06 and 08) at 35 windows sampled evenly across clip duration (seed=42).</li>
    <li><strong>Assembled Provisional Datasets:</strong> windows_2s_cheat.parquet (275 rows) and windows_4s_cheat.parquet (167 rows). Quarantined cheat_csgo_04 into cs2_exploratory/ (9 2s windows, 4 4s windows). Verified zero clean data alteration. Full test suite: 153/153 pass. Zero models trained.</li>
  </ul>

  <div class="box-deliverable">
    <strong>Deliverable:</strong> Provisional cheat window datasets, processing summary (reports/week5/part2_full_processing_summary.md), execution log (cheat_dataset_processing_summary.json), and unit tests (test_week5_processing.py).
  </div>

  <div class="next-leads">Next Week Leads Into: Week 6 training of unsupervised one-class anomaly detectors and provisional supervised ML baselines.</div>

  <div class="week-banner" style="margin-top: 10px;">
    <span>WEEK 6: Modeling I: One-Class Anomaly Detection & Supervised Baselines</span>
    <span class="status-tag planned">Next Phase (Target Week 6)</span>
  </div>

  <div class="box-why">
    <strong>Why This Week:</strong> One-class anomaly detection is the primary scientific differentiator over rule-based systems like VAC. It requires zero cheat labels and detects aimbots purely as out-of-distribution deviations from legitimate human aiming.
  </div>

  <div class="subheading">Planned Tasks & Execution Roadmap</div>
  <ul class="task-list">
    <li><strong>Primary Track: Unsupervised One-Class Anomaly Detectors:</strong>
      <ul>
        <li>Train Isolation Forest, One-Class SVM, Minimum Covariance Determinant (Elliptic Envelope), and Deep Feature Autoencoders strictly on clean-gameplay windows (using CS:GO Plan A match-grouped train split and Valorant session train split).</li>
        <li>Tune contamination parameters and anomaly decision thresholds strictly on clean validation splits.</li>
        <li><strong>False Positive Rate (FPR) Benchmark:</strong> Measure FPR on held-out clean test play and specifically on the CS:GO expert evaluation set (13 clips) to verify high-skill human flicks are not flagged as cheats.</li>
      </ul>
    </li>
    <li><strong>Secondary Track: Provisional Supervised ML Baselines:</strong>
      <ul>
        <li>Train Random Forest, XGBoost, and LightGBM classifiers on the 29 Tier-1 features across clean (12,042 windows) and provisional cheat (275 windows) sets.</li>
        <li><strong>Group-Aware Cross-Validation:</strong> Enforce GroupKFold on source_group (ensuring cluster_flush_4_7 and match/session IDs never leak between folds).</li>
        <li><strong>Missingness-Aware Target Handling:</strong> Route NaNs natively in XGBoost and evaluate with missingness indicators for overlay-gated and non-combat windows.</li>
      </ul>
    </li>
    <li><strong>Cross-Game Generalization Baseline:</strong> Evaluate cross-game transfer (train CS:GO &rarr; test Valorant; train Valorant &rarr; test CS:GO) using dimensionless kinematic ratios (log jerk-over-velocity, z-scores, reversal rates).</li>
  </ul>

  <div class="box-risk">
    <strong>Risk / Watch-out:</strong> Cheat-labeled volume is 275 windows vs 12,042 clean windows, and lacks same-source clean pairs. Supervised results must be reported as provisional; the unsupervised one-class FPR and AUROC curves serve as the primary finding.
  </div>

  <div class="box-deliverable">
    <strong>Deliverable for Weekly Update:</strong> Benchmark performance report for One-Class Anomaly Detectors and Supervised Baselines, ROC/PR curves, FPR analysis on expert human play, and feature importance rankings.
  </div>

  <div class="next-leads">Next Week Leads Into: Deep sequence modeling (LSTM, GRU, Transformer) on raw reconstructed angle trajectories.</div>
</div>

<!-- PAGE 6: WEEKS 7 & 8 + OPERATIONAL NOTES -->
<div class="doc-page">
  <div class="week-banner">
    <span>WEEK 7: Modeling II: Deep Sequence Models & Temporal Trajectories</span>
    <span class="status-tag planned">Planned (Target Week 7)</span>
  </div>

  <div class="box-why">
    <strong>Why This Week:</strong> Aggregated window statistics compress temporal trajectories into scalar means and percentiles. Deep sequence models test whether time-series dynamics can expose subtle, 'humanized' smooth aimbots and linear micro-corrections that aggregate statistics miss.
  </div>

  <div class="subheading">Planned Tasks & Execution Roadmap</div>
  <ul class="task-list">
    <li><strong>Trajectory Sequence Formulation:</strong> Extract multi-step temporal kinematic sequences (length T = 60&ndash;120 frames at 60Hz) containing raw normalized motion vectors (norm_med_dx, norm_med_dy, norm_mag, nominal_ang_speed, reversal_rate).</li>
    <li><strong>Deep Architecture Implementation:</strong>
      <ul>
        <li>Recurrent Baselines: Bi-directional LSTM and GRU networks with temporal attention mechanisms.</li>
        <li>Convolutional & Attention Models: 1D Temporal Convolutional Networks (TCN) and lightweight Temporal Transformers.</li>
        <li>Self-Supervised / Contrastive Pretraining: Evaluate sequence autoencoder loss on clean trajectories before fine-tuning.</li>
      </ul>
    </li>
    <li><strong>Sensitivity to Micro-Corrections:</strong> Test whether sequence models detect unnatural constant-velocity segments, sharp linear inflection points, and zero-jerk snapping.</li>
    <li><strong>Cross-Game Generalization Testing:</strong> Train sequence models on CS:GO and evaluate zero-shot on Valorant trajectories to verify learned physical aiming invariants.</li>
    <li><strong>Incorporate Human Provenance Annotations:</strong> If user fills claimed_cheat_type and cheat_strength in provenance CSV, break down detection sensitivity across cheat sub-types (aimlock, smooth aim assist, triggerbot).</li>
  </ul>

  <div class="box-deliverable">
    <strong>Deliverable for Weekly Update:</strong> Sequence model benchmark report, training loss/convergence curves, attention weight visualizations over flick-and-stop trajectories, and cross-game sequence generalization metrics.
  </div>

  <div class="next-leads">Next Week Leads Into: Week 8 consolidates all model families into the final unified evaluation, ablation study, and capstone presentation.</div>

  <div class="week-banner" style="margin-top: 10px;">
    <span>WEEK 8: Final Evaluation, Confound Ablation & Defense Deliverables</span>
    <span class="status-tag planned">Planned (Target Week 8)</span>
  </div>

  <div class="box-why">
    <strong>Why This Week:</strong> The central research question&mdash;which modeling family provides the most reliable, generalizable video-based aimbot detection without flagging skilled human players&mdash;must be synthesized rigorously and defended against real-world video confounds.
  </div>

  <div class="subheading">Planned Tasks & Execution Roadmap</div>
  <ul class="task-list">
    <li><strong>Unified Benchmark Comparison:</strong> Compare all three model families (Unsupervised One-Class, Tabular Supervised ML, and Deep Sequence Models) on held-out clean test sets, expert benchmarks, and provisional cheat sets.</li>
    <li><strong>Rigorous Feature Ablation Study:</strong>
      <ul>
        <li>Kinematics-Only (24 features) vs Target-Relative (5 features) vs Combined (29 features).</li>
        <li>Dimensionless Ratios (log jerk/vel, z-scores) vs Dimensional Speeds (deg/s).</li>
        <li>Ablation of YOLO Head Source (detected vs estimated vs none).</li>
      </ul>
    </li>
    <li><strong>Video Confound & Robustness Audit:</strong> Measure model error correlation against video encoding resolution (720p vs 1080p), scale factor, compression artifacts, static flow noise floors, and telecine duplicate cadences.</li>
    <li><strong>Exhaustive Limitations Defense Writeup:</strong>
      <ul>
        <li>Provisional nature of scraped cheat clips lacking paired same-source clean recordings.</li>
        <li>Single-creator Valorant clean baseline (Sunain) vs multi-creator cheat montages.</li>
        <li>TeaPearce 2D clicking benchmark boundary (calibration vs gameplay transfer).</li>
        <li>CS2 exploratory status (Source 2 engine and HUD changes).</li>
      </ul>
    </li>
    <li><strong>Final Deliverables Compilation:</strong> Final research thesis report (PDF), executive slide presentation, and standalone reproducible Jupyter demonstration notebook.</li>
  </ul>

  <div class="box-deliverable">
    <strong>Deliverable for Weekly Update:</strong> Final Capstone Research Report, slide deck presentation, and open-source demonstration notebook.
  </div>

  <div class="section-banner" style="margin-top: 10px;">Operational Notes for Project Execution</div>
  <ul style="margin: 4px 0 0 0; padding-left: 16px; font-size: 8.1pt; color: #475569;">
    <li><strong>Professor / Advisor Updates:</strong> Each week's Deliverable box provides a self-contained summary suitable for direct weekly status reporting.</li>
    <li><strong>Clean Baseline Primacy:</strong> Clean window datasets and leakage-free splits are frozen; no model training may modify data/derived/windows/.</li>
    <li><strong>Provisional Label Integrity:</strong> All cheat detection metrics remain provisional until verified same-source clean clips are ingested.</li>
    <li><strong>Zero Codebook Guessing:</strong> Ground truth calibrations and provenance fields remain empirical and uninvented.</li>
  </ul>
</div>

</body>
</html>
"""


def generate_markdown(html_path: pathlib.Path, md_path: pathlib.Path):
    """Generates a clean markdown companion file."""
    md_content = """# Nocturnum — 8-Week Project Plan & Execution Roadmap

**Updated:** Week 5 Execution Baseline & Empirical Findings (2026-12-01)  
**Status:** Weeks 1–5 Fully Executed & Validated; Weeks 6–8 Ready for Modeling  
**Test Suite:** 153 / 153 Passing (`pytest`)

---

## Executive Summary & Core Hypothesis

Nocturnum reconstructs tick-level angular camera velocity and target-relative aiming telemetry directly from video recordings (`.mp4`/`.mkv`) of CS:GO and Valorant without client hooks or anti-cheat hooks. The pipeline extracts **29 Tier-1 features** (24 dimensionless kinematic ratios/rates and 5 missingness-aware target dynamics), carefully purging domain shortcuts (FPS, resolution, flow estimator, and teammate ambiguity flags).

The system evaluates three distinct modeling architectures:
1. **Unsupervised One-Class Anomaly Detection (Primary Differentiator):** Isolation Forest, One-Class SVM, and Deep Autoencoders trained strictly on clean gameplay, measuring false-positive rates (FPR) on expert human aim.
2. **Supervised Tabular ML:** Random Forest and XGBoost classifiers trained on balanced window datasets with group-aware cross-validation.
3. **Deep Sequence Models:** LSTM, GRU, 1D-CNN, and Temporal Transformers trained on raw angular trajectory sequences to catch micro-corrections and linear humanized aimlock paths.

---

## Project Phase Overview & Weekly Status

| Week | Phase | Status | Primary Focus & Actual Scope Executed |
|---|---|---|---|
| **1** | **Foundation** | **APPROVED** | Environment setup (PyTorch CUDA 12.6, RTX 3050 GPU), dataset acquisition, probe verification across 3 domains, literature review, and HDF5 action telemetry inspection. |
| **2** | **CV Pipeline I** | **APPROVED** | Full probe of 539 clean clips (834,738 frames). Telemetry audit: discovered 49.1% recentering spike rate in Valorant mouse deltas; established continuous kinematics from optical flow only; defined game-specific central ROIs (CS:GO 4:3 vs 16:9). |
| **3** | **CV Pipeline II** | **APPROVED** | Trained champion detectors: CS:GO YOLOv8 nano (`best.pt`, mAP50=89.3%, Target=97.8%) and Valorant 1280 (`best.pt`, enemy mAP50=84.7%). Addressed CS:GO teammate ambiguity; evaluated D2/D3/D3b independent held-out combat benchmarks; calibrated top-20% head fallback (&alpha;=0.10). |
| **4** | **Reconstruction & Clean Curation** | **APPROVED** | Calibrated optical flow against mouse codebooks (0.032-0.035 deg/count empirical response). Large-displacement saturation benchmark. Extracted all 539 clean files. Spectator segment cluster extension (121 clips, 88 min excluded). Grouped leakage-free splits (CS:GO Plan A, 21 Steam IDs + 3 LOMO folds; Valorant 8 sessions; TeaPearce 45 files). Assembled 12,042 clean 2s windows. Defined 29 model features and excluded 7 domain shortcuts. |
| **5** | **Cheat Ingestion & Pre-Processing** | **COMPLETED (PROVISIONAL)** | Ingested 21 cheat clips (32,003 CS:GO frames, 25,302 Valorant frames). Provenance CSV created (12 human-only columns unpopulated). Audited CFR atoms; identified 30-in-60 telecine duplication (collapsed 8 clips with true dt). Adopted Option B domain-specific ROIs. Sliced flow, ran YOLO inference, gated 8 overlay/menu clips to kinematics-only. Excluded montage cuts (`cheat_valorant_07`). Capped windows to max 35 per clip (`seed=42`). Assembled 275 cheat 2s windows, 167 4s windows, and 9 CS2 exploratory windows. Zero clean data alteration. Zero model training. |
| **6** | **Modeling I: One-Class & Baselines** | **PLANNED (NEXT)** | Train Unsupervised One-Class Anomaly Detectors (Isolation Forest, One-Class SVM, Deep Autoencoders) strictly on clean-gameplay splits. Benchmark FPR on expert human aim. Train supervised baselines (Random Forest, XGBoost) on 29 Tier-1 features with group-aware cross-validation. |
| **7** | **Modeling II: Sequence & Transfer** | **PLANNED** | Train Deep Sequence Models (LSTM, GRU, 1D-CNN, Temporal Transformer) on raw angular trajectory time-series. Evaluate sensitivity to micro-corrections and linear aimbot paths. Cross-game generalization testing (CS:GO &harr; Valorant) on domain-invariant kinematics. |
| **8** | **Evaluation, Ablation & Defense** | **PLANNED** | Cross-model evaluation on held-out test sets. Feature ablation (kinematics vs target-relative). Confound sensitivity analysis (resolution scale, telecine artifacts, static noise floors). Full limitations writeup and final capstone thesis presentation. |

---

## Datasets Used in This Project (Final Audited Corpus)

| Dataset | Format & Scope | Role in Pipeline & Actual Usage |
|---|---|---|
| **Roboflow cs-go-1zu75** | Static images (479 imgs, 640x640, YOLOv8) | Trained champion CS:GO YOLOv8 detector (`best.pt`) for Head and Target localization. Evaluated on 53 held-out test images. |
| **Kaggle Valorant (dasunoutis)** | Static images (620 imgs, 1920x1080, YOLOv8) | Trained champion Valorant 1280 YOLOv8 detector (`best.pt`) for enemy, enemyhead, and teammate localization. |
| **csgo_competitive_dataset (Kaggle)** | 355 video clips (800x600, 32 fps, 612k frames) | Clean CS:GO baseline: Farnebäck flow, 198 train / 97 val / 60 test match-grouped splits (21 unique Steam IDs, zero player leakage) + 3 LOMO folds. |
| **CS:GO Expert (meta.csv)** | 13 video clips (800x600, 32 fps, 21k frames) | High-skill aim benchmark. Designated evaluation-only benchmark for False Positive Rate auditing. |
| **Sunain Gameplay (Hugging Face)** | 126 video clips (1080p/1200p, 60 fps, 102k frames) | Clean Valorant baseline: 8-session split (59 train / 14 val / 53 test). Continuous kinematics from optical flow; MOUSE_L combat indicators. |
| **TeaPearce dataset_aim_expert** | 45 HDF5 files (280x150, 16 fps, 98k frames) | Discrete mouse count codebook calibration source ($f_x=140, f_y=100$). Formally classified as separate 2D benchmark domain; 45-file split. |
| **Scraped Cheat Clips Corpus** | 21 video clips (11 CS:GO, 10 Valorant, 57k frames) | Provisional cheat evaluation set (275 2s windows, 167 4s windows). Pre-processed with dedup collapse, 35-window cap, and overlay gating. |
| **D2 / D3 / D3b Labelled Sets** | 170 combat frames across CS:GO and Valorant | Strictly held-out combat evaluation test sets for object detector field validation (D3b: 40 MOUSE_L frames at dHash > 2). |

---

## Detailed Weekly Execution & Forward Roadmap

### Week 1: Foundation, Dataset Acquisition & Verification (APPROVED)
- **Scope & Architecture:** Established CS:GO, Valorant, and TeaPearce aim-expert as target domains.
- **GPU Setup:** PyTorch CUDA 12.6, Ultralytics YOLOv8, OpenCV on NVIDIA RTX 3050 Laptop GPU (6GB VRAM).
- **Probed Corpus:** Roboflow CS:GO, Kaggle Valorant, 355 CS:GO competitive clips, 126 Sunain clips, 45 TeaPearce HDF5 files.
- **Telemetry Analysis:** Discovered non-physical jumps in Sunain raw mouse annotations and discrete binning in TeaPearce actions.

### Week 2: CV Pipeline I: Frame Extraction & Optical Flow Prototyping (APPROVED)
- **Video Probing:** Probed all 539 clean clips (834,738 frames).
- **Telemetry Audit:** Discovered 49.14% spike rate and 70.63% sign reversal in Valorant mouse deltas (cursor re-centering jumps); continuous kinematics derived from optical flow only.
- **Central ROIs:** Clean CS:GO 4:3 baseline `(0.20, 0.75, 0.20, 0.80)`; Valorant `(0.25, 0.72, 0.25, 0.75)` masking radar, killfeed, timer, and viewmodels.
- **Sobel Texture Mask:** &nabla; > 5.0 to suppress low-texture sky/wall noise.

### Week 3: CV Pipeline II: Object Detection Training & Validation (APPROVED)
- **CS:GO Detector:** YOLOv8 nano (`best.pt`, mAP50=89.3%, Target=97.8%, Head=80.7%). Mean head center error = 1.62 px.
- **Valorant Detector:** Selected `valorant_1280` (`best.pt`, enemy mAP50=84.7%). Documented head recall (<0.40) limitation.
- **Top-20% Head Fallback:** Profiled head location within Target/enemy boxes (&alpha;=0.10); evaluated on test split (CS:GO 4.11 px / 0.74&deg;, Valorant D3b 4.45 px / 0.33&deg;); tagged `head_source`.
- **Field Evaluations:** Evaluated held-out test sets D2, D3, and D3b (40 MOUSE_L frames). Tagged CS:GO competitive with `teammate_ambiguity = True`.

### Week 4: Telemetry Calibration, Full Extraction & Clean Window Dataset (APPROVED)
- **Flow Calibration:** Calibrated against discrete mouse count codebooks on TeaPearce files ($f_x=140, f_y=100$); linear regime agreed within 9.3% (0.0318&deg; vs 0.0350&deg; / count).
- **Large-Displacement Saturation Benchmark:** Tuned parameters (`csgo_w25_p7_s1.5` and `valorant_w31_p5_s1.1`) resolving saturation on 200–300 deg/s flicks (>99.8% accuracy up to 60+ px).
- **Full Clean Extraction:** Batch-extracted all 539 files (834,738 frames).
- **Spectator Cut Extension:** Excluded 121 CS:GO clips (5,294.9s / 88.25 min, 169,436 frames); covered 100% of quality-gate-flagged clips.
- **Grouped Leakage-Free Splits:** CS:GO Plan A (198 train / 97 val / 60 test, 21 Steam IDs) + 3 LOMO folds; Valorant 8 sessions; TeaPearce 45 files.
- **Clean Window Dataset:** Generated `windows_2s.parquet` (12,042 windows) and `windows_4s.parquet` (5,774 windows) with 29 Tier-1 features and 7 excluded domain shortcuts.

### Week 5: Cheat-Clip Ingestion, Pre-Processing Audits & Provisional Windows (COMPLETED / PROVISIONAL)
- **21-Clip Cheat Ingestion:** 11 CS:GO clips (32,003 frames) and 10 Valorant clips (25,302 frames). Populated `cheat_clip_provenance.csv` (12 human-only columns unpopulated).
- **CFR & Frame Duplication Audit:** Audited CFR atoms. Identified 30-in-60 telecine duplication in 5 CS:GO flush clips (49%–60%) and dropped frames in 3 Valorant clips (11%–20%).
- **Deduplication Collapse:** Collapsed 8 clips using true elapsed $dt = \Delta\text{frame} / fps_{\text{container}}$, preserving physical angular velocities.
- **Domain-Specific ROIs (Option B Adopted):** Clean 4:3 CS:GO retains `(0.20, 0.75, 0.20, 0.80)`; 16:9 cheat CS:GO uses Option A `(0.20, 0.70, 0.22, 0.78)`. Canonical widths: CS:GO 800px, Valorant 960px (`cv2.INTER_AREA`).
- **Overlay Safety Gating:** 8 clips with visible ESP or menus gated to kinematics-only; target features set to NaN.
- **Montage Exclusion:** `cheat_valorant_07` had 99.9% frames excluded by cut cluster rule (0 windows).
- **35-Window Cap:** Capped long clips (`cheat_valorant_06` and `08`) at 35 windows sampled evenly across clip duration (`seed=42`).
- **Assembled Provisional Windows:** `windows_2s_cheat.parquet` (275 rows) and `windows_4s_cheat.parquet` (167 rows). Quarantined `cheat_csgo_04` into `cs2_exploratory/` (9 2s windows, 4 4s windows). Zero clean data alteration. Zero model training. 153/153 tests pass.

### Week 6: Modeling I: One-Class Anomaly Detection & Supervised Baselines (NEXT PHASE)
- **Primary Track (Unsupervised One-Class Anomaly Detectors):**
  - Train Isolation Forest, One-Class SVM, Minimum Covariance Determinant, and Deep Feature Autoencoders strictly on clean-gameplay windows (CS:GO Plan A match-grouped train split and Valorant session train split).
  - Tune anomaly thresholds strictly on clean validation splits.
  - Measure False Positive Rate (FPR) on clean held-out test play and the CS:GO expert evaluation set (13 clips) to verify high-skill human flicks are not flagged as cheats.
- **Secondary Track (Provisional Supervised ML Baselines):**
  - Train Random Forest, XGBoost, and LightGBM classifiers on the 29 Tier-1 features across clean (12,042 windows) and provisional cheat (275 windows) sets.
  - Enforce GroupKFold on `source_group` (`cluster_flush_4_7` and match/session IDs never leak between folds).
  - Missingness-aware target handling: native NaN routing in XGBoost / missingness indicators.
- **Cross-Game Transfer Baseline:** Evaluate cross-game transfer (train CS:GO &rarr; test Valorant; train Valorant &rarr; test CS:GO) using dimensionless kinematic ratios.

### Week 7: Modeling II: Deep Sequence Models & Temporal Trajectories (PLANNED)
- **Trajectory Sequence Formulation:** Extract multi-step temporal kinematic sequences (length $T = 60\dots120$ frames at 60Hz) containing raw normalized motion vectors (`norm_med_dx`, `norm_med_dy`, `norm_mag`, `nominal_ang_speed`, `reversal_rate`).
- **Deep Sequence Architectures:**
  - Bi-directional LSTM and GRU networks with temporal attention mechanisms.
  - 1D Temporal Convolutional Networks (TCN) and Temporal Transformers.
  - Self-supervised sequence autoencoder pretraining on clean trajectories.
- **Sensitivity to Micro-Corrections:** Test detection against unnatural constant-velocity segments, sharp linear inflection points, and zero-jerk snapping.
- **Cross-Game Generalization:** Evaluate zero-shot cross-game transfer to verify learned physical aiming invariants.
- **Sub-Type Breakdown:** Incorporate human provenance annotations when completed and evaluate sub-types (aimlock, smooth aim assist, triggerbot).

### Week 8: Final Evaluation, Confound Ablation & Defense Deliverables (PLANNED)
- **Unified Benchmark:** Cross-model comparison across all 3 families (One-Class, Supervised ML, Deep Sequence) on held-out test sets.
- **Feature Ablation Study:** Kinematics-only vs Target-relative vs Combined; dimensionless ratios vs raw speeds; YOLO head source ablation.
- **Confound Sensitivity Audit:** Error analysis against resolution scale factor (800px vs 960px), telecine duplicate cadences, compression artifacts, and static noise floors.
- **Exhaustive Limitations Defense:** Document provisional cheat labels lacking same-source clean pairs, single-creator Valorant baseline (Sunain), 2D TeaPearce aim benchmark boundary, and CS2 exploratory status.
- **Final Deliverables:** Final research thesis report (PDF), executive slide presentation, and standalone open-source Jupyter demonstration notebook.

---

## Operational Notes for Project Execution

1. **Professor / Advisor Updates:** Each week's Deliverable box provides a self-contained summary suitable for direct weekly status reporting.
2. **Clean Baseline Primacy:** Clean window datasets and leakage-free splits are frozen; no model training may modify `data/derived/windows/`.
3. **Provisional Label Integrity:** All cheat detection metrics remain provisional until verified same-source clean clips are ingested.
4. **Zero Codebook Guessing:** Ground truth calibrations and provenance fields remain empirical and uninvented.
"""
    with md_path.open("w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"Generated markdown: {md_path}")


def main():
    print("Generating updated 8-Week Project Plan...")
    html_path = _REPO_ROOT / "Nocturnum_8_Week_Project_Plan.html"
    pdf_path_1 = _REPO_ROOT / "Nocturnum_8_Week_Project_Plan.pdf"
    pdf_path_2 = _REPO_ROOT / "Nocturnum_8Week_Project_Plan.pdf"
    md_path = _REPO_ROOT / "docs" / "Nocturnum_8_Week_Project_Plan.md"
    md_root = _REPO_ROOT / "Nocturnum_8_Week_Project_Plan.md"

    # 1. Write HTML
    with html_path.open("w", encoding="utf-8") as f:
        f.write(HTML_TEMPLATE)
    print(f"Generated HTML: {html_path}")

    # 2. Write Markdown
    generate_markdown(html_path, md_path)
    generate_markdown(html_path, md_root)

    # 3. Compile PDF using Chrome Headless
    chrome_exe = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    if not os.path.exists(chrome_exe):
        chrome_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

    print(f"Compiling PDF via headless browser: {chrome_exe}...")
    cmd = [
        chrome_exe,
        "--headless",
        "--no-sandbox",
        "--disable-gpu",
        f"--print-to-pdf={pdf_path_1}",
        str(html_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Warning: PDF compilation returned {res.returncode}")
        print("Stdout:", res.stdout)
        print("Stderr:", res.stderr)
    else:
        print(f"Successfully compiled PDF: {pdf_path_1} ({pdf_path_1.stat().st_size} bytes)")
        # Copy to original filename as well
        shutil.copyfile(pdf_path_1, pdf_path_2)
        print(f"Updated original filename: {pdf_path_2} ({pdf_path_2.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
