"""scripts/build_presentation_deck.py
Reworked v2 editorial ML student-research presentation template for Nocturnum.
Design language:
- Deep Obsidian (#0B1120) architectural cover & executive closing slide with subtle
  dot-grid geometry and crisp luminous indigo/teal accents.
- Paper-clean (#FFFFFF / #F8FAFC) content slides with left structural accent bar,
  guaranteed single-line editorial titles (zero orphan wraps), top progress bar,
  custom inline SVG diagrams, asymmetric magazine layouts, and embedded 300-DPI charts.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
PRES_DIR = _REPO_ROOT / "reports" / "presentation"
FIGS_DIR = PRES_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

CHROME_EXE = pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
EDGE_EXE = pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def copy_qualitative_figures() -> None:
    """Copy existing verified qualitative figures into reports/presentation/figs/ (originals untouched)."""
    src_cal = _REPO_ROOT / "reports" / "figs" / "week4" / "teapearce_binned_flow_vs_count_tuned.png"
    src_out = _REPO_ROOT / "reports" / "week6" / "inspection" / "clean_test_outlier_20feat_g151-n-202204021747533299_42.0s.png"
    if src_cal.is_file():
        shutil.copy2(src_cal, FIGS_DIR / "qual_flow_calibration.png")
    if src_out.is_file():
        shutil.copy2(src_out, FIGS_DIR / "qual_outlier_contact_sheet.png")


WORKFLOW_STEPS = ["Motivation", "Data", "CV & Flow", "Benchmark", "Source Shift", "Gate", "Roadmap"]


def stepper_html(active_idx: int) -> str:
    items = []
    for idx, label in enumerate(WORKFLOW_STEPS):
        cls = "st-done" if idx < active_idx else ("st-active" if idx == active_idx else "st-idle")
        items.append(f'<span class="st-item {cls}">{label}</span>')
    return '<div class="stepper">' + '<span class="st-dot">·</span>'.join(items) + "</div>"


def slide_chrome(
    chapter_num: str,
    kicker: str,
    title: str,
    active_idx: int,
    slide_num: int,
    body_html: str,
    accent: str = "#4F46E5",
) -> str:
    pct = round((slide_num / 12.0) * 100.0, 1)
    return f"""
<section class="slide content-slide">
  <div class="left-rail" style="background: {accent};"></div>
  <header class="slide-header">
    <div class="hdr-left">
      <div class="kicker-row">
        <span class="chap-badge" style="background: {accent}15; color: {accent}; border-color: {accent}33;">{chapter_num}</span>
        <span class="kicker">{kicker}</span>
      </div>
      <h2 class="slide-title">{title}</h2>
    </div>
    {stepper_html(active_idx)}
  </header>
  <div class="slide-body">
    {body_html}
  </div>
  <footer class="slide-footer">
    <div class="ftr-left">
      <strong>NOCTURNUM</strong>
      <span class="ftr-sep">|</span>
      <span>Video-Only Aimbot Anomaly Detection</span>
    </div>
    <div class="ftr-right">
      <div class="prog-track"><div class="prog-fill" style="width: {pct}%; background: {accent};"></div></div>
      <span class="mono">{slide_num:02d} / 12</span>
    </div>
  </footer>
</section>
"""


def build_html() -> str:
    slides = []

    # ── SLIDE 1: DARK OBSIDIAN EDITORIAL COVER ────────────────────────────────
    slides.append("""
<section class="slide dark-cover">
  <div class="cover-glow-1"></div>
  <div class="cover-glow-2"></div>
  <div class="cover-inner">
    <div class="cover-top">
      <div class="cover-tag-group">
        <span class="dark-pill pill-ind">ML RESEARCH PRESENTATION</span>
        <span class="dark-pill pill-tl">WEEKS 1–6 EXECUTED</span>
        <span class="dark-pill pill-amb">W6 PART 4 IN PROGRESS TODAY</span>
      </div>
      <span class="mono dark-ver">169 / 169 TESTS PASSING</span>
    </div>

    <div class="cover-hero">
      <div class="hero-kicker">NON-INVASIVE GAMEPLAY TELEMETRY &amp; ANOMALY DETECTION</div>
      <h1 class="hero-title">NOCTURNUM</h1>
      <div class="hero-bar"></div>
      <p class="hero-sub">
        Detecting Aim-Assist Purely From Gameplay Video via Calibrated Optical-Flow Kinematics<br/>
        and Unsupervised One-Class Learning Across CS:GO and Valorant
      </p>
    </div>

    <div class="cover-stats">
      <div class="cs-item">
        <div class="cs-num">834,738</div>
        <div class="cs-lbl">Clean Frames Extracted (539 Files)</div>
      </div>
      <div class="cs-item">
        <div class="cs-num">12,042</div>
        <div class="cs-lbl">Leakage-Free Clean 2s Windows</div>
      </div>
      <div class="cs-item">
        <div class="cs-num teal-txt">0.00%</div>
        <div class="cs-lbl">CS:GO Expert IF FPR @1% (0/330)</div>
      </div>
      <div class="cs-item">
        <div class="cs-num">20</div>
        <div class="cs-lbl">Primary Scale-Invariant Kinematics</div>
      </div>
    </div>

    <div class="cover-flow">
      <div class="cf-step"><span class="cf-n">01</span><div><strong>Raw Gameplay</strong><small>MP4 / HDF5</small></div></div>
      <div class="cf-arr">→</div>
      <div class="cf-step"><span class="cf-n">02</span><div><strong>CV &amp; Flow</strong><small>Farnebäck + YOLOv8</small></div></div>
      <div class="cf-arr">→</div>
      <div class="cf-step"><span class="cf-n">03</span><div><strong>Kinematics</strong><small>20 Ratio Features</small></div></div>
      <div class="cf-arr">→</div>
      <div class="cf-step"><span class="cf-n">04</span><div><strong>One-Class ML</strong><small>IF · EE · OCSVM · AE</small></div></div>
      <div class="cf-arr">→</div>
      <div class="cf-step cf-wip"><span class="cf-n">05</span><div><strong>Confound Gate</strong><small>Part 4 Today</small></div></div>
    </div>
  </div>
</section>
""")

    # ── SLIDE 2: MOTIVATION & RESEARCH WORKFLOW (INLINE SVG ARCHITECTURE) ────
    slides.append(slide_chrome(
        "01", "MOTIVATION & RESEARCH HYPOTHESIS",
        "Why Nocturnum? Video-Only Aimbot Detection Without Client Hooks",
        active_idx=0, slide_num=2, accent="#4F46E5",
        body_html="""
        <div class="grid-asym-left">
          <div class="col-stack">
            <div class="callout-hero">
              <div class="ch-label">PROBLEM STATEMENT</div>
              <p class="body-p">
                Kernel anti-cheats (Vanguard, FACEIT AC) require invasive <strong>ring-0 drivers</strong>,
                cannot audit tournament VODs or replay files post-hoc, and are blind to external DMA or
                computer-vision hardware aimbots that never touch game memory.
              </p>
            </div>
            <div class="editorial-block">
              <div class="eb-title">Core Research Hypothesis</div>
              <p class="body-p">
                Legitimate human aiming obeys biomechanical motor-control invariants (ballistic acceleration,
                overshoot correction, micro-jitter). Reconstructing tick-level angular camera velocity purely
                from <strong>optical flow</strong> allows <strong>clean-only one-class models</strong> to flag
                non-human trajectories without overfitting to known cheat signatures.
              </p>
            </div>
            <div class="principles-row">
              <div class="p-chip"><strong>Zero Hooks</strong><span>Standard MP4/MKV only</span></div>
              <div class="p-chip"><strong>Clean-Only Train</strong><span>No cheat label leakage</span></div>
              <div class="p-chip"><strong>7 Shortcuts Purged</strong><span>Enforced by pytest</span></div>
            </div>
          </div>

          <div class="col-stack">
            <div class="challenge-card ch-ind">
              <div class="cc-head"><span class="cc-idx">C1</span><strong>Corrupted Raw Mouse Telemetry</strong></div>
              <p class="small-p">
                Valorant mouse logs exhibited <strong>49.14%</strong> cursor re-centering spikes
                (<strong>70.63%</strong> immediate sign reversals; <em>r</em> = −0.0023). Continuous kinematics
                must be reconstructed solely from calibrated dense optical flow.
              </p>
            </div>
            <div class="challenge-card ch-teal">
              <div class="cc-head"><span class="cc-idx">C2</span><strong>The "Pro-Player Paradox"</strong></div>
              <p class="small-p">
                Anti-cheat models fail in practice if they flag elite human flicks. We audit false-positive
                rates on a dedicated held-out <code>csgo_expert</code> high-skill aim benchmark (330 windows).
              </p>
            </div>
            <div class="challenge-card ch-amb">
              <div class="cc-head"><span class="cc-idx">C3</span><strong>Codec &amp; Source Confounds</strong></div>
              <p class="small-p">
                Scraped cheat videos differ in bitrate, 16:9 vs 4:3 geometry, overlays/ESP, and 30-in-60
                telecine frames. Strict validation gates prevent mistaking compression artifacts for cheats.
              </p>
            </div>
          </div>
        </div>
        """
    ))

    # ── SLIDE 3: CORPUS & DATA ENGINEERING ────────────────────────────────────
    slides.append(slide_chrome(
        "02", "MULTI-DOMAIN CORPUS & DATA ENGINEERING",
        "Audited 539 Clean Files (834,738 Frames) Into Leakage-Free Splits",
        active_idx=1, slide_num=3, accent="#0D9488",
        body_html="""
        <div class="grid-chart-main">
          <div class="fig-panel">
            <img src="figs/fig01_corpus_splits.png" alt="Corpus Splits" class="fit-img"/>
          </div>
          <div class="col-stack">
            <div class="stat-strip-2">
              <div class="ss-box"><span class="ss-v">834,738</span><span class="ss-l">Clean Frames (0 Failures)</span></div>
              <div class="ss-box"><span class="ss-v">12,042</span><span class="ss-l">Clean 2s Windows (5,774 4s)</span></div>
            </div>
            <div class="editorial-card">
              <div class="eb-title">Leakage-Free Grouping &amp; Quality Gates</div>
              <ul class="clean-list">
                <li><strong>CS:GO Competitive:</strong> 21 unique Steam IDs split by match (198 / 97 / 60 clips) + 3 LOMO folds; zero player leakage.</li>
                <li><strong>Valorant &amp; TeaPearce:</strong> 8-session Valorant split (Sunain); TeaPearce modeled strictly as separate 2D domain (45 files).</li>
                <li><strong>Spectator Cut-Cluster Rule:</strong> <code>&ge;5</code> cuts in 10s extended to clip end, purging 121 CS:GO clips (88.25 min) &amp; montage <code>cheat_valorant_07</code>.</li>
                <li><strong>Telecine Collapse &amp; Cap:</strong> Collapsed 30-in-60 duplicates (8 cheat + 1 exploratory clean) using true <code>dt</code>; capped at 35 windows/clip (<code>seed=42</code>).</li>
              </ul>
            </div>
          </div>
        </div>
        """
    ))

    # ── SLIDE 4: CV & FLOW CALIBRATION ────────────────────────────────────────
    slides.append(slide_chrome(
        "03", "CV PIPELINE, FLOW CALIBRATION & FEATURE SPACE",
        "Tuned Farnebäck Flow (>99.8% at 60 px) & 20-Feature Kinematic Space",
        active_idx=2, slide_num=4, accent="#4F46E5",
        body_html="""
        <div class="grid-top-chart">
          <div class="fig-panel-wide">
            <img src="figs/fig02_yolo_and_flow.png" alt="YOLOv8 and Conditioning" class="fit-img"/>
          </div>
          <div class="grid-3">
            <div class="mini-ed-card mec-ind">
              <div class="mec-h">Large-Displacement Flow</div>
              <p class="small-p">
                Baseline Farnebäck collapsed at <code>&ge;40 px</code> (200–300°/s flicks). Tuned pyramid
                (<code>levels=5, winsize=25</code>) tracks <strong>&gt;99.8%</strong> up to 60+ px and agrees
                within <strong>9.3%</strong> of TeaPearce mouse counts (0.0318° vs 0.0350°/count).
              </p>
            </div>
            <div class="mini-ed-card mec-teal">
              <div class="mec-h">YOLOv8 Target &amp; Head Detection</div>
              <p class="small-p">
                CS:GO <code>best.pt</code> reaches <strong>92.2%</strong> test mAP@50 (1.62 px head error).
                Valorant <code>1280</code> reaches <strong>77.4%</strong> enemy mAP@50; low head recall (37.8%)
                is handled via top-20% fallback (<code>&alpha;=0.10</code>, 4.1–4.5 px error) + <code>head_source</code>.
              </p>
            </div>
            <div class="mini-ed-card mec-rose">
              <div class="mec-h">20-Feature Space &amp; Conditioning</div>
              <p class="small-p">
                Primary set: <strong>20 scale-invariant kinematics</strong> (<code>without_zscores</code>, post-hoc);
                24-feat &amp; 29-feat kept as ablations. Dropping 2 collinear speed/mag features reduces Elliptic
                Envelope condition number by <strong>&gt;4 orders of magnitude</strong> (9.32×10⁷ → 1,533).
              </p>
            </div>
          </div>
        </div>
        """
    ))

    # ── SLIDE 5: WEEK 6 CLEAN BENCHMARK ───────────────────────────────────────
    slides.append(slide_chrome(
        "04", "WEEK 6 CLEAN ONE-CLASS BENCHMARK",
        "Validation-Calibrated One-Class Detectors Hold Clean FPR Near 1%",
        active_idx=3, slide_num=5, accent="#4F46E5",
        body_html="""
        <div class="grid-chart-main">
          <div class="fig-panel">
            <img src="figs/fig03_week6_clean_fpr.png" alt="Clean Test FPR" class="fit-img"/>
          </div>
          <div class="col-stack">
            <div class="callout-strip cs-ind">
              <strong>Strict Single-Evaluation Discipline:</strong> Models trained strictly on clean train splits
              (<code>seed=42</code>); thresholds tuned on clean validation only; test splits evaluated <strong>once</strong>.
            </div>
            <table class="acad-table">
              <thead>
                <tr><th>Domain (Test n)</th><th>IF @1%</th><th>EE @1%</th><th>OCSVM</th><th>AE @1%</th></tr>
              </thead>
              <tbody>
                <tr><td><strong>CS:GO Comp.</strong> (1,037)</td><td class="hi-cell">2.12%</td><td>2.03%</td><td class="warn-cell">4.34%</td><td>1.83%</td></tr>
                <tr><td><strong>Valorant</strong> (823)</td><td class="hi-cell">1.34%</td><td>2.31%</td><td>0.73%</td><td>0.85%</td></tr>
                <tr><td><strong>TeaPearce</strong> (485)</td><td class="hi-cell">1.44%</td><td>1.24%</td><td>1.65%</td><td>1.03%</td></tr>
              </tbody>
            </table>
            <div class="editorial-card">
              <div class="eb-title">Post-Hoc Selection &amp; Integrity Audit</div>
              <p class="small-p">
                <strong>Primary:</strong> Isolation Forest (20-feat) · <strong>2nd Baseline:</strong> Elliptic Envelope.
                OCSVM &amp; Autoencoder retained as source-shift diagnostics. All 44 saved models SHA-256 verified
                in <code>models_manifest.json</code> with zero stale 24-feature leakage.
              </p>
            </div>
          </div>
        </div>
        """
    ))

    # ── SLIDE 6: LOMO & CLIP RULES ────────────────────────────────────────────
    slides.append(slide_chrome(
        "05", "CROSS-MATCH GENERALIZATION & CLIP RULES",
        "CS:GO LOMO Averages 1.21% FPR; M=5 Rule Stabilizes Clip Alarms",
        active_idx=3, slide_num=6, accent="#0D9488",
        body_html="""
        <div class="grid-top-chart">
          <div class="fig-panel-wide">
            <img src="figs/fig04_lomo_stability.png" alt="LOMO and Clip Rules" class="fit-img"/>
          </div>
          <div class="grid-3">
            <div class="mini-ed-card mec-ind">
              <div class="mec-h">3-Fold Match Generalization</div>
              <p class="small-p">
                Across matches M1 (3,682 win), M2 (2,577 win), and M3 (1,037 win), <strong>Isolation Forest</strong>
                averages <strong>1.21%</strong> FPR @1% (0.38%–2.12%) and <strong>Elliptic Envelope</strong>
                averages <strong>1.05%</strong> (1.08% de-collinearized).
              </p>
            </div>
            <div class="mini-ed-card mec-teal">
              <div class="mec-h">Autoencoder Seed Stability</div>
              <p class="small-p">
                Enforcing a fixed 32–16 bottleneck across 3 seeds (42, 101, 2024) resolved an earlier Fold 1
                discrepancy (4.92% → 1.83%), yielding consistent LOMO mean FPR of <strong>0.90%–1.55%</strong>
                (mean 1.18%).
              </p>
            </div>
            <div class="mini-ed-card mec-amb">
              <div class="mec-h">Clip-Level Decision Rule</div>
              <p class="small-p">
                Naive top-1 window flagging inflates CS:GO test clip FPR to <strong>63.04%</strong> (29/46 @5%).
                A validation-tuned count rule (<strong>M=5 windows @5%</strong>) cuts test clip FPR to
                <strong>10.87%</strong> (5/46) and achieves <strong>0.00%</strong> (0/13) on expert clips.
              </p>
            </div>
          </div>
        </div>
        """
    ))

    # ── SLIDE 7: PRO-PLAYER PARADOX ───────────────────────────────────────────
    slides.append(slide_chrome(
        "06", "HEADLINE FINDING · THE PRO-PLAYER PARADOX",
        "Isolation Forest Hits 0.00% Expert FPR While SVM & AE Collapse",
        active_idx=4, slide_num=7, accent="#E11D48",
        body_html="""
        <div class="grid-top-chart">
          <div class="fig-panel-wide">
            <img src="figs/fig05_expert_source_shift.png" alt="Expert Source Shift" class="fit-img"/>
          </div>
          <div class="grid-2">
            <div class="editorial-card ec-teal">
              <div class="eb-title">Pipeline-Artifact Audit Rules Out Codec Bias</div>
              <p class="small-p">
                <code>csgo_expert</code> (13 clips, 330 win) and <code>csgo_competitive</code> share identical
                <strong>800×600</strong> resolution and constant <strong>32.0 fps</strong> (<code>dt std = 0.0 ms</code>).
                The large shift in <code>log_jerk_over_vel</code> (<strong>Cohen's d = −4.84</strong>) and
                <code>clip_acc_mean</code> (<strong>d = +1.62</strong>) reflects continuous mechanical aim-map tracking—not
                a container or pipeline artifact.
              </p>
            </div>
            <div class="editorial-card ec-ind">
              <div class="eb-title">Why Tree Isolation Resists Behavioral Shift</div>
              <p class="small-p">
                <strong>OCSVM (32.1%)</strong> and <strong>Autoencoder (90.6%)</strong> learn tight joint density
                manifolds; sustained acceleration pushes expert tracking outside the manifold (AE #1 MSE = 1.835).
                <strong>Isolation Forest (0.00% @1%, 3.64% @5%)</strong> uses orthogonal marginal cuts—because expert
                values stay within physiological maximums, acceleration perturbation shift is near-zero (<code>&Delta;=0.00056</code>).
              </p>
            </div>
          </div>
        </div>
        """
    ))

    # ── SLIDE 8: VALIDATION GATE & CONFOUND AUDIT ─────────────────────────────
    slides.append(slide_chrome(
        "07", "SCIENTIFIC RIGOR · VALIDATION GATE & CONFOUNDS",
        "Why Cheat Scoring Is Gated: Encoding Nuisances Split 20/20 Clips",
        active_idx=5, slide_num=8, accent="#D97706",
        body_html="""
        <div class="grid-chart-main">
          <div class="fig-panel">
            <img src="figs/fig06_nuisance_confounds.png" alt="Nuisance Confounds" class="fit-img"/>
            <div class="fig-cap">
              Confound Size Diagnostic Only (zero ML models trained; zero AUROC/FPR/accuracy).
              With <strong>N = 1</strong> clean source group per game, group-aware CV is impossible on the clean side.
            </div>
          </div>
          <div class="col-stack">
            <div class="gate-box">
              <div class="gb-head"><span class="gb-pill">GATE: NOT MET</span><strong>Strict Pre-Evaluation Hold</strong></div>
              <ul class="clean-list" style="margin-top:6px;">
                <li><strong>Condition (a) — NOT MET:</strong> <code>0</code> same-source clean clips; <code>data/clean_clips/</code> has only <strong>1 video/game</strong> (253 exploratory 2s windows — pipeline check only, <em>not evidence of detection</em>).</li>
                <li><strong>Condition (b) — NOT MET:</strong> Cheat <code>creator_channel</code> filled (21/21: 3 CS:GO + 8 Valorant creators; <code>flush1–7</code> unified under <code>Gaming Flavorz</code>), but <code>cheat_csgo_01..02</code> repeat platform <code>cs2tracker</code> (needs <code>unknown_cs2tracker</code>) and clean CSV is 0/20.</li>
              </ul>
            </div>
            <div class="editorial-card">
              <div class="eb-title">Read-Only Label-Evidence Audit</div>
              <p class="small-p">
                <code>label_evidence</code> is blank on all 21 cheat rows. Flagged <code>cheat_csgo_01</code> &amp;
                <code>02</code> (generic Overwatch landing page) and <code>cheat_csgo_04</code> (Reddit complaint,
                quarantined CS2) as <strong>WEAK_EVIDENCE</strong>.
              </p>
            </div>
          </div>
        </div>
        """
    ))

    # ── SLIDE 9: QUALITATIVE VERIFICATION ─────────────────────────────────────
    slides.append(slide_chrome(
        "08", "QUALITATIVE & CALIBRATION VERIFICATION",
        "Flow Calibration & Visual Outlier Inspection Confirm Clean Signal",
        active_idx=4, slide_num=9, accent="#0D9488",
        body_html="""
        <div class="grid-2">
          <div class="qual-panel">
            <div class="qp-head">A. Tuned Optical Flow vs Discrete Mouse Counts (TeaPearce)</div>
            <div class="qp-img"><img src="figs/qual_flow_calibration.png" alt="Flow Calibration" class="fit-img"/></div>
            <p class="small-p" style="margin-top:8px;">
              Binned Farnebäck flow vs mouse codebook counts confirms linear tracking up to ~100 counts
              (<code>0.0318°</code> vs <code>0.0350°/count</code>, within 9.3%), validating physical velocity
              reconstruction before anomaly modeling.
            </p>
          </div>
          <div class="qual-panel">
            <div class="qp-head">B. Top Clean-Test Outlier Contact Sheet (20-Feat Isolation Forest)</div>
            <div class="qp-img"><img src="figs/qual_outlier_contact_sheet.png" alt="Outlier Inspection" class="fit-img"/></div>
            <p class="small-p" style="margin-top:8px;">
              Visual audit of top clean-test outliers (shown: #2 score <code>0.6993</code> vs 1% threshold
              <code>0.6301</code>) confirms rapid high-skill flicks and spawn micro-adjustments—not scene cuts,
              HUD glitches, or static artifacts. Early round windows (<code>t &lt; 3s</code>) are only 10% of top-20.
            </p>
          </div>
        </div>
        """
    ))

    # ── SLIDE 10: OVERALL CONCLUSIONS ─────────────────────────────────────────
    slides.append(slide_chrome(
        "09", "OVERALL RESEARCH CONCLUSIONS (WEEKS 1–6)",
        "Four Core Takeaways Established Before Cheat-vs-Clean Evaluation",
        active_idx=6, slide_num=10, accent="#4F46E5",
        body_html="""
        <div class="grid-2x2">
          <div class="concl-card cc-1">
            <div class="cc-top"><span class="cc-num">01</span><span class="cc-metric">&gt;99.8% @ 60 px</span></div>
            <div class="eb-title">Video-Only Kinematics Are Empirically Viable</div>
            <p class="body-p">
              Tuned large-displacement Farnebäck flow paired with domain-specific ROIs and Sobel texture masks
              recovers calibrated angular velocity purely from pixels—eliminating reliance on client hooks or
              noisy mouse logs.
            </p>
          </div>
          <div class="concl-card cc-2">
            <div class="cc-top"><span class="cc-num">02</span><span class="cc-metric">0.00% Expert FPR</span></div>
            <div class="eb-title">Isolation Forest Solves the High-Skill FPR Barrier</div>
            <p class="body-p">
              Achieves <strong>0.00% FPR @1%</strong> (<strong>3.64% @5%</strong>) on <code>csgo_expert</code>
              and <strong>1.21%</strong> CS:GO LOMO mean FPR, while manifold models collapse under expert
              tracking shift (OCSVM <strong>32.1%</strong>, Autoencoder <strong>90.6%</strong>).
            </p>
          </div>
          <div class="concl-card cc-3">
            <div class="cc-top"><span class="cc-num">03</span><span class="cc-metric">|Cliff's &delta;| = 1.00</span></div>
            <div class="eb-title">Confound Auditing Must Precede Detection Claims</div>
            <p class="body-p">
              Single-source clean controls produce <strong>20/20 disjoint separation</strong> on bitrate (Valorant)
              and FPS (CS:GO) alone. Enforcing multi-source, bitrate-overlapping clean controls prevents invalid
              AUROC driven by codec noise.
            </p>
          </div>
          <div class="concl-card cc-4">
            <div class="cc-top"><span class="cc-num">04</span><span class="cc-metric">169 / 169 Pytest</span></div>
            <div class="eb-title">Auditable, Leak-Free ML Engineering Foundation</div>
            <p class="body-p">
              Candidate frozen 20-feature config (<code>configs/week6_frozen.yaml</code>), SHA-256 verified
              44-model manifest, runtime cheat-path safety guards, and extended provenance validator ready
              for immediate Part 4 execution.
            </p>
          </div>
        </div>
        """
    ))

    # ── SLIDE 11: REMAINING WORK (TODAY + WEEKS 7-8) ──────────────────────────
    slides.append(slide_chrome(
        "10", "FUTURE WORK · IN PROGRESS TODAY & WEEKS 7–8",
        "Unlocking Week 6 Part 4 Today, Followed by Deep Sequence Models",
        active_idx=6, slide_num=11, accent="#D97706",
        body_html="""
        <div class="grid-asym-left">
          <div class="today-panel">
            <div class="tp-header"><span class="tp-pill">IN PROGRESS TODAY</span><strong>Unlocking &amp; Executing Week 6 Part 4</strong></div>
            <div class="tp-step">
              <div class="tp-num">1</div>
              <div>
                <strong>Lock Frozen Config &amp; Rules</strong>
                <p class="small-p">Confirm <code>configs/week6_frozen.yaml</code>, adopt 18-feature de-collinearized Elliptic Envelope (condition # <code>1,533</code>), and lock <code>M=5</code> clip decision rule.</p>
              </div>
            </div>
            <div class="tp-step">
              <div class="tp-num">2</div>
              <div>
                <strong>Satisfy Gate Conditions (a) &amp; (b)</strong>
                <p class="small-p">Add <code>&ge;3</code> independent bitrate-matched clean YouTube sources/game (2,500–6,500 kbps, 60 fps 16:9 + same-creator pairs where available), set <code>unknown_cs2tracker</code>, and fill <code>label_evidence</code>.</p>
              </div>
            </div>
            <div class="tp-step">
              <div class="tp-num">3</div>
              <div>
                <strong>Run Single-Shot Frozen Evaluation &amp; Tabular Baselines</strong>
                <p class="small-p">Score frozen IF &amp; EE on cheat vs multi-source clean controls (group-aware AUROC, clip recall @1%/5% FPR, weak-evidence stratified ablation) + RF/XGBoost under <code>GroupKFold</code>.</p>
              </div>
            </div>
          </div>

          <div class="col-stack">
            <div class="editorial-card ec-ind">
              <div class="badge-row"><span class="w-pill wp-ind">WEEK 7 · PLANNED</span><strong>Deep Sequence Models &amp; Cross-Game Transfer</strong></div>
              <ul class="clean-list" style="margin-top:6px;">
                <li><strong>Temporal Trajectories:</strong> Train Bi-LSTM, GRU, 1D-TCN, and Temporal Transformers on raw 60 Hz angular motion sequences (<code>T = 60–120</code> frames).</li>
                <li><strong>Micro-Correction Sensitivity:</strong> Detect linear humanized aimlock paths and constant-velocity snaps missed by window-level summary statistics.</li>
                <li><strong>Zero-Shot Cross-Game Transfer:</strong> Evaluate <code>CS:GO &harr; Valorant</code> generalization on scale-invariant kinematic invariants.</li>
              </ul>
            </div>
            <div class="editorial-card ec-teal">
              <div class="badge-row"><span class="w-pill wp-teal">WEEK 8 · PLANNED</span><strong>Unified Benchmark, Ablations &amp; Defense</strong></div>
              <ul class="clean-list" style="margin-top:6px;">
                <li>Cross-family benchmark: One-Class vs Supervised Tabular vs Deep Sequence.</li>
                <li>Feature ablations (20 vs 24 vs 29 features) &amp; confound sensitivity audit.</li>
                <li>Final capstone thesis report and standalone reproducible demo notebook.</li>
              </ul>
            </div>
          </div>
        </div>
        """
    ))

    # ── SLIDE 12: DARK OBSIDIAN CLOSING SCORECARD ─────────────────────────────
    slides.append("""
<section class="slide dark-cover dark-close">
  <div class="cover-glow-1"></div>
  <div class="cover-glow-2"></div>
  <div class="close-inner">
    <div class="close-header">
      <div>
        <div class="hero-kicker">11 · EXECUTIVE SCORECARD &amp; PROJECT TRACKER</div>
        <h2 class="close-title">Nocturnum Progress Dashboard — Ready for Part 4</h2>
      </div>
      <span class="mono dark-ver">Slide 12 / 12</span>
    </div>

    <div class="dark-kpi-grid">
      <div class="dk-card"><div class="dk-val v-teal">0.00%</div><div class="dk-t">CS:GO Expert IF FPR @1%</div><div class="dk-s">0 / 330 windows (3.64% @5%)</div></div>
      <div class="dk-card"><div class="dk-val v-ind">1.21%</div><div class="dk-t">CS:GO LOMO Mean IF FPR</div><div class="dk-s">Range 0.38%–2.12% across 3 matches</div></div>
      <div class="dk-card"><div class="dk-val v-ind">1.34%</div><div class="dk-t">Valorant Clean Test IF FPR</div><div class="dk-s">11 / 823 windows [0.67%, 2.38%]</div></div>
      <div class="dk-card"><div class="dk-val v-wht">12,042</div><div class="dk-t">Clean 2s Windows Curated</div><div class="dk-s">539 files · 834,738 frames · 0 leaks</div></div>
      <div class="dk-card"><div class="dk-val v-amb">275 / 253</div><div class="dk-t">Cheat / Expl. Clean 2s Win</div><div class="dk-s">Unscored · Gate (a) &amp; (b) NOT MET</div></div>
      <div class="dk-card"><div class="dk-val v-teal">169 / 169</div><div class="dk-t">Automated Pytest Suite</div><div class="dk-s">Manifest SHA-256 &amp; Cheat Guards</div></div>
    </div>

    <div class="dark-roadmap">
      <div class="dr-label">8-WEEK EXECUTION TRACKER</div>
      <div class="dr-grid">
        <div class="dr-item dr-done"><strong>W1–W2</strong><span>Probing &amp; ROI</span><em>APPROVED</em></div>
        <div class="dr-item dr-done"><strong>W3</strong><span>YOLOv8 Detectors</span><em>APPROVED</em></div>
        <div class="dr-item dr-done"><strong>W4</strong><span>Flow &amp; 12k Clean</span><em>APPROVED</em></div>
        <div class="dr-item dr-done"><strong>W5</strong><span>21 Cheat Clips</span><em>PROVISIONAL</em></div>
        <div class="dr-item dr-done"><strong>W6 P0–3</strong><span>One-Class &amp; Shift</span><em>DONE</em></div>
        <div class="dr-item dr-wip"><strong>W6 P4</strong><span>Gate &amp; Cheat Eval</span><em>TODAY</em></div>
        <div class="dr-item dr-todo"><strong>W7–W8</strong><span>Sequence &amp; Defense</span><em>NEXT</em></div>
      </div>
    </div>
  </div>
</section>
""")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Nocturnum — Student ML Research Presentation</title>
<style>
  @page {{
    size: 13.333in 7.5in;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Inter", "Helvetica Neue", Arial, sans-serif;
    background: #0F172A;
    color: #0F172A;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .slide {{
    width: 1280px;
    height: 720px;
    position: relative;
    page-break-after: always;
    break-after: page;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .slide:last-child {{ page-break-after: auto; break-after: auto; }}

  /* ── DARK OBSIDIAN COVER & CLOSING ── */
  .dark-cover {{
    background: #0B1120;
    background-image: radial-gradient(rgba(148, 163, 184, 0.14) 1px, transparent 1px);
    background-size: 24px 24px;
    color: #F8FAFC;
    padding: 42px 56px;
  }}
  .cover-glow-1 {{
    position: absolute; top: -140px; right: -100px;
    width: 520px; height: 520px; border-radius: 50%;
    background: radial-gradient(circle, rgba(79, 70, 229, 0.28) 0%, transparent 70%);
    pointer-events: none;
  }}
  .cover-glow-2 {{
    position: absolute; bottom: -160px; left: -120px;
    width: 480px; height: 480px; border-radius: 50%;
    background: radial-gradient(circle, rgba(13, 148, 136, 0.22) 0%, transparent 70%);
    pointer-events: none;
  }}
  .cover-inner, .close-inner {{
    position: relative; z-index: 2;
    display: flex; flex-direction: column; justify-content: space-between; height: 100%;
  }}
  .cover-top {{ display: flex; justify-content: space-between; align-items: center; }}
  .cover-tag-group {{ display: flex; gap: 10px; }}
  .dark-pill {{
    font-size: 10.5px; font-weight: 700; letter-spacing: 1px;
    padding: 5px 11px; border-radius: 999px; border: 1px solid transparent;
  }}
  .pill-ind {{ background: rgba(79,70,229,0.22); color: #A5B4FC; border-color: rgba(129,140,248,0.35); }}
  .pill-tl {{ background: rgba(13,148,136,0.22); color: #5EEAD4; border-color: rgba(45,212,191,0.35); }}
  .pill-amb {{ background: rgba(217,119,6,0.22); color: #FCD34D; border-color: rgba(251,191,36,0.35); }}
  .dark-ver {{ font-size: 11.5px; color: #94A3B8; }}

  .cover-hero {{ margin: 10px 0 4px 0; }}
  .hero-kicker {{ font-size: 11.5px; font-weight: 700; letter-spacing: 2.4px; color: #818CF8; margin-bottom: 10px; }}
  .hero-title {{ font-size: 66px; font-weight: 800; letter-spacing: -1.8px; color: #FFFFFF; line-height: 1.0; }}
  .hero-bar {{ width: 84px; height: 4px; border-radius: 2px; background: linear-gradient(90deg, #6366F1, #14B8A6); margin: 16px 0 18px 0; }}
  .hero-sub {{ font-size: 20px; font-weight: 400; color: #CBD5E1; line-height: 1.45; max-width: 900px; }}

  .cover-stats {{
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px;
    border-top: 1px solid rgba(148,163,184,0.2); border-bottom: 1px solid rgba(148,163,184,0.2);
    padding: 18px 0;
  }}
  .cs-num {{ font-family: "Consolas", monospace; font-size: 28px; font-weight: 800; color: #FFFFFF; line-height: 1.1; }}
  .teal-txt {{ color: #2DD4BF !important; }}
  .cs-lbl {{ font-size: 11.5px; color: #94A3B8; margin-top: 4px; }}

  .cover-flow {{
    display: flex; align-items: center; justify-content: space-between;
    background: rgba(30, 41, 59, 0.75); border: 1px solid rgba(148,163,184,0.22);
    border-radius: 12px; padding: 14px 22px;
  }}
  .cf-step {{ display: flex; align-items: center; gap: 10px; }}
  .cf-n {{
    width: 28px; height: 28px; border-radius: 8px; font-family: "Consolas", monospace;
    font-size: 12px; font-weight: 800; display: flex; align-items: center; justify-content: center;
    background: rgba(99,102,241,0.25); color: #A5B4FC; border: 1px solid rgba(129,140,248,0.35);
  }}
  .cf-wip .cf-n {{ background: rgba(217,119,6,0.25); color: #FCD34D; border-color: rgba(251,191,36,0.4); }}
  .cf-step strong {{ display: block; font-size: 13px; color: #F8FAFC; }}
  .cf-step small {{ display: block; font-size: 11px; color: #94A3B8; }}
  .cf-arr {{ color: #64748B; font-size: 18px; font-weight: 700; }}

  /* Closing Dark Dashboard */
  .close-header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 1px solid rgba(148,163,184,0.22); padding-bottom: 14px; }}
  .close-title {{ font-size: 28px; font-weight: 800; color: #FFFFFF; letter-spacing: -0.4px; margin-top: 4px; }}
  .dark-kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; }}
  .dk-card {{
    background: rgba(30, 41, 59, 0.72); border: 1px solid rgba(148,163,184,0.2);
    border-radius: 12px; padding: 20px 22px;
  }}
  .dk-val {{ font-family: "Consolas", monospace; font-size: 36px; font-weight: 800; line-height: 1.05; margin-bottom: 6px; }}
  .v-teal {{ color: #2DD4BF; }} .v-ind {{ color: #818CF8; }} .v-amb {{ color: #FBBF24; }} .v-wht {{ color: #F8FAFC; }}
  .dk-t {{ font-size: 14px; font-weight: 700; color: #F1F5F9; }}
  .dk-s {{ font-size: 11.5px; color: #94A3B8; margin-top: 3px; }}
  .dark-roadmap {{
    background: rgba(15, 23, 42, 0.85); border: 1px solid rgba(148,163,184,0.2);
    border-radius: 12px; padding: 16px 20px;
  }}
  .dr-label {{ font-size: 10.5px; font-weight: 700; letter-spacing: 1.5px; color: #94A3B8; margin-bottom: 10px; }}
  .dr-grid {{ display: grid; grid-template-columns: repeat(7, 1fr); gap: 9px; }}
  .dr-item {{ border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 2px; border: 1px solid transparent; }}
  .dr-item strong {{ font-size: 12px; color: #F8FAFC; }}
  .dr-item span {{ font-size: 11px; color: #CBD5E1; }}
  .dr-item em {{ font-style: normal; font-size: 9.5px; font-weight: 800; letter-spacing: 0.8px; margin-top: 4px; }}
  .dr-done {{ background: rgba(13,148,136,0.16); border-color: rgba(45,212,191,0.35); }}
  .dr-done em {{ color: #5EEAD4; }}
  .dr-wip {{ background: rgba(217,119,6,0.2); border-color: rgba(251,191,36,0.5); }}
  .dr-wip em {{ color: #FCD34D; }}
  .dr-todo {{ background: rgba(51,65,85,0.45); border-color: rgba(148,163,184,0.25); }}
  .dr-todo em {{ color: #94A3B8; }}

  /* ── LIGHT EDITORIAL CONTENT SLIDES ── */
  .content-slide {{
    background: #F8FAFC;
    padding: 30px 44px 40px 52px;
  }}
  .left-rail {{
    position: absolute; top: 0; bottom: 0; left: 0; width: 6px;
  }}
  .slide-header {{
    display: flex; justify-content: space-between; align-items: flex-start;
    border-bottom: 1.5px solid #E2E8F0; padding-bottom: 11px; margin-bottom: 16px;
  }}
  .kicker-row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 5px; }}
  .chap-badge {{
    font-family: "Consolas", monospace; font-size: 10.5px; font-weight: 800;
    padding: 1px 7px; border-radius: 5px; border: 1px solid;
  }}
  .kicker {{ font-size: 10.5px; font-weight: 700; letter-spacing: 1.5px; color: #64748B; }}
  .slide-title {{
    font-size: 22.5px; font-weight: 800; color: #0F172A; letter-spacing: -0.45px;
    line-height: 1.15; white-space: nowrap;
  }}
  .stepper {{
    display: flex; align-items: center; gap: 5px; background: #FFFFFF;
    border: 1px solid #E2E8F0; border-radius: 999px; padding: 5px 12px;
    margin-top: 2px; white-space: nowrap;
  }}
  .st-item {{ font-size: 10px; font-weight: 600; }}
  .st-idle {{ color: #94A3B8; }}
  .st-done {{ color: #0D9488; }}
  .st-active {{ background: #0F172A; color: #FFFFFF; padding: 2px 8px; border-radius: 999px; }}
  .st-dot {{ color: #CBD5E1; font-weight: 700; }}

  .slide-body {{ flex: 1; display: flex; flex-direction: column; justify-content: center; min-height: 0; }}
  .slide-footer {{
    position: absolute; bottom: 13px; left: 52px; right: 44px;
    display: flex; justify-content: space-between; align-items: center;
    font-size: 10.5px; color: #64748B; border-top: 1px solid #E2E8F0; padding-top: 7px;
  }}
  .ftr-left {{ display: flex; align-items: center; gap: 8px; }}
  .ftr-left strong {{ color: #0F172A; letter-spacing: 0.8px; }}
  .ftr-sep {{ color: #CBD5E1; }}
  .ftr-right {{ display: flex; align-items: center; gap: 12px; }}
  .prog-track {{ width: 96px; height: 4px; background: #E2E8F0; border-radius: 999px; overflow: hidden; }}
  .prog-fill {{ height: 100%; border-radius: 999px; }}
  .mono {{ font-family: "Consolas", monospace; font-weight: 700; }}

  /* Grids */
  .grid-asym-left {{ display: grid; grid-template-columns: 1.18fr 1fr; gap: 20px; height: 100%; align-items: stretch; }}
  .grid-chart-main {{ display: grid; grid-template-columns: 1.38fr 1fr; gap: 18px; height: 100%; align-items: center; }}
  .grid-top-chart {{ display: flex; flex-direction: column; gap: 13px; height: 100%; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; height: 100%; align-items: stretch; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .grid-2x2 {{ display: grid; grid-template-columns: 1fr 1fr; grid-template-rows: 1fr 1fr; gap: 16px; height: 100%; }}
  .col-stack {{ display: flex; flex-direction: column; gap: 13px; justify-content: center; }}

  /* Editorial Components */
  .callout-hero {{
    background: #EEF2FF; border: 1px solid #C7D2FE; border-left: 4px solid #4F46E5;
    border-radius: 10px; padding: 15px 18px;
  }}
  .ch-label {{ font-size: 10px; font-weight: 800; letter-spacing: 1.4px; color: #4338CA; margin-bottom: 6px; }}
  .editorial-block, .editorial-card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 15px 18px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.03);
  }}
  .ec-teal {{ border-top: 3px solid #0D9488; }}
  .ec-ind {{ border-top: 3px solid #4F46E5; }}
  .eb-title {{ font-size: 14px; font-weight: 800; color: #0F172A; margin-bottom: 7px; }}
  .principles-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
  .p-chip {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 10px 12px;
  }}
  .p-chip strong {{ display: block; font-size: 12px; color: #0F172A; }}
  .p-chip span {{ display: block; font-size: 11px; color: #64748B; margin-top: 2px; }}

  .challenge-card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 15px 17px;
    border-left: 4px solid;
  }}
  .ch-ind {{ border-left-color: #4F46E5; }}
  .ch-teal {{ border-left-color: #0D9488; }}
  .ch-amb {{ border-left-color: #D97706; }}
  .cc-head {{ display: flex; align-items: center; gap: 9px; margin-bottom: 6px; font-size: 13.5px; color: #0F172A; }}
  .cc-idx {{
    font-family: "Consolas", monospace; font-size: 11px; font-weight: 800;
    background: #F1F5F9; color: #334155; padding: 2px 7px; border-radius: 5px;
  }}

  .stat-strip-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  .ss-box {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-top: 3px solid #0D9488;
    border-radius: 10px; padding: 12px 15px;
  }}
  .ss-v {{ display: block; font-family: "Consolas", monospace; font-size: 24px; font-weight: 800; color: #0F172A; }}
  .ss-l {{ display: block; font-size: 11px; color: #64748B; margin-top: 2px; }}

  .mini-ed-card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 13px 15px;
    border-top: 3px solid;
  }}
  .mec-ind {{ border-top-color: #4F46E5; }}
  .mec-teal {{ border-top-color: #0D9488; }}
  .mec-rose {{ border-top-color: #E11D48; }}
  .mec-amb {{ border-top-color: #D97706; }}
  .mec-h {{ font-size: 13.2px; font-weight: 800; color: #0F172A; margin-bottom: 5px; }}

  .callout-strip {{
    border-radius: 9px; padding: 11px 14px; font-size: 12px; line-height: 1.45;
  }}
  .cs-ind {{ background: #EEF2FF; border: 1px solid #C7D2FE; color: #1E1B4B; }}

  .gate-box {{
    background: #FFF1F2; border: 1px solid #FECDD3; border-left: 4px solid #E11D48;
    border-radius: 10px; padding: 14px 16px;
  }}
  .gb-head {{ display: flex; align-items: center; gap: 9px; font-size: 13.5px; color: #881337; }}
  .gb-pill {{
    background: #E11D48; color: #FFFFFF; font-size: 10px; font-weight: 800;
    letter-spacing: 0.8px; padding: 3px 8px; border-radius: 999px;
  }}

  /* Conclusions */
  .concl-card {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 18px 20px;
    border-top: 4px solid; display: flex; flex-direction: column; justify-content: flex-start;
  }}
  .cc-1 {{ border-top-color: #4F46E5; }} .cc-2 {{ border-top-color: #0D9488; }}
  .cc-3 {{ border-top-color: #D97706; }} .cc-4 {{ border-top-color: #0F172A; }}
  .cc-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; }}
  .cc-num {{ font-family: "Consolas", monospace; font-size: 12px; font-weight: 800; color: #64748B; }}
  .cc-metric {{
    font-family: "Consolas", monospace; font-size: 11px; font-weight: 700;
    background: #F1F5F9; color: #0F172A; padding: 3px 9px; border-radius: 999px;
  }}

  /* Today Panel */
  .today-panel {{
    background: #FFFBEB; border: 1px solid #FDE68A; border-top: 4px solid #D97706;
    border-radius: 12px; padding: 18px 20px; display: flex; flex-direction: column; gap: 15px;
  }}
  .tp-header {{ display: flex; align-items: center; gap: 10px; font-size: 14.5px; color: #78350F; }}
  .tp-pill {{
    background: #D97706; color: #FFFFFF; font-size: 10px; font-weight: 800;
    letter-spacing: 0.9px; padding: 3px 9px; border-radius: 999px;
  }}
  .tp-step {{ display: flex; gap: 12px; align-items: flex-start; }}
  .tp-num {{
    flex-shrink: 0; width: 26px; height: 26px; border-radius: 50%;
    background: #FFFFFF; border: 1.5px solid #D97706; color: #B45309;
    font-family: "Consolas", monospace; font-weight: 800; font-size: 12px;
    display: flex; align-items: center; justify-content: center; margin-top: 2px;
  }}
  .tp-step strong {{ display: block; font-size: 13px; color: #0F172A; margin-bottom: 3px; }}
  .badge-row {{ display: flex; align-items: center; gap: 8px; font-size: 13.5px; color: #0F172A; }}
  .w-pill {{ font-size: 9.8px; font-weight: 800; letter-spacing: 0.8px; padding: 3px 8px; border-radius: 999px; }}
  .wp-ind {{ background: #EEF2FF; color: #4338CA; }}
  .wp-teal {{ background: #CCFBF1; color: #0F766E; }}

  /* Typography & Lists */
  .body-p {{ font-size: 13px; line-height: 1.52; color: #334155; }}
  .small-p {{ font-size: 12px; line-height: 1.46; color: #334155; }}
  code {{
    font-family: "Consolas", monospace; font-size: 11px;
    background: #F1F5F9; padding: 1px 4px; border-radius: 4px; color: #0F172A;
  }}
  .clean-list {{ padding-left: 16px; font-size: 12px; line-height: 1.48; color: #334155; }}
  .clean-list li {{ margin-bottom: 6px; }}
  .clean-list li:last-child {{ margin-bottom: 0; }}

  /* Figures & Tables */
  .fig-panel {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 10px;
    display: flex; flex-direction: column; align-items: center; justify-content: center;
    height: 100%; max-height: 530px;
  }}
  .fig-panel-wide {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 8px 12px;
    display: flex; align-items: center; justify-content: center; height: 325px;
  }}
  .fit-img {{ max-width: 100%; max-height: 100%; object-fit: contain; display: block; }}
  .fig-cap {{ font-size: 10.8px; color: #64748B; margin-top: 6px; text-align: center; line-height: 1.35; }}

  .qual-panel {{
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 14px 16px;
    display: flex; flex-direction: column; height: 100%;
  }}
  .qp-head {{ font-size: 13.5px; font-weight: 800; color: #0F172A; margin-bottom: 8px; }}
  .qp-img {{
    flex: 1; display: flex; align-items: center; justify-content: center;
    background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 6px;
    min-height: 0; max-height: 375px;
  }}

  .acad-table {{
    width: 100%; border-collapse: collapse; background: #FFFFFF;
    border: 1px solid #E2E8F0; border-radius: 9px; overflow: hidden; font-size: 11.8px;
  }}
  .acad-table th {{
    background: #0F172A; color: #F8FAFC; font-weight: 700; text-align: left; padding: 7px 9px;
  }}
  .acad-table td {{
    padding: 7px 9px; border-bottom: 1px solid #F1F5F9; color: #1E293B;
    font-family: "Consolas", monospace;
  }}
  .acad-table td:first-child {{ font-family: "Segoe UI", sans-serif; }}
  .hi-cell {{ background: #EEF2FF; color: #4338CA !important; font-weight: 800; }}
  .warn-cell {{ color: #B45309 !important; font-weight: 800; }}
</style>
</head>
<body>
{"".join(slides)}
</body>
</html>
"""


def main() -> None:
    copy_qualitative_figures()
    html_path = PRES_DIR / "nocturnum_deck.html"
    pdf_path = PRES_DIR / "Nocturnum_Research_Deck.pdf"

    html_path.write_text(build_html(), encoding="utf-8")
    print(f"Wrote reworked HTML deck -> {html_path}")

    browser = CHROME_EXE if CHROME_EXE.is_file() else EDGE_EXE
    if not browser.is_file():
        raise RuntimeError("Neither Google Chrome nor Microsoft Edge found for PDF export.")

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not pdf_path.is_file():
        raise RuntimeError(f"PDF export failed (rc={res.returncode}): {res.stderr}")

    size_kb = pdf_path.stat().st_size / 1024.0
    print(f"Exported reworked 16:9 PDF -> {pdf_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
