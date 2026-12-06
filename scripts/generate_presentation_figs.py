"""scripts/generate_presentation_figs.py
Generates 6 minimalistic, publication-grade 300-DPI matplotlib figures for the
Nocturnum student research slide deck, strictly from verified project metrics.
"""

from __future__ import annotations

import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DIR = _REPO_ROOT / "reports" / "presentation" / "figs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Minimalistic academic ML color palette
SLATE_DARK = "#0F172A"
SLATE_MED = "#475569"
SLATE_LIGHT = "#94A3B8"
GRID_COLOR = "#E2E8F0"
BG_COLOR = "#FFFFFF"

INDIGO = "#4F46E5"      # Primary (Isolation Forest / Highlight)
TEAL = "#0D9488"        # Secondary (Elliptic Envelope / Clean)
AMBER = "#D97706"       # Warning / OCSVM / Confound
ROSE = "#E11D48"        # Failure / Autoencoder / Disjoint Confound
SKY = "#0284C7"         # Auxiliary blue
VIOLET = "#7C3AED"      # Auxiliary purple


def apply_clean_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.facecolor": BG_COLOR,
        "figure.facecolor": BG_COLOR,
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.titlecolor": SLATE_DARK,
        "axes.labelsize": 9.5,
        "axes.labelcolor": SLATE_MED,
        "xtick.color": SLATE_MED,
        "ytick.color": SLATE_MED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "legend.fontsize": 8.2,
    })


def clean_ax(ax, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID_COLOR, linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def fig01_corpus_splits() -> None:
    """Stacked horizontal bar chart of 2.0s window counts across all audited corpora."""
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=300)

    labels = [
        "CS:GO Competitive\n(355 clips · 21 Steam IDs)",
        "TeaPearce Aim Expert\n(45 HDF5 · Separate 2D)",
        "Valorant (Sunain)\n(126 clips · 8 Sessions)",
        "CS:GO Expert\n(13 clips · Eval-Only)",
        "Provisional Cheat\n(20 clips · Unscored)",
        "Exploratory Clean\n(20 clips · 1 vid/game)",
    ][::-1]

    # Exact verified counts from windows_2s.parquet, windows_2s_cheat.parquet, windows_2s_exploratory_clean_external.parquet
    train = np.array([3682, 1826, 680, 0, 0, 0][::-1])
    val = np.array([2577, 425, 177, 0, 0, 0][::-1])
    test = np.array([1037, 485, 823, 0, 0, 0][::-1])
    eval_only = np.array([0, 0, 0, 330, 0, 0][::-1])
    unscored_cheat = np.array([0, 0, 0, 0, 275, 0][::-1])
    unscored_exp = np.array([0, 0, 0, 0, 0, 253][::-1])

    y = np.arange(len(labels))
    h = 0.56

    ax.barh(y, train, height=h, color=INDIGO, label="Train (Clean)")
    ax.barh(y, val, left=train, height=h, color=SKY, label="Validation (Threshold Cal.)")
    ax.barh(y, test, left=train + val, height=h, color=TEAL, label="Held-Out Test (Single Eval)")
    ax.barh(y, eval_only, height=h, color=VIOLET, label="Eval-Only Expert Benchmark")
    ax.barh(y, unscored_cheat, height=h, color=ROSE, label="Provisional Cheat (Gate Closed)")
    ax.barh(y, unscored_exp, height=h, color=AMBER, label="Exploratory Clean (Pipeline Check)")

    totals = train + val + test + eval_only + unscored_cheat + unscored_exp
    for i, tot in enumerate(totals):
        ax.text(tot + 110, i, f"{tot:,}", va="center", ha="left", fontsize=8.8, fontweight="bold", color=SLATE_DARK)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.3, color=SLATE_DARK)
    ax.set_xlabel("Number of 2.0-Second Windows (1.0s Hop, >=50% Moving Frames)")
    ax.set_xlim(0, 8450)
    ax.set_title("Audited 2.0s Window Corpus Across Domains & Leakage-Free Splits", pad=10, loc="left")
    clean_ax(ax, grid_axis="x")
    ax.legend(loc="lower right", ncol=2, fontsize=7.6, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig01_corpus_splits.png", dpi=300)
    plt.close(fig)


def fig02_yolo_and_flow() -> None:
    """Two-panel CV & feature conditioning chart: Held-out YOLOv8 mAP50 + MCD conditioning fix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.3), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Held-out YOLOv8 Test mAP@0.5
    cats = ["All Classes", "Body / Enemy", "Head"]
    csgo_map = [92.2, 98.2, 86.3]   # 53 held-out test images
    val_map = [60.1, 77.4, 50.0]    # 56 held-out test images (1280px; head recall 37.8%)

    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, csgo_map, width=w, color=INDIGO, label="CS:GO YOLOv8n (640px)")
    b2 = ax1.bar(x + w / 2, val_map, width=w, color=TEAL, label="Valorant YOLOv8n (1280px)")

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=SLATE_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.5, color=SLATE_DARK)
    ax1.set_ylabel("Held-Out Test mAP@0.5 (%)")
    ax1.set_ylim(0, 128)
    ax1.set_title("A. Held-Out YOLOv8 Detector Test mAP@0.5", loc="left", pad=8, fontsize=10.2)
    clean_ax(ax1, grid_axis="y")
    ax1.legend(loc="upper right", fontsize=7.5)

    # Panel B: Elliptic Envelope MCD Condition Number (20-feat vs 18-feat de-collinearized)
    doms = ["CS:GO Comp.", "Valorant", "TeaPearce"]
    cond_20 = [9.32e7, 3.05e7, 3.59e7]
    cond_18 = [1532.7, 1698.8, 941.5]

    x2 = np.arange(len(doms))
    b3 = ax2.bar(x2 - w / 2, cond_20, width=w, color=ROSE, label="20-Feat (Collinear)")
    b4 = ax2.bar(x2 + w / 2, cond_18, width=w, color=TEAL, label="18-Feat (De-collinearized)")

    ax2.set_yscale("log")
    ax2.set_ylim(100, 6e9)
    for bar, v in zip(b3, cond_20):
        ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.35, f"{v/1e7:.1f}e7", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=ROSE)
    for bar, v in zip(b4, cond_18):
        ax2.text(bar.get_x() + bar.get_width() / 2, v * 1.35, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=TEAL)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(doms, fontsize=8.3, color=SLATE_DARK)
    ax2.set_ylabel("MCD Condition Number (log scale)")
    ax2.set_title("B. Covariance Conditioning (>4-OOM Fix)", loc="left", pad=8, fontsize=10.2)
    clean_ax(ax2, grid_axis="y")
    ax2.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "fig02_yolo_and_flow.png", dpi=300)
    plt.close(fig)


def fig03_week6_clean_fpr() -> None:
    """Grouped bar chart with exact Clopper-Pearson 95% CIs on Held-Out Clean Test Splits @1%."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)

    domains = ["CS:GO Competitive\n(n = 1,037)", "Valorant\n(n = 823)", "TeaPearce\n(n = 485)"]
    models = [
        ("Isolation Forest (Primary)", INDIGO, [2.12, 1.34, 1.44], [1.33, 0.67, 0.58], [3.19, 2.38, 2.95]),
        ("Elliptic Envelope (2nd Base)", TEAL, [2.03, 2.31, 1.24], [1.26, 1.40, 0.46], [3.08, 3.58, 2.67]),
        ("One-Class SVM (Diag.)", AMBER, [4.34, 0.73, 1.65], [3.18, 0.27, 0.71], [5.76, 1.58, 3.22]),
        ("Autoencoder (Diag.)", ROSE, [1.83, 0.85, 1.03], [1.11, 0.34, 0.34], [2.85, 1.74, 2.39]),
    ]

    x = np.arange(len(domains))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    for (name, color, vals, lows, highs), off in zip(models, offsets):
        v = np.array(vals)
        err_lo = v - np.array(lows)
        err_hi = np.array(highs) - v
        bars = ax.bar(x + off, v, width=w, color=color, label=name, zorder=3)
        ax.errorbar(
            x + off, v, yerr=[err_lo, err_hi], fmt="none",
            ecolor=SLATE_DARK, elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=4
        )
        for xi, yi, hi in zip(x + off, v, highs):
            ax.text(xi, hi + 0.18, f"{yi:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=SLATE_DARK)

    ax.axhline(1.0, color=SLATE_DARK, linestyle="--", linewidth=1.1, zorder=2, label="Nominal 1.0% Val Target")
    ax.set_xticks(x)
    ax.set_xticklabels(domains, fontsize=9.0, fontweight="bold", color=SLATE_DARK)
    ax.set_ylabel("Held-Out Test Window FPR @1% Nominal (%)")
    ax.set_ylim(0, 6.8)
    ax.set_title("Primary 20-Feature Clean Test False-Positive Rates (Exact Clopper-Pearson 95% CIs)", loc="left", pad=10)
    clean_ax(ax, grid_axis="y")
    ax.legend(loc="upper right", ncol=2, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig03_week6_clean_fpr.png", dpi=300)
    plt.close(fig)


def fig04_lomo_stability() -> None:
    """Two-panel: CS:GO 3-Fold LOMO FPR @1% + Clip-Level Decision Rule Calibration."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.45), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: LOMO Folds (M3, M2, M1)
    models = ["Isolation\nForest", "Elliptic\nEnvelope", "One-Class\nSVM", "AE\n(Seed 42)", "AE\n(Seed 101)", "AE\n(Seed 2024)"]
    f1 = [2.12, 2.03, 4.34, 1.83, 1.35, 1.83]  # M3
    f2 = [1.13, 0.90, 0.89, 2.44, 0.89, 0.97]  # M2
    f3 = [0.38, 0.22, 0.33, 0.38, 0.46, 0.46]  # M1
    means = [1.21, 1.05, 1.85, 1.55, 0.90, 1.09]

    x = np.arange(len(models))
    ax1.scatter(x - 0.14, f1, color=INDIGO, s=34, label="Fold 1 (M3)", zorder=4)
    ax1.scatter(x, f2, color=TEAL, s=34, label="Fold 2 (M2)", zorder=4)
    ax1.scatter(x + 0.14, f3, color=SKY, s=34, label="Fold 3 (M1)", zorder=4)
    ax1.plot(x, means, color=SLATE_DARK, marker="D", markersize=5.2, linewidth=1.3, linestyle="-", label="LOMO Mean", zorder=5)

    for xi, mn in zip(x, means):
        ax1.text(xi, max(f1[xi], f2[xi], f3[xi]) + 0.25, f"μ={mn:.2f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=SLATE_DARK)

    ax1.axhline(1.0, color=SLATE_LIGHT, linestyle="--", linewidth=1.0, zorder=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=7.6, color=SLATE_DARK)
    ax1.set_ylabel("Test Window FPR @1% (%)")
    ax1.set_ylim(0, 6.0)
    ax1.set_title("A. CS:GO 3-Fold LOMO & AE Seed Stability", loc="left", pad=8, fontsize=10.0)
    clean_ax(ax1, grid_axis="y")
    ax1.legend(loc="upper right", ncol=2, fontsize=6.8)

    # Panel B: Clip-Level Decision Rule Comparison (CS:GO Isolation Forest)
    rules = ["Top-1\n(@5% win)", "Top-1\n(@1% win)", "Fractional\n(θ=0.181)", "Min Count\n(M=5 @5%)"]
    test_clip_fpr = [63.04, 17.39, 13.04, 10.87]
    colors = [ROSE, AMBER, SKY, INDIGO]

    x2 = np.arange(len(rules))
    bars = ax2.bar(x2, test_clip_fpr, width=0.52, color=colors, zorder=3)
    for bar, v in zip(bars, test_clip_fpr):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=SLATE_DARK)

    ax2.annotate(
        "Expert FPR:\n0.00% (0/13)",
        xy=(3, 18.2), xytext=(1.95, 44.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3),
        fontsize=7.8, fontweight="bold", color=TEAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F0FDFA", edgecolor=TEAL, lw=0.9),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(rules, fontsize=7.8, color=SLATE_DARK)
    ax2.set_ylabel("CS:GO Test Clip-Level FPR (%)")
    ax2.set_ylim(0, 74)
    ax2.set_title("B. Clip-Level Rule Calibration (n=46 Clips)", loc="left", pad=8, fontsize=10.0)
    clean_ax(ax2, grid_axis="y")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig04_lomo_stability.png", dpi=300)
    plt.close(fig)


def fig05_expert_source_shift() -> None:
    """Two-panel Pro-Player Paradox figure: csgo_expert FPR collapse vs IF score margin."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.5), dpi=300, gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: csgo_expert FPR @1% and @5%
    models = ["Isolation\nForest", "Elliptic\nEnvelope", "One-Class\nSVM", "Feature\nAutoencoder"]
    fpr_1 = [0.00, 0.00, 32.12, 90.61]
    fpr_5 = [3.64, 0.61, 50.00, 97.27]

    x = np.arange(len(models))
    w = 0.34
    b1 = ax1.bar(x - w / 2, fpr_1, width=w, color=INDIGO, label="@1% Val Threshold", zorder=3)
    b2 = ax1.bar(x + w / 2, fpr_5, width=w, color=ROSE, alpha=0.85, label="@5% Val Threshold", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=SLATE_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=8.2, color=SLATE_DARK)
    ax1.set_ylabel("CS:GO Expert Window FPR (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("A. CS:GO Expert Benchmark FPR (n = 330 Windows)", loc="left", pad=8, fontsize=10.0)
    clean_ax(ax1, grid_axis="y")
    ax1.legend(loc="upper left", fontsize=7.6)

    # Panel B: Isolation Forest Perturbation Drivers vs Acceleration Shift
    drivers = [
        "peak_over_med_p95",
        "ang_speed_median",
        "reversal_rate",
        "clip_acc_mean\n(AE #1 MSE: 1.84)",
        "clip_acc_p95",
        "clip_acc_std",
    ][::-1]
    deltas = [0.0092, 0.0066, 0.0060, 0.00056, 0.00047, 0.00037][::-1]
    d_colors = [TEAL, TEAL, TEAL, INDIGO, INDIGO, INDIGO]

    y2 = np.arange(len(drivers))
    ax2.barh(y2, deltas, height=0.55, color=d_colors, zorder=3)
    for i, dv in enumerate(deltas):
        ax2.text(dv + 0.00025, i, f"{dv:.5f}" if dv < 0.001 else f"{dv:.4f}", va="center", ha="left", fontsize=7.3, fontweight="bold", color=SLATE_DARK)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(drivers, fontsize=7.5, color=SLATE_DARK)
    ax2.set_xlabel("IF Score Shift (Mean |Δ| vs Clean Median)", fontsize=8.6)
    ax2.set_xlim(0, 0.0118)
    ax2.set_title("B. Why IF Resists Expert Accel. Shift", loc="left", pad=8, fontsize=10.0)
    clean_ax(ax2, grid_axis="x")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT_DIR / "fig05_expert_source_shift.png", dpi=300)
    plt.close(fig)


def fig06_nuisance_confounds() -> None:
    """Horizontal bar chart of |Cliff's delta| nuisance separability (Confound Size Only)."""
    diag_path = _REPO_ROOT / "reports" / "week6" / "gate_step2_diagnostics.json"
    with diag_path.open("r", encoding="utf-8") as f:
        diag = json.load(f)

    nuis = diag["nuisance_separability_diagnostic"]
    feat_order = [
        ("bitrate_kbps", "Video Bitrate (kbps)"),
        ("fps", "Container FPS"),
        ("dup_frac_lt_0_5", "Duplicate Frame Frac"),
        ("resolution_width_px", "Resolution Width (px)"),
        ("static_noise_floor_median", "Static Flow Noise Floor"),
    ]

    cs_map = {r["feature"]: r for r in nuis["csgo_excl_cs2"]["features"]}
    va_map = {r["feature"]: r for r in nuis["valorant"]["features"]}

    labels = [lbl for _, lbl in feat_order][::-1]
    cs_vals = [cs_map[k]["abs_cliffs_delta"] for k, _ in feat_order][::-1]
    va_vals = [va_map[k]["abs_cliffs_delta"] for k, _ in feat_order][::-1]
    cs_disj = [cs_map[k]["ranges_disjoint"] for k, _ in feat_order][::-1]
    va_disj = [va_map[k]["ranges_disjoint"] for k, _ in feat_order][::-1]

    fig, ax = plt.subplots(figsize=(7.0, 3.55), dpi=300)
    y = np.arange(len(labels))
    h = 0.35

    ax.barh(y + h / 2, cs_vals, height=h, color=INDIGO, label="CS:GO (1 clean grp vs 3 cheat grps)", zorder=3)
    ax.barh(y - h / 2, va_vals, height=h, color=AMBER, label="Valorant (1 clean grp vs 8 cheat grps)", zorder=3)

    for i, (cv, cd, vv, vd) in enumerate(zip(cs_vals, cs_disj, va_vals, va_disj)):
        c_tag = f"{cv:.2f} (20/20 DISJOINT)" if cd else f"{cv:.2f}"
        v_tag = f"{vv:.2f} (20/20 DISJOINT)" if vd else f"{vv:.2f}"
        ax.text(cv + 0.02, i + h / 2, c_tag, va="center", ha="left", fontsize=7.6,
                fontweight="bold" if cd else "normal", color=ROSE if cd else SLATE_DARK)
        ax.text(vv + 0.02, i - h / 2, v_tag, va="center", ha="left", fontsize=7.6,
                fontweight="bold" if vd else "normal", color=ROSE if vd else SLATE_DARK)

    ax.axvline(0.5, color=SLATE_LIGHT, linestyle="--", linewidth=0.9, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.6, color=SLATE_DARK)
    ax.set_xlabel("Non-Parametric Confound Dominance  |Cliff's δ|  (0 = Overlap, 1 = Complete Separation)")
    ax.set_xlim(0, 1.38)
    ax.set_title("Nuisance Confound Size: Clean vs Cheat (Not Detection)", loc="left", pad=10, fontsize=10.6)
    clean_ax(ax, grid_axis="x")
    ax.legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig06_nuisance_confounds.png", dpi=300)
    plt.close(fig)


def main() -> None:
    apply_clean_style()
    fig01_corpus_splits()
    fig02_yolo_and_flow()
    fig03_week6_clean_fpr()
    fig04_lomo_stability()
    fig05_expert_source_shift()
    fig06_nuisance_confounds()
    print(f"Generated 6 high-DPI presentation figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
