"""Generate the Nocturnum Senior-Researcher Technical Defense Presentation (.pptx) + Charts + Source Map."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "reports" / "presentation_defense"
CHART_DIR = OUT_DIR / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

# Restrained Research-Defense Color Palette
BG_HEX = "#F8FAFC"
NAVY_HEX = "#0F172A"
SLATE_HEX = "#475569"
LIGHT_BORDER_HEX = "#CBD5E1"
TEAL_HEX = "#0D9488"      # Verified Clean
AMBER_HEX = "#D97706"     # Provisional / Exploratory
CRIMSON_HEX = "#DC2626"   # Invalidated / Blocked
BLUE_HEX = "#2563EB"      # Secondary comparison

C_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
C_SLATE = RGBColor(0x47, 0x55, 0x69)
C_MUTED = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0xCB, 0xD5, 0xE1)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_TEAL = RGBColor(0x0D, 0x94, 0x88)
C_AMBER = RGBColor(0xD9, 0x77, 0x06)
C_CRIMSON = RGBColor(0xDC, 0x26, 0x26)
C_BLUE = RGBColor(0x25, 0x63, 0xEB)
C_ROW_ALT = RGBColor(0xF1, 0xF5, 0xF9)


def load_verified_data() -> dict:
    w7_gru = json.loads((ROOT / "reports" / "week7" / "week7_gru_results.json").read_text(encoding="utf-8"))
    w7_seq = json.loads((ROOT / "reports" / "week7" / "sequence_build_report.json").read_text(encoding="utf-8"))
    w6_lomo = json.loads((ROOT / "reports" / "week6" / "closeout2_lomo_and_ee_audit.json").read_text(encoding="utf-8"))
    return {"w7_gru": w7_gru, "w7_seq": w7_seq, "w6_lomo": w6_lomo}


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LIGHT_BORDER_HEX)
    ax.spines["bottom"].set_color(LIGHT_BORDER_HEX)
    ax.tick_params(colors=NAVY_HEX, labelsize=9.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)


def generate_charts(data: dict) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    plt.rcParams["font.family"] = "DejaVu Sans"

    # 1. Dataset Map: 2s Windows vs Independent Clips/Groups
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220, facecolor=BG_HEX)
    domains = ["CS:GO Comp\n(Clean)", "TeaPearce\n(Clean)", "Valorant\n(Clean)", "CS:GO Expert\n(Diag Only)", "Provisional\nCheat (All)", "CS2\nQuarantine"]
    win_2s = [7296, 2736, 1680, 330, 275, 9]
    clips = [287, 45, 123, 13, 20, 1]
    colors = [TEAL_HEX, TEAL_HEX, TEAL_HEX, BLUE_HEX, AMBER_HEX, CRIMSON_HEX]

    x = np.arange(len(domains))
    bars1 = ax1.bar(x, win_2s, color=colors, width=0.62, edgecolor="none")
    ax1.set_title("2s Window Counts by Domain & Role", fontsize=11, fontweight="bold", color=NAVY_HEX, pad=10)
    ax1.set_ylabel("2s Windows (n)", fontsize=9.5, color=NAVY_HEX)
    ax1.set_xticks(x)
    ax1.set_xticklabels(domains, fontsize=8.5)
    _style_ax(ax1)
    for b, v in zip(bars1, win_2s):
        ax1.text(b.get_x() + b.get_width() / 2, v + 140, f"{v:,}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY_HEX)
    ax1.set_ylim(0, 8400)

    bars2 = ax2.bar(x, clips, color=colors, width=0.62, edgecolor="none")
    ax2.set_title("Independent Clips in 2s Windows", fontsize=11, fontweight="bold", color=NAVY_HEX, pad=10)
    ax2.set_ylabel("Clips (n)", fontsize=9.5, color=NAVY_HEX)
    ax2.set_xticks(x)
    ax2.set_xticklabels(domains, fontsize=8.5)
    _style_ax(ax2)
    for b, v in zip(bars2, clips):
        ax2.text(b.get_x() + b.get_width() / 2, v + 6, f"{v}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY_HEX)
    ax2.set_ylim(0, 330)

    fig.tight_layout(pad=1.5)
    p1 = CHART_DIR / "chart_dataset_map.png"
    fig.savefig(p1, facecolor=BG_HEX)
    plt.close(fig)
    paths["dataset_map"] = p1

    # 2. Week 6 IF/EE vs Week 7 SmallGRUAutoencoder Clean Test FPR (@1% and @5%)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=220, facecolor=BG_HEX)
    dom_labels = ["CS:GO Comp\n(n=1,037)", "Valorant\n(n=823)", "TeaPearce\n(n=485)", "CS:GO LOMO\n(mean, 3 folds)"]
    w6_if_1 = [2.12, 1.94, 0.41, 1.14]
    w6_ee_1 = [2.03, 2.67, 0.62, 1.07]  # EE 20-feat clean test; LOMO IF=1.14
    w7_gru_1 = [2.44, 2.63, 0.00, 1.26]

    w6_if_5 = [8.39, 13.73, 1.86, 5.10]
    w7_gru_5 = [8.33, 18.51, 1.03, 5.39]

    x = np.arange(len(dom_labels))
    w = 0.28
    b1 = ax1.bar(x - w / 2, w6_if_1, width=w, label="Week 6 IF (20-feat)", color=BLUE_HEX)
    b2 = ax1.bar(x + w / 2, w7_gru_1, width=w, label="Week 7 SmallGRU (30 Hz)", color=TEAL_HEX)
    ax1.axhline(1.0, color=CRIMSON_HEX, linestyle="--", linewidth=1.2, label="Target 1% FPR")
    ax1.set_title("Clean Test Window FPR at 1% Val Threshold", fontsize=10.5, fontweight="bold", color=NAVY_HEX)
    ax1.set_ylabel("Window FPR (%)", fontsize=9.5, color=NAVY_HEX)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_labels, fontsize=8.5)
    ax1.set_ylim(0, 4.0)
    _style_ax(ax1)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, color=NAVY_HEX)

    b3 = ax2.bar(x - w / 2, w6_if_5, width=w, label="Week 6 IF (20-feat)", color=BLUE_HEX)
    b4 = ax2.bar(x + w / 2, w7_gru_5, width=w, label="Week 7 SmallGRU (30 Hz)", color=TEAL_HEX)
    ax2.axhline(5.0, color=CRIMSON_HEX, linestyle="--", linewidth=1.2, label="Target 5% FPR")
    ax2.set_title("Clean Test Window FPR at 5% Val Threshold", fontsize=10.5, fontweight="bold", color=NAVY_HEX)
    ax2.set_ylabel("Window FPR (%)", fontsize=9.5, color=NAVY_HEX)
    ax2.set_xticks(x)
    ax2.set_xticklabels(dom_labels, fontsize=8.5)
    ax2.set_ylim(0, 22.5)
    _style_ax(ax2)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    for bars in (b3, b4):
        for b in bars:
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=NAVY_HEX)

    fig.tight_layout(pad=1.5)
    p2 = CHART_DIR / "chart_week6_vs_week7_fpr.png"
    fig.savefig(p2, facecolor=BG_HEX)
    plt.close(fig)
    paths["w6_vs_w7"] = p2

    # 3. Half-Rate Telecine Confound in csgo_expert
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=220, facecolor=BG_HEX)
    eff_domains = ["CS:GO Comp\n(32 Hz cont.)", "CS:GO Expert\n(32 Hz cont.)", "Valorant\n(60 Hz cont.)", "TeaPearce\n(16 Hz cont.)"]
    cont_fps = [32.0, 32.0, 60.0, 16.0]
    eff_fps = [30.93, 18.12, 59.69, 15.73]
    x = np.arange(len(eff_domains))
    w = 0.34
    ax1.bar(x - w / 2, cont_fps, width=w, label="Container FPS", color="#94A3B8")
    bars_e = ax1.bar(x + w / 2, eff_fps, width=w, label="Effective Unique FPS", color=[TEAL_HEX, CRIMSON_HEX, TEAL_HEX, TEAL_HEX])
    ax1.set_title("Container vs. Effective Unique Frame Rate", fontsize=10.5, fontweight="bold", color=NAVY_HEX)
    ax1.set_ylabel("Frames per Second (Hz)", fontsize=9.5, color=NAVY_HEX)
    ax1.set_xticks(x)
    ax1.set_xticklabels(eff_domains, fontsize=8.5)
    ax1.set_ylim(0, 72)
    _style_ax(ax1)
    ax1.legend(frameon=False, fontsize=8.5)
    for b, v in zip(bars_e, eff_fps):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY_HEX)

    models_exp = ["W6 MLP-AE\n(INVALID)", "W6 OCSVM\n(INVALID)", "W6 IF\n(INVALID)", "W7 GRU 30Hz\n(Corrected)", "W7 GRU 16Hz\n(Corrected)"]
    exp_fpr = [96.7, 22.1, 0.0, 0.0, 0.0]
    exp_cols = [CRIMSON_HEX, CRIMSON_HEX, AMBER_HEX, TEAL_HEX, TEAL_HEX]
    bars_x = ax2.bar(np.arange(len(models_exp)), exp_fpr, color=exp_cols, width=0.58)
    ax2.set_title("csgo_expert (n=330) @1% Threshold: Invalid vs. Corrected", fontsize=10.5, fontweight="bold", color=NAVY_HEX)
    ax2.set_ylabel("Window Flag Rate (%)", fontsize=9.5, color=NAVY_HEX)
    ax2.set_xticks(np.arange(len(models_exp)))
    ax2.set_xticklabels(models_exp, fontsize=8.2)
    ax2.set_ylim(0, 112)
    _style_ax(ax2)
    for b, v in zip(bars_x, exp_fpr):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY_HEX)

    fig.tight_layout(pad=1.5)
    p3 = CHART_DIR / "chart_telecine_diagnostic.png"
    fig.savefig(p3, facecolor=BG_HEX)
    plt.close(fig)
    paths["telecine"] = p3

    # 4. Week 7 Cadence Probe AUROCs (Input vs GRU Embedding)
    fig, ax = plt.subplots(figsize=(10.2, 3.8), dpi=220, facecolor=BG_HEX)
    labels = [
        "CS:GO\nPrimary", "Valorant\nPrimary", "TeaPearce\nPrimary",
        "CS:GO\nWith-Mask", "Valorant\nWith-Mask", "TeaPearce\nWith-Mask",
        "CS:GO\n16 Hz", "Valorant\n16 Hz", "TeaPearce\n16 Hz",
    ]
    in_auroc = [0.6088, 0.6719, 0.5497, 0.6086, 0.6818, 0.5585, 0.6002, 0.6236, 0.5283]
    emb_auroc = [0.5702, 0.5760, 0.5608, 0.5719, 0.5844, 0.5473, 0.5688, 0.6018, 0.5484]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, in_auroc, width=w, label="Input Sequence Linear Probe", color="#94A3B8")
    ax.bar(x + w / 2, emb_auroc, width=w, label="SmallGRU Embedding Probe (z=8)", color=TEAL_HEX)
    ax.axhline(0.65, color=CRIMSON_HEX, linestyle="--", linewidth=1.4, label="FAIL Threshold (AUROC 0.65)")
    ax.axhline(0.50, color=SLATE_HEX, linestyle=":", linewidth=1.1, label="Chance (0.50)")
    ax.set_title("Week 7 Pre-Test Cadence Probe: pulldown_present AUROC (seed=42)", fontsize=11, fontweight="bold", color=NAVY_HEX)
    ax.set_ylabel("Linear Probe AUROC", fontsize=9.5, color=NAVY_HEX)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0.45, 0.74)
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
    for i, (iv, ev) in enumerate(zip(in_auroc, emb_auroc)):
        if iv > 0.65:
            ax.text(i - w / 2, iv + 0.005, f"{iv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=CRIMSON_HEX)
        ax.text(i + w / 2, ev + 0.005, f"{ev:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=TEAL_HEX)

    fig.tight_layout(pad=1.2)
    p4 = CHART_DIR / "chart_cadence_probes.png"
    fig.savefig(p4, facecolor=BG_HEX)
    plt.close(fig)
    paths["cadence_probes"] = p4

    # 5. Week 7 One-Factor Ablations (@1% Clean Test Window FPR)
    fig, ax = plt.subplots(figsize=(9.8, 3.7), dpi=220, facecolor=BG_HEX)
    variants = ["Primary\n(2s, 30 Hz, no-mask)", "4s Window\n(4s, 30 Hz, no-mask)", "With Mask\n(2s, 30 Hz, 4ch)", "16 Hz Grid\n(2s, 16 Hz, no-mask)"]
    csgo_v = [2.51, 3.35, 2.31, 1.93]
    val_v = [3.04, 6.89, 2.43, 4.50]
    tp_v = [0.00, 0.00, 0.00, 0.00]
    x = np.arange(len(variants))
    w = 0.25
    b1 = ax.bar(x - w, csgo_v, width=w, label="CS:GO Comp (n=1,037 / 508)", color=BLUE_HEX)
    b2 = ax.bar(x, val_v, width=w, label="Valorant (n=823 / 392)", color=AMBER_HEX)
    b3 = ax.bar(x + w, tp_v, width=w, label="TeaPearce (n=485 / 239)", color=TEAL_HEX)
    ax.axhline(1.0, color=CRIMSON_HEX, linestyle="--", linewidth=1.2, label="Target 1% FPR")
    ax.set_title("Week 7 One-Factor Ablations: Clean Test Window FPR @1% (seed=42)", fontsize=10.8, fontweight="bold", color=NAVY_HEX)
    ax.set_ylabel("Window FPR (%)", fontsize=9.5, color=NAVY_HEX)
    ax.set_xticks(x)
    ax.set_xticklabels(variants, fontsize=9)
    ax.set_ylim(0, 8.2)
    _style_ax(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
    for bars in (b1, b2, b3):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, color=NAVY_HEX)

    fig.tight_layout(pad=1.2)
    p5 = CHART_DIR / "chart_week7_ablations.png"
    fig.savefig(p5, facecolor=BG_HEX)
    plt.close(fig)
    paths["ablations"] = p5

    return paths


# --- PPTX Helper Functions ---
def new_slide(prs: Presentation, title: str, badge_text: str, badge_color: RGBColor, source_footer: str, notes: str):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = C_BG

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    # Title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(9.7), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = C_NAVY

    # Status Badge
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.45), Inches(0.26), Inches(2.35), Inches(0.36))
    badge.fill.solid()
    badge.fill.fore_color.rgb = badge_color
    badge.line.fill.background()
    btf = badge.text_frame
    btf.vertical_anchor = MSO_ANCHOR.MIDDLE
    bp = btf.paragraphs[0]
    bp.text = badge_text
    bp.alignment = PP_ALIGN.CENTER
    bp.font.name = "Calibri"
    bp.font.size = Pt(10.5)
    bp.font.bold = True
    bp.font.color.rgb = C_WHITE

    # Subtle divider under header
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(0.92), Inches(12.23), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(12.23), Inches(0.32))
    ftf = ft.text_frame
    ftf.word_wrap = True
    fp = ftf.paragraphs[0]
    fp.text = f"Sources: {source_footer}"
    fp.font.name = "Calibri"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = C_MUTED

    # Speaker notes
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def add_bullets(slide, left, top, width, height, items: list[tuple[str, str]], font_size=13.5):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        r1 = p.add_run()
        r1.text = f"▪  {lead}: " if lead else "▪  "
        r1.font.name = "Calibri"
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = C_NAVY
        r2 = p.add_run()
        r2.text = body
        r2.font.name = "Calibri"
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = C_SLATE


def add_table(slide, left, top, width, height, headers: list[str], rows: list[list[str]], font_size=10.5):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = C_WHITE

    for r_idx, row in enumerate(rows):
        bg = C_WHITE if r_idx % 2 == 0 else C_ROW_ALT
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.color.rgb = C_NAVY if c_idx == 0 else C_SLATE
            if c_idx == 0:
                p.font.bold = True
    return tbl


def add_flow_boxes(slide, boxes: list[tuple[str, str, RGBColor]], top=1.6, height=1.25):
    n = len(boxes)
    margin = 0.55
    gap = 0.18
    total_w = 13.333 - 2 * margin
    box_w = (total_w - gap * (n - 1)) / n
    for i, (title, sub, col) in enumerate(boxes):
        x = margin + i * (box_w + gap)
        shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(top), Inches(box_w), Inches(height))
        shp.fill.solid()
        shp.fill.fore_color.rgb = C_WHITE
        shp.line.color.rgb = col
        shp.line.width = Pt(2.0)
        tf = shp.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p1 = tf.paragraphs[0]
        p1.text = title
        p1.alignment = PP_ALIGN.CENTER
        p1.font.name = "Calibri"
        p1.font.size = Pt(11.5)
        p1.font.bold = True
        p1.font.color.rgb = col
        p2 = tf.add_paragraph()
        p2.text = sub
        p2.alignment = PP_ALIGN.CENTER
        p2.font.name = "Calibri"
        p2.font.size = Pt(9.5)
        p2.font.color.rgb = C_SLATE


def build_deck(charts: dict[str, Path], data: dict):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    source_map_rows = []

    def log_src(num: str, title: str, status: str, sources: str):
        source_map_rows.append((num, title, status, sources))

    # --- SLIDE 1: Title & Research Question ---
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    s1.background.fill.solid()
    s1.background.fill.fore_color.rgb = C_NAVY
    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.2), Inches(11.7), Inches(1.5))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "NOCTURNUM"
    p.font.name = "Calibri"
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = C_WHITE
    p2 = tf.add_paragraph()
    p2.text = "Video-Based Behavioral Modeling of Aimbot-Assisted Aiming in CS:GO & Valorant"
    p2.font.name = "Calibri"
    p2.font.size = Pt(22)
    p2.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)

    card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(3.1), Inches(11.7), Inches(2.8))
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    card.line.color.rgb = C_TEAL
    ctf = card.text_frame
    ctf.word_wrap = True
    for idx, (k, v) in enumerate([
        ("Research Question", "Can gameplay video alone—without kernel drivers or game-engine telemetry—support calibrated, cadence-invariant one-class models of human aiming kinematics?"),
        ("Input", "Raw first-person gameplay video (CS:GO, Valorant, TeaPearce 2D benchmark) processed into domain-ROI optical flow & optional YOLO target detections."),
        ("System Output", "Continuous window-level anomaly scores (IF, EE, SmallGRU MSE) calibrated to clean-validation 1% & 5% FPR thresholds. High score ≠ proof of cheating."),
        ("Current Checkpoint", "Weeks 1–7 Parts 0–3 COMPLETE (182/182 tests passing). Part 4 cheat evaluation STOPPED at fail-closed Gate (a)."),
    ]):
        cp = ctf.paragraphs[0] if idx == 0 else ctf.add_paragraph()
        cp.space_after = Pt(8)
        r1 = cp.add_run()
        r1.text = f"{k}: "
        r1.font.name = "Calibri"
        r1.font.size = Pt(13.5)
        r1.font.bold = True
        r1.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)
        r2 = cp.add_run()
        r2.text = v
        r2.font.name = "Calibri"
        r2.font.size = Pt(13.5)
        r2.font.color.rgb = C_WHITE

    ft1 = s1.shapes.add_textbox(Inches(0.8), Inches(6.5), Inches(11.7), Inches(0.5))
    fp1 = ft1.text_frame.paragraphs[0]
    fp1.text = "Technical Defense Presentation  |  Checkpoint: 2026-12-02  |  Sources: docs/Nocturnum_8_Week_Project_Plan.md, docs/PROGRESS.md, reports/week7/part00_03_report.md"
    fp1.font.name = "Calibri"
    fp1.font.size = Pt(10.5)
    fp1.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
    s1.notes_slide.notes_text_frame.text = (
        "Speaker Notes (Slide 1): Frame Nocturnum strictly as a quantitative behavioral modeling study, not a deployed anti-cheat ban engine. "
        "Emphasize three core questions: (1) what telemetry-first workflow we started with, (2) what empirical audits forced us to change at each week, "
        "and (3) what is verified vs. blocked at our Week 7 Part 3 checkpoint. Stress that a high anomaly score measures deviation from clean training distributions—never proof of cheating."
    )
    log_src("1", "Title & Research Question", "OVERVIEW", "docs/Nocturnum_8_Week_Project_Plan.md; docs/PROGRESS.md; reports/week7/part00_03_report.md")

    # --- SLIDE 2: Motivation & Brief Theory ---
    s2 = new_slide(
        prs,
        "2. Aim Trajectories Carry Behavioral Signal, But Video Imposes Physical Limits",
        "THEORY & SCOPE",
        C_BLUE,
        "docs/Nocturnum_8_Week_Project_Plan.md; reports/week4_summary.md; TeaPearce (2021) CS:GO Behavioral Cloning",
        "Speaker Notes (Slide 2): Human aiming follows ballistic-plus-corrective submovements (Woodworth / Fitts' Law): an initial high-velocity flick followed by visual feedback micro-corrections. "
        "Aimbots alter this velocity/acceleration/jerk profile (e.g., instant target lock, linear smoothing, or zero-overshoot snaps). "
        "Why video? Kernel-level anti-cheats are invasive and game-specific; video is universal and post-hoc auditable. "
        "Theoretical limits of video-derived optical flow (Farnebäck polynomial expansion): measures camera rotation up to saturation (~60 px/frame with tuned pyramid), "
        "cannot recover sub-frame mouse polling (1000 Hz) or distinguish hardware sensitivity from DPI without scale-invariant/within-clip normalization."
    )
    add_bullets(s2, 0.55, 1.15, 6.0, 5.6, [
        ("Motor-Control Basis", "Human aiming combines ballistic flicks with closed-loop micro-corrections; aimbots perturb velocity, jerk, and deceleration profiles."),
        ("Why Video-Only Input", "Avoids kernel drivers and proprietary game telemetry; works on standard VODs, demos, and spectator recordings across titles."),
        ("What Optical Flow Can Represent", "Camera angular velocity (deg/s) via Hor+ focal length f_x = 0.375·W, within-clip ratios (log jerk/vel, peak/median), and reversal rates."),
        ("What Video Cannot Represent", "Sub-frame mouse polling (500–1000 Hz), true DPI/sensitivity without calibration, or player intent—anomaly scores are strictly statistical."),
    ], font_size=13.5)
    add_table(s2, 6.8, 1.25, 5.95, 4.8,
        ["Signal Property", "Telemetry (Ideal)", "Video Optical Flow (Actual)"],
        [
            ["Sampling Rate", "64–1000 Hz raw", "16–60 Hz container (cadence-limited)"],
            ["Flick Saturation", "None", "Saturates >=40 px (default) -> 60+ px (tuned)"],
            ["Cross-Game Scale", "Exact deg/count", "Nominal FOV + Hor+ scaling (unverified FOV)"],
            ["Target Context", "Exact 3D hitboxes", "2D YOLO boxes + head_source fallback"],
            ["Primary Failure Mode", "Missing/corrupt logs", "Duplicate frames, HUD/ESP overlays, cuts"],
        ], font_size=10.5)
    log_src("2", "Motivation & Brief Theory", "THEORY", "docs/Nocturnum_8_Week_Project_Plan.md; reports/week4_summary.md")

    # --- SLIDE 3: Original Workflow ---
    s3 = new_slide(
        prs,
        "3. Original Plan Assumed Aligned Telemetry & Supervised Multi-Architecture Models",
        "ORIGINAL INTENT",
        C_SLATE,
        "docs/Nocturnum_8_Week_Project_Plan.md (Weeks 1–7); docs/PROGRESS.md (Unresolved Issues 1–3)",
        "Speaker Notes (Slide 3): Show the original 8-week plan honestly so the committee sees how evidence reshaped the project. "
        "Originally, we expected paired mouse-delta logs + video at 60 Hz, supervised cheat-vs-clean classifiers (LSTM, GRU, 1D-CNN, Temporal Transformer), and cross-game cheat transfer. "
        "Why did we pivot to video-only one-class modeling? Week 2–4 audits proved that CS:GO expert timestamps were all zeros, CS:GO competitive tick offsets had 0/20 significant correlations, "
        "and Valorant mouse logs suffered 49.14% cursor-reset spikes (r = -0.0023)."
    )
    add_flow_boxes(s3, [
        ("1. Paired Telemetry", "Mouse dx/dy + 60 Hz video", C_SLATE),
        ("2. Direct Labeling", "Clean vs. Cheat clips", C_SLATE),
        ("3. 4 Deep Models", "LSTM, GRU, 1D-CNN, Transformer", C_SLATE),
        ("4. Supervised Eval", "AUROC + Cross-Game Transfer", C_SLATE),
    ], top=1.3, height=1.2)
    add_bullets(s3, 0.55, 2.85, 12.2, 3.8, [
        ("Original Assumption 1 — Reliable Mouse Logs", "Expected frame-aligned mouse_dx/dy across CS:GO and Valorant to serve as ground-truth aim kinematics."),
        ("Original Assumption 2 — Matched Cheat & Clean Sources", "Expected cheat clips and clean clips to be directly comparable in a supervised binary classification setup."),
        ("Original Assumption 3 — High-Capacity Sequence Models", "Planned 4 deep architectures (LSTM, GRU, 1D-CNN, Transformer) trained on 60 Hz sequences."),
        ("Why It Pivoted", "Empirical audits revealed broken telemetry alignment, severe capture-source confounds (4:3 32fps vs 16:9 60fps), and missing multi-creator clean controls—forcing a shift to video-only, clean-trained one-class modeling."),
    ], font_size=13.5)
    log_src("3", "Original Workflow", "PLANNED (SUPERSEDED)", "docs/Nocturnum_8_Week_Project_Plan.md")

    # --- SLIDE 4: Final Workflow ---
    s4 = new_slide(
        prs,
        "4. Final Evidence-Driven Pipeline: Video-Only, Cadence-Normalised & Gate-Controlled",
        "VERIFIED PIPELINE",
        C_TEAL,
        "docs/PROGRESS.md (Weeks 2–7); src/nocturnum/sequence_builder.py; scripts/run_week7_gru_parts2_3.py",
        "Speaker Notes (Slide 4): Walk through the 8-stage final pipeline. Every stage was introduced to close a specific empirical failure mode: "
        "frame/cadence audit catches 30-in-60 and 16-in-32 telecine; domain-specific ROIs eliminate HUD/weapon flow; YOLO target detection is gated off on ESP/menu overlays; "
        "spectator cut clustering removes observer switches; grouped splits prevent player/session leakage; and a fail-closed provenance gate blocks cheat evaluation until multi-creator clean controls exist."
    )
    add_flow_boxes(s4, [
        ("1. Video Intake", "Read-only decode\nCFR & res check", C_NAVY),
        ("2. Cadence Audit", "Remove capture dups\nTrue dt = dF / fps", C_TEAL),
        ("3. ROI & Flow", "Domain ROI\nTuned Farnebäck", C_TEAL),
        ("4. Target Det.", "YOLO (stride 2)\nGated on overlays", C_BLUE),
    ], top=1.35, height=1.3)
    add_flow_boxes(s4, [
        ("5. Quality Gates", "Moving >=50%\nSpectator cut ext.", C_BLUE),
        ("6. Grouped Splits", "2s/4s windows &\n30/16 Hz sequences", C_TEAL),
        ("7. One-Class Fit", "Clean-train only\nIF, EE, SmallGRU", C_TEAL),
        ("8. Gated Eval", "Clean FPR + LOMO\nPart 4 Gate-Blocked", C_CRIMSON),
    ], top=3.05, height=1.3)
    add_bullets(s4, 0.55, 4.75, 12.2, 2.0, [
        ("Strict Clean-Only Discipline", "Zero cheat frames or labels touch scalers, hyperparameters, thresholds, or model weights."),
        ("Reproducibility & Guardrails", "Deterministic seeds (42/43/44), SHA-256 frozen artifacts, zero pickle/joblib loading in Week 7, and 182/182 passing pytest checks."),
    ], font_size=13)
    log_src("4", "Final Workflow", "VERIFIED", "docs/PROGRESS.md; src/nocturnum/sequence_builder.py; reports/week7/part00_03_report.md")

    # --- SLIDE 5: Dataset Map ---
    s5 = new_slide(
        prs,
        "5. Dataset Map: 12,042 Clean 2s Windows Across 468 Clips vs. 275 Provisional Cheat Windows",
        "VERIFIED & PROVISIONAL",
        C_TEAL,
        "docs/PROGRESS.md (Week 4 Part 7, Week 5 Part 2); reports/week7/sequence_build_report.json",
        "Speaker Notes (Slide 5): Always distinguish window counts from independent clips/source groups—adjacent 2s windows from the same clip are strongly autocorrelated. "
        "Note the separate roles: CS:GO Competitive, Valorant, and TeaPearce are modeled per-domain (never pooled); CS:GO Expert is eval-only diagnostic; "
        "Provisional Cheat clips (20 CS:GO/Val + 1 CS2 quarantined) are processed but NOT scored by any model pending Gate (a). "
        "Also note object detector training sets (Roboflow CS:GO 479 imgs, Kaggle Valorant 620 imgs) are strictly separate from gameplay behavioral splits."
    )
    s5.shapes.add_picture(str(charts["dataset_map"]), Inches(0.55), Inches(1.05), width=Inches(12.2))
    add_table(s5, 0.55, 5.15, 12.2, 1.75,
        ["Dataset / Role", "Clips / Files", "2s Windows", "4s Windows", "Independent Unit & Status"],
        [
            ["Clean Gameplay (CS:GO Comp / Val / TeaPearce)", "287 / 123 / 45", "7,296 / 1,680 / 2,736", "3,540 / 797 / 1,349", "21 Steam IDs / 8 sessions / 45 HDF5 (VERIFIED CLEAN)"],
            ["CS:GO Expert Diagnostic", "13 clips", "330", "88", "Eval-only; half-rate telecine 18.12 Hz (DIAGNOSTIC)"],
            ["Provisional Cheat + CS2 Quarantine", "20 + 1 CS2", "275 + 9 CS2", "167 + 4 CS2", "21 clips (10 Val, 10 CS:GO, 1 CS2); UNSCORED (PROVISIONAL)"],
            ["Clean External (Gate Controls) / YOLO Det.", "28 clips / 1,099 imgs", "Exploratory only", "Exploratory only", "CS:GO 1/4, Val 2/5 creators (GATE NOT MET); YOLO separate"],
        ], font_size=9.5)
    log_src("5", "Dataset Map", "VERIFIED / PROVISIONAL", "reports/week7/sequence_build_report.json; docs/PROGRESS.md (Week 4–5)")

    # --- SLIDE 6: Weeks 1-2 Input Audit & Motion Extraction ---
    s6 = new_slide(
        prs,
        "6. Weeks 1–2: Telemetry Audits Failed Ground-Truth Checks, Driving Domain-ROI Optical Flow",
        "VERIFIED CLEAN",
        C_TEAL,
        "docs/PROGRESS.md (Week 2 Parts 1–2, Week 4 Parts 2–4); reports/week1/week1_closeout.md",
        "Speaker Notes (Slide 6): Quantitative evidence from Weeks 1–2 and Week 4 calibration: "
        "CS:GO Expert clockTime/tick were all zeros (rows/frame 2.21–2.77); CS:GO Competitive had 0/20 clips significant in a 50-permutation lag test; "
        "Valorant mouse logs had ±0.6 cursor-reset spikes in 49.14% of frames (70.63% sign reversal next frame, r = -0.0023 non-spike). "
        "Default Farnebäck saturated at >=40 px/frame (failing 200–300 deg/s CS:GO flicks at 32 fps). Tuned large-displacement Farnebäck achieved >99.8% synthetic accuracy up to 60+ px."
    )
    add_table(s6, 0.55, 1.15, 12.2, 2.7,
        ["Domain", "Telemetry Audit Finding", "Resolution / Measurement Method", "Calibration / Verification"],
        [
            ["CS:GO Competitive", "Tick step=8 (16 Hz), but 0/20 clips significant in ±90s 50-perm lag test", "Continuous kinematics from full-res 800×600 optical flow only (offset=0)", "UNVERIFIED tick alignment; w=25, p7 (>99.8% to 60 px)"],
            ["CS:GO Expert", "clockTime & tick all zeros; rows/frame 2.21–2.77 (non-constant)", "Optical flow only; visualization linear stretch marked unverified", "Eval-only; later found 16-in-32 telecine"],
            ["Valorant (Sunain)", "49.14% ±0.6 cursor-reset spikes; 70.63% reversals; r = -0.0023", "Half-res 960×540 central ROI optical flow; keep MOUSE_L only", "Half-res vs full-res r = 0.9748; w=31, p5"],
            ["TeaPearce (HDF5)", "Discrete one-hot mouse bins (16 fps, 280×150); no documented deg/bin", "Full-frame Farnebäck sliced to central ROI; w=25, p7", "Empirical 0.0318°–0.0350°/count (9.3% agreement, |c|<=30)"],
        ], font_size=10.2)
    add_bullets(s6, 0.55, 4.15, 12.2, 2.7, [
        ("Mixed-Resolution Handling", "Valorant contains both 1080p and 1200p recordings; solved via fractional ROI presets keyed by resolution_group (no force-scaling)."),
        ("Synthetic Saturation Benchmark", "20 real frames × shifts 5–60 px proved default Farnebäck collapses at >=40 px; domain-specific estimators (levels=5, w=25/31) eliminated flick collapse."),
        ("Scale-Invariant Feature Design", "Because FOV is nominal/unverified, within-clip ratios (log jerk/vel, peak/median, reversal rate) were prioritized alongside Hor+ deg/s."),
    ], font_size=13)
    log_src("6", "Weeks 1–2: Input Audit & Motion Extraction", "VERIFIED", "docs/PROGRESS.md (Week 2, Week 4 Parts 2–4); reports/week1/week1_closeout.md")

    # --- SLIDE 7: Weeks 3-4 Detection, Calibration & Clean Windows ---
    s7 = new_slide(
        prs,
        "7. Weeks 3–4: YOLOv8 Detection, Head Fallback & Clean Window Assembly (834,738 Frames)",
        "VERIFIED CLEAN",
        C_TEAL,
        "docs/PROGRESS.md (Week 3 Parts 4–8, Week 4 Parts 1, 5–7); reports/week3_summary.md; reports/week4_summary.md",
        "Speaker Notes (Slide 7): Distinguish detector mAP (object localization quality) from behavioral model FPR (anomaly rate). "
        "CS:GO YOLOv8n (imgsz=640) reached 0.922 mAP@0.5 on Roboflow test (53 imgs), but Roboflow is Deathmatch (enemies only), causing teammate detections in 5v5 competitive (tagged teammate_ambiguity=True). "
        "Valorant YOLOv8n (imgsz=1280) had enemyhead recall 0.378 on single-recording test (<0.40 limitation) but improved to 0.911 enemy / 0.622 head mAP@0.5 on independent D3b combat frames (40 frames). "
        "Top-20% body-box head fallback error was 4.11 px (0.74°) CS:GO and 4.45 px (0.33°) Val D3b. Full extraction covered 539 files (834,738 frames) with 0 corrupt files."
    )
    add_table(s7, 0.55, 1.15, 12.2, 2.55,
        ["Detector / Dataset", "Held-Out Test Metric (mAP@0.5)", "Key Limitation & Mitigation"],
        [
            ["CS:GO YOLOv8n (640)", "All 0.922 | Target 0.982 | Head 0.863 (n=53 imgs)", "Deathmatch-trained -> fires on teammates in 5v5; tagged teammate_ambiguity=True"],
            ["Valorant YOLOv8n (1280)", "Single-rec test (n=56): All 0.601 | Head R=0.378", "Head recall <0.40 on single-rec; D3b combat (n=40): Enemy 0.911, Head 0.622 (R=0.556)"],
            ["Head Fallback (Top-20%)", "Mean error: 4.11 px (0.74°) CS:GO; 4.45 px (0.33°) Val D3b", "Tracked via explicit head_source (detected / estimated / none); kinematics kept primary"],
        ], font_size=10.2)
    add_bullets(s7, 0.55, 3.95, 12.2, 2.9, [
        ("Full Clean Extraction", "539 files (834,738 frames) extracted with 0 failures; CS:GO decoded frames (612,690) reconciled to flow rows (612,335 = 612,690 − 355 clips)."),
        ("Spectator Cut Extension", "Cluster onset (>=5 cuts in 10 s) extended to clip end across 121 CS:GO clips (88.25 min, 169,436 frames), covering 100% of 9 quality-flagged clips."),
        ("Feature Isolation & Windows", "29 model features (24 kinematics + 5 target dynamics); 7 domain shortcuts excluded by unit test. Assembled windows_2s.parquet (12,042) & windows_4s.parquet (5,774)."),
    ], font_size=13)
    log_src("7", "Weeks 3–4: Detection, Calibration & Clean Windows", "VERIFIED", "docs/PROGRESS.md (Weeks 3–4); reports/week3_summary.md; reports/week4_summary.md")

    # --- SLIDE 8: Week 5 Provisional Cheat Processing ---
    s8 = new_slide(
        prs,
        "8. Week 5: Provisional Cheat Ingestion Exposed Severe Capture Confounds & Duplicate Bugs",
        "PROVISIONAL (UNSCORED)",
        C_AMBER,
        "docs/PROGRESS.md (Week 5 Parts 0–2); reports/week6/gate_step4_report.md",
        "Speaker Notes (Slide 8): Week 5 processed 21 cheat clips (57,478 raw frames) WITHOUT scoring them with any model. "
        "Audits uncovered major domain confounds: CS:GO clean is 4:3 800×600 32 fps vs cheat 16:9 720p/1080p 60 fps; static noise floor differs (clean 0.000374 vs cheat 0.000016); "
        "5 CS:GO flush clips had 30-in-60 telecine (49–70% duplicates); 5 Valorant clips had ESP overlays and 4 had menus (gated to kinematics-only). "
        "Critically, Week 6 Gate Step 4 later found that Week 5's first-500-frame dedup trigger missed full-clip duplicates in cheat_csgo_07 (28.9%), cheat_csgo_09 (27.9%), and cheat_valorant_04 (15.5%)—triggering v2 reprocessing."
    )
    add_table(s8, 0.55, 1.15, 12.2, 2.9,
        ["Processing Control", "Quantitative Scope", "Outcome / Open Reconciliation"],
        [
            ["Domain-Specific ROIs (Option B)", "Clean 4:3 (0.20,0.75,0.20,0.80) vs Cheat 16:9 (0.20,0.70,0.22,0.78)", "Preserved clean baseline; canonical resize CS:GO 800px, Val 960px"],
            ["Frame Deduplication", "Week 5 collapsed 8 clips (>10% dup in first 500 frames)", "OPEN FIX (Step 4): 3 clips missed by 500-frame trigger -> always-on dedup in v2/W7"],
            ["Overlay & Montage Gating", "5 Val ESP, 4 Val + 1 CS:GO menu -> kinematics-only; spectator cut rule", "Safely excluded cheat_valorant_05 & cheat_valorant_07 montages"],
            ["Window Cap & Yield", "Capped at 35 windows/clip (even spacing, seed=42)", "275 2s windows, 167 4s windows (unscored); per-group cap of 35 set for Part 4"],
            ["CS2 Quarantine", "cheat_csgo_04 flagged as Source 2 HUD", "Isolated into windows_2s_cs2.parquet (9 rows) & 4s (4 rows)"],
        ], font_size=10.2)
    add_bullets(s8, 0.55, 4.35, 12.2, 2.3, [
        ("Zero Model Scoring", "No Week 6 or Week 7 model has scored any cheat window; zero AUROC/FPR/accuracy detection claims exist."),
        ("Provenance Status", "All 21 cheat clips now have human-verified creator_channel (Gate (b) MET), but cheat_csgo_05–11 share one source_group (flush)."),
    ], font_size=13)
    log_src("8", "Week 5: Provisional Cheat Processing", "PROVISIONAL", "docs/PROGRESS.md (Week 5); reports/week6/gate_step4_report.md")

    # --- SLIDE 9: Evaluation Design ---
    s9 = new_slide(
        prs,
        "9. Evaluation Design: Grouped Splits Prevent Player, Match & Session Leakage",
        "VERIFIED PROTOCOL",
        C_TEAL,
        "docs/PROGRESS.md (Week 4 Part 7); reports/week6/part00_03_report.md; reports/week7/week7_gru_results.json",
        "Speaker Notes (Slide 9): Why never split by window? Consecutive 2s windows share the same player sensitivity, weapon, map, and recording rig—random window splits leak identity and yield artificially low FPR. "
        "We enforce strict group-level partitions: CS:GO splits by Steam ID / Match (plus 3 Leave-One-Match-Out folds); Valorant splits by 8 chronological sessions; TeaPearce splits by 45 HDF5 files. "
        "All confidence intervals use clip-level block bootstrap (2,000 resamples), switching to exact binomial CIs when flagged count is 0 or n."
    )
    add_table(s9, 0.55, 1.15, 12.2, 3.1,
        ["Domain", "Independent Split Unit", "Train (Win / Clips)", "Val (Win / Clips)", "Test (Win / Clips)", "Threshold Resolution"],
        [
            ["CS:GO Comp (Plan A)", "21 Steam IDs / Match", "3,682 / 156", "2,577 / 84", "1,037 / 46", "Adequate (n_val = 2,577)"],
            ["CS:GO LOMO (3 Folds)", "3 Matches (1 held out/fold)", "Per-fold train", "Per-fold val", "7,289 / 286 total", "Adequate across all 3 folds"],
            ["Valorant (Sunain)", "8 Recording Sessions", "680 / 59*", "177 / 14*", "823 / 51", "LOW-RES FLAG (n_val = 177 < 500)"],
            ["TeaPearce (2D)", "45 HDF5 Files", "1,826 / 30", "425 / 7", "485 / 8", "LOW-RES FLAG (n_val = 425 < 500)"],
            ["CS:GO Expert", "13 Clips (Eval-Only)", "0", "0", "330 / 13 (Diag)", "Never used for tuning/selection"],
        ], font_size=10.2)
    add_bullets(s9, 0.55, 4.55, 12.2, 2.2, [
        ("Single-Shot Test Rule", "Hyperparameters, scalers, early stopping, and 1%/5% FPR thresholds are frozen strictly on clean train/val; clean test is evaluated ONCE per final model."),
        ("Uncertainty Quantification", "Clip-level bootstrap 95% CIs account for within-clip autocorrelation; exact binomial CIs prevent degenerate [0, 0] intervals at 0 flags."),
    ], font_size=13)
    log_src("9", "Evaluation Design", "VERIFIED", "docs/PROGRESS.md (Week 4 Part 7); reports/week7/week7_gru_results.json")

    # --- SLIDE 10: Week 6 Clean-Only Baselines ---
    s10 = new_slide(
        prs,
        "10. Week 6 Clean-Only Baselines: Isolation Forest Holds 1.14% Mean LOMO FPR; MLP-AE Collapses",
        "VERIFIED CLEAN",
        C_TEAL,
        "docs/PROGRESS.md (Week 6 Parts 0–3); reports/week6/part00_03_report.md; reports/week6/closeout2_lomo_and_ee_audit.json",
        "Speaker Notes (Slide 10): Explain one-class scoring and validation-derived thresholds: each model outputs a continuous anomaly score; "
        "thresholds tau_1% and tau_5% are set at the 99th and 95th percentiles of clean validation scores (method='higher', flag iff score > tau) without using any cheat data. "
        "On clean test and CS:GO LOMO folds, Isolation Forest (20 kinematic features, excluding clip z-scores) achieved 1.14% mean LOMO FPR @1% and 5.10% @5%, closely tracking nominal targets. "
        "Valorant @5% drifted to 13.73% due to small validation sample (n_val=177) and single-player session shift."
    )
    s10.shapes.add_picture(str(charts["w6_vs_w7"]), Inches(0.55), Inches(1.05), width=Inches(12.2))
    add_table(s10, 0.55, 5.15, 12.2, 1.7,
        ["Week 6 Model (20-feat)", "CS:GO Test (n=1,037) @1% / @5%", "CS:GO LOMO Mean @1% / @5%", "Valorant (n=823) @1% / @5%", "TeaPearce (n=485) @1% / @5%"],
        [
            ["Isolation Forest (Champion)", "2.12% (22) / 8.39% (87)", "1.14% / 5.10%", "1.94% / 13.73%", "0.41% / 1.86%"],
            ["Elliptic Envelope", "2.03% (21) / 8.10% (84)", "Matches IF closely", "2.67% / 14.34%", "0.62% / 1.86%"],
            ["OCSVM & MLP-AE", "High variance / tail collapse", "Unstable on shift", "Not selected", "Not selected"],
        ], font_size=9.8)
    log_src("10", "Week 6: Clean-Only Baselines", "VERIFIED", "reports/week6/part00_03_report.md; reports/week6/closeout2_lomo_and_ee_audit.json")

    # --- SLIDE 11: Week 6 Confounds & Course Corrections ---
    s11 = new_slide(
        prs,
        "11. Week 6 Confound Audit: Half-Rate Telecine Invalidated the csgo_expert Skill Benchmark",
        "INVALIDATED -> CORRECTED",
        C_CRIMSON,
        "reports/week6/gate_step4_report.md; reports/week7/sequence_build_report.json; reports/week7/week7_gru_results.json",
        "Speaker Notes (Slide 11): This is a textbook example of why forensic data auditing matters. "
        "In Week 6, MLP-AE flagged 96.7% and OCSVM flagged 22.1% of csgo_expert windows at the 1% threshold—which initially looked like a skill-level domain shift. "
        "Cadence auditing revealed that csgo_expert (32 Hz container) actually had 43.38% median capture duplicates (16-in-32 half-rate telecine, effective unique FPS 18.12 Hz, min 16.56 Hz). "
        "Therefore, ALL Week 6 csgo_expert numbers are officially INVALIDATED as a skill benchmark. Once capture duplicates were removed and velocity rescaled by true dt in Week 7, SmallGRUAutoencoder dropped to 0.00% (0/330) at both 30 Hz and 16 Hz."
    )
    s11.shapes.add_picture(str(charts["telecine"]), Inches(0.55), Inches(1.05), width=Inches(12.2))
    add_bullets(s11, 0.55, 5.05, 12.2, 1.85, [
        ("Root Cause", "csgo_expert clips contain 43.38% median (48.26% max) exact duplicate frames—corrupting acceleration/jerk features under fixed 1/32 s dt."),
        ("Gate Audit Outcome", "Provenance validator enforced two hard gates: Gate (a) multi-creator clean controls (CS:GO 1/4, Val 2/5 -> NOT MET) and Gate (b) valid creators (21/21 cheat, 28/28 clean -> MET)."),
        ("Non-Pickle Blocker", "Frozen Week 6 .joblib models were NOT re-run on csgo_expert_dedup under the strict no-pickle guardrail; Week 6 clean comparisons use saved JSONs."),
    ], font_size=12.5)
    log_src("11", "Week 6: Confounds & Course Corrections", "INVALIDATED / CORRECTED", "reports/week6/gate_step4_report.md; reports/week7/part00_03_report.md")

    # --- SLIDE 12: Week 7 Cadence-Normalised Sequences ---
    s12 = new_slide(
        prs,
        "12. Week 7: Cadence-Normalised Sequences Pass Embedding Probes Across All 3 Domains",
        "VERIFIED CLEAN",
        C_TEAL,
        "src/nocturnum/sequence_builder.py; reports/week7/sequence_build_report.json; reports/week7/week7_gru_results.json",
        "Speaker Notes (Slide 12): Explain how Week 7 eliminated cadence leakage: "
        "(1) Remove active-bracketed capture duplicates at ANY fraction while preserving genuine near-static frames; "
        "(2) Rescale angular velocity by true elapsed time (delta_frames / fps)—validated against direct unique-frame video re-decoding at r_x = 0.999975 (MAE = 0.030 deg/s); "
        "(3) Resample onto a fixed 30 Hz grid (60 steps for 2s, 120 for 4s) plus 16 Hz ablation (32 steps); "
        "(4) Restrict strictly to 4 channels [vx, vy, mag, moving_mask] with zero fps/dt/target/z-score shortcuts. "
        "Before opening any clean test results, linear cadence probes verified that SmallGRU embeddings do not encode pulldown_present (AUROC 0.56–0.58 < 0.65)."
    )
    s12.shapes.add_picture(str(charts["cadence_probes"]), Inches(0.55), Inches(1.05), width=Inches(12.2))
    add_bullets(s12, 0.55, 5.05, 12.2, 1.85, [
        ("Stored-Flow Dedup Identity", "Dividing stored ang_vel by delta_frames matched direct unique-frame optical-flow re-decode to r_x = 0.999975 (MAE = 0.030 deg/s), avoiding raw video re-decoding."),
        ("Input vs. Embedding Probe", "Valorant 30 Hz input showed mild pulldown signal (AUROC 0.6719, FAIL), but the 8-D GRU bottleneck stripped it out (embedding AUROC 0.5760, PASS); 16 Hz input also PASSED (0.6236)."),
        ("1-to-1 Alignment", "All 12,042 (2s) and 5,774 (4s) sequences align 1-to-1 with frozen Week 4 window parquets (verified by SHA-256 and pytest)."),
    ], font_size=12.5)
    log_src("12", "Week 7: Cadence-Normalised Sequences", "VERIFIED", "reports/week7/sequence_build_report.json; reports/week7/week7_gru_results.json")

    # --- SLIDE 13: Week 7 Small GRU Autoencoder ---
    s13 = new_slide(
        prs,
        "13. Week 7 SmallGRUAutoencoder (2,971 Params) Matches IF on CS:GO & Hits 0.00% on Expert",
        "VERIFIED CLEAN",
        C_TEAL,
        "src/nocturnum/sequence_models.py; reports/week7/week7_gru_results.json; reports/week7/part00_03_report.md",
        "Speaker Notes (Slide 13): Why a tiny 2,971-parameter GRU autoencoder instead of a large Transformer? "
        "With 680–3,682 clean training windows per domain, overparameterized models memorize training trajectories and collapse on unseen players (as Week 6 MLP-AE did). "
        "Architecture: 1-layer unidirectional GRU encoder (h=16) -> Linear bottleneck (z=8) -> 1-layer GRU decoder (h=16) conditioned ONLY on z + fixed sinusoidal schedule (no skip connections, no teacher forcing) -> Linear (16->3) reconstructing [vx, vy, mag]. "
        "MSE reconstruction error is the anomaly score. All 20 checkpoints trained in 83.88 s total on RTX 3050 (<=63 MB VRAM)."
    )
    add_flow_boxes(s13, [
        ("Input (60×3)", "[vx, vy, mag]\nTrain-only scaler", C_NAVY),
        ("Encoder GRU", "1-layer uni-GRU\nhidden = 16", C_TEAL),
        ("Bottleneck", "Linear 16 -> 8\n(z ∈ R^8)", C_BLUE),
        ("Decoder GRU", "z + fixed sin sched\nNo skip / no TF", C_TEAL),
        ("MSE Score", "Reconstruct 60×3\n2,971 params", C_NAVY),
    ], top=1.1, height=1.1)
    s13.shapes.add_picture(str(charts["ablations"]), Inches(0.55), Inches(2.35), width=Inches(7.35))
    add_table(s13, 8.05, 2.4, 4.75, 3.6,
        ["Eval Split (Primary s42–44)", "Win FPR @1%", "Win FPR @5%"],
        [
            ["CS:GO Test (n=1,037)", "2.44% [2.31,2.51]", "8.33% [7.91,8.78]"],
            ["CS:GO LOMO (3 folds)", "1.26% [0.49,2.51]", "5.39% [2.50,8.78]"],
            ["Valorant Test (n=823)*", "2.63% [2.19,3.04]", "18.51% [18.1,19.2]"],
            ["TeaPearce Test (n=485)*", "0.00% [0.00,0.00]", "1.03% [1.03,1.03]"],
            ["csgo_expert 30Hz (n=330)", "0.00% (0/330)", "0.00% (0/330)"],
            ["csgo_expert 16Hz (n=330)", "0.00% (0/330)", "0.00% (0/330)"],
        ], font_size=9.5)
    ft_note = s13.shapes.add_textbox(Inches(8.05), Inches(6.05), Inches(4.75), Inches(0.85))
    ft_note.text_frame.word_wrap = True
    p_n = ft_note.text_frame.paragraphs[0]
    p_n.text = "*Low-resolution val thresholds (Val n_val=177, TP n_val=425). Top-3 clean test outliers inspected via contact sheets: all legitimate high-speed flicks (261–474 deg/s)."
    p_n.font.name = "Calibri"
    p_n.font.size = Pt(9.5)
    p_n.font.color.rgb = C_SLATE
    log_src("13", "Week 7: Small GRU Autoencoder", "VERIFIED", "reports/week7/week7_gru_results.json; reports/week7/part00_03_report.md")

    # --- SLIDE 14: What Changed and Why ---
    s14 = new_slide(
        prs,
        "14. Course Corrections: How Empirical Evidence Reshaped Every Stage of Nocturnum",
        "DECISION AUDIT",
        C_BLUE,
        "docs/PROGRESS.md (Weeks 2–7); reports/week6/gate_step4_report.md; reports/week7/part00_03_report.md",
        "Speaker Notes (Slide 14): Summarize the scientific trajectory for the committee. Every major departure from the original 8-week plan was forced by quantitative evidence—never convenience. "
        "Highlight the five pivots: video-only input, tuned Farnebäck + Hor+ scaling, cheat provenance gates, half-rate telecine invalidation + cadence-normalised sequences, and narrowing Week 7 to a single 2,971-param GRU autoencoder."
    )
    add_table(s14, 0.55, 1.15, 12.2, 5.65,
        ["Stage", "Before (Original Plan)", "Empirical Evidence", "Decision Taken", "Consequence"],
        [
            ["Input Signal", "Paired mouse telemetry + 60 Hz video", "Val 49.1% reset spikes (r=-0.002); CS:GO 0/20 lag sig.", "Pivot to video-only optical flow + MOUSE_L", "Universal VOD pipeline; nominal FOV limitation"],
            ["Motion & ROI", "Default Farnebäck; uniform ROI", "Saturates >=40 px; 4:3 vs 16:9 HUD mismatch", "Tuned Farnebäck (>99.8% to 60px) + Domain ROIs", "Zero flick collapse; clean 4:3 baseline preserved"],
            ["Cheat Eval", "Direct supervised cheat-vs-clean", "Source confounds (4:3 32fps vs 16:9 60fps); 1 Val player", "One-class clean-only + fail-closed Gate (a)/(b)", "Zero data leakage; Part 4 blocked until Gate (a) met"],
            ["Expert Bench", "csgo_expert as skill benchmark", "43.4% median dup frames (16-in-32 telecine, 18.1 Hz)", "Invalidate W6 numbers; build W7 cadence-norm seqs", "W7 SmallGRU achieves 0.00% (0/330) on expert"],
            ["W7 Models", "4 deep architectures @ 60 Hz", "Small clean n_train (680–3,682); W6 MLP-AE collapse", "Single 2,971-param SmallGRUAutoencoder @ 30 Hz", "83.9s GPU fit; passes cadence probes; matches IF"],
        ], font_size=10.0)
    log_src("14", "What Changed and Why", "AUDIT SUMMARY", "docs/PROGRESS.md; reports/week6/gate_step4_report.md; reports/week7/part00_03_report.md")

    # --- SLIDE 15: Findings & Limitations ---
    s15 = new_slide(
        prs,
        "15. Supported Conclusions & Current Experimental Limits",
        "CRITICAL ASSESSMENT",
        C_AMBER,
        "reports/week6/part00_03_report.md; reports/week7/part00_03_report.md",
        "Speaker Notes (Slide 15): Be rigorously honest about what is proven vs. what cannot yet be claimed. "
        "We HAVE proven that video-only kinematics can be extracted deterministically, normalised across capture cadences, and modeled with calibrated clean FPRs (IF 1.14% LOMO, SmallGRU 1.26% LOMO, 0.00% on corrected csgo_expert). "
        "We have NOT yet measured aimbot detection power (recall/AUROC) because Gate (a) is NOT MET. Reiterate: a high anomaly score alone never establishes cheating."
    )
    add_bullets(s15, 0.55, 1.2, 5.9, 5.5, [
        ("Conclusion 1 — Calibrated Clean Modeling Works", "Both Week 6 IF (1.14% LOMO @1%) and Week 7 SmallGRU (1.26% LOMO @1%) maintain near-nominal FPR on unseen CS:GO matches."),
        ("Conclusion 2 — Cadence Normalisation Solves Telecine", "Removing capture duplicates at any fraction and rescaling by true dt eliminated the csgo_expert collapse (0.00% FPR at 30 Hz and 16 Hz) and passed all embedding cadence probes."),
        ("Conclusion 3 — Small Bottlenecks Resist Overfitting", "A 2,971-parameter GRU autoencoder trained in 83.9 s on a 6 GB GPU without memorizing capture cadence or collapsing on expert aimers."),
        ("Conclusion 4 — Engineering Integrity", "182/182 unit/integrity tests pass; frozen Week 4/6 artifacts verified untouched via SHA-256."),
    ], font_size=12.8)
    add_bullets(s15, 6.75, 1.2, 6.0, 5.5, [
        ("Limitation 1 — No Cheat Detection Claims Yet", "Part 4 is blocked by Gate (a). Zero cheat windows have been scored; recall and AUROC against aimbots remain unmeasured."),
        ("Limitation 2 — Source & Sample Imbalance", "Valorant clean data is 1 player (Sunain, n_val=177 -> low-res threshold, 18.5% test FPR @5%); TeaPearce n_val=425."),
        ("Limitation 3 — Recording & Noise-Floor Confounds", "Static noise floor differs between clean (0.000374) and cheat (0.000016) recordings; Valorant 30 Hz input still shows 0.6719 pulldown AUROC."),
        ("Limitation 4 — Non-Pickle Tabular Blocker", "Frozen Week 6 .joblib models cannot be loaded under the no-pickle rule to score csgo_expert_dedup."),
    ], font_size=12.8)
    log_src("15", "Findings & Limitations", "ASSESSMENT", "reports/week6/part00_03_report.md; reports/week7/part00_03_report.md")

    # --- SLIDE 16: Future Work ---
    s16 = new_slide(
        prs,
        "16. Prioritized Roadmap: Resolve Gate (a) First, Then Execute Controlled Part 4 Evaluation",
        "PLANNED / GATED",
        C_CRIMSON,
        "reports/week7/part00_03_report.md (Sections 6 & 8); scripts/eval_week7_part4_cheat_prepared.py",
        "Speaker Notes (Slide 16): Present the exact next steps in priority order, clearly flagging which require user/committee approval. "
        "Step 1 (highest priority): satisfy Gate (a) by adding 3 more independent clean creators for CS:GO (currently 1/4: AJ | CS2) and 3 more for Valorant (currently 2/5: ChaoticCoffee, dessirous). "
        "Step 2: freeze SmallGRUAutoencoder (2s, 30 Hz, no-mask) alongside Week 6 IF. "
        "Step 3: run the fail-closed Part 4 script with per-group results and a seeded 35-window cap per group."
    )
    add_table(s16, 0.55, 1.2, 12.2, 4.3,
        ["Priority", "Action Item", "Current Blocker / Status", "Approval Required?"],
        [
            ["P0 (Immediate)", "Add 3 more independent clean creators per game to data/clean_clips/ & clean_clip_provenance.csv", "Gate (a) NOT MET: CS:GO 1/4, Val 2/5 (Gate (b) MET: 21/21 & 28/28)", "YES — Decision 1 A (User supplies clips)"],
            ["P1 (Freeze)", "Freeze SmallGRUAutoencoder (2s, 30 Hz, no-mask, 2,971 params) as Week 7 candidate", "Verified clean; passed all embedding cadence probes", "YES — Decision 2 A"],
            ["P2 (Part 4)", "Run scripts/eval_week7_part4_cheat_prepared.py with per-group reporting & 35-win cap", "Fail-closed script ready; blocked until P0 complete", "Auto-unlocked once Gate (a) MET"],
            ["P3 (Diagnostic)", "Optional non-pickle refit of tabular IF/EE on csgo_expert_dedup_windows_2s.parquet", "Week 6 .joblib blocked by no-pickle guardrail", "YES — Optional"],
            ["P4 (Later)", "Cross-game transfer, multi-player Valorant expansion, and CS2 Source 2 evaluation", "CS2 quarantined (9 windows); Val single-player", "YES — Post-Part 4"],
        ], font_size=10.5)
    add_bullets(s16, 0.55, 5.75, 12.2, 1.1, [
        ("Guardrail Commitment", "Part 4 will report per-group anomaly rates alongside multi-creator clean external controls—never pooled cheat-vs-clean headline numbers without source-matched baselines."),
    ], font_size=12.5)
    log_src("16", "Future Work", "PLANNED / GATED", "reports/week7/part00_03_report.md (Sections 6 & 8)")

    # --- SLIDE 17: References ---
    s17 = new_slide(
        prs,
        "17. References & Project Artifact Index",
        "CITATIONS",
        C_SLATE,
        "docs/PROGRESS.md; reports/week1–week7; external literature",
        "Speaker Notes (Slide 17): Every quantitative claim in this deck maps directly to versioned artifacts in the Nocturnum repository and the cited external literature."
    )
    add_bullets(s17, 0.55, 1.15, 5.9, 5.6, [
        ("External Scientific Context", ""),
        ("Farnebäck (2003)", "Two-Frame Motion Estimation Based on Polynomial Expansion. SCIA 2003 (dense optical flow basis)."),
        ("Pearce & Zhu (2022)", "Counter-Strike Deathmatch with Large-Scale Behavioural Cloning. IEEE CoG (TeaPearce HDF5 dataset & action codebooks)."),
        ("Liu et al. (2008)", "Isolation Forest. IEEE ICDM (Week 6 tabular one-class champion)."),
        ("Cho et al. (2014)", "Learning Phrase Representations using RNN Encoder-Decoder (GRU architecture basis for Week 7 SmallGRUAutoencoder)."),
        ("Jocher et al. (2023)", "Ultralytics YOLOv8 (Week 3 CS:GO & Valorant player/head detectors)."),
    ], font_size=11.8)
    add_bullets(s17, 6.75, 1.15, 6.0, 5.6, [
        ("Primary Project Artifacts", ""),
        ("Plan & Progress", "docs/Nocturnum_8_Week_Project_Plan.md; docs/PROGRESS.md"),
        ("Weeks 1–4 Reports", "reports/week1/week1_closeout.md; reports/week3_summary.md; reports/week4_summary.md"),
        ("Week 6 Reports", "reports/week6/part00_03_report.md; reports/week6/closeout2_lomo_and_ee_audit.json; reports/week6/gate_step4_report.md"),
        ("Week 7 Reports", "reports/week7/part00_03_report.md; reports/week7/sequence_build_report.json; reports/week7/week7_gru_results.json"),
        ("Verification Logs", "reports/week7/pytest_week7_output.txt (182/182 passed); data/clean_clips/clean_clip_provenance.csv"),
    ], font_size=11.8)
    log_src("17", "References", "REFERENCES", "All project reports & cited literature")

    # --- APPENDIX A1: Model & Feature Schema ---
    sa1 = new_slide(
        prs,
        "Appendix A1. Feature Schema, Excluded Shortcuts & SmallGRUAutoencoder Specification",
        "APPENDIX",
        C_SLATE,
        "src/nocturnum/features.py; src/nocturnum/sequence_builder.py; src/nocturnum/sequence_models.py",
        "Appendix A1: Exact feature counts and architecture details for committee inspection."
    )
    add_table(sa1, 0.55, 1.15, 12.2, 5.5,
        ["Component", "Specification", "Verification / Guardrail"],
        [
            ["Week 4–6 Tabular Features", "29 total (24 kinematics + 5 target dynamics); Week 6 primary uses 20 kinematics (excluding 4 clip z-scores)", "7 domain shortcuts (fps, dt, resolution, etc.) excluded by unit test"],
            ["Week 7 Sequence Channels", "Strictly 4 channels: [ang_vel_x_deg_s, ang_vel_y_deg_s, ang_vel_mag_deg_s, moving_mask]", "13 forbidden channels verified absent in tests/test_week7_part00_03.py"],
            ["SmallGRUAutoencoder", "Enc: 1-layer uni-GRU (h=16) -> Linear (16->8) -> Dec: 1-layer uni-GRU (h=16) + fixed sin sched -> Linear (16->3)", "2,971 params (no-mask) / 3,019 params (with-mask); no skip/TF"],
            ["Training Hyperparameters", "AdamW (lr=0.001), batch=64, max_epochs=30, patience=5, train-only StandardScaler", "RTX 3050 6GB GPU; 83.88s for 20 checkpoints; peak VRAM 62.91 MB"],
            ["Threshold Calibration", "np.quantile(val_scores, q, method='higher'); flag iff score > tau; low-res flag if n_val < 500", "Clean validation only; zero cheat data"],
        ], font_size=10.2)
    log_src("A1", "Appendix: Feature & Model Schema", "APPENDIX", "src/nocturnum/features.py; src/nocturnum/sequence_models.py")

    # --- APPENDIX A2: Per-Seed & LOMO Breakdown ---
    sa2 = new_slide(
        prs,
        "Appendix A2. Week 7 SmallGRUAutoencoder Per-Seed & CS:GO LOMO Exact Metrics",
        "APPENDIX",
        C_SLATE,
        "reports/week7/week7_gru_results.json",
        "Appendix A2: Exact per-seed and per-fold counts, FPRs, and 95% confidence intervals."
    )
    add_table(sa2, 0.55, 1.15, 12.2, 5.5,
        ["Run / Fold", "Test Denom (Win / Clips)", "Win FPR @1% (95% CI)", "Win FPR @5% (95% CI)", "Clip FPR @5% (95% CI)"],
        [
            ["CS:GO Comp — seed 42", "1,037 / 46", "2.51% [1.41, 3.90] (26)", "8.78% [6.00, 12.23] (91)", "15.22% [6.52, 26.09] (7)"],
            ["CS:GO Comp — seed 43", "1,037 / 46", "2.31% [1.16, 3.85] (24)", "8.29% [5.57, 11.89] (86)", "15.22% [6.52, 26.09] (7)"],
            ["CS:GO Comp — seed 44", "1,037 / 46", "2.51% [1.32, 4.09] (26)", "7.91% [5.17, 11.38] (82)", "15.22% [6.52, 26.09] (7)"],
            ["Valorant — seeds 42/43/44", "823 / 51", "3.04% / 2.19% / 2.67%", "18.23% / 18.10% / 19.20%", "17.65% / 17.65% / 21.57%"],
            ["TeaPearce — seeds 42/43/44", "485 / 8", "0.00% [0.00, 0.76]* (all 3)", "1.03% (5/485, all 3)", "0.00% [0.00, 36.94]* (all 3)"],
            ["CS:GO LOMO Fold 1 (s42)", "1,037 / 46", "2.51% [1.41, 3.90] (26)", "8.78% [6.00, 12.23] (91)", "15.22% [6.52, 26.09] (7)"],
            ["CS:GO LOMO Fold 2 (s42)", "2,577 / 84", "0.78% [0.38, 1.20] (20)", "4.89% [3.80, 5.97] (126)", "2.38% [0.00, 5.95] (2)"],
            ["CS:GO LOMO Fold 3 (s42)", "3,675 / 156", "0.49% [0.23, 0.79] (18)", "2.50% [1.81, 3.22] (92)", "0.64% [0.00, 1.92] (1)"],
        ], font_size=9.8)
    log_src("A2", "Appendix: Per-Seed & LOMO Breakdown", "APPENDIX", "reports/week7/week7_gru_results.json")

    # --- APPENDIX A3: Gate Status & Reproducibility Manifest ---
    sa3 = new_slide(
        prs,
        "Appendix A3. Gate Status, Frozen Artifact SHA-256 Hashes & Test Suite Totals",
        "APPENDIX",
        C_SLATE,
        "reports/week7/sequence_build_report.json; reports/week7/pytest_week7_output.txt; reports/week7/part00_03_report.md",
        "Appendix A3: Complete audit trail for reproducibility and fail-closed gate verification."
    )
    add_table(sa3, 0.55, 1.15, 12.2, 5.5,
        ["Audit Check", "Status", "Verified Evidence"],
        [
            ["Gate (a) — Multi-Creator Clean Controls", "NOT MET", "CS:GO: 1/4 (AJ | CS2); Valorant: 2/5 (ChaoticCoffee, dessirous) — Part 0 status"],
            ["Gate (b) — Valid Creator Provenance", "MET", "21/21 cheat clips & 28/28 clean clips have valid creator_channel"],
            ["Part 4 Fail-Closed Guard", "VERIFIED", "scripts/eval_week7_part4_cheat_prepared.py exits non-zero (tested in pytest)"],
            ["Frozen Week 4/6 Immutability", "UNCHANGED", "configs/week6_frozen.yaml, models_manifest.json, windows_2s/4s.parquet SHA-256 verified"],
            ["Full Repository Test Suite", "182 PASSED, 0 FAILED", "reports/week7/pytest_week7_output.txt (9.44s); includes 6 new Week 7 tests"],
        ], font_size=10.5)
    log_src("A3", "Appendix: Gate Status & Reproducibility", "APPENDIX", "reports/week7/sequence_build_report.json; reports/week7/pytest_week7_output.txt")

    pptx_path = OUT_DIR / "Nocturnum_Research_Defense_Deck.pptx"
    prs.save(pptx_path)

    # Write Slide-by-Slide Source Map
    md_lines = [
        "# Nocturnum Research Defense Deck — Slide-by-Slide Source Map",
        "",
        f"**Deck File:** `{pptx_path.relative_to(ROOT)}` (20 slides: 17 core + 3 technical appendix)",
        "",
        "| Slide | Title | Status Label | Primary Sources |",
        "|---|---|---|---|",
    ]
    for num, title, status, src in source_map_rows:
        md_lines.append(f"| {num} | {title} | {status} | {src} |")
    (OUT_DIR / "slide_source_map.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Saved editable presentation -> {pptx_path}")
    print(f"Saved source map -> {OUT_DIR / 'slide_source_map.md'}")
    print(f"Generated {len(charts)} charts in {CHART_DIR}")


if __name__ == "__main__":
    data = load_verified_data()
    charts = generate_charts(data)
    build_deck(charts, data)
