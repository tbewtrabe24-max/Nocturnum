"""scripts/compile_part06_comparison.py
Compiles Part 6 comparison charts and copies existing single-run test evaluation figures
into reports/figs/week3/ without re-running any test split evaluation.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
FIGS_DIR = REPO_ROOT / "reports" / "figs" / "week3"

CSGO_AUDIT_JSON = REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "part04_conditions_audit.json"
CSGO_TEST_DIR = REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "test_eval"

VAL_TEST_JSON = REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "test_eval_summary.json"
VAL_TEST_DIR = REPO_ROOT / "runs" / "detect" / "data" / "derived" / "models" / "week3" / "valorant_1280" / "test_eval"


def main() -> None:
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # Copy existing test evaluation figures without moving or deleting originals
    for fname in ["BoxPR_curve.png", "confusion_matrix_normalized.png", "val_batch0_pred.jpg"]:
        src_csgo = CSGO_TEST_DIR / fname
        if src_csgo.is_file():
            shutil.copy2(src_csgo, FIGS_DIR / f"csgo_test_{fname}")
        src_val = VAL_TEST_DIR / fname
        if src_val.is_file():
            shutil.copy2(src_val, FIGS_DIR / f"valorant_1280_test_{fname}")

    with CSGO_AUDIT_JSON.open("r", encoding="utf-8") as f:
        csgo_res = json.load(f)["test_evaluation"]
    with VAL_TEST_JSON.open("r", encoding="utf-8") as f:
        val_res = json.load(f)

    # Build comparison chart across headline overall and target/head classes
    labels = [
        "CS:GO Overall\n(n=53)",
        "CS:GO Target\n(n=63 inst)",
        "CS:GO Head\n(n=63 inst)",
        "Valorant Overall*\n(n=56, 1 rec)",
        "Valorant enemy*\n(n=43 inst)",
        "Valorant enemyhead*\n(n=37 inst)",
    ]

    csgo_by_cls = {c["class_name"]: c for c in csgo_res["per_class"]}
    val_by_cls = {c["class_name"]: c for c in val_res["per_class"]}

    rows = [
        csgo_res["overall"],
        csgo_by_cls["Target"],
        csgo_by_cls["Head"],
        val_res["overall"],
        val_by_cls["enemy"],
        val_by_cls["enemyhead"],
    ]

    precision = [r["precision"] for r in rows]
    recall = [r["recall"] for r in rows]
    map50 = [r["mAP50"] for r in rows]
    map50_95 = [r["mAP50_95"] for r in rows]

    x = np.arange(len(labels))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=150)
    b1 = ax.bar(x - 1.5 * width, precision, width, label="Precision", color="#2b5c8f")
    b2 = ax.bar(x - 0.5 * width, recall, width, label="Recall", color="#4e9a51")
    b3 = ax.bar(x + 0.5 * width, map50, width, label="mAP@0.5", color="#e08e26")
    b4 = ax.bar(x + 1.5 * width, map50_95, width, label="mAP@0.5:0.95", color="#9d5ca5")

    ax.axhline(0.40, color="#c0392b", linestyle="--", linewidth=1.0, alpha=0.8, label="Head Recall Reliability Floor (0.40)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_ylabel("Score")
    ax.set_title(
        "Week 3 Part 6: Single-Run Held-Out Test Comparison — CS:GO (640) vs. Valorant (1280)\n"
        "*Valorant test numbers are single-recording smoke-test feasibility results, not generalisation accuracy"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)

    out_fig = FIGS_DIR / "part06_csgo_vs_valorant_test_comparison.png"
    plt.tight_layout()
    plt.savefig(out_fig)
    plt.close(fig)
    print(f"Saved comparison figure to {out_fig}")


if __name__ == "__main__":
    main()
