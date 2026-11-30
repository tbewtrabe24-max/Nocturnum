"""scripts/train_valorant_detector.py
CLI script to smoke-test (1 epoch) and train the Valorant YOLOv8 detector at imgsz=960, batch=4.
Saves model weights, logs, loss curves, confusion matrices, and training summaries under
data/derived/models/week3/valorant/ (or valorant_smoke/ for --smoke-test).
"""

from __future__ import annotations

import argparse
import pathlib
import sys

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.train_detector import resolve_training_args, train_detector


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Valorant YOLOv8 detector")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a 1-epoch smoke test at configured imgsz and batch to measure peak VRAM.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Optional override for image size (e.g. 1280).",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional override for output run directory name (e.g. valorant_1280).",
    )
    args = parser.parse_args()

    print("=" * 75)
    mode_label = "1-Epoch VRAM Smoke Test" if args.smoke_test else "Full 50-Epoch Training"
    print(f"Nocturnum Week 3 Part 5: Valorant YOLOv8 Detector ({mode_label})")
    print("=" * 75)

    config_path = _REPO_ROOT / "configs" / "detection.yaml"
    training_args = resolve_training_args(config_path, "valorant")

    if args.imgsz is not None:
        training_args["imgsz"] = int(args.imgsz)
    if args.name is not None:
        training_args["name"] = args.name

    if args.smoke_test:
        training_args["epochs"] = 1
        if args.name is None:
            training_args["name"] = "valorant_smoke"
        training_args["save_period"] = -1

    print("\nResolved Valorant Training Arguments:")
    for k, v in training_args.items():
        print(f"  {k}: {v}")

    summary = train_detector(training_args)

    print("\n" + "=" * 75)
    print(f"Valorant {mode_label} Finished Successfully")
    print("=" * 75)
    print(f"Epochs Completed:  {summary['epochs_completed']} (Early stopped: {summary['early_stopped']})")
    print(f"Elapsed Time:      {summary['duration_formatted']}")
    print(f"Peak VRAM:         {summary['peak_vram_mb']} MB")
    print(f"Best Checkpoint:   {summary['best_weights']}")
    print(f"Results CSV:       {summary['results_csv']}")

    fm = summary.get("final_metrics", {})
    if fm:
        print("\nFinal Epoch Metrics (52-image single-recording val split):")
        for k in ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
            if k in fm:
                print(f"  {k}: {fm[k]:.4f}")


if __name__ == "__main__":
    main()

