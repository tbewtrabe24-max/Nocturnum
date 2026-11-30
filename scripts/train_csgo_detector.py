"""scripts/train_csgo_detector.py
CLI script to train the CS:GO YOLOv8 detector using Roboflow dataset.
Saves model weights, logs, loss curves, confusion matrices, and training summaries under data/derived/models/week3/csgo/.
"""

from __future__ import annotations

import pathlib
import sys
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.train_detector import resolve_training_args, train_detector


def main() -> None:
    print("=" * 75)
    print("Nocturnum Week 3 Part 4: Train CS:GO YOLOv8 Detector")
    print("=" * 75)

    config_path = _REPO_ROOT / "configs" / "detection.yaml"
    training_args = resolve_training_args(config_path, "csgo")

    print("\nResolved CS:GO Training Arguments:")
    for k, v in training_args.items():
        print(f"  {k}: {v}")

    # Launch training
    summary = train_detector(training_args)

    print("\n" + "=" * 75)
    print("CS:GO Training Run Finished Successfully")
    print("=" * 75)
    print(f"Epochs Completed:  {summary['epochs_completed']} (Early stopped: {summary['early_stopped']})")
    print(f"Elapsed Time:      {summary['duration_formatted']}")
    print(f"Peak VRAM:         {summary['peak_vram_mb']} MB")
    print(f"Best Checkpoint:   {summary['best_weights']}")
    print(f"Results CSV:       {summary['results_csv']}")

    fm = summary.get("final_metrics", {})
    if fm:
        print("\nFinal Epoch Metrics:")
        for k in ["metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
            if k in fm:
                print(f"  {k}: {fm[k]:.4f}")


if __name__ == "__main__":
    main()

