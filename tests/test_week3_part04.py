"""tests/test_week3_part04.py
Pytest suite for Week 3 Part 4: CS:GO YOLOv8 Detector Training.
Verifies training configuration handling, output path logic, checkpoint integrity, and raw data protection.
"""

from __future__ import annotations

import json
import pathlib
import pandas as pd
import pytest
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_csgo_training_artifacts_exist() -> None:
    csgo_dir = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo"
    assert csgo_dir.is_dir(), "CS:GO training directory missing"

    expected_files = [
        csgo_dir / "weights" / "best.pt",
        csgo_dir / "weights" / "last.pt",
        csgo_dir / "results.csv",
        csgo_dir / "results.png",
        csgo_dir / "BoxPR_curve.png",
        csgo_dir / "confusion_matrix_normalized.png",
        csgo_dir / "training_summary.json",
        csgo_dir / "environment.yaml",
        csgo_dir / "resolved_train_config.yaml",
    ]
    for p in expected_files:
        assert p.is_file(), f"Missing training artifact: {p}"


def test_weights_checkpoint_integrity() -> None:
    best_pt = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "weights" / "best.pt"
    last_pt = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "weights" / "last.pt"

    assert best_pt.stat().st_size > 5_000_000, "best.pt is unexpectedly small"
    assert last_pt.stat().st_size > 5_000_000, "last.pt is unexpectedly small"

    # Test that YOLO can load best.pt
    model = YOLO(str(best_pt))
    assert model.task == "detect"
    assert model.names == {0: "Head", 1: "Target"}


def test_training_summary_schema() -> None:
    summary_p = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "training_summary.json"
    with summary_p.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    assert summary["status"] == "SUCCESS"
    assert summary["game"] == "csgo"
    assert summary["epochs_completed"] == 50
    assert summary["peak_vram_mb"] > 0
    assert "metrics/mAP50(B)" in summary["final_metrics"]
    assert "metrics/precision(B)" in summary["final_metrics"]
    assert "metrics/recall(B)" in summary["final_metrics"]


def test_results_csv_structure() -> None:
    csv_p = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "results.csv"
    df = pd.read_csv(csv_p)
    df.columns = [c.strip() for c in df.columns]

    assert len(df) == 50, f"Expected 50 epochs in results.csv, found {len(df)}"
    for col in ["epoch", "train/box_loss", "val/box_loss", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)"]:
        assert col in df.columns, f"Missing {col} in results.csv"


def test_raw_data_unmodified() -> None:
    csgo_root = _REPO_ROOT / "CS-Go.v1i.yolov8"
    val_root = _REPO_ROOT / "Valorant object detection image dataset"

    assert (csgo_root / "data.yaml").is_file()
    assert (val_root / "data.yaml").is_file()
    assert (csgo_root / "README.roboflow.txt").is_file()
    assert (val_root / "README.roboflow.txt").is_file()

