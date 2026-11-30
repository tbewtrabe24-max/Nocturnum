"""tests/test_week3_part05.py
Pytest suite for Week 3 Part 5: Valorant YOLOv8 Detector Training (imgsz=960, batch=4).
Verifies training configuration, 1-epoch smoke test artifacts, full training artifacts,
checkpoint integrity, results schema, and raw data preservation.
"""

from __future__ import annotations

import json
import pathlib
import pandas as pd
import yaml
from ultralytics import YOLO

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_valorant_config_960_batch4() -> None:
    cfg_path = _REPO_ROOT / "configs" / "detection.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    v_cfg = cfg["training"]["valorant"]
    assert v_cfg["image_size"] == 960
    assert v_cfg["batch"] == 4
    assert v_cfg["workers"] <= 2
    assert v_cfg["amp"] is True


def test_valorant_smoke_test_artifacts_exist() -> None:
    smoke_dir = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_smoke"
    assert smoke_dir.is_dir(), "valorant_smoke directory missing"
    summary_p = smoke_dir / "training_summary.json"
    assert summary_p.is_file(), "valorant_smoke training_summary.json missing"

    with summary_p.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["status"] == "SUCCESS"
    assert summary["epochs_completed"] == 1
    assert 0 < summary["peak_vram_mb"] < 5120


def test_valorant_training_artifacts_exist() -> None:
    val_dir = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant"
    assert val_dir.is_dir(), "Valorant training directory missing"

    expected_files = [
        val_dir / "weights" / "best.pt",
        val_dir / "weights" / "last.pt",
        val_dir / "results.csv",
        val_dir / "results.png",
        val_dir / "BoxPR_curve.png",
        val_dir / "confusion_matrix_normalized.png",
        val_dir / "training_summary.json",
        val_dir / "environment.yaml",
        val_dir / "resolved_train_config.yaml",
    ]
    for p in expected_files:
        assert p.is_file(), f"Missing Valorant training artifact: {p}"


def test_valorant_weights_checkpoint_integrity() -> None:
    best_pt = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant" / "weights" / "best.pt"
    last_pt = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant" / "weights" / "last.pt"

    assert best_pt.stat().st_size > 5_000_000, "Valorant best.pt is unexpectedly small"
    assert last_pt.stat().st_size > 5_000_000, "Valorant last.pt is unexpectedly small"

    model = YOLO(str(best_pt))
    assert model.task == "detect"
    assert model.names == {0: "crosshair", 1: "enemy", 2: "enemyhead", 3: "teammate"}


def test_valorant_training_summary_schema() -> None:
    summary_p = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant" / "training_summary.json"
    with summary_p.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    assert summary["status"] == "SUCCESS"
    assert summary["game"] == "valorant"
    assert summary["epochs_completed"] >= 10
    assert summary["peak_vram_mb"] > 0
    assert "metrics/mAP50(B)" in summary["final_metrics"]
    assert "metrics/precision(B)" in summary["final_metrics"]
    assert "metrics/recall(B)" in summary["final_metrics"]


def test_valorant_results_csv_structure() -> None:
    csv_p = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant" / "results.csv"
    df = pd.read_csv(csv_p)
    df.columns = [c.strip() for c in df.columns]

    assert len(df) >= 10
    for col in ["epoch", "train/box_loss", "val/box_loss", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)"]:
        assert col in df.columns, f"Missing {col} in Valorant results.csv"


def test_valorant_1280_smoke_and_training_artifacts() -> None:
    smoke_1280 = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280_smoke" / "training_summary.json"
    assert smoke_1280.is_file(), "valorant_1280_smoke training_summary.json missing"
    with smoke_1280.open("r", encoding="utf-8") as f:
        s_data = json.load(f)
    assert s_data["status"] == "SUCCESS"
    assert s_data["epochs_completed"] == 1
    assert 0 < s_data["peak_vram_mb"] < 5120

    val_1280 = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280"
    assert (val_1280 / "weights" / "best.pt").is_file()
    assert (val_1280 / "results.csv").is_file()
    with (val_1280 / "training_summary.json").open("r", encoding="utf-8") as f:
        t_data = json.load(f)
    assert t_data["status"] == "SUCCESS"
    assert t_data["epochs_completed"] >= 10

    test_summary = val_1280 / "test_eval_summary.json"
    assert test_summary.is_file(), "valorant_1280 test_eval_summary.json missing"
    with test_summary.open("r", encoding="utf-8") as f:
        te = json.load(f)
    assert te["split"] == "test"
    assert te["imgsz"] == 1280
    assert len(te["per_class"]) == 4


