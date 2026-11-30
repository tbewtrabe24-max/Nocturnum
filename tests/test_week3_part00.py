"""tests/test_week3_part00.py
Pytest suite for Week 3 Part 0: Readiness, environment, and configuration.
"""

from __future__ import annotations

import pathlib
import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_detection_config_exists_and_valid() -> None:
    cfg_path = _REPO_ROOT / "configs" / "detection.yaml"
    assert cfg_path.is_file(), "configs/detection.yaml is missing"

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for section in ["datasets", "training", "inference", "evaluation"]:
        assert section in cfg, f"Missing section '{section}' in configs/detection.yaml"

    assert "csgo" in cfg["datasets"]
    assert "valorant" in cfg["datasets"]

    # Verify paths exist on disk
    csgo_root = pathlib.Path(cfg["datasets"]["csgo"]["root"])
    val_root = pathlib.Path(cfg["datasets"]["valorant"]["root"])
    assert csgo_root.is_dir(), f"CS:GO dataset root not found: {csgo_root}"
    assert val_root.is_dir(), f"Valorant dataset root not found: {val_root}"


def test_week3_directories_exist() -> None:
    expected_dirs = [
        _REPO_ROOT / "data" / "derived" / "detection",
        _REPO_ROOT / "data" / "derived" / "models" / "week3",
        _REPO_ROOT / "reports" / "week3",
        _REPO_ROOT / "reports" / "figs" / "week3",
    ]
    for d in expected_dirs:
        assert d.is_dir(), f"Required Week 3 directory missing: {d}"


def test_week2_artifacts_preserved() -> None:
    manifest = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    labels_audit = _REPO_ROOT / "data" / "derived" / "labels_audit.csv"
    assert manifest.is_file(), "data/derived/manifest.csv must be preserved"
    assert labels_audit.is_file(), "data/derived/labels_audit.csv must be preserved"


def test_gpu_environment_and_checkpoint() -> None:
    import torch
    import torchvision
    import ultralytics

    assert torch.__version__.startswith("2.14.1")
    assert torchvision.__version__.startswith("0.29.1")
    assert ultralytics.__version__.startswith("8.4.199")
    assert torch.cuda.is_available(), "CUDA must be available for PyTorch"

    checkpoint = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "yolov8n.pt"
    assert checkpoint.is_file(), "yolov8n.pt missing in data/derived/models/week3"
    assert checkpoint.stat().st_size == 6549796


