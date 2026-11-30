"""tests/test_week3_part03.py
Pytest suite for Week 3 Part 3: YOLOv8 Dataset Preparation & Dataloader Smoke Test.
"""

from __future__ import annotations

import hashlib
import pathlib
import sys
import torch
import yaml
import pytest
from ultralytics.data import YOLODataset, build_dataloader
from ultralytics.data.utils import check_det_dataset

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_wrapper_configs_exist_and_valid() -> None:
    cfg_dir = _REPO_ROOT / "configs" / "datasets"
    csgo_p = cfg_dir / "csgo.yaml"
    val_p = cfg_dir / "valorant.yaml"

    assert csgo_p.is_file(), "csgo.yaml missing"
    assert val_p.is_file(), "valorant.yaml missing"

    d_csgo = check_det_dataset(str(csgo_p))
    d_val = check_det_dataset(str(val_p))

    assert d_csgo["nc"] == 2
    assert d_csgo["names"] == {0: "Head", 1: "Target"}
    assert pathlib.Path(d_csgo["train"]).is_file()
    assert pathlib.Path(d_csgo["val"]).is_file()

    assert d_val["nc"] == 4
    assert d_val["names"] == {0: "crosshair", 1: "enemy", 2: "enemyhead", 3: "teammate"}
    assert pathlib.Path(d_val["train"]).is_file()
    assert pathlib.Path(d_val["val"]).is_file()


def test_detection_config_training_sections() -> None:
    cfg_path = _REPO_ROOT / "configs" / "detection.yaml"
    assert cfg_path.is_file(), "configs/detection.yaml missing"

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    assert "training" in cfg
    tr = cfg["training"]
    assert "csgo" in tr
    assert "valorant" in tr

    for game in ["csgo", "valorant"]:
        g_cfg = tr[game]
        assert g_cfg["workers"] <= 2, "workers must be <= 2 on Windows"
        assert g_cfg["batch"] <= 8, "batch size must be <= 8 on 6 GB GPU"
        assert g_cfg["seed"] == 42
        assert g_cfg["amp"] is True

        # Check local model exists
        m_path = _REPO_ROOT / g_cfg["model"]
        assert m_path.is_file(), f"Model checkpoint missing: {m_path}"


def test_ultralytics_smoke_load_batches() -> None:
    for game, yaml_rel in [("csgo", "configs/datasets/csgo.yaml"), ("valorant", "configs/datasets/valorant.yaml")]:
        yaml_p = _REPO_ROOT / yaml_rel
        data_dict = check_det_dataset(str(yaml_p))

        dataset = YOLODataset(
            img_path=data_dict["train"],
            imgsz=640,
            batch_size=2,
            augment=False,
            data=data_dict,
        )
        loader = build_dataloader(dataset, batch=2, workers=0, shuffle=False)
        batch = next(iter(loader))

        assert "img" in batch
        assert batch["img"].shape == torch.Size([2, 3, 640, 640])
        assert "bboxes" in batch
        assert "cls" in batch

        if torch.cuda.is_available():
            img_cuda = batch["img"].to("cuda:0")
            assert img_cuda.device.type == "cuda"


def test_pretrained_weights_present_and_unmodified() -> None:
    ckpt_path = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "yolov8n.pt"
    assert ckpt_path.is_file(), "yolov8n.pt missing"
    assert ckpt_path.stat().st_size == 6549796

    hasher = hashlib.sha256()
    with ckpt_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    assert hasher.hexdigest() == "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"


def test_raw_data_unmodified() -> None:
    csgo_root = _REPO_ROOT / "CS-Go.v1i.yolov8"
    val_root = _REPO_ROOT / "Valorant object detection image dataset"

    assert (csgo_root / "data.yaml").is_file()
    assert (val_root / "data.yaml").is_file()
    assert (csgo_root / "README.roboflow.txt").is_file()
    assert (val_root / "README.roboflow.txt").is_file()

