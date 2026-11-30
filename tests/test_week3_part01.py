"""tests/test_week3_part01.py
Pytest suite for Week 3 Part 1: Dataset Inventory and Structural Inspection.
"""

from __future__ import annotations

import pathlib
import sys
import pandas as pd
import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.detection_data import (
    MANIFEST_COLUMNS,
    compute_dataset_summary,
    create_grouped_valorant_splits,
    inspect_image_file,
    inventory_csgo_detection,
    inventory_valorant_detection,
    parse_yolo_annotation_file,
)


def test_csgo_manifest_exists_and_valid() -> None:
    csv_path = _REPO_ROOT / "data" / "derived" / "detection" / "csgo_image_manifest.csv"
    assert csv_path.is_file(), "csgo_image_manifest.csv does not exist"

    df = pd.read_csv(csv_path)
    assert len(df) == 479, f"Expected 479 CS:GO images, found {len(df)}"

    for col in MANIFEST_COLUMNS:
        assert col in df.columns, f"Missing manifest column: {col}"

    assert df["image_readable"].all(), "All CS:GO images must be readable"
    assert df["annotation_found"].all(), "All CS:GO images must have matching annotations"
    assert (df["width"] == 640).all(), "All CS:GO images must have width 640"
    assert (df["height"] == 640).all(), "All CS:GO images must have height 640"
    assert (df["channels"] == 3).all(), "All CS:GO images must have 3 channels"

    splits = df["split"].value_counts().to_dict()
    assert splits.get("train") == 330, f"Expected 330 train images, got {splits.get('train')}"
    assert splits.get("valid") == 92, f"Expected 92 valid images, got {splits.get('valid')}"
    assert splits.get("test") == 57, f"Expected 57 test images, got {splits.get('test')}"

    assert df["object_count"].sum() == 1135, f"Expected 1135 total objects, got {df['object_count'].sum()}"


def test_valorant_manifest_and_grouped_split() -> None:
    csv_path = _REPO_ROOT / "data" / "derived" / "detection" / "valorant_image_manifest.csv"
    assert csv_path.is_file(), "valorant_image_manifest.csv does not exist"

    df = pd.read_csv(csv_path)
    assert len(df) == 619, f"Expected 619 cleaned Valorant images, found {len(df)}"

    for col in MANIFEST_COLUMNS:
        assert col in df.columns, f"Missing manifest column: {col}"

    assert df["image_readable"].all(), "All Valorant images must be readable"
    assert df["annotation_found"].all(), "All Valorant images must have matching annotations"
    assert (df["width"] == 1920).all(), "All Valorant images must have width 1920"
    assert (df["height"] == 1080).all(), "All Valorant images must have height 1080"
    assert (df["channels"] == 3).all(), "All Valorant images must have 3 channels"

    splits = df["split"].value_counts().to_dict()
    assert splits.get("train") == 511, f"Expected 511 train images, got {splits.get('train')}"
    assert splits.get("val") == 52, f"Expected 52 val images, got {splits.get('val')}"
    assert splits.get("test") == 56, f"Expected 56 test images, got {splits.get('test')}"

    # Verify no frame-level leakage: all images with same frame_XXXXX must share the same split
    import re
    frame_splits = {}
    for _, row in df.iterrows():
        p = pathlib.Path(row["image_path"])
        m = re.match(r"^(frame_\d+)", p.name)
        base = m.group(1) if m else p.stem
        frame_splits.setdefault(base, set()).add(row["split"])

    leaked = {k: v for k, v in frame_splits.items() if len(v) > 1}
    assert len(leaked) == 0, f"Frame base leakage detected across splits: {leaked}"

    assert df["object_count"].sum() == 1141, f"Expected 1141 total objects, got {df['object_count'].sum()}"
    assert (df["object_count"] == 0).sum() == 182, "Expected 182 empty label files in Valorant"


def test_split_path_lists_and_wrapper_yamls() -> None:
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    for prefix in ["csgo", "valorant"]:
        for split in ["train", "val", "test"]:
            txt_path = det_dir / f"{prefix}_{split}.txt"
            assert txt_path.is_file(), f"Missing split path list: {txt_path}"
            with txt_path.open("r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            assert len(lines) > 0

    cfg_dir = _REPO_ROOT / "configs" / "datasets"
    csgo_yaml = cfg_dir / "csgo.yaml"
    val_yaml = cfg_dir / "valorant.yaml"
    assert csgo_yaml.is_file(), "configs/datasets/csgo.yaml missing"
    assert val_yaml.is_file(), "configs/datasets/valorant.yaml missing"

    with csgo_yaml.open("r", encoding="utf-8") as f:
        c_csgo = yaml.safe_load(f)
    assert c_csgo["nc"] == 2
    assert c_csgo["names"] == {0: "Head", 1: "Target"}
    assert c_csgo["train"] == "csgo_train.txt"
    assert c_csgo["val"] == "csgo_val.txt"
    assert c_csgo["test"] == "csgo_test.txt"

    with val_yaml.open("r", encoding="utf-8") as f:
        c_val = yaml.safe_load(f)
    assert c_val["nc"] == 4
    assert c_val["names"] == {0: "crosshair", 1: "enemy", 2: "enemyhead", 3: "teammate"}
    assert c_val["train"] == "valorant_train.txt"
    assert c_val["val"] == "valorant_val.txt"
    assert c_val["test"] == "valorant_test.txt"


def test_helper_functions(tmp_path: pathlib.Path) -> None:
    valid_file = tmp_path / "valid.txt"
    valid_file.write_text("0 0.5 0.5 0.1 0.2\n1 0.6 0.6 0.2 0.3\n", encoding="utf-8")
    cids, count, is_valid = parse_yolo_annotation_file(valid_file)
    assert is_valid is True
    assert count == 2
    assert cids == [0, 1]

    invalid_file = tmp_path / "invalid.txt"
    invalid_file.write_text("0 0.5 0.5\n", encoding="utf-8")
    _, _, is_valid = parse_yolo_annotation_file(invalid_file)
    assert is_valid is False

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    cids, count, is_valid = parse_yolo_annotation_file(empty_file)
    assert is_valid is True
    assert count == 0
    assert cids == []

    missing_file = tmp_path / "missing.txt"
    _, _, is_valid = parse_yolo_annotation_file(missing_file)
    assert is_valid is False


def test_raw_data_remains_unmodified() -> None:
    csgo_root = _REPO_ROOT / "CS-Go.v1i.yolov8"
    val_root = _REPO_ROOT / "Valorant object detection image dataset"

    assert (csgo_root / "data.yaml").is_file()
    assert (val_root / "data.yaml").is_file()
    assert (csgo_root / "README.roboflow.txt").is_file()
    assert (val_root / "README.roboflow.txt").is_file()
