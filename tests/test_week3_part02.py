"""tests/test_week3_part02.py
Pytest suite for Week 3 Part 2: Annotation audit, bounding box validity, and leakage / duplicate check.
"""

from __future__ import annotations

import pathlib
import sys
import cv2
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from nocturnum.detection_data import (
    audit_dataset_labels,
    detect_dataset_duplicates,
    render_annotation_preview,
)


def test_label_audit_csvs_exist_and_valid() -> None:
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    csgo_csv = det_dir / "csgo_label_audit.csv"
    val_csv = det_dir / "valorant_label_audit.csv"

    assert csgo_csv.is_file(), "csgo_label_audit.csv missing"
    assert val_csv.is_file(), "valorant_label_audit.csv missing"

    csgo_df = pd.read_csv(csgo_csv)
    val_df = pd.read_csv(val_csv)

    # CS:GO cleaned: 1109 boxes + 6 empty images = 1115 rows (468 images)
    assert len(csgo_df) == 1115, f"Expected 1115 CS:GO audit rows, got {len(csgo_df)}"
    # Valorant cleaned: 1141 boxes + 182 empty images = 1323 rows (619 images)
    assert len(val_df) == 1323, f"Expected 1323 Valorant audit rows, got {len(val_df)}"

    required_cols = [
        "image_path", "annotation_path", "split", "image_width", "image_height",
        "box_index", "class_id", "class_name", "x_center", "y_center", "width", "height",
        "x1_px", "y1_px", "x2_px", "y2_px", "width_px", "height_px", "area_px", "area_fraction",
        "touches_boundary", "is_out_of_bounds", "is_zero_area", "is_known_class",
    ]
    for col in required_cols:
        assert col in csgo_df.columns, f"Missing {col} in csgo_label_audit.csv"
        assert col in val_df.columns, f"Missing {col} in valorant_label_audit.csv"


def test_no_invalid_or_zero_area_boxes() -> None:
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    csgo_df = pd.read_csv(det_dir / "csgo_label_audit.csv")
    val_df = pd.read_csv(det_dir / "valorant_label_audit.csv")

    csgo_boxes = csgo_df[csgo_df["box_index"] >= 0]
    val_boxes = val_df[val_df["box_index"] >= 0]

    assert not csgo_boxes["is_zero_area"].any(), "Found zero-area box in CS:GO"
    assert not val_boxes["is_zero_area"].any(), "Found zero-area box in Valorant"

    assert not csgo_boxes["is_out_of_bounds"].any(), "Found out-of-bounds box in CS:GO"
    assert not val_boxes["is_out_of_bounds"].any(), "Found out-of-bounds box beyond epsilon in Valorant"

    assert csgo_boxes["is_known_class"].all(), "Found unknown class ID in CS:GO"
    assert val_boxes["is_known_class"].all(), "Found unknown class ID in Valorant"


def test_class_counts_match_ground_truth() -> None:
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    csgo_df = pd.read_csv(det_dir / "csgo_label_audit.csv")
    val_df = pd.read_csv(det_dir / "valorant_label_audit.csv")

    csgo_boxes = csgo_df[csgo_df["box_index"] >= 0]
    val_boxes = val_df[val_df["box_index"] >= 0]

    csgo_counts = csgo_boxes["class_name"].value_counts().to_dict()
    assert csgo_counts.get("Head") == 552
    assert csgo_counts.get("Target") == 557

    val_counts = val_boxes["class_name"].value_counts().to_dict()
    assert val_counts.get("crosshair") == 404
    assert val_counts.get("enemy") == 215
    assert val_counts.get("enemyhead") == 190
    assert val_counts.get("teammate") == 332


def test_visual_preview_samples_exist() -> None:
    figs_dir = _REPO_ROOT / "reports" / "figs" / "week3"
    assert figs_dir.is_dir(), "reports/figs/week3 directory missing"

    csgo_previews = list(figs_dir.glob("csgo_sample_*.png"))
    val_previews = list(figs_dir.glob("valorant_sample_*.png"))

    assert len(csgo_previews) >= 10, f"Expected >=10 CS:GO previews, found {len(csgo_previews)}"
    assert len(val_previews) >= 10, f"Expected >=10 Valorant previews, found {len(val_previews)}"

    for p in csgo_previews + val_previews:
        assert p.stat().st_size > 50_000, f"Preview image {p.name} appears suspiciously small"
        img = cv2.imread(str(p))
        assert img is not None, f"Could not read preview image {p.name}"
        assert img.shape[0] > 100 and img.shape[1] > 100


def test_duplicate_detection_logic(tmp_path: pathlib.Path) -> None:
    # Test detect_dataset_duplicates on a synthetic manifest
    import numpy as np

    img1 = tmp_path / "img1.jpg"
    img2 = tmp_path / "img2.jpg"
    img3 = tmp_path / "img3.jpg"

    # Write synthetic images: img1 and img2 identical, img3 different
    mat1 = np.full((100, 100, 3), 128, dtype=np.uint8)
    mat3 = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(img1), mat1)
    cv2.imwrite(str(img2), mat1)
    cv2.imwrite(str(img3), mat3)

    synth_df = pd.DataFrame([
        {"image_path": str(img1), "split": "train"},
        {"image_path": str(img2), "split": "test"},
        {"image_path": str(img3), "split": "train"},
    ])

    dups = detect_dataset_duplicates(synth_df, threshold=2)
    assert dups["exact_duplicate_groups"] == 1
    assert dups["exact_cross_split_groups"] == 1

