"""tests/test_week3_part06_07.py
Pytest suite for Week 3 Part 6 (test comparison), Part 7 (gameplay inference),
and Decisions D2/D3 (unlabelled Roboflow-ready labelling sets).
"""

from __future__ import annotations

import json
import pathlib
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_part06_comparison_artifacts_exist() -> None:
    figs = _REPO_ROOT / "reports" / "figs" / "week3"
    expected = [
        figs / "part06_csgo_vs_valorant_test_comparison.png",
        figs / "csgo_test_BoxPR_curve.png",
        figs / "csgo_test_confusion_matrix_normalized.png",
        figs / "valorant_1280_test_BoxPR_curve.png",
        figs / "valorant_1280_test_confusion_matrix_normalized.png",
        _REPO_ROOT / "reports" / "week3" / "part06_report.md",
        _REPO_ROOT / "reports" / "week3" / "part06_checklist.md",
    ]
    for p in expected:
        assert p.is_file(), f"Missing Part 6 artifact: {p}"


def test_part07_gameplay_inference_artifacts_exist() -> None:
    inf_root = _REPO_ROOT / "reports" / "figs" / "week3" / "gameplay_inference"
    summary_p = inf_root / "gameplay_inference_summary.json"
    assert summary_p.is_file(), "gameplay_inference_summary.json missing"

    with summary_p.open("r", encoding="utf-8") as f:
        s = json.load(f)

    assert s["csgo"]["frames_processed"] == 30
    assert s["valorant"]["frames_processed"] == 24
    assert s["valorant_combat"]["frames_processed"] == 8

    assert (inf_root / "csgo" / "csgo_gameplay_detections.csv").is_file()
    assert (inf_root / "valorant" / "valorant_gameplay_detections.csv").is_file()
    assert (inf_root / "valorant_combat" / "valorant_combat_detections.csv").is_file()
    assert (_REPO_ROOT / "reports" / "week3" / "part07_report.md").is_file()
    assert (_REPO_ROOT / "reports" / "week3" / "part07_checklist.md").is_file()


def test_d2_csgo_competitive_labelling_set() -> None:
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    list_p = det_dir / "csgo_competitive_labelling_frames.txt"
    manifest_p = det_dir / "csgo_competitive_labelling_manifest.csv"
    export_dir = det_dir / "labelling" / "csgo_competitive_set"

    assert list_p.is_file()
    assert manifest_p.is_file()
    assert (export_dir / "classes.txt").is_file()
    assert (export_dir / "LABELLING_GUIDE.md").is_file()

    paths = [l.strip() for l in list_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 60 <= len(paths) <= 100
    for p in paths:
        assert pathlib.Path(p).is_file(), f"Exported CS:GO labelling frame missing: {p}"

    df = pd.read_csv(manifest_p)
    assert len(df) == len(paths)
    assert df["clip_id"].value_counts().max() <= 4
    assert int(df["seed"].iloc[0]) == 42

    # Ensure zero pre-labels were written in images/ or labels/
    txt_files = list((export_dir / "images").glob("*.txt"))
    assert len(txt_files) == 0, "CS:GO labelling set must not contain pre-labelled .txt files"


def test_d3_valorant_sunain_test_labelling_set() -> None:
    det_dir = _REPO_ROOT / "data" / "derived" / "detection"
    list_p = det_dir / "valorant_sunain_test_labelling_frames.txt"
    manifest_p = det_dir / "valorant_sunain_test_labelling_manifest.csv"
    export_dir = det_dir / "labelling" / "valorant_sunain_test_set"

    assert list_p.is_file()
    assert manifest_p.is_file()
    assert (export_dir / "classes.txt").is_file()
    assert (export_dir / "LABELLING_GUIDE.md").is_file()

    paths = [l.strip() for l in list_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert 40 <= len(paths) <= 60
    for p in paths:
        assert pathlib.Path(p).is_file(), f"Exported Valorant labelling frame missing: {p}"

    df = pd.read_csv(manifest_p)
    assert len(df) == len(paths)
    assert df["clip_id"].nunique() >= 10
    res_groups = set(df["resolution_group"].unique())
    assert {"1920x1080", "1920x1200"}.issubset(res_groups)
    assert int(df["seed"].iloc[0]) == 42

    # Ensure zero pre-labels were written
    txt_files = list((export_dir / "images").glob("*.txt"))
    assert len(txt_files) == 0, "Valorant held-out labelling set must not contain pre-labelled .txt files"
