"""tests/test_week4_part00.py
Pytest suite for Week 4 Part 0: Readiness, extraction audit, calibration issues, and plan.
"""

from __future__ import annotations

import json
import pathlib
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_week4_reports_exist() -> None:
    rep_path = _REPO_ROOT / "reports" / "week4" / "part00_report.md"
    chk_path = _REPO_ROOT / "reports" / "week4" / "part00_checklist.md"
    assert rep_path.is_file(), "reports/week4/part00_report.md missing"
    assert chk_path.is_file(), "reports/week4/part00_checklist.md missing"


def test_week2_manifest_and_labels_audit_intact() -> None:
    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    labels_audit_p = _REPO_ROOT / "data" / "derived" / "labels_audit.csv"

    assert manifest_p.is_file(), "data/derived/manifest.csv missing"
    assert labels_audit_p.is_file(), "data/derived/labels_audit.csv missing"

    df_m = pd.read_csv(manifest_p)
    df_l = pd.read_csv(labels_audit_p)

    assert len(df_m) == 494, f"Expected 494 manifest rows, found {len(df_m)}"
    assert len(df_l) == 494, f"Expected 494 label audit rows, found {len(df_l)}"

    # Check subset distribution
    counts = df_m["subset"].value_counts().to_dict()
    assert counts.get("csgo_competitive") == 355
    assert counts.get("valorant") == 126
    assert counts.get("csgo_expert") == 13


def test_cfr_verification() -> None:
    manifest_p = _REPO_ROOT / "data" / "derived" / "manifest.csv"
    df = pd.read_csv(manifest_p)

    # Every clip should have constant pts deltas (CFR)
    diff = (df["pts_delta_max_s"] - df["pts_delta_min_s"]).abs()
    assert (diff < 1e-4).all(), "Detected variable frame rate (VFR) in video manifest"


def test_champion_weights_ready() -> None:
    csgo_best = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "csgo" / "weights" / "best.pt"
    val_best = _REPO_ROOT / "data" / "derived" / "models" / "week3" / "valorant_1280" / "weights" / "best.pt"

    assert csgo_best.is_file(), f"Missing champion CS:GO detector weights: {csgo_best}"
    assert val_best.is_file(), f"Missing champion Valorant detector weights: {val_best}"


def test_part00_report_contents() -> None:
    rep_p = _REPO_ROOT / "reports" / "week4" / "part00_report.md"
    content = rep_p.read_text(encoding="utf-8")

    # Check for all required calibration issues
    assert "Issue 1" in content and "mouse bins" in content.lower()
    assert "(mouse_x = 22, mouse_y = 16)" in content
    assert "(mouse_x = 22, mouse_y = 28)" in content
    assert "4–48" in content
    assert "Issue 2" in content and "16 hz" in content.lower()
    assert "Issue 3" in content and "re-centering" in content.lower()
    assert "Issue 4" in content and "23 \\text{ X bins}" in content or "23 x bins" in content.lower()
    assert "15 \\text{ Y bins}" in content or "15 y bins" in content.lower()

    # Check for FOV values and caveats
    assert "70.5" in content
    assert "76.3" in content
    assert "focal length" in content.lower() or "fov" in content.lower()
    assert "cheat-labelled clips" in content.lower() or "cheat clips" in content.lower()

    # Check for mandatory Part 1 head error measurement
    assert "top-20%" in content.lower() or "top 20%" in content.lower()
    assert "head_source" in content


def test_d3b_test_set_ready_for_part01() -> None:
    # Verify D3b test set images and labels exist so Part 1 can evaluate top-20% error immediately
    d3b_manifest = _REPO_ROOT / "data" / "derived" / "detection" / "valorant_sunain_d3b_test_labelling_manifest.csv"
    d3b_mapped = _REPO_ROOT / "data" / "derived" / "detection" / "labelling" / "d3b_mapped"

    assert d3b_manifest.is_file()
    assert d3b_mapped.is_dir()
    assert (d3b_mapped / "images").is_dir()
    assert (d3b_mapped / "labels").is_dir()

    lbl_files = list((d3b_mapped / "labels").glob("*.txt"))
    assert len(lbl_files) == 40
