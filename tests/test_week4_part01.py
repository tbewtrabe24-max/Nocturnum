"""tests/test_week4_part01.py
Pytest suite for Week 4 Part 1: Head Centroid Error Profiling & Height Binning Audit.
"""

from __future__ import annotations

import json
import pathlib
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_part01_reports_exist() -> None:
    rep_p = _REPO_ROOT / "reports" / "week4" / "part01_report.md"
    chk_p = _REPO_ROOT / "reports" / "week4" / "part01_checklist.md"
    json_p = _REPO_ROOT / "reports" / "week4" / "head_estimate_error_audit.json"

    assert rep_p.is_file(), "reports/week4/part01_report.md missing"
    assert chk_p.is_file(), "reports/week4/part01_checklist.md missing"
    assert json_p.is_file(), "reports/week4/head_estimate_error_audit.json missing"


def test_part01_head_estimate_audit_data() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "head_estimate_error_audit.json"
    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Alpha decision
    alpha_sec = data["alpha_selection"]
    assert alpha_sec["selected_production_alpha"] == 0.10
    assert "0.10" in alpha_sec["decision"]

    # 2. Detected body evaluation (Primary production pipeline)
    det_eval = data["detected_body_evaluation"]
    csgo_det = det_eval["csgo_test"]
    assert csgo_det["total_gt_heads"] == 63
    assert csgo_det["matched_detected_bodies"] >= 55

    csgo_stats = csgo_det["alpha_0_10"]
    assert csgo_stats["pixel_error"]["mean"] < 5.0
    assert csgo_stats["pixel_error"]["median"] < 4.0
    assert csgo_stats["angular_error_deg"]["mean"] < 1.0
    assert "by_body_height" in csgo_stats
    assert "small_lt_60px" in csgo_stats["by_body_height"]
    assert "medium_60_to_120px" in csgo_stats["by_body_height"]
    assert "large_ge_120px" in csgo_stats["by_body_height"]

    val_det = det_eval["valorant_d3b"]
    assert val_det["total_gt_heads"] == 27
    assert val_det["matched_detected_bodies"] >= 20

    val_stats = val_det["alpha_0_10"]
    assert val_stats["pixel_error"]["mean"] < 6.0
    assert val_stats["pixel_error"]["median"] < 4.5
    assert val_stats["angular_error_deg"]["mean"] < 0.5
    assert "by_body_height" in val_stats
    assert "small_lt_100px" in val_stats["by_body_height"]
    assert "medium_100_to_180px" in val_stats["by_body_height"]
    assert "large_ge_180px" in val_stats["by_body_height"]

    # 3. Ground truth body baseline
    gt_eval = data["ground_truth_body_baseline"]
    assert gt_eval["csgo_test"]["instances"] == 63
    assert gt_eval["valorant_d3b"]["instances"] == 27


def test_part01_report_contents() -> None:
    rep_p = _REPO_ROOT / "reports" / "week4" / "part01_report.md"
    content = rep_p.read_text(encoding="utf-8")

    assert "head_source" in content
    assert "4.11" in content
    assert "3.24" in content
    assert "4.45" in content
    assert "3.67" in content
    assert "unverified" in content.lower()
