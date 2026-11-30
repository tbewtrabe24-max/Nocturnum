"""tests/test_week4_part02.py
Pytest suite for Week 4 Part 2: TeaPearce Calibration & Optical Flow Resolution Validation (Redo).
"""

from __future__ import annotations

import json
import pathlib
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_part02_reports_exist() -> None:
    rep_p = _REPO_ROOT / "reports" / "week4" / "part02_report.md"
    chk_p = _REPO_ROOT / "reports" / "week4" / "part02_checklist.md"
    json_p = _REPO_ROOT / "reports" / "week4" / "part02_calibration_audit.json"

    assert rep_p.is_file(), "reports/week4/part02_report.md missing"
    assert chk_p.is_file(), "reports/week4/part02_checklist.md missing"
    assert json_p.is_file(), "reports/week4/part02_calibration_audit.json missing"


def test_part02_temporal_lag_audit() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "part02_calibration_audit.json"
    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    lag_sec = data["temporal_lag_audit"]
    assert lag_sec["optimal_lag"] == -1
    assert "-1" in lag_sec["lag_results"]
    assert lag_sec["lag_results"]["-1"]["corr_x"] > 0.50
    assert lag_sec["lag_results"]["-1"]["corr_y"] > 0.55


def test_part02_teapearce_calibration_data() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "part02_calibration_audit.json"
    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    tp = data["teapearce_calibration"]
    focal = tp["focal_lengths_per_axis"]
    assert focal["f_x_px"] == 140.0
    assert focal["f_y_px"] == 100.0

    train_pool = tp["train_subset_files_1_to_5"]["pooled"]
    assert train_pool["total_frame_pairs"] == 4995
    assert train_pool["corr_x"] > 0.50
    assert train_pool["corr_y"] > 0.60
    assert "gain_x_px_per_count" in train_pool
    assert "gain_y_px_per_count" in train_pool

    # Small-count regime checks
    sm = train_pool["small_count_regime"]
    assert 0.025 <= sm["deg_per_count_x"] <= 0.040
    assert 0.025 <= sm["deg_per_count_y"] <= 0.045
    assert 0.80 <= sm["ratio_dpc_x_over_y"] <= 1.05  # Within 20% agreement

    # Check held-out subset
    val_pool = tp["held_out_subset_files_6_to_10"]["pooled"]
    assert val_pool["corr_x"] > 0.55
    assert val_pool["corr_y"] > 0.65


def test_part02_flow_resolution_decisions() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "part02_calibration_audit.json"
    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    flow_val = data["flow_resolution_validation"]
    csgo_dec = flow_val["csgo_decision"]
    assert "800x600" in csgo_dec["resolution"]
    assert "REJECTED" in csgo_dec["half_res_status"]

    val_dec = flow_val["valorant_decision"]
    assert val_dec["selected_scale"] == "0.50x_half_res"
    assert val_dec["half_res_eval"]["mean_correlation"] >= 0.90


def test_part02_report_contents() -> None:
    rep_p = _REPO_ROOT / "reports" / "week4" / "part02_report.md"
    content = rep_p.read_text(encoding="utf-8")

    assert "0.017324" in content
    assert "0.024301" in content
    assert "0.05588" in content or "0.056" in content
    assert "0.031769" in content or "0.0318" in content
    assert "0.035017" in content or "0.0350" in content
    assert "0.9748" in content
