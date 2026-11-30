"""tests/test_week4_part04.py
Pytest suite for Week 4 Part 4: Synthetic Shift Audit, Saturation Curves & Smoke Feature Extraction.
"""

from __future__ import annotations

import json
import pathlib
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_synthetic_shift_audit_artifact_exists() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "synthetic_shift_and_saturation_audit.json"
    plot_p = _REPO_ROOT / "reports" / "figs" / "week4" / "teapearce_binned_flow_vs_count.png"
    subpix_p = _REPO_ROOT / "reports" / "week4" / "tuned_subpixel_and_calibration_audit.json"

    assert json_p.is_file(), "synthetic_shift_and_saturation_audit.json missing"
    assert plot_p.is_file(), "teapearce_binned_flow_vs_count.png plot missing"
    assert plot_p.stat().st_size > 1000, "plot file is empty or too small"
    assert subpix_p.is_file(), "tuned_subpixel_and_calibration_audit.json missing"


def test_synthetic_shift_saturation_data() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "synthetic_shift_and_saturation_audit.json"
    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Calibration finding recorded
    calib = data["calibration_finding"]
    assert "0.032" in calib["value"]
    assert calib["status"] == "EMPIRICAL"
    assert "UNVERIFIED" in calib["cause"]

    # 2. Flick displacement calculations
    flicks = data["flick_displacement_calculations"]
    assert "csgo_full_800x600" in flicks
    assert "teapearce_280x150" in flicks
    assert "valorant_half_960x540" in flicks

    # Check CS:GO flick displacement: 300 deg/s at 32 fps ~ 66 px
    csgo_300 = flicks["csgo_full_800x600"]["speeds"]["300_deg_s"]["32_fps"]
    assert 60.0 <= csgo_300["displacement_px"] <= 70.0

    # 3. Synthetic shift tests
    synth = data["synthetic_shift_audit"]
    assert "csgo_masked_roi_800x600" in synth
    assert "teapearce_280x150" in synth
    assert "valorant_central_roi_960x540" in synth

    # CS:GO tuned settings should track 60 px with rel_error < 0.05
    csgo_eval = synth["csgo_masked_roi_800x600"]["tuned_eval"]
    eval_60 = next(e for e in csgo_eval if e["true_shift_px"] == 60.0)
    assert eval_60["rel_error"] < 0.05
    assert 58.0 <= eval_60["recovered_shift_textured_median"] <= 61.0

    # 4. TeaPearce ROI vs full-frame
    roi_comp = data["teapearce_roi_vs_full_frame"]
    assert "mean_corr_x_full_frame" in roi_comp
    assert "mean_corr_x_central_roi" in roi_comp


def test_tuned_subpixel_and_calibration_audit() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "tuned_subpixel_and_calibration_audit.json"
    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    sub = data["subpixel_evaluation"]
    assert "teapearce_280x150" in sub
    assert "csgo_800x600_masked_roi" in sub
    assert "valorant_960x540_central_roi" in sub

    # Valorant 960x540 tracks subpixel shifts with high precision
    val_sub = sub["valorant_960x540_central_roi"]
    shift_05 = next(s for s in val_sub if s["true_shift_px"] == 0.5)
    assert 0.45 <= shift_05["recovered_shift_px"] <= 0.55

    # Check TeaPearce tuned calibration
    tr = data["train_calibration_files_1_to_5"]
    sm = tr["small_count_regime"]
    assert 0.030 <= sm["deg_per_count_x"] <= 0.050
    assert 0.040 <= sm["deg_per_count_y"] <= 0.060


def test_smoke_features_and_distributions() -> None:
    json_p = _REPO_ROOT / "reports" / "week4" / "smoke_feature_distribution_audit.json"
    if not json_p.is_file():
        pytest.skip("smoke_feature_distribution_audit.json not yet generated")

    with json_p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    assert ("whole_clips" in data["version_tag"]) or ("smoke_v4" in data["version_tag"])
    dist = data["distributions"]

    assert dist["csgo"]["total_clips"] == 20
    assert dist["valorant"]["total_clips"] == 20
    assert dist["teapearce"]["total_clips"] == 5

    # Whole clips should have substantially more frames than 300 cap (CS:GO > 20000 frames)
    assert dist["csgo"]["total_frames"] > 15000
    assert dist["valorant"]["total_frames"] > 10000
    assert dist["teapearce"]["total_frames"] >= 4900

    for g in ["csgo", "valorant", "teapearce"]:
        assert "norm_mag" in dist[g]
        assert "static_period_pct" in dist[g]
        assert "clip_jerk_over_vel" in dist[g]
        assert "clip_log_jerk_over_vel" in dist[g]
        assert "clip_peak_over_med" in dist[g]
        assert "per_clip_max_over_med" in dist[g]
        assert "clip_reversal_rate" in dist[g]

    # Verify parquet files exist
    feat_dir = _REPO_ROOT / "data" / "derived" / "features" / "week4_smoke"
    assert (feat_dir / "csgo").is_dir()
    assert (feat_dir / "valorant").is_dir()
    assert (feat_dir / "teapearce").is_dir()

    assert len(list((feat_dir / "csgo").glob("*.parquet"))) == 20
    assert len(list((feat_dir / "valorant").glob("*.parquet"))) == 20
    assert len(list((feat_dir / "teapearce").glob("*.parquet"))) == 5


def test_controlled_benchmark_and_feature_shift_audits() -> None:
    ctrl_p = _REPO_ROOT / "reports" / "week4" / "controlled_flow_benchmark_audit.json"
    shift_p = _REPO_ROOT / "reports" / "week4" / "estimator_poly_n_feature_shift_audit.json"

    assert ctrl_p.is_file(), "controlled_flow_benchmark_audit.json missing"
    assert shift_p.is_file(), "estimator_poly_n_feature_shift_audit.json missing"

    with ctrl_p.open("r", encoding="utf-8") as f:
        cdata = json.load(f)
    assert len(cdata["benchmark_results"]) == 6

    # Verify TeaPearce unscaled w=25 p7 achieved held-out r >= 0.58
    c_unscaled_p7 = next(c for c in cdata["benchmark_results"] if c["candidate_id"] == "unscaled_w25_p7")
    assert c_unscaled_p7["teapearce_calibration"]["mean_corr"] >= 0.58
    assert c_unscaled_p7["teapearce_calibration"]["nominal_isotropy_ratio"] > 0.75

    with shift_p.open("r", encoding="utf-8") as f:
        sdata = json.load(f)
    for g in ["csgo", "valorant", "teapearce"]:
        assert g in sdata
        assert len(sdata[g]) > 0
        for item in sdata[g]:
            assert item["corr_velocity"] > 0.85
            assert item["corr_log_jerk_over_vel"] > 0.80

