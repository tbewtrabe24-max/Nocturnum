"""tests/test_week4_full_qc.py
Unit tests verifying the integrity and accuracy of the Week 4 Full Dataset QC Report.
"""

from __future__ import annotations

import json
import pathlib
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
QC_JSON_PATH = _REPO_ROOT / "reports" / "week4" / "full_feature_qc_report.json"
QC_MD_PATH = _REPO_ROOT / "reports" / "week4" / "full_feature_qc_report.md"


@pytest.fixture(scope="module")
def qc_data():
    assert QC_JSON_PATH.is_file(), f"Missing QC JSON report: {QC_JSON_PATH}"
    with QC_JSON_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def test_qc_inventory_and_status(qc_data):
    assert qc_data["qc_passed"] is True
    assert qc_data["total_clips"] == 539
    assert qc_data["total_frames"] >= 830_000
    assert qc_data["failed_clips_count"] == 0
    assert qc_data["skipped_clips_count"] == 0
    assert qc_data["total_size_mb"] > 100.0


def test_qc_domain_breakdown(qc_data):
    dstats = qc_data["domain_stats"]
    assert "valorant" in dstats
    assert "teapearce" in dstats
    assert "csgo_expert" in dstats
    assert "csgo_competitive" in dstats

    assert dstats["valorant"]["file_count"] == 126
    assert dstats["teapearce"]["file_count"] == 45
    assert dstats["csgo_expert"]["file_count"] == 13
    assert dstats["csgo_competitive"]["file_count"] == 355


def test_qc_flow_estimators(qc_data):
    dstats = qc_data["domain_stats"]
    assert dstats["valorant"]["estimators_present"] == ["valorant_w31_p5_s1.1"]
    assert dstats["teapearce"]["estimators_present"] == ["teapearce_w25_p7_s1.5"]
    assert dstats["csgo_expert"]["estimators_present"] == ["csgo_w25_p7_s1.5"]
    assert dstats["csgo_competitive"]["estimators_present"] == ["csgo_w25_p7_s1.5"]

    for dname, ds in dstats.items():
        assert ds["estimator_valid"] is True


def test_qc_outliers(qc_data):
    outliers = qc_data["flag_outliers_gt_3_std"]
    assert len(outliers) == qc_data["flag_outliers_count"]
    for o in outliers:
        assert o["z_score"] >= 3.0
        assert o["flag"] in ["low_texture_pct", "scene_cut_pct", "static_period_pct"]
        assert o["domain"] in ["valorant", "teapearce", "csgo_expert", "csgo_competitive"]


def test_qc_distribution_comparison(qc_data):
    comp = qc_data["distribution_comparison_against_smoke"]
    for grp in ["csgo", "valorant", "teapearce"]:
        assert grp in comp
        fs = comp[grp]["full_sample"]
        ss = comp[grp]["smoke_sample"]
        assert fs["clips"] > ss["clips"]
        assert fs["frames"] > ss["frames"]
        assert "features_side_by_side" in comp[grp]
        assert "norm_mag" in comp[grp]["features_side_by_side"]
        assert "nominal_ang_speed_deg_s" in comp[grp]["features_side_by_side"]


def test_qc_markdown_exists():
    assert QC_MD_PATH.is_file()
    content = QC_MD_PATH.read_text(encoding="utf-8")
    assert "539" in content
    assert "834,738" in content
    assert "valorant_w31_p5_s1.1" in content
    assert "csgo_w25_p7_s1.5" in content
    assert "teapearce_w25_p7_s1.5" in content
