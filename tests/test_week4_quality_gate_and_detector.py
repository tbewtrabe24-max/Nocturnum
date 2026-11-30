"""tests/test_week4_quality_gate_and_detector.py
Unit tests verifying quality gate annotations, feature lists, detector smoke subset,
spectator segmentation, full detector inference (stride 2), and player split plans.
"""

from __future__ import annotations

import json
import pathlib
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
QG_SUMMARY_PATH = _REPO_ROOT / "reports" / "week4" / "quality_gate_summary.json"
DET_SMOKE_PATH = _REPO_ROOT / "reports" / "week4" / "detector_smoke_report.json"
SG_REPORT_PATH = _REPO_ROOT / "reports" / "week4" / "source_group_inference_report.json"
CONFIG_FEATURES_PATH = _REPO_ROOT / "configs" / "modelling_features.json"
SPEC_REPORT_PATH = _REPO_ROOT / "reports" / "week4" / "spectator_segments_audit.json"
PLAYER_AUDIT_PATH = _REPO_ROOT / "reports" / "week4" / "player_audit_and_split_proposals.json"
DET_SUMMARY_PATH = _REPO_ROOT / "reports" / "week4" / "full_detector_summary.json"
DET_FEATURES_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full_with_detector"


def test_quality_gate_summary():
    assert QG_SUMMARY_PATH.is_file()
    with QG_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    assert d["total_clips"] == 539
    assert d["total_passed"] == 530
    assert d["total_flagged"] == 9
    assert d["policy"] == "flag_only_never_delete"


def test_modelling_features_config():
    assert CONFIG_FEATURES_PATH.is_file()
    with CONFIG_FEATURES_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    assert "clip_jerk_over_vel" in d["dropped_features"]
    assert "clip_log_jerk_over_vel" in d["modelling_feature_groups"]["within_clip_ratios"]
    assert "clip_jerk_over_vel" not in d["modelling_feature_groups"]["within_clip_ratios"]


def test_spectator_segments_audit():
    assert SPEC_REPORT_PATH.is_file()
    with SPEC_REPORT_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    assert d["clips_affected_count"] == 121
    assert d["total_spectator_seconds"] > 1400.0


def test_player_audit_and_split_plans():
    assert PLAYER_AUDIT_PATH.is_file()
    with PLAYER_AUDIT_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    assert d["unique_players_count"] == 21
    assert "plan_a_match_grouped" in d["proposed_split_plans"]
    assert "plan_b_player_grouped" in d["proposed_split_plans"]
    assert "single_player_source_limitations" in d


def test_full_detector_summary():
    assert DET_SUMMARY_PATH.is_file()
    with DET_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    assert d["total_clips_processed"] == 494
    assert d["failed"] == 0
    assert d["success"] + d["resumed"] == 494


def test_full_detector_parquet_schemas():
    for dom in ["teapearce", "valorant", "csgo_expert", "csgo_competitive"]:
        dom_dir = DET_FEATURES_DIR / dom
        files = list(dom_dir.glob("*.parquet"))
        assert len(files) > 0, f"No parquets in {dom_dir}"
        sample_df = pd.read_parquet(files[0])
        assert sample_df["detector_stride"].iloc[0] == 2
        assert "target_presence_share" in sample_df.columns
        assert "norm_target_dist" in sample_df.columns
        assert "spectator_segment" in sample_df.columns
        assert "exclude_window" in sample_df.columns
        if dom == "csgo_competitive":
            assert sample_df["teammate_ambiguity"].iloc[0] is True or sample_df["teammate_ambiguity"].iloc[0] == True
        else:
            assert sample_df["teammate_ambiguity"].iloc[0] is False or sample_df["teammate_ambiguity"].iloc[0] == False
