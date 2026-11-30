"""tests/test_week4_detector_full.py
Unit tests verifying the full dataset detector inference, spectator audit, and split proposals.
"""

from __future__ import annotations

import json
import pathlib
import pytest
import pandas as pd

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DETECTOR_OUT_DIR = _REPO_ROOT / "data" / "derived" / "features" / "full_with_detector"
SPECTATOR_REPORT_PATH = _REPO_ROOT / "reports" / "week4" / "spectator_segments_audit.json"
PLAYER_AUDIT_PATH = _REPO_ROOT / "reports" / "week4" / "player_audit_and_split_proposals.json"
DETECTOR_SUMMARY_PATH = _REPO_ROOT / "reports" / "week4" / "full_detector_summary.json"


def test_spectator_segments_audit():
    assert SPECTATOR_REPORT_PATH.is_file()
    with SPECTATOR_REPORT_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    assert d["clips_affected_count"] == 121
    assert d["total_spectator_seconds"] > 1400.0
    assert d["total_spectator_frames"] > 40000


def test_full_detector_summary():
    assert DETECTOR_SUMMARY_PATH.is_file()
    with DETECTOR_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    assert d["total_clips_processed"] == 494
    assert d["failed"] == 0


def test_detector_output_files_and_schema():
    for dom, expected_count in [("valorant", 126), ("teapearce", 45), ("csgo_expert", 13), ("csgo_competitive", 355)]:
        p_dir = DETECTOR_OUT_DIR / dom
        files = list(p_dir.glob("*.parquet"))
        assert len(files) == expected_count, f"{dom} has {len(files)} files, expected {expected_count}"

    # Sample inspect
    sample_p = next((DETECTOR_OUT_DIR / "csgo_competitive").glob("*.parquet"))
    df_sample = pd.read_parquet(sample_p)
    assert df_sample["detector_stride"].iloc[0] == 2
    assert df_sample["teammate_ambiguity"].iloc[0] == True
    assert "target_presence_share" in df_sample.columns
    assert "target_dist_mean_present" in df_sample.columns
    assert "target_ang_speed_present" in df_sample.columns

    val_sample_p = next((DETECTOR_OUT_DIR / "valorant").glob("*.parquet"))
    df_val = pd.read_parquet(val_sample_p)
    assert df_val["teammate_ambiguity"].iloc[0] == False


def test_player_audit_report():
    assert PLAYER_AUDIT_PATH.is_file()
    with PLAYER_AUDIT_PATH.open("r", encoding="utf-8") as f:
        d = json.load(f)
    assert d["unique_players_count"] == 21
    assert d["unique_matches_count"] == 5
    assert "plan_a_match_grouped" in d["proposed_split_plans"]
    assert "plan_b_player_grouped" in d["proposed_split_plans"]
