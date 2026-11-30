"""tests/test_week4_windows.py
Tests for Week 4 Clean-Data Window Dataset Assembly.
Verifies schemas, kinematic/target feature columns, exclusion constraints,
and zero player/match leakage across splits and LOMO folds.
"""

from __future__ import annotations

import pathlib
import pytest
import pandas as pd
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WINDOWS_2S_PATH = REPO_ROOT / "data" / "derived" / "windows" / "windows_2s.parquet"
WINDOWS_4S_PATH = REPO_ROOT / "data" / "derived" / "windows" / "windows_4s.parquet"
SUMMARY_PATH = REPO_ROOT / "reports" / "week4" / "window_dataset_summary.json"


@pytest.fixture(scope="module")
def df_2s() -> pd.DataFrame:
    assert WINDOWS_2S_PATH.exists(), f"Missing {WINDOWS_2S_PATH}"
    return pd.read_parquet(WINDOWS_2S_PATH)


@pytest.fixture(scope="module")
def df_4s() -> pd.DataFrame:
    assert WINDOWS_4S_PATH.exists(), f"Missing {WINDOWS_4S_PATH}"
    return pd.read_parquet(WINDOWS_4S_PATH)


def test_window_datasets_exist_and_non_empty(df_2s: pd.DataFrame, df_4s: pd.DataFrame):
    assert len(df_2s) > 10000, f"Expected >10,000 2s windows, got {len(df_2s)}"
    assert len(df_4s) > 5000, f"Expected >5,000 4s windows, got {len(df_4s)}"
    assert SUMMARY_PATH.exists(), f"Missing {SUMMARY_PATH}"


def test_required_metadata_columns(df_2s: pd.DataFrame):
    required_cols = [
        "clip_id",
        "domain",
        "game",
        "fps",
        "window_duration_s",
        "window_start_s",
        "window_end_s",
        "n_frames",
        "moving_fraction",
        "default_split",
        "lomo_fold1",
        "lomo_fold2",
        "lomo_fold3",
        "match_id",
        "round_id",
        "player_id",
        "teammate_ambiguity",
    ]
    for col in required_cols:
        assert col in df_2s.columns, f"Missing required column: {col}"


def test_tier1_kinematic_features_present(df_2s: pd.DataFrame):
    kinematic_cols = [
        "clip_log_jerk_over_vel_mean",
        "clip_log_jerk_over_vel_std",
        "clip_acc_mean",
        "clip_acc_std",
        "clip_acc_p95",
        "clip_jerk_mean",
        "clip_jerk_std",
        "clip_jerk_p95",
        "clip_peak_over_med_mean",
        "clip_peak_over_med_p95",
        "clip_max_over_med",
        "clip_zscore_vel_mean",
        "clip_zscore_vel_std",
        "clip_zscore_dx_mean",
        "clip_zscore_dy_mean",
        "norm_med_dx_mean",
        "norm_med_dy_mean",
        "norm_mag_mean",
        "norm_mag_std",
        "norm_mag_p95",
        "nominal_ang_speed_mean",
        "nominal_ang_speed_median",
        "nominal_ang_speed_p95",
        "reversal_rate_per_sec",
    ]
    for col in kinematic_cols:
        assert col in df_2s.columns, f"Missing kinematic feature: {col}"
        # Ensure no infinite values
        assert not np.isinf(df_2s[col].dropna()).any(), f"Inf found in {col}"


def test_missingness_aware_target_features(df_2s: pd.DataFrame):
    target_cols = [
        "head_source_detected_frac",
        "head_source_estimated_frac",
        "head_source_none_frac",
        "target_presence_share",
        "target_dist_mean_present",
        "target_dist_p95_present",
        "target_ang_speed_present",
        "nominal_target_ang_deg_mean",
    ]
    for col in target_cols:
        assert col in df_2s.columns, f"Missing target feature: {col}"

    # Head source fractions should sum to ~1.0
    sum_fractions = (
        df_2s["head_source_detected_frac"]
        + df_2s["head_source_estimated_frac"]
        + df_2s["head_source_none_frac"]
    )
    assert np.allclose(sum_fractions, 1.0, atol=1e-3)


def test_quality_and_exclusion_criteria(df_2s: pd.DataFrame, df_4s: pd.DataFrame):
    # All windows in dataset must have moving_fraction >= 0.50
    assert (df_2s["moving_fraction"] >= 0.50).all()
    assert (df_4s["moving_fraction"] >= 0.50).all()

    # Window durations
    assert np.allclose(df_2s["window_duration_s"], 2.0)
    assert np.allclose(df_4s["window_duration_s"], 4.0)


def test_teammate_ambiguity_tagging(df_2s: pd.DataFrame):
    csgo_comp = df_2s[df_2s["domain"] == "csgo_competitive"]
    other_domains = df_2s[df_2s["domain"] != "csgo_competitive"]

    assert csgo_comp["teammate_ambiguity"].all(), "CS:GO competitive must have teammate_ambiguity=True"
    assert not other_domains["teammate_ambiguity"].any(), "Other domains must have teammate_ambiguity=False"


def test_csgo_player_and_match_isolation(df_2s: pd.DataFrame):
    csgo_comp = df_2s[df_2s["domain"] == "csgo_competitive"]

    # Verify Plan A: Train, Val, Test have disjoint matches
    train_matches = set(csgo_comp[csgo_comp["default_split"] == "train"]["match_id"].unique())
    val_matches = set(csgo_comp[csgo_comp["default_split"] == "val"]["match_id"].unique())
    test_matches = set(csgo_comp[csgo_comp["default_split"] == "test"]["match_id"].unique())

    assert train_matches.isdisjoint(val_matches), "Train and Val share matches"
    assert train_matches.isdisjoint(test_matches), "Train and Test share matches"
    assert val_matches.isdisjoint(test_matches), "Val and Test share matches"

    # Verify Plan A: Train, Val, Test have disjoint players
    train_players = set(csgo_comp[csgo_comp["default_split"] == "train"]["player_id"].unique())
    val_players = set(csgo_comp[csgo_comp["default_split"] == "val"]["player_id"].unique())
    test_players = set(csgo_comp[csgo_comp["default_split"] == "test"]["player_id"].unique())

    assert train_players.isdisjoint(val_players), "Train and Val share players"
    assert train_players.isdisjoint(test_players), "Train and Test share players"
    assert val_players.isdisjoint(test_players), "Val and Test share players"

    # Verify single matches S1 and S2 are always assigned to Train across all folds
    s1_match = "g151-c-20220408093547288403881_de_dust2"
    s2_match = "g151-c-20220403132450318523519_de_dust2"
    for fold in ["default_split", "lomo_fold1", "lomo_fold2", "lomo_fold3"]:
        s1_rows = csgo_comp[csgo_comp["match_id"] == s1_match]
        s2_rows = csgo_comp[csgo_comp["match_id"] == s2_match]
        if len(s1_rows) > 0:
            assert (s1_rows[fold] == "train").all(), f"S1 not in train for {fold}"
        if len(s2_rows) > 0:
            assert (s2_rows[fold] == "train").all(), f"S2 not in train for {fold}"


def test_model_input_features_exclude_domain_shortcuts():
    import sys
    sys.path.insert(0, str(REPO_ROOT / "src"))
    from nocturnum.features import (
        MODEL_INPUT_FEATURES,
        FORBIDDEN_DOMAIN_COLUMNS,
        METADATA_COLUMNS,
    )

    # 1. Ensure model-input feature list is non-empty and well-formed
    assert len(MODEL_INPUT_FEATURES) == 29, f"Expected 29 model features, got {len(MODEL_INPUT_FEATURES)}"

    # 2. Strict exclusion test: forbidden domain columns must not appear in model inputs
    intersection = set(MODEL_INPUT_FEATURES).intersection(set(FORBIDDEN_DOMAIN_COLUMNS))
    assert len(intersection) == 0, f"Domain-identifying shortcuts leaked into MODEL_INPUT_FEATURES: {intersection}"

    # 3. Specific individual assertions for required banned columns
    banned_explicit = [
        "teammate_ambiguity",
        "fps",
        "resolution_group",
        "flow_estimator",
        "head_source_detected_frac",
        "head_source_estimated_frac",
        "head_source_none_frac",
    ]
    for col in banned_explicit:
        assert col not in MODEL_INPUT_FEATURES, f"Banned column {col} found in model feature list!"

    # 4. Ensure metadata columns also do not appear in model inputs
    meta_leak = set(MODEL_INPUT_FEATURES).intersection(set(METADATA_COLUMNS))
    assert len(meta_leak) == 0, f"Metadata columns leaked into model inputs: {meta_leak}"


def test_csgo_expert_is_eval_only(df_2s: pd.DataFrame, df_4s: pd.DataFrame):
    expert_2s = df_2s[df_2s["domain"] == "csgo_expert"]
    expert_4s = df_4s[df_4s["domain"] == "csgo_expert"]

    assert len(expert_2s) > 0, "No CS:GO expert windows found in 2s dataset"
    assert (expert_2s["default_split"] == "eval_only").all(), "CS:GO expert 2s must be eval_only"
    assert (expert_2s["lomo_fold1"] == "eval_only").all()
    assert (expert_2s["lomo_fold2"] == "eval_only").all()
    assert (expert_2s["lomo_fold3"] == "eval_only").all()

    assert (expert_4s["default_split"] == "eval_only").all(), "CS:GO expert 4s must be eval_only"


def test_valorant_and_teapearce_splits_disjoint(df_2s: pd.DataFrame):
    # Valorant sessions
    val = df_2s[df_2s["domain"] == "valorant"]
    val_train_stems = set(val[val["default_split"] == "train"]["source_stem"].unique())
    val_val_stems = set(val[val["default_split"] == "val"]["source_stem"].unique())
    val_test_stems = set(val[val["default_split"] == "test"]["source_stem"].unique())

    assert val_train_stems.isdisjoint(val_val_stems), "Valorant train and val share clips"
    assert val_train_stems.isdisjoint(val_test_stems), "Valorant train and test share clips"
    assert val_val_stems.isdisjoint(val_test_stems), "Valorant val and test share clips"

    # TeaPearce files
    tp = df_2s[df_2s["domain"] == "teapearce"]
    tp_train_stems = set(tp[tp["default_split"] == "train"]["source_stem"].unique())
    tp_val_stems = set(tp[tp["default_split"] == "val"]["source_stem"].unique())
    tp_test_stems = set(tp[tp["default_split"] == "test"]["source_stem"].unique())

    assert tp_train_stems.isdisjoint(tp_val_stems), "TeaPearce train and val share files"
    assert tp_train_stems.isdisjoint(tp_test_stems), "TeaPearce train and test share files"
    assert tp_val_stems.isdisjoint(tp_test_stems), "TeaPearce val and test share files"

