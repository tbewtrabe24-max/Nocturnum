"""tests/test_week5_processing.py
Unit tests verifying Week 5 Step 3 full provisional processing outputs:
- Parquet file existence and schemas
- Window capping at max 35 windows per clip
- Complete isolation of CS2 exploratory windows
- Kinematics-only gating for clips with overlays/menus/ESP
- Source grouping consistency (cluster_flush_4_7)
- Zero alteration to clean dataset files and windows
- Verification of MODEL_INPUT_FEATURES and FORBIDDEN_DOMAIN_COLUMNS
"""

import pathlib
import pandas as pd
import pytest

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WINDOWS_CHEAT_DIR = _REPO_ROOT / "data" / "derived" / "windows_cheat"
WINDOWS_CLEAN_DIR = _REPO_ROOT / "data" / "derived" / "windows"
FEATURES_CHEAT_DIR = _REPO_ROOT / "data" / "derived" / "features" / "cheat"

from src.nocturnum.features import (
    MODEL_INPUT_FEATURES,
    MODEL_INPUT_KINEMATIC_FEATURES,
    MODEL_INPUT_TARGET_FEATURES,
    FORBIDDEN_DOMAIN_COLUMNS,
)


@pytest.fixture(scope="module")
def cheat_windows_2s():
    p = WINDOWS_CHEAT_DIR / "windows_2s_cheat.parquet"
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)


@pytest.fixture(scope="module")
def cheat_windows_4s():
    p = WINDOWS_CHEAT_DIR / "windows_4s_cheat.parquet"
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)


@pytest.fixture(scope="module")
def cs2_windows_2s():
    p = WINDOWS_CHEAT_DIR / "cs2_exploratory" / "windows_2s_cs2.parquet"
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)


@pytest.fixture(scope="module")
def cs2_windows_4s():
    p = WINDOWS_CHEAT_DIR / "cs2_exploratory" / "windows_4s_cs2.parquet"
    assert p.exists(), f"Missing {p}"
    return pd.read_parquet(p)


def test_cheat_windows_exist_and_non_empty(cheat_windows_2s, cheat_windows_4s):
    assert len(cheat_windows_2s) > 0, "windows_2s_cheat.parquet is empty"
    assert len(cheat_windows_4s) > 0, "windows_4s_cheat.parquet is empty"
    assert "label" in cheat_windows_2s.columns
    assert (cheat_windows_2s["label"] == "cheat").all()
    assert (cheat_windows_2s["is_provisional"] == True).all()


def test_window_cap_max_35(cheat_windows_2s, cheat_windows_4s):
    counts_2s = cheat_windows_2s["clip_id"].value_counts()
    for cid, cnt in counts_2s.items():
        assert cnt <= 35, f"Clip {cid} has {cnt} 2s windows, exceeding cap of 35"

    counts_4s = cheat_windows_4s["clip_id"].value_counts()
    for cid, cnt in counts_4s.items():
        assert cnt <= 35, f"Clip {cid} has {cnt} 4s windows, exceeding cap of 35"


def test_cs2_exploratory_isolation(cheat_windows_2s, cheat_windows_4s, cs2_windows_2s, cs2_windows_4s):
    # cheat_csgo_04 must NOT appear in main cheat window datasets
    assert "cheat_csgo_04" not in cheat_windows_2s["clip_id"].values
    assert "cheat_csgo_04" not in cheat_windows_4s["clip_id"].values

    # cheat_csgo_04 must be the only clip in cs2_exploratory
    assert (cs2_windows_2s["clip_id"] == "cheat_csgo_04").all()
    assert (cs2_windows_4s["clip_id"] == "cheat_csgo_04").all()
    assert len(cs2_windows_2s) == 9
    assert len(cs2_windows_4s) == 4


def test_source_group_clustering(cheat_windows_2s):
    flush4_groups = cheat_windows_2s.loc[cheat_windows_2s["clip_id"] == "cheat_csgo_08", "source_group"].unique()
    flush7_groups = cheat_windows_2s.loc[cheat_windows_2s["clip_id"] == "cheat_csgo_11", "source_group"].unique()

    assert len(flush4_groups) == 1 and flush4_groups[0] == "cluster_flush_4_7"
    assert len(flush7_groups) == 1 and flush7_groups[0] == "cluster_flush_4_7"


def test_kinematics_only_gated_clips(cheat_windows_2s):
    gated_clips = [
        "cheat_valorant_01",
        "cheat_valorant_02",
        "cheat_valorant_04",
        "cheat_valorant_05",
        "cheat_valorant_06",
        "cheat_valorant_08",
        "cheat_valorant_10",
        "cheat_csgo_03",
    ]
    for cid in gated_clips:
        sub = cheat_windows_2s[cheat_windows_2s["clip_id"] == cid]
        if len(sub) > 0:
            assert (sub["target_presence_share"] == 0.0).all(), f"{cid} has non-zero target_presence_share"
            assert sub["target_dist_mean_present"].isna().all(), f"{cid} has non-NaN target_dist_mean_present"
            assert sub["nominal_target_ang_deg_mean"].isna().all(), f"{cid} has non-NaN nominal_target_ang_deg_mean"
            assert sub["target_ang_speed_present"].isna().all(), f"{cid} has non-NaN target_ang_speed_present"


def test_clean_datasets_unaltered():
    p_2s = WINDOWS_CLEAN_DIR / "windows_2s.parquet"
    p_4s = WINDOWS_CLEAN_DIR / "windows_4s.parquet"
    assert p_2s.exists(), "Clean windows_2s.parquet missing"
    assert p_4s.exists(), "Clean windows_4s.parquet missing"

    df_clean_2s = pd.read_parquet(p_2s)
    df_clean_4s = pd.read_parquet(p_4s)
    assert len(df_clean_2s) == 12042, f"Expected 12042 clean 2s windows, got {len(df_clean_2s)}"
    assert len(df_clean_4s) == 5774, f"Expected 5774 clean 4s windows, got {len(df_clean_4s)}"


def test_model_feature_columns_and_forbidden_check(cheat_windows_2s):
    # All model input features must be present
    for feat in MODEL_INPUT_FEATURES:
        assert feat in cheat_windows_2s.columns, f"Model feature {feat} missing from cheat windows"

    # None of the forbidden domain columns should be in MODEL_INPUT_FEATURES
    for forb in FORBIDDEN_DOMAIN_COLUMNS:
        assert forb not in MODEL_INPUT_FEATURES, f"Forbidden column {forb} found in MODEL_INPUT_FEATURES"


def test_all_21_feature_parquets_exist():
    # 11 CS:GO clips (including cs2)
    for i in range(1, 12):
        cid = f"cheat_csgo_{i:02d}"
        if cid == "cheat_csgo_04":
            p = FEATURES_CHEAT_DIR / "cs2_exploratory" / f"{cid}_features.parquet"
        else:
            p = FEATURES_CHEAT_DIR / "csgo" / f"{cid}_features.parquet"
        assert p.exists(), f"Feature parquet missing for {cid}: {p}"

    # 10 Valorant clips
    for i in range(1, 11):
        cid = f"cheat_valorant_{i:02d}"
        p = FEATURES_CHEAT_DIR / "valorant" / f"{cid}_features.parquet"
        assert p.exists(), f"Feature parquet missing for {cid}: {p}"
